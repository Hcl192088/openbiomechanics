"""Analyze elbow varus moment vs pitch speed trade-off and load efficiency.

Uses POI `elbow_varus_moment` (peak internal elbow varus moment, Nm; README.md)
both raw (Nm) and normalized by body mass x height (`session_mass_kg *
session_height_m`, units Nm/(kg*m)) from `metadata.csv`.

Event & handedness rules (per AGENTS.md):
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Left-handers (`p_throws == "L"`) are verified for sign consistency in
    `elbow_varus_moment` and for agreement between `joint_angles.csv` and POI
    at FP (`elbow_angle_x` vs `elbow_flexion_fp`, `shoulder_angle_y` vs
    `shoulder_abduction_fp`, `lead_knee_angle_x(FP) - lead_knee_angle_x(BR)` vs
    `lead_knee_extension_from_fp_to_br`).

Analyses (session = prefix of `session_pitch` before '_'; pitcher bootstrap
N = 2000, seed = 0; split-half = sorted sessions shuffled with
`np.random.default_rng(10)`):
  1. Speed/load trade-off:
     - Between pitchers (pitcher means) and within pitcher (pitcher-centred,
       pitcher-cluster bootstrap): Pearson r of raw and normalized varus moment
       with `pitch_speed_mph`, plus within-pitcher (and between-pitcher) OLS
       slope in Nm per mph (and Nm/(kg*m) per mph).
  2. Load efficiency = OLS residual of pitcher-mean `pitch_speed_mph` regressed
     on pitcher-mean normalized varus moment (`Nm/(kg*m)`), in mph.
     Screens a pre-stated list of 10 mechanics against efficiency (pitcher
     means, Benjamini-Hochberg FDR-corrected) and reports the top 3.
  3. Split-half by pitcher (`default_rng(10)` shuffle, halves) for the top 3
     candidates from item 2: r + 95% bootstrap CI per half.

Outputs (5 CSVs) in:
  baseball_pitching/code/py/elbow_varus_efficiency_outputs/
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_kinematic_sequence import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_ci,
    near,
    partial_r,
    pearson_r,
    r_pvalue,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)

OUT_DIR = HERE / "elbow_varus_efficiency_outputs"
KS_PER_PITCH_PATH = HERE / "kinematic_sequence_outputs" / "per_pitch.csv"

VARUS_COL = "elbow_varus_moment"
VARUS_NORM_COL = "elbow_varus_norm_nm_per_kgm"
EFF_COL = "efficiency_mph"
SPLIT_SEED = 10

METRIC_LABELS: dict[str, str] = {
    VARUS_COL: "Peak Elbow Varus Moment (Varus (+)/Valgus (-), Nm)",
    VARUS_NORM_COL: "Normalized Elbow Varus Moment (Varus (+), Nm/(kg*m))",
    SPEED_COL: "Pitch Speed (mph)",
    EFF_COL: "Pitch Speed Efficiency Residual (Faster (+)/Slower (-) per Norm Varus, mph)",
    "max_shoulder_external_rotation": (
        "Max Shoulder External Rotation (External (+)/Internal (-), deg)"
    ),
    "elbow_angle_x_fp": "Elbow Angle X at FP (Flexion (+)/Extension (-), deg)",
    "shoulder_abduction_fp": "Shoulder Abduction at FP (Abduction (+), deg)",
    "shoulder_abduction_br": "Shoulder Angle Y at BR (Abduction (+), deg)",
    "max_torso_rotational_velo": (
        "Max Torso Rotational Velocity (Toward Home (+)/Away (-), deg/s)"
    ),
    "max_rotation_hip_shoulder_separation": (
        "Max Hip-Shoulder Separation (Separation (+)/Closing (-), deg)"
    ),
    "torso_anterior_tilt_br": (
        "Torso Anterior Tilt at BR (Flexion (+)/Extension (-), deg)"
    ),
    "lead_knee_extension_from_fp_to_br": (
        "Lead Knee Extension FP-to-BR (Extension (+)/Flexion (-), deg)"
    ),
    "arm_slot": "Arm Slot (Global Forearm Projection Angle, deg)",
    "gap_torso_to_elbow_ms": (
        "Torso-to-Elbow Peak Velocity Gap (Elbow After Torso (+), ms)"
    ),
    "lead_knee_extension_angular_velo_br": (
        "Lead Knee Extension Angular Velocity at BR (Extension (+)/Flexion (-), deg/s)"
    ),
    "lead_knee_angle_x_br": (
        "Lead Knee Angle X at BR (Flexion (+)/Extension (-), deg)"
    ),
}

# Pre-stated primary candidate screen (exact order; BH-corrected across this family)
PRIMARY_CANDIDATES: list[tuple[str, str]] = [
    ("max_shoulder_external_rotation", "poi"),
    ("elbow_angle_x_fp", "joint_angles@fp_poi_time"),
    ("shoulder_abduction_fp", "poi"),
    ("shoulder_abduction_br", "joint_angles@BR_time"),
    ("max_torso_rotational_velo", "poi"),
    ("max_rotation_hip_shoulder_separation", "poi"),
    ("torso_anterior_tilt_br", "poi"),
    ("lead_knee_extension_from_fp_to_br", "poi"),
    ("arm_slot", "poi"),
    ("gap_torso_to_elbow_ms", "kinematic_sequence_outputs/per_pitch.csv"),
]

# Secondary lead-knee metrics logged for sensitivity only (excluded from primary BH family)
SENSITIVITY_CANDIDATES: list[tuple[str, str]] = [
    ("lead_knee_extension_angular_velo_br", "poi"),
    ("lead_knee_angle_x_br", "joint_angles@BR_time"),
]


def ols_fit_resid(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Simple OLS y = intercept + slope * x; returns (intercept, slope, resid)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) < 3 or not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        return (np.nan, np.nan, np.full_like(y, np.nan, dtype=float))
    xm = float(x.mean())
    ym = float(y.mean())
    x0 = x - xm
    sxx = float(np.dot(x0, x0))
    if sxx <= 0.0 or not np.isfinite(sxx):
        return (np.nan, np.nan, np.full_like(y, np.nan, dtype=float))
    slope = float(np.dot(x0, y - ym) / sxx)
    intercept = float(ym - slope * xm)
    return intercept, slope, y - (intercept + slope * x)


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope dy/dx for 1D arrays x and y."""
    _, slope, _ = ols_fit_resid(y, x)
    return slope


def boot_slope_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Between-pitcher OLS slope dy/dx with pitcher bootstrap 95% CI."""
    if len(x) < 4:
        return (np.nan, np.nan, np.nan)
    s = ols_slope(x, y)
    lo, hi = boot_ci(lambda i: ols_slope(x[i], y[i]), len(x), n_boot=N_BOOT, seed=BOOT_SEED)
    return s, lo, hi


def within_pitcher_slope_ci(
    df: pd.DataFrame, xcol: str, ycol: str
) -> tuple[float, float, float, int]:
    """Within-pitcher (pitcher-centred) OLS slope dy/dx with pitcher-cluster bootstrap CI."""
    d = df.dropna(subset=[xcol, ycol, "session"]).copy()
    if d.empty:
        return (np.nan, np.nan, np.nan, 0)

    xc = d[xcol] - d.groupby("session")[xcol].transform("mean")
    yc = d[ycol] - d.groupby("session")[ycol].transform("mean")
    xc_a = xc.to_numpy(dtype=float)
    yc_a = yc.to_numpy(dtype=float)
    sxx_tot = float(np.dot(xc_a, xc_a))
    slope = float(np.dot(xc_a, yc_a) / sxx_tot) if sxx_tot > 0.0 else np.nan

    d = d.assign(_xc=xc, _yc=yc)
    sxx_list: list[float] = []
    sxy_list: list[float] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        xv = g["_xc"].to_numpy(dtype=float)
        yv = g["_yc"].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        sxx_list.append(float(np.dot(xv, xv)))
        sxy_list.append(float(np.dot(xv, yv)))

    sxx_a = np.asarray(sxx_list, dtype=float)
    sxy_a = np.asarray(sxy_list, dtype=float)
    if len(sxx_a) < 4 or n_ge2 == 0:
        return (slope, np.nan, np.nan, n_ge2)

    def cluster_slope(idx: np.ndarray) -> float:
        denom = float(sxx_a[idx].sum())
        return float(sxy_a[idx].sum() / denom) if denom > 0.0 else np.nan

    lo, hi = boot_ci(cluster_slope, len(sxx_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return slope, lo, hi, n_ge2


def boot_eff_r_ci(
    m: np.ndarray, speed: np.ndarray, varus_norm: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Correlation r(m, resid(speed | varus_norm)) with refit & fixed bootstrap CIs.

    Returns (r, ci_lo_refit, ci_hi_refit, p_value, ci_lo_fixed, ci_hi_fixed).
    """
    n = len(m)
    if n < 5:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    _, _, eff = ols_fit_resid(speed, varus_norm)
    r = pearson_r(m, eff)
    p = r_pvalue(r, n - 2)

    def stat_refit(idx: np.ndarray) -> float:
        _, _, eff_b = ols_fit_resid(speed[idx], varus_norm[idx])
        if not np.all(np.isfinite(eff_b)):
            return np.nan
        return pearson_r(m[idx], eff_b)

    lo_refit, hi_refit = boot_ci(stat_refit, n, n_boot=N_BOOT, seed=BOOT_SEED)
    lo_fix, hi_fix = boot_ci(
        lambda idx: pearson_r(m[idx], eff[idx]), n, n_boot=N_BOOT, seed=BOOT_SEED
    )
    return r, lo_refit, hi_refit, p, lo_fix, hi_fix


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (NaN-preserving)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=float)
    q = ranked * (m / ranks)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    adj = np.empty(m, dtype=float)
    adj[order] = q
    out[valid] = adj
    return out


def match_stats(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """Return (pearson_r, median_abs_diff, n) for finite paired entries."""
    m = a.notna() & b.notna()
    n = int(m.sum())
    if n < 3:
        return (np.nan, np.nan, n)
    av = a[m].to_numpy(dtype=float)
    bv = b[m].to_numpy(dtype=float)
    return (pearson_r(av, bv), float(np.median(np.abs(av - bv))), n)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        "max_shoulder_external_rotation",
        "elbow_flexion_fp",
        "shoulder_abduction_fp",
        "max_torso_rotational_velo",
        "max_rotation_hip_shoulder_separation",
        "torso_anterior_tilt_br",
        "lead_knee_extension_from_fp_to_br",
        "lead_knee_extension_angular_velo_br",
        "arm_slot",
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    add_check("poi_varus_col_found", VARUS_COL, True)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    meta_cols = [
        "session_pitch",
        "session",
        "session_mass_kg",
        "session_height_m",
        SPEED_COL,
    ]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(
        columns={"session": "meta_session", SPEED_COL: "meta_pitch_speed_mph"}
    )

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    meta_ok = bool(
        df["session_mass_kg"].notna().all()
        and df["session_height_m"].notna().all()
        and (df["session_mass_kg"] > 0).all()
        and (df["session_height_m"] > 0).all()
    )
    add_check("meta_mass_height_complete_positive", meta_ok, meta_ok)
    sess_match_meta = bool((df["session"].astype(str) == df["meta_session"].astype(str)).all())
    add_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)

    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_pitch_speed_mph"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    df["bw_x_h_kgm"] = df["session_mass_kg"] * df["session_height_m"]
    df.loc[~(df["bw_x_h_kgm"] > 0), "bw_x_h_kgm"] = np.nan
    df[VARUS_NORM_COL] = df[VARUS_COL] / df["bw_x_h_kgm"]

    bwh_const = bool(
        (df.groupby("session")["bw_x_h_kgm"].nunique(dropna=True) <= 1).all()
    )
    add_check("bw_x_h_constant_within_session", bwh_const, bwh_const)

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    # ---------------- 2. Validate elbow_varus_moment by handedness ----------------
    v_all = df[VARUS_COL]
    n_varus = int(v_all.notna().sum())
    med_all = float(v_all.median())
    med_r = float(df.loc[df["p_throws"] == "R", VARUS_COL].median())
    med_l = float(df.loc[df["p_throws"] == "L", VARUS_COL].median())
    min_r = float(df.loc[df["p_throws"] == "R", VARUS_COL].min())
    min_l = float(df.loc[df["p_throws"] == "L", VARUS_COL].min())
    med_norm_r = float(df.loc[df["p_throws"] == "R", VARUS_NORM_COL].median())
    med_norm_l = float(df.loc[df["p_throws"] == "L", VARUS_NORM_COL].median())

    sign_consistent = bool(
        np.isfinite(med_r)
        and np.isfinite(med_l)
        and (np.sign(med_r) == np.sign(med_l))
        and (med_r > 0.0)
        and (med_l > 0.0)
    )
    add_check("varus_n_non_missing", f"{n_varus}/{len(df)}", n_varus > 0)
    add_check("varus_median_all_nm", f"{med_all:.3f}", np.isfinite(med_all))
    add_check("varus_median_R_nm", f"{med_r:.3f} (min={min_r:.3f})", np.isfinite(med_r))
    add_check("varus_median_L_nm", f"{med_l:.3f} (min={min_l:.3f})", np.isfinite(med_l))
    add_check("varus_sign_consistent_R_L", sign_consistent, sign_consistent)
    add_check(
        "varus_norm_median_R_L_nm_per_kgm",
        f"R={med_norm_r:.4f}, L={med_norm_l:.4f}",
        np.isfinite(med_norm_r) and np.isfinite(med_norm_l),
    )

    # Always print the validation line before any potential stop on sign inconsistency
    print(
        f"Validate varus: col={VARUS_COL} (Nm) | n_non_missing={n_varus}/{len(df)} | "
        f"median R={med_r:.2f}, L={med_l:.2f} Nm (sign_consistent={'PASS' if sign_consistent else 'FAIL'}) | "
        f"norm Nm/(kg*m) median R={med_norm_r:.3f}, L={med_norm_l:.3f}"
    )
    if not sign_consistent:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(
            f"STOP: inconsistent or non-positive {VARUS_COL} median by handedness "
            f"(R={med_r}, L={med_l})."
        )

    # ---------------- 3. Extract full-signal angles at fp_poi_time & BR_time ----------------
    ang_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "BR_time",
        "elbow_angle_x",
        "shoulder_angle_y",
        "torso_angle_x",
        "lead_knee_angle_x",
    ]
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    sig_rows: list[dict] = []
    fp_diffs_ms: list[float] = []
    br_diffs_ms: list[float] = []
    fp_poi_mismatch = 0

    for row in df[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp.get(sp)
        if g is None or g.empty:
            sig_rows.append(dict(session_pitch=sp))
            continue

        t = g["time"].to_numpy(dtype=float)
        fp_sig_vals = g["fp_poi_time"].dropna().unique()
        br_sig_vals = g["BR_time"].dropna().unique()
        fp_t = float(fp_sig_vals[0]) if len(fp_sig_vals) > 0 else np.nan
        br_t = float(br_sig_vals[0]) if len(br_sig_vals) > 0 else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            fp_poi_mismatch += 1

        rec: dict[str, object] = dict(session_pitch=sp, BR_time=br_t)
        if np.isfinite(fp_t):
            i_fp = near(t, fp_t)
            fp_diffs_ms.append(abs(float(t[i_fp]) - fp_t) * 1000.0)
            rec["elbow_angle_x_fp"] = float(g["elbow_angle_x"].iloc[i_fp])
            rec["shoulder_angle_y_fp_sig"] = float(g["shoulder_angle_y"].iloc[i_fp])
            rec["lead_knee_angle_x_fp_sig"] = float(g["lead_knee_angle_x"].iloc[i_fp])
        if np.isfinite(br_t):
            i_br = near(t, br_t)
            br_diffs_ms.append(abs(float(t[i_br]) - br_t) * 1000.0)
            rec["shoulder_abduction_br"] = float(g["shoulder_angle_y"].iloc[i_br])
            rec["torso_angle_x_br_sig"] = float(g["torso_angle_x"].iloc[i_br])
            rec["lead_knee_angle_x_br"] = float(g["lead_knee_angle_x"].iloc[i_br])
        if "lead_knee_angle_x_fp_sig" in rec and "lead_knee_angle_x_br" in rec:
            rec["lead_knee_ext_fp_to_br_sig"] = (
                float(rec["lead_knee_angle_x_fp_sig"]) - float(rec["lead_knee_angle_x_br"])
            )
        sig_rows.append(rec)

    sig_df = pd.DataFrame(sig_rows)
    df = df.merge(sig_df, on="session_pitch", how="left", validate="one_to_one")

    max_fp_snap_ms = float(np.max(fp_diffs_ms)) if fp_diffs_ms else np.nan
    max_br_snap_ms = float(np.max(br_diffs_ms)) if br_diffs_ms else np.nan
    add_check("fp_poi_time_matches_joint_angles", fp_poi_mismatch == 0, fp_poi_mismatch == 0)
    add_check(
        "fp_nearest_frame_max_err_ms",
        f"{max_fp_snap_ms:.4f}",
        np.isfinite(max_fp_snap_ms) and max_fp_snap_ms < 2.0,
    )
    add_check(
        "br_nearest_frame_max_err_ms",
        f"{max_br_snap_ms:.4f}",
        np.isfinite(max_br_snap_ms) and max_br_snap_ms < 2.0,
    )

    # Validate full-signal angle extractions against POI (overall & by handedness)
    val_pairs = [
        ("elbow_angle_x_fp", "elbow_flexion_fp", "elbow_fp_sig_vs_poi"),
        ("shoulder_angle_y_fp_sig", "shoulder_abduction_fp", "shoulder_abd_fp_sig_vs_poi"),
        ("torso_angle_x_br_sig", "torso_anterior_tilt_br", "torso_tilt_br_sig_vs_poi"),
        (
            "lead_knee_ext_fp_to_br_sig",
            "lead_knee_extension_from_fp_to_br",
            "lead_knee_ext_sig_vs_poi",
        ),
    ]
    angle_val_summary: dict[str, tuple[float, float]] = {}
    for sig_col, poi_col, chk_name in val_pairs:
        r_all, mad_all, n_all = match_stats(df[sig_col], df[poi_col])
        r_r, mad_r, _ = match_stats(
            df.loc[df["p_throws"] == "R", sig_col], df.loc[df["p_throws"] == "R", poi_col]
        )
        r_l, mad_l, _ = match_stats(
            df.loc[df["p_throws"] == "L", sig_col], df.loc[df["p_throws"] == "L", poi_col]
        )
        ok = bool(
            np.isfinite(r_all)
            and r_all > 0.999
            and np.isfinite(r_r)
            and r_r > 0.999
            and np.isfinite(r_l)
            and r_l > 0.999
        )
        add_check(
            chk_name,
            f"r={r_all:.6f} (R={r_r:.6f}, L={r_l:.6f}), med|d|={mad_all:.4f} deg (n={n_all})",
            ok,
        )
        angle_val_summary[chk_name] = (r_all, mad_all)

    # ---------------- 4. Merge kinematic sequence gap_torso_to_elbow_ms if present ----------------
    ks_present = KS_PER_PITCH_PATH.exists()
    active_primary: list[tuple[str, str]] = list(PRIMARY_CANDIDATES)
    if ks_present:
        ks = pd.read_csv(
            KS_PER_PITCH_PATH,
            usecols=lambda c: c in ("session_pitch", "gap_torso_to_elbow_ms"),
        )
        require_cols(ks, ["session_pitch", "gap_torso_to_elbow_ms"], str(KS_PER_PITCH_PATH))
        df = df.merge(ks, on="session_pitch", how="left", validate="one_to_one")
        n_gap = int(df["gap_torso_to_elbow_ms"].notna().sum())
        add_check("kinematic_sequence_gap_joined", f"{n_gap}/{len(df)}", n_gap > 0)
    else:
        add_check("kinematic_sequence_per_pitch_present", "False (omitted from screen)", True)
        active_primary = [
            (m, src) for m, src in active_primary if m != "gap_torso_to_elbow_ms"
        ]

    # ---------------- 5. Pitcher-mean table & efficiency residual ----------------
    all_candidate_cols = [m for m, _ in active_primary] + [
        m for m, _ in SENSITIVITY_CANDIDATES
    ]
    mean_cols = [
        "session_mass_kg",
        "session_height_m",
        "bw_x_h_kgm",
        SPEED_COL,
        VARUS_COL,
        VARUS_NORM_COL,
    ] + all_candidate_cols

    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    eff_valid = ath[SPEED_COL].notna() & ath[VARUS_NORM_COL].notna()
    b0_eff, b1_eff, eff_vals = ols_fit_resid(
        ath.loc[eff_valid, SPEED_COL].to_numpy(dtype=float),
        ath.loc[eff_valid, VARUS_NORM_COL].to_numpy(dtype=float),
    )
    ath[EFF_COL] = np.nan
    ath.loc[eff_valid, EFF_COL] = eff_vals

    eff_mean = float(np.mean(eff_vals))
    eff_orth_r = pearson_r(
        eff_vals, ath.loc[eff_valid, VARUS_NORM_COL].to_numpy(dtype=float)
    )
    eff_r2 = float(
        pearson_r(
            ath.loc[eff_valid, SPEED_COL].to_numpy(dtype=float),
            ath.loc[eff_valid, VARUS_NORM_COL].to_numpy(dtype=float),
        )
        ** 2
    )
    eff_sd = float(np.std(eff_vals, ddof=1))
    add_check(
        "efficiency_resid_zero_mean_and_orthogonal",
        f"mean={eff_mean:.2e}, r_orth={eff_orth_r:.2e}",
        abs(eff_mean) < 1e-10 and abs(eff_orth_r) < 1e-10,
    )

    # ---------------- 6. Item 1: Between- & within-pitcher trade-off ----------------
    tradeoff_rows: list[dict] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        for vcol, slope_units in (
            (VARUS_COL, "Nm per mph"),
            (VARUS_NORM_COL, "Nm/(kg*m) per mph"),
        ):
            # Between pitchers (pitcher means)
            sa = sub_ath.dropna(subset=[vcol, SPEED_COL])
            xv_b = sa[vcol].to_numpy(dtype=float)
            sp_b = sa[SPEED_COL].to_numpy(dtype=float)
            r_b, r_lo_b, r_hi_b, p_b = safe_boot_r_ci(xv_b, sp_b)
            # Slope of varus (y) on pitch_speed_mph (x) -> Nm per mph
            sl_b, sl_lo_b, sl_hi_b = boot_slope_ci(sp_b, xv_b)
            tradeoff_rows.append(
                dict(
                    subset=subset_name,
                    level="between_pitchers",
                    varus_metric=vcol,
                    label=METRIC_LABELS[vcol],
                    speed_metric=SPEED_COL,
                    n_pitchers=len(sa),
                    n_pitches=int(sub_df.dropna(subset=[vcol, SPEED_COL]).shape[0]),
                    n_pitchers_ge2=np.nan,
                    r=r_b,
                    r_ci_lo=r_lo_b,
                    r_ci_hi=r_hi_b,
                    p_value=p_b,
                    slope_varus_per_mph=sl_b,
                    slope_ci_lo=sl_lo_b,
                    slope_ci_hi=sl_hi_b,
                    slope_units=slope_units,
                )
            )

            # Within pitcher (pitcher-centred, cluster bootstrap)
            sd = sub_df.dropna(subset=[vcol, SPEED_COL])
            r_w, r_lo_w, r_hi_w, n_ge2_r, _ = safe_within_pitcher_r(sd, vcol, SPEED_COL)
            sl_w, sl_lo_w, sl_hi_w, n_ge2_s = within_pitcher_slope_ci(
                sd, SPEED_COL, vcol
            )
            tradeoff_rows.append(
                dict(
                    subset=subset_name,
                    level="within_pitcher",
                    varus_metric=vcol,
                    label=METRIC_LABELS[vcol],
                    speed_metric=SPEED_COL,
                    n_pitchers=int(sd["session"].nunique()),
                    n_pitches=len(sd),
                    n_pitchers_ge2=int(max(n_ge2_r, n_ge2_s)),
                    r=r_w,
                    r_ci_lo=r_lo_w,
                    r_ci_hi=r_hi_w,
                    p_value=np.nan,
                    slope_varus_per_mph=sl_w,
                    slope_ci_lo=sl_lo_w,
                    slope_ci_hi=sl_hi_w,
                    slope_units=slope_units,
                )
            )

    tradeoff_df = pd.DataFrame(tradeoff_rows)

    # ---------------- 7. Item 2: Pre-stated screen against efficiency ----------------
    screen_rows: list[dict] = []

    def eval_candidate(
        metric: str, source: str, section: str, in_primary_bh: bool
    ) -> dict:
        sa = ath.dropna(subset=[metric, SPEED_COL, VARUS_NORM_COL])
        m_a = sa[metric].to_numpy(dtype=float)
        sp_a = sa[SPEED_COL].to_numpy(dtype=float)
        vn_a = sa[VARUS_NORM_COL].to_numpy(dtype=float)

        r_eff, lo_refit, hi_refit, p_eff, lo_fix, hi_fix = boot_eff_r_ci(
            m_a, sp_a, vn_a
        )
        r_spd, _, _, p_spd = safe_boot_r_ci(m_a, sp_a)
        r_vn, _, _, p_vn = safe_boot_r_ci(m_a, vn_a)
        pr_spd = partial_r(m_a, sp_a, vn_a) if len(sa) >= 5 else np.nan
        r_w_spd, _, _, _, _ = safe_within_pitcher_r(df, metric, SPEED_COL)
        r_w_vraw, _, _, _, _ = safe_within_pitcher_r(df, metric, VARUS_COL)

        return dict(
            section=section,
            in_primary_bh=in_primary_bh,
            metric=metric,
            label=METRIC_LABELS[metric],
            source=source,
            n_pitchers=len(sa),
            r_efficiency=r_eff,
            ci_lo=lo_refit,
            ci_hi=hi_refit,
            p_value=p_eff,
            p_bh=np.nan,
            rank=np.nan,
            ci_lo_fixed_resid=lo_fix,
            ci_hi_fixed_resid=hi_fix,
            r_with_speed=r_spd,
            p_with_speed=p_spd,
            r_with_varus_norm=r_vn,
            p_with_varus_norm=p_vn,
            partial_r_speed_given_varus_norm=pr_spd,
            r_within_speed=r_w_spd,
            r_within_varus_raw=r_w_vraw,
        )

    for metric, src in active_primary:
        screen_rows.append(eval_candidate(metric, src, "primary_prestated", True))
    for metric, src in SENSITIVITY_CANDIDATES:
        screen_rows.append(eval_candidate(metric, src, "sensitivity_lead_knee", False))

    screen_df = pd.DataFrame(screen_rows)
    prim_mask = screen_df["in_primary_bh"].astype(bool)
    screen_df.loc[prim_mask, "p_bh"] = bh_adjust(
        screen_df.loc[prim_mask, "p_value"].to_numpy(dtype=float)
    )

    prim_sorted = (
        screen_df.loc[prim_mask]
        .assign(_abs_r=lambda d: d["r_efficiency"].abs())
        .sort_values(["p_value", "_abs_r", "metric"], ascending=[True, False, True])
    )
    rank_map = {idx: rk for rk, idx in enumerate(prim_sorted.index, start=1)}
    for idx, rk in rank_map.items():
        screen_df.loc[idx, "rank"] = rk

    # Sort CSV: primary candidates by rank, then sensitivity rows
    screen_df = screen_df.sort_values(
        ["in_primary_bh", "rank", "metric"], ascending=[False, True, True]
    ).reset_index(drop=True)

    top3_df = screen_df[screen_df["in_primary_bh"]].head(3).copy()
    top3_metrics = top3_df["metric"].tolist()

    # ---------------- 8. Item 3: Split-half by pitcher (default_rng(10)) for top 3 ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed10",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict] = []
    for _, row in top3_df.iterrows():
        metric = str(row["metric"])
        rk = int(row["rank"])
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr].dropna(subset=[metric, SPEED_COL, VARUS_NORM_COL])
            m_a = sub_a[metric].to_numpy(dtype=float)
            sp_a = sub_a[SPEED_COL].to_numpy(dtype=float)
            vn_a = sub_a[VARUS_NORM_COL].to_numpy(dtype=float)

            # Primary split-half: efficiency OLS refit strictly inside each half (zero leakage)
            r_h, lo_h, hi_h, p_h, _, _ = boot_eff_r_ci(m_a, sp_a, vn_a)
            split_rows.append(
                dict(
                    rank=rk,
                    metric=metric,
                    label=METRIC_LABELS[metric],
                    eff_mode="refit_in_half",
                    half=half_name,
                    n_pitchers=len(sub_a),
                    r=r_h,
                    ci_lo=lo_h,
                    ci_hi=hi_h,
                    p_value=p_h,
                )
            )

            # Sensitivity split-half: using full-sample efficiency residual
            sub_fix = ath.loc[sess_arr].dropna(subset=[metric, EFF_COL])
            r_f, lo_f, hi_f, p_f = safe_boot_r_ci(
                sub_fix[metric].to_numpy(dtype=float),
                sub_fix[EFF_COL].to_numpy(dtype=float),
            )
            split_rows.append(
                dict(
                    rank=rk,
                    metric=metric,
                    label=METRIC_LABELS[metric],
                    eff_mode="full_sample_resid",
                    half=half_name,
                    n_pitchers=len(sub_fix),
                    r=r_f,
                    ci_lo=lo_f,
                    ci_hi=hi_f,
                    p_value=p_f,
                )
            )

    split_df = pd.DataFrame(split_rows)

    # ---------------- 9. Save CSVs (5 files) ----------------
    ath_out = ath.reset_index()
    ath_out.to_csv(OUT_DIR / "pitcher_means.csv", index=False, encoding="utf-8-sig")
    tradeoff_df.to_csv(
        OUT_DIR / "tradeoff_between_within.csv", index=False, encoding="utf-8-sig"
    )
    screen_df.to_csv(OUT_DIR / "efficiency_screen.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_top3.csv", index=False, encoding="utf-8-sig")
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 10. Concise stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L)"
    )
    elb_r, elb_mad = angle_val_summary["elbow_fp_sig_vs_poi"]
    shd_r, shd_mad = angle_val_summary["shoulder_abd_fp_sig_vs_poi"]
    print(
        f"Validate angles@FP: elbow_angle_x vs elbow_flexion_fp r={elb_r:.5f} (med|d|={elb_mad:.4f} deg) | "
        f"shoulder_angle_y vs shoulder_abduction_fp r={shd_r:.5f} (med|d|={shd_mad:.4f} deg)"
    )

    def get_trade(lvl: str, vcol: str) -> pd.Series:
        return tradeoff_df[
            (tradeoff_df["subset"] == "all")
            & (tradeoff_df["level"] == lvl)
            & (tradeoff_df["varus_metric"] == vcol)
        ].iloc[0]

    for vcol, tag in ((VARUS_COL, "raw_Nm"), (VARUS_NORM_COL, "norm_Nm/kgm")):
        b = get_trade("between_pitchers", vcol)
        w = get_trade("within_pitcher", vcol)
        print(
            f"Tradeoff {tag:11s}: btw r={b['r']:+.3f} [{b['r_ci_lo']:+.3f},{b['r_ci_hi']:+.3f}] "
            f"(p={b['p_value']:.2e}, slope={b['slope_varus_per_mph']:+.3f} [{b['slope_ci_lo']:+.3f},{b['slope_ci_hi']:+.3f}]) | "
            f"within r={w['r']:+.3f} [{w['r_ci_lo']:+.3f},{w['r_ci_hi']:+.3f}] "
            f"(slope={w['slope_varus_per_mph']:+.3f} [{w['slope_ci_lo']:+.3f},{w['slope_ci_hi']:+.3f}] {w['slope_units']}, n_ge2={int(w['n_pitchers_ge2'])})"
        )

    print(
        f"Efficiency model (n={int(eff_valid.sum())}, m_screen={len(active_primary)}): "
        f"speed_mph = {b0_eff:.2f} + {b1_eff:.2f} * varus_norm (R2={eff_r2:.3f}, SD_eff={eff_sd:.2f} mph) | Top 3:"
    )
    for _, r_row in top3_df.iterrows():
        print(
            f"  #{int(r_row['rank'])} {r_row['metric']:38s}: "
            f"r_eff={r_row['r_efficiency']:+.3f} [{r_row['ci_lo']:+.3f},{r_row['ci_hi']:+.3f}] "
            f"p={r_row['p_value']:.4f} p_BH={r_row['p_bh']:.4f} "
            f"(r_spd={r_row['r_with_speed']:+.3f}, r_vnorm={r_row['r_with_varus_norm']:+.3f})"
        )

    for metric in top3_metrics:
        h1 = split_df[
            (split_df["metric"] == metric)
            & (split_df["eff_mode"] == "refit_in_half")
            & (split_df["half"] == "half_1")
        ].iloc[0]
        h2 = split_df[
            (split_df["metric"] == metric)
            & (split_df["eff_mode"] == "refit_in_half")
            & (split_df["half"] == "half_2")
        ].iloc[0]
        print(
            f"SplitHalf(seed={SPLIT_SEED}) {metric:38s}: "
            f"H1(n={int(h1['n_pitchers'])})={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] | "
            f"H2(n={int(h2['n_pitchers'])})={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
        )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
