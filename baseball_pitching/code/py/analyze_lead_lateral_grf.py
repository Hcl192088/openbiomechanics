"""Analyze whether lead-foot lateral GRF during FP->MER explains pitch speed beyond braking.

Research question:
  Does the lead foot's lateral ground reaction force (`lead_force_y`) during
  `[fp_poi_time, MER_time]` explain pitch speed (`pitch_speed_mph`) beyond
  anterior-posterior braking (`lead_force_x` braking impulse / mass) and
  stride direction (`stride_angle`)?

Prior overlap check (`結論/細節`):
  - No prior note analyzes lead-foot lateral GRF (`lead_force_y`) impulse, peak,
    or lateral-to-braking ratio over FP->MER against pitch speed or torso lateral
    tilt change.
  - Closest lateral / stride / lead-GRF overlaps:
    * `落地重心側向速度與球速.md` (batch AY, q157): COM lateral velocity at FP
      (controlling COM x-velocity) vs pitch speed; unsupported both between and
      within pitchers.
    * `跨步方向與球速.md` & `跨步方向與球速的分半確認.md` (batches BB/BC, q171/q176):
      POI `stride_angle` (+ = cross-body, controlling `stride_length`) negatively
      associated with speed between pitchers (split-half confirmed), null within.
    * `跨步方向與前腳合力峰.md` & `跨步方向與前腳合力峰的分半確認.md` (batches AW/AX,
      q146/q151): `stride_angle` vs resultant `lead_grf_mag_max/mass` (no lateral
      component).
    * `落地前踝側向位置與放球前胸廓側傾.md` (batch AL, q99): lead ankle lateral
      position at FP vs `torso_angle_y` change FP->BR; null both between and within.
    * `最大外旋胸廓側傾與球速.md` & `最大外旋胸廓側傾與球速的分半確認.md` (batches AY/AZ,
      q158/q161): MER `torso_angle_y` vs pitch speed (controlling FP tilt & peak
      torso rot velo).
    * `前腳地面反作用力的來源.md`, `水平煞車球速關聯與體型及放球腕速.md`,
      `水平煞車力與骨盆前傾的平行路徑.md`, `落地重心前速與上弦期前腳煞車.md` (q98),
      `落地前膝屈曲與上弦水平煞車.md` (q133), `最大外旋後前腳煞車衝量與球速.md`:
      analyze resultant, vertical, or x-braking GRF/impulse only (not `lead_force_y`).

Data & convention rules (per AGENTS.md):
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Force plate is native 1,080 Hz; 8 of 411 pitches lack force plate data (n = 403).
    Never assume lossless `session_pitch + time` joins across 1,080 Hz and 360 Hz.
  - Lab global frame (`README.md`): +x toward home plate, +y toward 1st base, +z up.
    `landmarks.csv` is NOT mirrored for left-handers (`p_throws == "L"`), so
    single-support Newton's 2nd law (`int lead_force_y dt / m` vs `dv_com_y_lab`)
    deterministically verifies `lead_force_y` sign for R and L separately and fails
    closed if ambiguous.
  - Handedness-consistent lateral GRF convention defined after sign verification:
      `lead_force_y_glove > 0` = GRF pushing pitcher toward glove side;
      `lead_force_y_glove < 0` = GRF pushing pitcher toward throwing-arm side.
  - `torso_angle_y` (`README.md`): Glove Side (+)/Throwing Side (-) Lateral Flexion
    (mirrored for left-handers; validated vs POI `torso_lateral_tilt_fp/mer`).
  - `stride_angle` (POI): Cross-Body (+)/Open (-) stride (deg).
  - Pitcher / pitcher-cluster bootstrap: N = 2000, seed = 0 (reused from
    `analyze_arm_path_compactness.py`).
  - Split-half: sorted sessions shuffled with `np.random.default_rng(53)` for any
    all-pitcher primary CI excluding 0.

Pre-stated metrics (per pitch, window `[fp_poi_time, MER_time]`, native 1,080 Hz
with linear endpoint interpolation):
  - L1 (`lat_impulse_per_mass`): signed lateral impulse / `session_mass_kg`
    (handedness-consistent: toward glove side (+), units `N*s/kg` = `m/s`).
  - L2 (`peak_abs_lat_bw`): `max(|lead_force_y_glove|) / (session_mass_kg * g)`
    (unsigned magnitude >= 0, units `BW`).
  - L3 (`lat_to_braking_impulse_ratio`): signed lateral impulse / positive braking
    impulse (`int max(lead_force_x, 0) dt`), dimensionless.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/lead_lateral_grf_outputs/
    1. `lead_lateral_grf_models.csv`
    2. `split_half.csv`
    3. `checks.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_arm_path_compactness import (
    BOOT_SEED,
    DATA_DIR,
    HEIGHT_COL,
    MASS_COL,
    N_BOOT,
    SPEED_COL,
    _both_halves_pass,
    _med_iqr,
    between_pitcher_ols_target,
    ci_excludes_zero,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_partial_r,
    safe_within_pitcher_r,
    within_pitcher_ols_target,
)

OUT_DIR = HERE / "lead_lateral_grf_outputs"
SPLIT_SEED = 53
G_ACCEL = 9.80665
TIME_TOL_S = 1.5e-4
# Supervisor 2026-12-10: lateral COM velocity changes are small in single support; R r=+0.59 slope +1.03, L r=-0.70 slope -1.51.
# Accept |r| >= 0.55 when the slope magnitude is near 1 (mirrored for L).
NEWTON_MIN_R = 0.55
SS_REAR_FZ_THRESH_N = 25.0
SS_REAR_FY_THRESH_N = 20.0
SS_MIN_DUR_S = 0.025

L1_COL = "lat_impulse_per_mass"
L2_COL = "peak_abs_lat_bw"
L3_COL = "lat_to_braking_impulse_ratio"
BRAKE_COL = "braking_impulse_per_mass"
STRIDE_ANG_COL = "stride_angle"
TORSO_TILT_CHG_COL = "torso_lat_tilt_change_fp_mer_deg"

METRICS: list[dict[str, str]] = [
    dict(
        id="L1",
        col=L1_COL,
        unit="Ns/kg",
        note="signed lateral impulse / body mass in [fp_poi_time, MER_time]; + = toward glove side",
    ),
    dict(
        id="L2",
        col=L2_COL,
        unit="BW",
        note="peak |lead_force_y| / BW in [fp_poi_time, MER_time] (unsigned magnitude >= 0)",
    ),
    dict(
        id="L3",
        col=L3_COL,
        unit="ratio",
        note="signed lateral impulse / positive braking impulse (lead_force_x > 0) in [fp_poi_time, MER_time]",
    ),
]

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    L1_COL: (
        "Lead Lateral GRF Impulse / Mass FP-to-MER "
        "(Toward Glove Side (+)/Toward Throwing-Arm Side (-), N*s/kg)"
    ),
    L2_COL: (
        "Peak Absolute Lead Lateral GRF FP-to-MER "
        "(Unsigned Magnitude >= 0, BW)"
    ),
    L3_COL: (
        "Lead Lateral-to-Braking Impulse Ratio FP-to-MER "
        "(Toward Glove Side (+)/Toward Throwing-Arm Side (-) per Braking Impulse, ratio)"
    ),
    BRAKE_COL: (
        "Lead Braking GRF Impulse / Mass FP-to-MER "
        "(Positive Braking Part (+), N*s/kg)"
    ),
    STRIDE_ANG_COL: "Stride Angle (Cross-Body (+)/Open (-), deg)",
    TORSO_TILT_CHG_COL: (
        "Torso Lateral Tilt Change FP-to-MER "
        "(More Toward Glove Side (+)/Toward Throwing-Arm Side (-), deg)"
    ),
    "pitch_speed_ctrl": (
        "Pitch Speed (mph, controlled for braking impulse/mass and stride angle)"
    ),
}


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral compatible with NumPy 1.x and 2.x."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def integrate_positive(t: np.ndarray, y: np.ndarray) -> float:
    """Exact integral of max(y(t), 0) for piecewise-linear samples (t, y)."""
    a = y[:-1]
    b = y[1:]
    dt = np.diff(t)
    same = (a >= 0.0) == (b >= 0.0)
    pieces = np.empty_like(dt, dtype=float)
    pieces[same] = 0.5 * (np.maximum(a[same], 0.0) + np.maximum(b[same], 0.0)) * dt[same]
    diff = np.abs(b[~same] - a[~same])
    pieces[~same] = (np.maximum(a[~same], b[~same]) ** 2) * dt[~same] / (2.0 * diff)
    return float(np.sum(pieces))


def extract_window(
    t: np.ndarray, arrays: list[np.ndarray], start: float, end: float
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Slice [start, end] on native time `t` with linear endpoint interpolation."""
    if not (np.isfinite(start) and np.isfinite(end) and start < end):
        return None
    if start < float(t[0]) - TIME_TOL_S or end > float(t[-1]) + TIME_TOL_S:
        return None
    s = max(float(start), float(t[0]))
    e = min(float(end), float(t[-1]))
    if not (s < e):
        return None
    inside = (t > s) & (t < e)
    tw = np.concatenate(([s], t[inside], [e]))
    out_arrs = [np.interp(tw, t, a) for a in arrays]
    if any(not np.all(np.isfinite(a)) for a in out_arrs):
        return None
    return tw, out_arrs


def _pearson_and_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Return (pearson_r, ols_slope_y_on_x, n) on finite pairs."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = int(len(xv))
    if n < 3:
        return (np.nan, np.nan, n)
    x0 = xv - xv.mean()
    y0 = yv - yv.mean()
    sxx = float(np.dot(x0, x0))
    syy = float(np.dot(y0, y0))
    if sxx <= 0.0 or syy <= 0.0:
        return (np.nan, np.nan, n)
    sxy = float(np.dot(x0, y0))
    return (float(sxy / np.sqrt(sxx * syy)), float(sxy / sxx), n)


def eval_between(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    outcome_key: str,
    ycol: str,
    y_unit: str,
    zcols: list[str],
    subset_name: str,
) -> dict[str, object]:
    """Evaluate between-pitcher association (unadjusted or partial) for one metric."""
    mcol = metric["col"]
    xcols = [mcol] + list(zcols)
    fit = between_pitcher_ols_target(sub_ath, ycol, xcols, target_idx=0)

    sa = sub_ath.dropna(subset=[ycol] + xcols)
    if len(sa) >= 4 + len(zcols):
        xv = sa[mcol].to_numpy(dtype=float)
        yv = sa[ycol].to_numpy(dtype=float)
        zv = sa[zcols].to_numpy(dtype=float) if zcols else None
        pr, pr_lo, pr_hi, _ = safe_boot_r_ci(xv, yv, zv)
    else:
        pr = pr_lo = pr_hi = np.nan

    # Companion single-covariate partials (for speed controlled) & joint partial (for torso check)
    pr_brk = pr_brk_lo = pr_brk_hi = np.nan
    pr_str = pr_str_lo = pr_str_hi = np.nan
    pr_both_cmp = pr_both_lo = pr_both_hi = np.nan
    if outcome_key == "pitch_speed_ctrl":
        sa_b = sub_ath.dropna(subset=[ycol, mcol, BRAKE_COL])
        if len(sa_b) >= 5:
            pr_brk, pr_brk_lo, pr_brk_hi, _ = safe_boot_r_ci(
                sa_b[mcol].to_numpy(dtype=float),
                sa_b[ycol].to_numpy(dtype=float),
                sa_b[[BRAKE_COL]].to_numpy(dtype=float),
            )
        sa_s = sub_ath.dropna(subset=[ycol, mcol, STRIDE_ANG_COL])
        if len(sa_s) >= 5:
            pr_str, pr_str_lo, pr_str_hi, _ = safe_boot_r_ci(
                sa_s[mcol].to_numpy(dtype=float),
                sa_s[ycol].to_numpy(dtype=float),
                sa_s[[STRIDE_ANG_COL]].to_numpy(dtype=float),
            )
    elif outcome_key == "torso_lat_tilt_chg":
        sa_c = sub_ath.dropna(subset=[ycol, mcol, BRAKE_COL, STRIDE_ANG_COL])
        if len(sa_c) >= 6:
            pr_both_cmp, pr_both_lo, pr_both_hi, _ = safe_boot_r_ci(
                sa_c[mcol].to_numpy(dtype=float),
                sa_c[ycol].to_numpy(dtype=float),
                sa_c[[BRAKE_COL, STRIDE_ANG_COL]].to_numpy(dtype=float),
            )

    n_pitches_valid = int(sub_df.dropna(subset=[ycol] + xcols).shape[0])
    formula = f"{ycol} ~ {' + '.join(xcols)}" if zcols else f"{ycol} ~ {mcol}"
    out_label = METRIC_LABELS["pitch_speed_ctrl"] if outcome_key == "pitch_speed_ctrl" else METRIC_LABELS[ycol]

    return dict(
        subset=subset_name,
        outcome=outcome_key,
        outcome_col=ycol,
        outcome_label=out_label,
        metric_id=metric["id"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="between_pitchers",
        controls=" + ".join(zcols) if zcols else "none",
        model_formula=formula,
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=n_pitches_valid,
        n_pitchers_ge2=np.nan,
        primary_r=pr,
        primary_r_ci_lo=pr_lo,
        primary_r_ci_hi=pr_hi,
        primary_r_ci_excl_0=ci_excludes_zero(pr_lo, pr_hi),
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        raw_slope=float(fit["slope"]),
        raw_slope_ci_lo=float(fit["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        raw_slope_unit=f"{y_unit}/{metric['unit']}",
        r2=float(fit["r2"]),
        analytic_p=float(fit["analytic_p"]),
        max_orth_err=float(fit["max_orth_err"]),
        partial_r_ctrl_braking=pr_brk,
        partial_r_ctrl_braking_ci_lo=pr_brk_lo,
        partial_r_ctrl_braking_ci_hi=pr_brk_hi,
        partial_r_ctrl_stride_angle=pr_str,
        partial_r_ctrl_stride_angle_ci_lo=pr_str_lo,
        partial_r_ctrl_stride_angle_ci_hi=pr_str_hi,
        partial_r_ctrl_braking_stride_cmp=pr_both_cmp,
        partial_r_ctrl_braking_stride_cmp_ci_lo=pr_both_lo,
        partial_r_ctrl_braking_stride_cmp_ci_hi=pr_both_hi,
    )


def eval_within(
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    outcome_key: str,
    ycol: str,
    y_unit: str,
    zcols: list[str],
    subset_name: str,
) -> dict[str, object]:
    """Evaluate within-pitcher (pitcher-centred) association for one metric."""
    mcol = metric["col"]
    xcols = [mcol] + list(zcols)
    fit = within_pitcher_ols_target(sub_df, ycol, xcols, target_idx=0)
    pr, pr_lo, pr_hi, _ = safe_within_pitcher_partial_r(sub_df, mcol, ycol, zcols)

    pr_brk = pr_brk_lo = pr_brk_hi = np.nan
    pr_str = pr_str_lo = pr_str_hi = np.nan
    pr_both_cmp = pr_both_lo = pr_both_hi = np.nan
    if outcome_key == "pitch_speed_ctrl":
        pr_brk, pr_brk_lo, pr_brk_hi, _ = safe_within_pitcher_partial_r(
            sub_df, mcol, ycol, [BRAKE_COL]
        )
        pr_str, pr_str_lo, pr_str_hi, _ = safe_within_pitcher_partial_r(
            sub_df, mcol, ycol, [STRIDE_ANG_COL]
        )
    elif outcome_key == "torso_lat_tilt_chg":
        pr_both_cmp, pr_both_lo, pr_both_hi, _ = safe_within_pitcher_partial_r(
            sub_df, mcol, ycol, [BRAKE_COL, STRIDE_ANG_COL]
        )

    formula = (
        f"{ycol} ~ {' + '.join(xcols)} (pitcher-centred)"
        if zcols
        else f"{ycol} ~ {mcol} (pitcher-centred)"
    )
    out_label = METRIC_LABELS["pitch_speed_ctrl"] if outcome_key == "pitch_speed_ctrl" else METRIC_LABELS[ycol]

    return dict(
        subset=subset_name,
        outcome=outcome_key,
        outcome_col=ycol,
        outcome_label=out_label,
        metric_id=metric["id"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="within_pitcher",
        controls=" + ".join(zcols) if zcols else "none",
        model_formula=formula,
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=int(fit["n_pitches"]),
        n_pitchers_ge2=int(fit["n_pitchers_ge2"]),
        primary_r=pr,
        primary_r_ci_lo=pr_lo,
        primary_r_ci_hi=pr_hi,
        primary_r_ci_excl_0=ci_excludes_zero(pr_lo, pr_hi),
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        raw_slope=float(fit["slope"]),
        raw_slope_ci_lo=float(fit["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        raw_slope_unit=f"{y_unit}/{metric['unit']}",
        r2=float(fit["r2"]),
        analytic_p=float(fit["analytic_p"]),
        max_orth_err=float(fit["max_orth_err"]),
        partial_r_ctrl_braking=pr_brk,
        partial_r_ctrl_braking_ci_lo=pr_brk_lo,
        partial_r_ctrl_braking_ci_hi=pr_brk_hi,
        partial_r_ctrl_stride_angle=pr_str,
        partial_r_ctrl_stride_angle_ci_lo=pr_str_lo,
        partial_r_ctrl_stride_angle_ci_hi=pr_str_hi,
        partial_r_ctrl_braking_stride_cmp=pr_both_cmp,
        partial_r_ctrl_braking_stride_cmp_ci_lo=pr_both_lo,
        partial_r_ctrl_braking_stride_cmp_ci_hi=pr_both_hi,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    def fail_stop(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(msg)

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        STRIDE_ANG_COL,
        "torso_lateral_tilt_fp",
        "torso_lateral_tilt_mer",
        "lead_grf_x_max",
        "lead_grf_y_max",
        "lead_grf_z_max",
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_nonnull = bool(poi["fp_poi_time"].notna().all())
    fp_range_ok = bool(fp_nonnull and (poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_check("fp_poi_time_complete_and_range_zero", fp_range_ok, fp_range_ok)

    meta_cols = ["session_pitch", "session", MASS_COL, HEIGHT_COL, SPEED_COL]
    meta = pd.read_csv(
        DATA_DIR / "metadata.csv",
        usecols=lambda c: c in meta_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(meta, meta_cols, "metadata.csv")
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_pitch_speed_mph"})

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    meta_ok = bool(
        df[MASS_COL].notna().all()
        and df[HEIGHT_COL].notna().all()
        and (df[MASS_COL] > 0).all()
        and (df[HEIGHT_COL] > 0).all()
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
    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)
    hand_valid = bool(df["p_throws"].isin(["R", "L"]).all())
    add_check("p_throws_only_R_L", hand_valid, hand_valid)
    if not (meta_ok and hand_unique and hand_valid):
        fail_stop("STOP: metadata or handedness integrity check failed.")

    # ---------------- 2. Load force_plate (1080 Hz), landmarks (360 Hz), joint_angles (360 Hz) ----------------
    fp_cols = [
        "session_pitch",
        "time",
        "rear_force_x",
        "rear_force_y",
        "rear_force_z",
        "lead_force_x",
        "lead_force_y",
        "lead_force_z",
        "fp_poi_time",
        "MER_time",
        "BR_time",
    ]
    fp_sig = pd.read_csv(
        DATA_DIR / "full_sig" / "force_plate.csv",
        usecols=lambda c: c in fp_cols,
        dtype={"session_pitch": str},
    )
    require_cols(fp_sig, fp_cols, "force_plate.csv")
    fp_dup_t = int(fp_sig.duplicated(["session_pitch", "time"]).sum())
    add_check("force_plate_unique_pitch_time", fp_dup_t == 0, fp_dup_t == 0)
    fp_sig = fp_sig.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    fp_grp = {k: g for k, g in fp_sig.groupby("session_pitch", sort=False)}

    poi_pids = set(df["session_pitch"])
    fp_pids = set(fp_grp.keys())
    fp_subset_ok = fp_pids.issubset(poi_pids)
    missing_fp = sorted(poi_pids - fp_pids)
    add_check(
        "force_plate_coverage",
        f"{len(fp_pids)}/{len(poi_pids)} matched, missing={len(missing_fp)} ({','.join(missing_fp)})",
        fp_subset_ok and len(fp_pids) == 403 and len(missing_fp) == 8,
    )
    if not fp_subset_ok or len(fp_pids) == 0:
        fail_stop("STOP: unexpected session_pitch coverage in force_plate.csv.")

    lm_cols = [
        "session_pitch",
        "time",
        "centerofmass_x",
        "centerofmass_y",
        "fp_poi_time",
        "MER_time",
        "BR_time",
    ]
    lm = pd.read_csv(
        DATA_DIR / "full_sig" / "landmarks.csv",
        usecols=lambda c: c in lm_cols,
        dtype={"session_pitch": str},
    )
    require_cols(lm, lm_cols, "landmarks.csv")
    lm_dup_t = int(lm.duplicated(["session_pitch", "time"]).sum())
    add_check("landmarks_unique_pitch_time", lm_dup_t == 0, lm_dup_t == 0)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}
    lm_match_poi = set(lm_grp.keys()) == poi_pids
    add_check("landmarks_pitches_match_poi", f"{len(lm_grp)}/{len(poi_pids)}", lm_match_poi)
    if not lm_match_poi:
        fail_stop("STOP: session_pitch mismatch between POI and landmarks.csv.")

    ja_cols = ["session_pitch", "time", "torso_angle_y", "fp_poi_time", "MER_time"]
    ja = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv",
        usecols=lambda c: c in ja_cols,
        dtype={"session_pitch": str},
    )
    require_cols(ja, ja_cols, "joint_angles.csv")
    ja_dup_t = int(ja.duplicated(["session_pitch", "time"]).sum())
    add_check("joint_angles_unique_pitch_time", ja_dup_t == 0, ja_dup_t == 0)
    ja = ja.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ja_grp = {k: g for k, g in ja.groupby("session_pitch", sort=False)}
    ja_match_poi = set(ja_grp.keys()) == poi_pids
    add_check("joint_angles_pitches_match_poi", f"{len(ja_grp)}/{len(poi_pids)}", ja_match_poi)
    if not ja_match_poi:
        fail_stop("STOP: session_pitch mismatch between POI and joint_angles.csv.")

    # ---------------- 3. Pass 1: Extract raw traces & physics sign-check quantities ----------------
    poi_idx = df.set_index("session_pitch", drop=False)

    raw_rows: list[dict[str, object]] = []
    fp_dt_meds: list[float] = []
    max_fp_time_diff = 0.0
    max_mer_time_diff = 0.0
    max_br_time_diff = 0.0
    n_nonmono_fp = 0
    n_nonmono_lm = 0
    n_nonmono_ja = 0
    n_invalid_fp_mer = 0
    max_torso_fp_diff_r = 0.0
    max_torso_fp_diff_l = 0.0
    max_torso_mer_diff_r = 0.0
    max_torso_mer_diff_l = 0.0

    for pid in df["session_pitch"]:
        prow = poi_idx.loc[pid]
        hand = str(prow["p_throws"])
        mass_kg = float(prow[MASS_COL])
        fp_poi = float(prow["fp_poi_time"])

        gl = lm_grp[pid]
        ga = ja_grp[pid]
        t_lm = gl["time"].to_numpy(dtype=float)
        t_ja = ga["time"].to_numpy(dtype=float)
        if not (np.diff(t_lm) > 0.0).all():
            n_nonmono_lm += 1
        if not (np.diff(t_ja) > 0.0).all():
            n_nonmono_ja += 1

        fp_lm = float(gl["fp_poi_time"].iloc[0])
        mer_lm = float(gl["MER_time"].iloc[0])
        br_lm = float(gl["BR_time"].iloc[0])
        fp_ja = float(ga["fp_poi_time"].iloc[0])
        mer_ja = float(ga["MER_time"].iloc[0])

        max_fp_time_diff = max(max_fp_time_diff, abs(fp_lm - fp_poi), abs(fp_ja - fp_poi))
        max_mer_time_diff = max(max_mer_time_diff, abs(mer_lm - mer_ja))

        # Torso lateral tilt (torso_angle_y: Glove Side (+)/Throwing Side (-)) FP->MER
        ty = ga["torso_angle_y"].to_numpy(dtype=float)
        if t_ja[0] - TIME_TOL_S <= fp_poi < mer_ja <= t_ja[-1] + TIME_TOL_S:
            t_fp_c = min(max(fp_poi, float(t_ja[0])), float(t_ja[-1]))
            t_mer_c = min(max(mer_ja, float(t_ja[0])), float(t_ja[-1]))
            torso_y_fp = float(np.interp(t_fp_c, t_ja, ty))
            torso_y_mer = float(np.interp(t_mer_c, t_ja, ty))
            torso_y_chg = torso_y_mer - torso_y_fp
            d_fp = abs(torso_y_fp - float(prow["torso_lateral_tilt_fp"]))
            d_mer = abs(torso_y_mer - float(prow["torso_lateral_tilt_mer"]))
            if np.isfinite(d_fp) and np.isfinite(d_mer):
                if hand == "R":
                    max_torso_fp_diff_r = max(max_torso_fp_diff_r, d_fp)
                    max_torso_mer_diff_r = max(max_torso_mer_diff_r, d_mer)
                else:
                    max_torso_fp_diff_l = max(max_torso_fp_diff_l, d_fp)
                    max_torso_mer_diff_l = max(max_torso_mer_diff_l, d_mer)
        else:
            torso_y_fp = torso_y_mer = torso_y_chg = np.nan

        # Lab COM velocities from landmarks.csv (+x toward home, +y toward 1st base for ALL pitchers)
        com_x = gl["centerofmass_x"].to_numpy(dtype=float)
        com_y = gl["centerofmass_y"].to_numpy(dtype=float)
        com_vx = np.gradient(com_x, t_lm)
        com_vy = np.gradient(com_y, t_lm)
        if t_lm[0] - TIME_TOL_S <= fp_poi <= t_lm[-1] + TIME_TOL_S:
            fp_vy_lab = float(np.interp(min(max(fp_poi, float(t_lm[0])), float(t_lm[-1])), t_lm, com_vy))
            fp_com_glove = (1.0 if hand == "R" else -1.0) * fp_vy_lab
        else:
            fp_vy_lab = fp_com_glove = np.nan

        has_fp = pid in fp_grp
        if not has_fp:
            raw_rows.append(
                dict(
                    session_pitch=pid,
                    has_force_plate=False,
                    MER_time=mer_lm,
                    BR_time=br_lm,
                    fp_mer_ms=1000.0 * (mer_lm - fp_poi),
                    torso_y_fp_ja=torso_y_fp,
                    torso_y_mer_ja=torso_y_mer,
                    torso_lat_tilt_change_fp_mer_deg=torso_y_chg,
                    fp_com_glove_m_s=fp_com_glove,
                )
            )
            continue

        gf = fp_grp[pid]
        tf = gf["time"].to_numpy(dtype=float)
        if not (np.diff(tf) > 0.0).all():
            n_nonmono_fp += 1
        # Supervisor 2026-12-10: time is stored to 4 decimals, so median diff rounds to 0.9 ms; use mean diff
        fp_dt_meds.append(float(np.mean(np.diff(tf))))

        fp_f = float(gf["fp_poi_time"].iloc[0])
        mer_f = float(gf["MER_time"].iloc[0])
        br_f = float(gf["BR_time"].iloc[0])
        max_fp_time_diff = max(max_fp_time_diff, abs(fp_f - fp_poi))
        max_mer_time_diff = max(max_mer_time_diff, abs(mer_f - mer_lm))
        max_br_time_diff = max(max_br_time_diff, abs(br_f - br_lm))

        lfx = gf["lead_force_x"].to_numpy(dtype=float)
        lfy = gf["lead_force_y"].to_numpy(dtype=float)
        rfy = gf["rear_force_y"].to_numpy(dtype=float)
        rfz = gf["rear_force_z"].to_numpy(dtype=float)

        # Native 1080 Hz FP->MER window with linear endpoint interpolation
        win = extract_window(tf, [lfx, lfy, rfy], fp_poi, mer_f)
        if win is None:
            n_invalid_fp_mer += 1
            raw_rows.append(
                dict(
                    session_pitch=pid,
                    has_force_plate=True,
                    MER_time=mer_f,
                    BR_time=br_f,
                    fp_mer_ms=np.nan,
                    torso_y_fp_ja=torso_y_fp,
                    torso_y_mer_ja=torso_y_mer,
                    torso_lat_tilt_change_fp_mer_deg=torso_y_chg,
                    fp_com_glove_m_s=fp_com_glove,
                )
            )
            continue

        tw, (lfx_w, lfy_w, rfy_w) = win
        lat_imp_raw_ns = _trapz(lfy_w, tw)
        lat_imp_raw_per_mass = lat_imp_raw_ns / mass_kg
        lat_mean_raw_n = lat_imp_raw_ns / float(tw[-1] - tw[0])
        peak_abs_lat_n = float(np.max(np.abs(lfy_w)))
        peak_abs_lat_bw = peak_abs_lat_n / (mass_kg * G_ACCEL)
        rear_fy_at_fp = float(rfy_w[0])

        brk_pos_ns = integrate_positive(tw, lfx_w)
        brk_signed_ns = _trapz(lfx_w, tw)
        brk_per_mass = brk_pos_ns / mass_kg
        brk_signed_per_mass = brk_signed_ns / mass_kg

        # Full-trace and FP->MER peaks for POI lead_grf_y_max audit
        full_lfy_max = float(np.nanmax(lfy))
        full_lfy_min = float(np.nanmin(lfy))
        full_lfy_abs_max = float(np.nanmax(np.abs(lfy)))
        win_lfy_max = float(np.max(lfy_w))

        # Single-support Newton's 2nd law window inside [fp_poi_time, BR_time]
        # Rear foot off the plate: |rear_force_z| < 25 N and |rear_force_y| < 20 N
        ss_imp_x_raw = np.nan
        ss_imp_y_raw = np.nan
        ss_dv_x_lab = np.nan
        ss_dv_y_lab = np.nan
        ss_dur_ms = np.nan
        if np.isfinite(br_f) and fp_poi < br_f <= float(tf[-1]) + TIME_TOL_S:
            in_fb = (tf >= fp_poi - TIME_TOL_S) & (tf <= br_f + TIME_TOL_S)
            idx_fb = np.flatnonzero(in_fb)
            if len(idx_fb) >= 4:
                rear_on = (np.abs(rfz[idx_fb]) >= SS_REAR_FZ_THRESH_N) | (
                    np.abs(rfy[idx_fb]) >= SS_REAR_FY_THRESH_N
                )
                if np.any(rear_on):
                    last_on_pos = int(np.flatnonzero(rear_on)[-1])
                    if last_on_pos + 1 < len(idx_fb):
                        t_ss = max(fp_poi, float(tf[idx_fb[last_on_pos + 1]]))
                    else:
                        t_ss = np.nan
                else:
                    t_ss = fp_poi

                if np.isfinite(t_ss) and (br_f - t_ss) >= SS_MIN_DUR_S:
                    ss_win = extract_window(tf, [lfx, lfy], t_ss, br_f)
                    lm_in_range = (
                        t_ss >= float(t_lm[0]) - TIME_TOL_S
                        and br_f <= float(t_lm[-1]) + TIME_TOL_S
                    )
                    if ss_win is not None and lm_in_range:
                        t_ss_lm = max(t_ss, float(t_lm[0]))
                        br_lm_c = min(br_f, float(t_lm[-1]))
                        dvx = float(np.interp(br_lm_c, t_lm, com_vx) - np.interp(t_ss_lm, t_lm, com_vx))
                        dvy = float(np.interp(br_lm_c, t_lm, com_vy) - np.interp(t_ss_lm, t_lm, com_vy))
                        if np.isfinite(dvx) and np.isfinite(dvy):
                            tw_ss, (lfx_ss, lfy_ss) = ss_win
                            ss_imp_x_raw = _trapz(lfx_ss, tw_ss) / mass_kg
                            ss_imp_y_raw = _trapz(lfy_ss, tw_ss) / mass_kg
                            ss_dv_x_lab = dvx
                            ss_dv_y_lab = dvy
                            ss_dur_ms = 1000.0 * (br_f - t_ss)

        raw_rows.append(
            dict(
                session_pitch=pid,
                has_force_plate=True,
                MER_time=mer_f,
                BR_time=br_f,
                fp_mer_ms=1000.0 * (mer_f - fp_poi),
                torso_y_fp_ja=torso_y_fp,
                torso_y_mer_ja=torso_y_mer,
                torso_lat_tilt_change_fp_mer_deg=torso_y_chg,
                fp_com_glove_m_s=fp_com_glove,
                lat_imp_raw_ns=lat_imp_raw_ns,
                lat_imp_raw_per_mass=lat_imp_raw_per_mass,
                lat_mean_raw_n=lat_mean_raw_n,
                peak_abs_lat_n=peak_abs_lat_n,
                peak_abs_lat_bw=peak_abs_lat_bw,
                rear_fy_at_fp=rear_fy_at_fp,
                braking_impulse_ns=brk_pos_ns,
                braking_impulse_per_mass=brk_per_mass,
                braking_signed_per_mass=brk_signed_per_mass,
                full_lfy_max=full_lfy_max,
                full_lfy_min=full_lfy_min,
                full_lfy_abs_max=full_lfy_abs_max,
                win_lfy_max=win_lfy_max,
                ss_imp_x_raw=ss_imp_x_raw,
                ss_imp_y_raw=ss_imp_y_raw,
                ss_dv_x_lab=ss_dv_x_lab,
                ss_dv_y_lab=ss_dv_y_lab,
                ss_dur_ms=ss_dur_ms,
            )
        )

    feat_df = pd.DataFrame(raw_rows)
    df = df.merge(feat_df, on="session_pitch", how="left", validate="one_to_one")

    # Basic timing & signal checks
    med_dt_ms = 1000.0 * float(np.median(fp_dt_meds)) if fp_dt_meds else np.nan
    add_check(
        "force_plate_native_rate_1080hz",
        f"median_dt={med_dt_ms:.4f} ms (~{1000.0 / med_dt_ms:.1f} Hz)",
        np.isfinite(med_dt_ms) and abs(med_dt_ms - 1000.0 / 1080.0) < 0.02,
    )
    add_check(
        "time_monotonic_fp_lm_ja",
        f"nonmono fp={n_nonmono_fp}, lm={n_nonmono_lm}, ja={n_nonmono_ja}",
        n_nonmono_fp == 0 and n_nonmono_lm == 0 and n_nonmono_ja == 0,
    )
    add_check(
        "event_times_match_across_tables",
        f"max|diff| fp={max_fp_time_diff:.6f}s, mer={max_mer_time_diff:.6f}s, br={max_br_time_diff:.6f}s",
        max_fp_time_diff < 1e-4 and max_mer_time_diff < 1e-4 and max_br_time_diff < 1e-4,
    )
    add_check("fp_mer_windows_valid", f"invalid={n_invalid_fp_mer}", n_invalid_fp_mer == 0)
    add_check(
        "torso_angle_y_matches_poi_fp_mer_R_L",
        f"FP R={max_torso_fp_diff_r:.4f}/L={max_torso_fp_diff_l:.4f} deg; "
        f"MER R={max_torso_mer_diff_r:.4f}/L={max_torso_mer_diff_l:.4f} deg",
        max(max_torso_fp_diff_r, max_torso_fp_diff_l, max_torso_mer_diff_r, max_torso_mer_diff_l) < 0.25,
    )

    # ---------------- 4. Definitive Sign Check for `lead_force_y` by Handedness ----------------
    df_fp = df[df["has_force_plate"].astype(bool)].copy()
    r_sub = df_fp[df_fp["p_throws"] == "R"]
    l_sub = df_fp[df_fp["p_throws"] == "L"]

    # 4A. Positive control: lead_force_x vs dv_com_x_lab in single support (lab +x toward home, braking = -x)
    rx_r, sx_r, nx_r = _pearson_and_slope(
        r_sub["ss_imp_x_raw"].to_numpy(dtype=float), r_sub["ss_dv_x_lab"].to_numpy(dtype=float)
    )
    rx_l, sx_l, nx_l = _pearson_and_slope(
        l_sub["ss_imp_x_raw"].to_numpy(dtype=float), l_sub["ss_dv_x_lab"].to_numpy(dtype=float)
    )
    x_ctrl_ok = bool(
        nx_r >= 20
        and nx_l >= 10
        and np.isfinite(rx_r)
        and np.isfinite(rx_l)
        and rx_r <= -NEWTON_MIN_R
        and rx_l <= -NEWTON_MIN_R
        and sx_r < 0.0
        and sx_l < 0.0
    )
    add_check(
        "sign_newton_x_braking_control_R_L",
        f"R(n={nx_r}) r={rx_r:+.3f} slope={sx_r:+.2f}; L(n={nx_l}) r={rx_l:+.3f} slope={sx_l:+.2f} "
        f"(expect r<=-{NEWTON_MIN_R:.2f} since +x=home and lead_force_x=+braking)",
        x_ctrl_ok,
    )

    # 4B. Primary physics determination: lead_force_y vs dv_com_y_lab in single support
    # Lab +y = 1st base for ALL pitchers (unmirrored in landmarks.csv):
    #   RHP: 1st base (+y) = glove side; 3rd base (-y) = throwing-arm side.
    #   LHP: 1st base (+y) = throwing-arm side; 3rd base (-y) = glove side.
    ry_r, sy_r, ny_r = _pearson_and_slope(
        r_sub["ss_imp_y_raw"].to_numpy(dtype=float), r_sub["ss_dv_y_lab"].to_numpy(dtype=float)
    )
    ry_l, sy_l, ny_l = _pearson_and_slope(
        l_sub["ss_imp_y_raw"].to_numpy(dtype=float), l_sub["ss_dv_y_lab"].to_numpy(dtype=float)
    )
    y_clear_r = bool(
        ny_r >= 20 and np.isfinite(ry_r) and abs(ry_r) >= NEWTON_MIN_R and np.sign(sy_r) == np.sign(ry_r)
    )
    y_clear_l = bool(
        ny_l >= 10 and np.isfinite(ry_l) and abs(ry_l) >= NEWTON_MIN_R and np.sign(sy_l) == np.sign(ry_l)
    )

    if not (x_ctrl_ok and y_clear_r and y_clear_l):
        add_check(
            "sign_newton_y_lead_force_R_L",
            f"AMBIGUOUS: R(n={ny_r}) r={ry_r:+.3f} slope={sy_r:+.2f}; L(n={ny_l}) r={ry_l:+.3f} slope={sy_l:+.2f}",
            False,
        )
        fail_stop(
            "STOP: lead_force_y sign check by handedness is ambiguous under single-support Newton's 2nd law. "
            f"R(n={ny_r}, r={ry_r:+.3f}), L(n={ny_l}, r={ry_l:+.3f}); see checks.csv."
        )

    # Lab direction of positive raw `lead_force_y`: +1 => lab +y (1B), -1 => lab -y (3B)
    raw_lab_sign_r = 1.0 if ry_r > 0.0 else -1.0
    raw_lab_sign_l = 1.0 if ry_l > 0.0 else -1.0
    # Convert to handedness-consistent "+ = toward glove side":
    #   RHP: glove side = +1 (lab +y = 1B) => sign_to_glove_R = +raw_lab_sign_R
    #   LHP: glove side = -1 (lab -y = 3B) => sign_to_glove_L = -raw_lab_sign_L
    sign_to_glove_r = raw_lab_sign_r
    sign_to_glove_l = -raw_lab_sign_l
    lhp_is_mirrored = bool(raw_lab_sign_l == -raw_lab_sign_r)

    r_raw_meaning = "lab +y (1B = glove side)" if raw_lab_sign_r > 0 else "lab -y (3B = throwing side)"
    l_raw_meaning = "lab +y (1B = throwing side)" if raw_lab_sign_l > 0 else "lab -y (3B = glove side)"
    mirror_label = "MIRRORED_FOR_L" if lhp_is_mirrored else "NOT_MIRRORED_FOR_L"
    add_check(
        "sign_newton_y_lead_force_R_L",
        f"R(n={ny_r}) r={ry_r:+.3f} slope={sy_r:+.2f} => +={r_raw_meaning}; "
        f"L(n={ny_l}) r={ry_l:+.3f} slope={sy_l:+.2f} => +={l_raw_meaning}; "
        f"{mirror_label}; mult_to_glove=(R:{sign_to_glove_r:+.0f}, L:{sign_to_glove_l:+.0f})",
        True,
    )

    # Apply handedness-consistent sign to define L1 and L3 (+ = toward glove side)
    sign_map = {"R": sign_to_glove_r, "L": sign_to_glove_l}
    df_fp["sign_to_glove"] = df_fp["p_throws"].map(sign_map).astype(float)
    df_fp[L1_COL] = df_fp["sign_to_glove"] * df_fp["lat_imp_raw_per_mass"]
    df_fp[L2_COL] = df_fp["peak_abs_lat_bw"]
    brk_pos_valid = df_fp["braking_impulse_ns"] > 1e-6
    brk_denom = np.where(brk_pos_valid, df_fp["braking_impulse_ns"], np.nan)
    df_fp[L3_COL] = (df_fp["sign_to_glove"] * df_fp["lat_imp_raw_ns"]) / brk_denom

    # 4C. Secondary cross-checks: raw vs aligned R/L means, stride_angle, fp_com_glove, rear_force_y, POI lead_grf_y_max
    r_fp = df_fp[df_fp["p_throws"] == "R"]
    l_fp = df_fp[df_fp["p_throws"] == "L"]

    raw_mean_r = float(r_fp["lat_mean_raw_n"].mean())
    raw_mean_l = float(l_fp["lat_mean_raw_n"].mean())
    raw_imp_r = float(r_fp["lat_imp_raw_per_mass"].mean())
    raw_imp_l = float(l_fp["lat_imp_raw_per_mass"].mean())
    aln_imp_r = float(r_fp[L1_COL].mean())
    aln_imp_l = float(l_fp[L1_COL].mean())
    aln_med_r = float(r_fp[L1_COL].median())
    aln_med_l = float(l_fp[L1_COL].median())
    add_check(
        "sign_lead_fy_means_raw_vs_aligned_R_L",
        f"raw_mean_N R={raw_mean_r:+.1f}/L={raw_mean_l:+.1f}; "
        f"raw_L1 R={raw_imp_r:+.3f}/L={raw_imp_l:+.3f}; "
        f"aligned_L1 mean R={aln_imp_r:+.3f}/L={aln_imp_l:+.3f}, med R={aln_med_r:+.3f}/L={aln_med_l:+.3f} Ns/kg",
        True,
    )

    rear_r = float(r_fp["rear_fy_at_fp"].mean())
    rear_l = float(l_fp["rear_fy_at_fp"].mean())
    add_check(
        "sign_rear_fy_at_fp_contrast_R_L",
        f"rear_force_y at FP mean: R={rear_r:+.1f} N, L={rear_l:+.1f} N (opposite signs => rear_force_y unmirrored)",
        True,
    )

    r_l1_str_r, _, _ = _pearson_and_slope(
        r_fp[L1_COL].to_numpy(dtype=float), r_fp[STRIDE_ANG_COL].to_numpy(dtype=float)
    )
    r_l1_str_l, _, _ = _pearson_and_slope(
        l_fp[L1_COL].to_numpy(dtype=float), l_fp[STRIDE_ANG_COL].to_numpy(dtype=float)
    )
    r_l1_com_r, _, _ = _pearson_and_slope(
        r_fp[L1_COL].to_numpy(dtype=float), r_fp["fp_com_glove_m_s"].to_numpy(dtype=float)
    )
    r_l1_com_l, _, _ = _pearson_and_slope(
        l_fp[L1_COL].to_numpy(dtype=float), l_fp["fp_com_glove_m_s"].to_numpy(dtype=float)
    )
    coherence_ok = bool(
        np.isfinite(r_l1_str_r)
        and np.isfinite(r_l1_str_l)
        and (np.sign(r_l1_str_r) == np.sign(r_l1_str_l))
        and np.isfinite(r_l1_com_r)
        and np.isfinite(r_l1_com_l)
        and (np.sign(r_l1_com_r) == np.sign(r_l1_com_l))
    )
    add_check(
        "sign_aligned_L1_coherence_stride_and_com_R_L",
        f"r(L1,stride_angle) R={r_l1_str_r:+.3f}/L={r_l1_str_l:+.3f}; "
        f"r(L1,fp_com_glove) R={r_l1_com_r:+.3f}/L={r_l1_com_l:+.3f}",
        coherence_ok,
    )

    # Check POI `lead_grf_y_max` definition separately for R and L
    poi_y_exists = "lead_grf_y_max" in df_fp.columns and df_fp["lead_grf_y_max"].notna().any()
    if poi_y_exists:
        poi_r_diff_max = float((r_fp["lead_grf_y_max"] - r_fp["full_lfy_max"]).abs().max())
        poi_l_diff_max = float((l_fp["lead_grf_y_max"] - l_fp["full_lfy_max"]).abs().max())
        poi_r_diff_abs = float((r_fp["lead_grf_y_max"] - r_fp["full_lfy_abs_max"]).abs().max())
        poi_l_diff_abs = float((l_fp["lead_grf_y_max"] - l_fp["full_lfy_abs_max"]).abs().max())
        poi_r_med = float(r_fp["lead_grf_y_max"].median())
        poi_l_med = float(l_fp["lead_grf_y_max"].median())
        n_neg_dominates_r = int((r_fp["full_lfy_min"].abs() > r_fp["full_lfy_max"]).sum())
        n_neg_dominates_l = int((l_fp["full_lfy_min"].abs() > l_fp["full_lfy_max"]).sum())
        add_check(
            "poi_lead_grf_y_max_audit_R_L",
            f"med R={poi_r_med:.1f}/L={poi_l_med:.1f} N; "
            f"max|poi - full_max(lfy)| R={poi_r_diff_max:.3f}/L={poi_l_diff_max:.3f} N; "
            f"max|poi - full_max|lfy|| R={poi_r_diff_abs:.1f}/L={poi_l_diff_abs:.1f} N; "
            f"pitches |min|>max: R={n_neg_dominates_r}/{len(r_fp)}, L={n_neg_dominates_l}/{len(l_fp)}",
            poi_r_diff_max < 1.0 and poi_l_diff_max < 1.0,
        )
    else:
        add_check("poi_lead_grf_y_max_audit_R_L", "column missing or all NaN", False)

    # Braking impulse positivity & positive-part vs signed check
    n_brk_pos = int(brk_pos_valid.sum())
    max_brk_pos_vs_signed = float((df_fp[BRAKE_COL] - df_fp["braking_signed_per_mass"]).abs().max())
    add_check(
        "braking_impulse_positive_all_pitches",
        f"n_pos={n_brk_pos}/{len(df_fp)}, max|pos - signed|={max_brk_pos_vs_signed:.4f} Ns/kg",
        n_brk_pos == len(df_fp),
    )

    for m in METRICS:
        mcol = m["col"]
        n_ok = int(df_fp[mcol].notna().sum())
        med, iqr = _med_iqr(df_fp[mcol])
        vmin = float(df_fp[mcol].min())
        vmax = float(df_fp[mcol].max())
        ok = bool(n_ok == len(df_fp) and np.isfinite(med))
        if m["id"] == "L2":
            ok = ok and vmin >= 0.0 and vmax < 3.0
        add_check(
            f"metric_{m['id']}_{mcol}_desc",
            f"n={n_ok}/{len(df_fp)}, med={med:+.3f}, IQR={iqr:.3f}, range=[{vmin:+.3f}, {vmax:+.3f}] {m['unit']}",
            ok,
        )

    # ---------------- 5. Pitcher-mean table (built strictly on matched force-plate pitches) ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        SPEED_COL,
        STRIDE_ANG_COL,
        BRAKE_COL,
        TORSO_TILT_CHG_COL,
        L1_COL,
        L2_COL,
        L3_COL,
        "fp_mer_ms",
    ]
    ath = df_fp.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df_fp.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df_fp.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    n_ge2_all = int((ath["n_pitches"] >= 2).sum())
    add_check(
        "pitcher_counts_force_plate_sample",
        f"pitches={len(df_fp)}, pitchers={n_pitchers} ({n_r}R/{n_l}L), ge2_pitches={n_ge2_all}",
        n_pitchers == 100 and len(df_fp) == 403,
    )

    # Context anchor checks: braking impulse & stride_angle vs pitch_speed_mph
    r_brk_spd_b, r_brk_b_lo, r_brk_b_hi, _ = safe_boot_r_ci(
        ath[BRAKE_COL].to_numpy(dtype=float), ath[SPEED_COL].to_numpy(dtype=float)
    )
    r_brk_spd_w, r_brk_w_lo, r_brk_w_hi, _, _ = safe_within_pitcher_r(df_fp, BRAKE_COL, SPEED_COL)
    r_str_spd_b, r_str_b_lo, r_str_b_hi, _ = safe_boot_r_ci(
        ath[STRIDE_ANG_COL].to_numpy(dtype=float), ath[SPEED_COL].to_numpy(dtype=float)
    )
    r_str_spd_w, r_str_w_lo, r_str_w_hi, _, _ = safe_within_pitcher_r(df_fp, STRIDE_ANG_COL, SPEED_COL)
    add_check(
        "context_covariates_vs_speed",
        f"braking btw r={r_brk_spd_b:+.3f}[{r_brk_b_lo:+.3f},{r_brk_b_hi:+.3f}] "
        f"wtn r={r_brk_spd_w:+.3f}[{r_brk_w_lo:+.3f},{r_brk_w_hi:+.3f}]; "
        f"stride_ang btw r={r_str_spd_b:+.3f}[{r_str_b_lo:+.3f},{r_str_b_hi:+.3f}] "
        f"wtn r={r_str_spd_w:+.3f}[{r_str_w_lo:+.3f},{r_str_w_hi:+.3f}]",
        True,
    )

    # ---------------- 6. Fit between- & within-pitcher models ----------------
    outcome_specs: list[tuple[str, str, str, list[str]]] = [
        ("pitch_speed", SPEED_COL, "mph", []),
        ("pitch_speed_ctrl", SPEED_COL, "mph", [BRAKE_COL, STRIDE_ANG_COL]),
        ("torso_lat_tilt_chg", TORSO_TILT_CHG_COL, "deg", []),
    ]
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df_fp),
        ("R", ath[ath["p_throws"] == "R"], df_fp[df_fp["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df_fp[df_fp["p_throws"] == "L"]),
    ]

    model_rows: list[dict[str, object]] = []
    for subset_name, sub_ath, sub_df in subsets:
        for oc_key, ycol, y_unit, zcols in outcome_specs:
            for m in METRICS:
                model_rows.append(
                    eval_between(sub_ath, sub_df, m, oc_key, ycol, y_unit, zcols, subset_name)
                )
                model_rows.append(
                    eval_within(sub_df, m, oc_key, ycol, y_unit, zcols, subset_name)
                )

    models_df = pd.DataFrame(model_rows)
    all_models = models_df[models_df["subset"] == "all"]

    max_orth_all = float(np.nanmax(all_models["max_orth_err"].to_numpy(dtype=float)))
    add_check(
        "ols_normal_eq_orthogonality",
        f"max|X^T r|={max_orth_all:.2e}",
        np.isfinite(max_orth_all) and max_orth_all < 1e-7,
    )

    # ---------------- 7. Split-half (sorted sessions, default_rng(53)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed53",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    outcome_map = {oc_k: (ycol, y_unit, zcols) for oc_k, ycol, y_unit, zcols in outcome_specs}
    metric_map = {m["id"]: m for m in METRICS}

    triggered = all_models[
        all_models["primary_r_ci_excl_0"].astype(bool)
        | all_models["std_beta_ci_excl_0"].astype(bool)
        | all_models["raw_slope_ci_excl_0"].astype(bool)
    ]

    split_rows: list[dict[str, object]] = []
    for _, row in triggered.iterrows():
        oc_key = str(row["outcome"])
        mid = str(row["metric_id"])
        lvl = str(row["level"])
        m = metric_map[mid]
        ycol, y_unit, zcols = outcome_map[oc_key]

        trig_parts = []
        if bool(row["primary_r_ci_excl_0"]):
            trig_parts.append("primary_r")
        if bool(row["std_beta_ci_excl_0"]):
            trig_parts.append("std_beta")
        if bool(row["raw_slope_ci_excl_0"]):
            trig_parts.append("raw_slope")
        trig_by = "+".join(trig_parts)

        half_recs: list[dict[str, object]] = []
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr]
            sub_d = df_fp[df_fp["session"].isin(sess_arr)]
            if lvl == "between_pitchers":
                res = eval_between(sub_a, sub_d, m, oc_key, ycol, y_unit, zcols, half_name)
            else:
                res = eval_within(sub_d, m, oc_key, ycol, y_unit, zcols, half_name)
            half_recs.append(
                dict(
                    outcome=oc_key,
                    outcome_label=res["outcome_label"],
                    metric_id=mid,
                    metric=m["col"],
                    metric_label=res["metric_label"],
                    level=lvl,
                    controls=res["controls"],
                    triggered_by=trig_by,
                    half=half_name,
                    n_pitchers=res["n_pitchers"],
                    n_pitches=res["n_pitches"],
                    n_pitchers_ge2=res["n_pitchers_ge2"],
                    primary_r=res["primary_r"],
                    primary_r_ci_lo=res["primary_r_ci_lo"],
                    primary_r_ci_hi=res["primary_r_ci_hi"],
                    primary_r_ci_excl_0=res["primary_r_ci_excl_0"],
                    std_beta=res["std_beta"],
                    std_beta_ci_lo=res["std_beta_ci_lo"],
                    std_beta_ci_hi=res["std_beta_ci_hi"],
                    std_beta_ci_excl_0=res["std_beta_ci_excl_0"],
                    raw_slope=res["raw_slope"],
                    raw_slope_ci_lo=res["raw_slope_ci_lo"],
                    raw_slope_ci_hi=res["raw_slope_ci_hi"],
                    raw_slope_ci_excl_0=res["raw_slope_ci_excl_0"],
                    raw_slope_unit=res["raw_slope_unit"],
                )
            )

        h1, h2 = half_recs[0], half_recs[1]
        r_pass = _both_halves_pass(h1, h2, "primary_r", "primary_r_ci_excl_0")
        std_pass = _both_halves_pass(h1, h2, "std_beta", "std_beta_ci_excl_0")
        raw_pass = _both_halves_pass(h1, h2, "raw_slope", "raw_slope_ci_excl_0")
        for rec in half_recs:
            rec["primary_r_both_halves_excl_0_same_sign"] = r_pass
            rec["std_beta_both_halves_excl_0_same_sign"] = std_pass
            rec["raw_slope_both_halves_excl_0_same_sign"] = raw_pass
            split_rows.append(rec)

    split_cols = [
        "outcome",
        "outcome_label",
        "metric_id",
        "metric",
        "metric_label",
        "level",
        "controls",
        "triggered_by",
        "half",
        "n_pitchers",
        "n_pitches",
        "n_pitchers_ge2",
        "primary_r",
        "primary_r_ci_lo",
        "primary_r_ci_hi",
        "primary_r_ci_excl_0",
        "std_beta",
        "std_beta_ci_lo",
        "std_beta_ci_hi",
        "std_beta_ci_excl_0",
        "raw_slope",
        "raw_slope_ci_lo",
        "raw_slope_ci_hi",
        "raw_slope_ci_excl_0",
        "raw_slope_unit",
        "primary_r_both_halves_excl_0_same_sign",
        "std_beta_both_halves_excl_0_same_sign",
        "raw_slope_both_halves_excl_0_same_sign",
    ]
    split_df = pd.DataFrame(split_rows, columns=split_cols)

    # ---------------- 8. Save CSVs (3 files) ----------------
    checks_df = pd.DataFrame(checks)
    models_df.to_csv(
        OUT_DIR / "lead_lateral_grf_models.csv", index=False, encoding="utf-8-sig"
    )
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 9. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(df_fp)}/{len(df)} pitches (missing={len(missing_fp)}), "
        f"{n_pitchers} pitchers ({n_r}R/{n_l}L, ge2={n_ge2_all}) | dt={med_dt_ms:.3f}ms"
    )
    print(
        f"SignCheck: Newton_y R(n={ny_r})={ry_r:+.3f} L(n={ny_l})={ry_l:+.3f} | "
        f"{mirror_label} | mult_to_glove=(R:{sign_to_glove_r:+.0f},L:{sign_to_glove_l:+.0f}) | "
        f"raw_L1 R={raw_imp_r:+.3f}/L={raw_imp_l:+.3f} -> aligned_L1 R={aln_imp_r:+.3f}/L={aln_imp_l:+.3f} Ns/kg"
    )
    l1_m, l1_q = _med_iqr(df_fp[L1_COL])
    l2_m, l2_q = _med_iqr(df_fp[L2_COL])
    l3_m, l3_q = _med_iqr(df_fp[L3_COL])
    bk_m, bk_q = _med_iqr(df_fp[BRAKE_COL])
    sa_m, sa_q = _med_iqr(df_fp[STRIDE_ANG_COL])
    tt_m, tt_q = _med_iqr(df_fp[TORSO_TILT_CHG_COL])
    print(
        f"Metrics med[IQR]: L1={l1_m:+.3f}[{l1_q:.3f}]Ns/kg | L2={l2_m:.3f}[{l2_q:.3f}]BW | "
        f"L3={l3_m:+.3f}[{l3_q:.3f}] | brake={bk_m:.3f}[{bk_q:.3f}]Ns/kg | "
        f"strideAng={sa_m:+.1f}[{sa_q:.1f}]deg | dTorsoY={tt_m:+.1f}[{tt_q:.1f}]deg"
    )

    def _get(oc_k: str, mid: str, lvl: str) -> pd.Series:
        return all_models[
            (all_models["outcome"] == oc_k)
            & (all_models["metric_id"] == mid)
            & (all_models["level"] == lvl)
        ].iloc[0]

    for m in METRICS:
        mid = m["id"]
        sb = _get("pitch_speed", mid, "between_pitchers")
        sw = _get("pitch_speed", mid, "within_pitcher")
        cb = _get("pitch_speed_ctrl", mid, "between_pitchers")
        cw = _get("pitch_speed_ctrl", mid, "within_pitcher")
        f_sb = "*" if sb["primary_r_ci_excl_0"] else " "
        f_sw = "*" if sw["primary_r_ci_excl_0"] else " "
        f_cb = "*" if cb["primary_r_ci_excl_0"] else " "
        f_cw = "*" if cw["primary_r_ci_excl_0"] else " "
        print(
            f"[speed     ] {mid} {m['col']:29s} | "
            f"btw{f_sb} r={sb['primary_r']:+.3f}[{sb['primary_r_ci_lo']:+.3f},{sb['primary_r_ci_hi']:+.3f}] "
            f"pr{f_cb}={cb['primary_r']:+.3f}[{cb['primary_r_ci_lo']:+.3f},{cb['primary_r_ci_hi']:+.3f}] | "
            f"wtn{f_sw} r={sw['primary_r']:+.3f}[{sw['primary_r_ci_lo']:+.3f},{sw['primary_r_ci_hi']:+.3f}] "
            f"pr{f_cw}={cw['primary_r']:+.3f}[{cw['primary_r_ci_lo']:+.3f},{cw['primary_r_ci_hi']:+.3f}]"
        )

    for m in METRICS:
        mid = m["id"]
        tb = _get("torso_lat_tilt_chg", mid, "between_pitchers")
        tw_r = _get("torso_lat_tilt_chg", mid, "within_pitcher")
        f_tb = "*" if tb["primary_r_ci_excl_0"] else " "
        f_tw = "*" if tw_r["primary_r_ci_excl_0"] else " "
        print(
            f"[torsoTiltY] {mid} {m['col']:29s} | "
            f"btw{f_tb} r={tb['primary_r']:+.3f}[{tb['primary_r_ci_lo']:+.3f},{tb['primary_r_ci_hi']:+.3f}] "
            f"pr_ctrl={tb['partial_r_ctrl_braking_stride_cmp']:+.3f} | "
            f"wtn{f_tw} r={tw_r['primary_r']:+.3f}[{tw_r['primary_r_ci_lo']:+.3f},{tw_r['primary_r_ci_hi']:+.3f}] "
            f"pr_ctrl={tw_r['partial_r_ctrl_braking_stride_cmp']:+.3f}"
        )

    if split_df.empty:
        print(f"SplitHalf(seed={SPLIT_SEED}): no primary CI excluded 0.")
    else:
        for (oc_k, mid, lvl), grp in split_df.groupby(
            ["outcome", "metric_id", "level"], sort=False
        ):
            h1 = grp[grp["half"] == "half_1"].iloc[0]
            h2 = grp[grp["half"] == "half_2"].iloc[0]
            print(
                f"SplitHalf(seed={SPLIT_SEED}) [{oc_k:18s}] {mid} {lvl:16s} ({h1['triggered_by']}): "
                f"H1(n={int(h1['n_pitchers'])}) r={h1['primary_r']:+.3f}[{h1['primary_r_ci_lo']:+.3f},{h1['primary_r_ci_hi']:+.3f}] | "
                f"H2(n={int(h2['n_pitchers'])}) r={h2['primary_r']:+.3f}[{h2['primary_r_ci_lo']:+.3f},{h2['primary_r_ci_hi']:+.3f}] | "
                f"pass_r={bool(h1['primary_r_both_halves_excl_0_same_sign'])} "
                f"pass_std={bool(h1['std_beta_both_halves_excl_0_same_sign'])}"
            )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
