"""Screen between-pitcher mediators of the MER -> lower elbow varus association.

Reuses helpers, constants, and data conventions from
`analyze_mer_varus_within.py` and `analyze_elbow_varus_efficiency.py`:
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata)
  - Foot plant (FP) = `fp_poi_time` strictly (never `fp_10_time` / `fp_100_time`)
  - Varus peak = `argmax(elbow_moment_y)` in `[fp_poi_time, BR_time]` from
    `full_sig/forces_moments.csv`, validated against POI `elbow_varus_moment`
    (`r > 0.99` overall, R, and L; stops without silent fallback if invalid)
  - MER time = `argmax(shoulder_angle_z)` in `[fp_poi_time, BR_time]` from
    `full_sig/joint_angles.csv`, validated against POI
    `max_shoulder_external_rotation` and cross-checked against `MER_time`
  - Bootstrap CI = 2000 pitcher resamples, `seed = 0`
  - Split-half = sorted sessions shuffled with `np.random.default_rng(14)`

Pre-stated mediators (measured at the varus-peak frame per pitch, then
averaged per pitcher):
  1. `elbow_flexion_vp`      : `elbow_angle_x` (Flexion (+)/Extension (-), deg)
  2. `shoulder_abduction_vp` : `shoulder_angle_y` (Abduction (+)/Adduction (-),
                               deg; validated vs POI `shoulder_abduction_fp` —
                               README Kinematics table prints reversed sign)
  3. `shoulder_horiz_abd_vp` : `shoulder_angle_x` (Horizontal Abduction (+)/
                               Adduction (-), deg)
  4. `shoulder_er_vp`        : `shoulder_angle_z` (External (+)/Internal (-)
                               Rotation, deg)
  5. `torso_lateral_tilt_vp` : `torso_angle_y` (Glove-Side (+)/Throwing-Side (-)
                               Lateral Flexion, deg)
  6. `torso_forward_tilt_vp` : `torso_angle_x` (Flexion (+)/Extension (-), deg)
  7. `varus_to_mer_lag_ms`   : `1000 * (t_mer_argmax - t_varus_peak)`
                               (MER After Varus Peak (+), ms)
  (Forearm/hand linear speed at varus peak is checked dynamically against
  `joint_velos.csv` and `landmarks.csv` headers; skipped cleanly if no validated
  column exists.)

Analyses:
  1. Between pitchers (pitcher means): for each mediator M,
     - `r(M, MER)` + bootstrap 95% CI (plus `partial_r(M, MER | speed, height, mass)`)
     - `r(M, varus_resid)` where `varus_resid = resid(varus | speed, height, mass)`
       with refit pitcher bootstrap 95% CI (plus `partial_r(M, varus | controls)`)
     - OLS MER coefficient (`b_MER`, Nm/deg) in
       `varus ~ MER + speed + height + mass` (before) vs
       `varus ~ MER + speed + height + mass + M` (after), and
       `attenuation_pct = 100 * (b_before - b_after) / b_before` with paired
       pitcher bootstrap 95% CI (2000 resamples, seed 0).
  2. Prints only the top 3 mediators ranked by `attenuation_pct` (descending).
  3. Split-half (`np.random.default_rng(14)` shuffle of sorted sessions, halves):
     `attenuation_pct` (+ 95% bootstrap CI) for the top 1 mediator in each half.

Outputs (4 CSVs) in:
  baseball_pitching/code/py/mer_varus_mechanism_outputs/
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_elbow_varus_efficiency import (
    BOOT_SEED,
    DATA_DIR,
    METRIC_LABELS,
    N_BOOT,
    SPEED_COL,
    VARUS_COL,
    boot_ci,
    match_stats,
    near,
    pearson_r,
    r_pvalue,
    require_cols,
    safe_boot_r_ci,
)
from analyze_mer_varus_within import (
    HEIGHT_COL,
    MASS_COL,
    MER_COL,
    PEAK_MATCH_R_THRESHOLD,
    _solve_centred_scaled_slopes,
    between_pitcher_joint_ols_ci,
    find_elbow_varus_sig_col,
)

OUT_DIR = HERE / "mer_varus_mechanism_outputs"
SPLIT_SEED = 14
ANGLE_MATCH_R_THRESHOLD = 0.999
ANGLE_MATCH_MAD_TOL = 0.1
ATTEN_DENOM_TOL = 1e-8
CONTROL_COLS = [SPEED_COL, HEIGHT_COL, MASS_COL]
BASE_XCOLS = [MER_COL, SPEED_COL, HEIGHT_COL, MASS_COL]

ANGLE_SPECS: list[dict[str, str]] = [
    dict(
        key="elbow_flexion_vp",
        sig_col="elbow_angle_x",
        poi_fp_col="elbow_flexion_fp",
        label="Elbow Angle X at Varus Peak (Flexion (+)/Extension (-), deg)",
        sign_convention="Flexion (+)/Extension (-)",
        readme_sign_note="Matches README Kinematics table & POI elbow_flexion_fp",
        units="deg",
    ),
    dict(
        key="shoulder_abduction_vp",
        sig_col="shoulder_angle_y",
        poi_fp_col="shoulder_abduction_fp",
        label="Shoulder Angle Y at Varus Peak (Abduction (+)/Adduction (-), deg)",
        sign_convention="Abduction (+)/Adduction (-)",
        readme_sign_note=(
            "Validated vs POI shoulder_abduction_fp (positive ~90 deg); "
            "README Kinematics table prints reversed 'Add (+)/Abduction (-)'"
        ),
        units="deg",
    ),
    dict(
        key="shoulder_horiz_abd_vp",
        sig_col="shoulder_angle_x",
        poi_fp_col="shoulder_horizontal_abduction_fp",
        label="Shoulder Angle X at Varus Peak (Horizontal Abduction (+)/Adduction (-), deg)",
        sign_convention="Horizontal Abduction (+)/Adduction (-)",
        readme_sign_note="Matches README Kinematics table & POI shoulder_horizontal_abduction_fp",
        units="deg",
    ),
    dict(
        key="shoulder_er_vp",
        sig_col="shoulder_angle_z",
        poi_fp_col="shoulder_external_rotation_fp",
        label="Shoulder Angle Z at Varus Peak (External (+)/Internal (-) Rotation, deg)",
        sign_convention="External (+)/Internal (-) Rotation",
        readme_sign_note=(
            "Matches README Kinematics table, POI shoulder_external_rotation_fp, "
            "and POI max_shoulder_external_rotation"
        ),
        units="deg",
    ),
    dict(
        key="torso_lateral_tilt_vp",
        sig_col="torso_angle_y",
        poi_fp_col="torso_lateral_tilt_fp",
        label="Torso Angle Y at Varus Peak (Glove-Side (+)/Throwing-Side (-) Lateral Flexion, deg)",
        sign_convention="Glove-Side (+)/Throwing-Side (-) Lateral Flexion",
        readme_sign_note="Matches README Kinematics table & POI torso_lateral_tilt_fp",
        units="deg",
    ),
    dict(
        key="torso_forward_tilt_vp",
        sig_col="torso_angle_x",
        poi_fp_col="torso_anterior_tilt_fp",
        label="Torso Angle X at Varus Peak (Flexion (+)/Extension (-), deg)",
        sign_convention="Flexion (+)/Extension (-)",
        readme_sign_note="Matches README Kinematics table & POI torso_anterior_tilt_fp",
        units="deg",
    ),
]

LAG_SPEC: dict[str, str] = dict(
    key="varus_to_mer_lag_ms",
    sig_col="1000*(mer_time_argmax-varus_peak_time)",
    poi_fp_col="",
    label="Varus-Peak-to-MER Lag (MER After Varus Peak (+), ms)",
    sign_convention="MER After Varus Peak (+)/Before (-)",
    readme_sign_note="Derived from validated argmax(shoulder_angle_z) minus argmax(elbow_moment_y)",
    units="ms",
)

MEDIATOR_SPECS: list[dict[str, str]] = list(ANGLE_SPECS) + [LAG_SPEC]

LOCAL_LABELS: dict[str, str] = {
    **METRIC_LABELS,
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
    "varus_resid_nm": "Elbow Varus Moment Residual given Speed, Height, Mass (Varus (+), Nm)",
    **{spec["key"]: spec["label"] for spec in MEDIATOR_SPECS},
}


def ols_resid_multi(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """OLS residual of y regressed on intercept + Z using centred/scaled solver."""
    y = np.asarray(y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    if len(y) < Z.shape[1] + 2 or not (np.all(np.isfinite(y)) and np.all(np.isfinite(Z))):
        return np.full_like(y, np.nan, dtype=float)
    beta = _solve_centred_scaled_slopes(Z, y, centre=True)
    if beta is None:
        return np.full_like(y, np.nan, dtype=float)
    intercept = float(y.mean() - float(np.dot(Z.mean(axis=0), beta)))
    return y - (intercept + Z @ beta)


def boot_varus_resid_r_ci(
    m: np.ndarray, y: np.ndarray, C: np.ndarray
) -> tuple[float, float, float, float]:
    """Pearson r(m, resid(y | C)) with refit pitcher bootstrap 95% CI."""
    n = len(m)
    if n < C.shape[1] + 4:
        return (np.nan, np.nan, np.nan, np.nan)
    y_res = ols_resid_multi(y, C)
    if not np.all(np.isfinite(y_res)):
        return (np.nan, np.nan, np.nan, np.nan)
    r = pearson_r(m, y_res)
    p = r_pvalue(r, n - 2)

    def _stat_refit(idx: np.ndarray) -> float:
        yr = ols_resid_multi(y[idx], C[idx])
        if not np.all(np.isfinite(yr)):
            return np.nan
        return pearson_r(m[idx], yr)

    lo, hi = boot_ci(_stat_refit, n, n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, p


def detect_validated_forearm_hand_speed_col() -> tuple[str | None, str]:
    """Check full_sig headers for a validated forearm/hand linear speed column."""
    candidates: list[str] = []
    for fname in ("joint_velos.csv", "landmarks.csv"):
        fpath = DATA_DIR / "full_sig" / fname
        if not fpath.exists():
            continue
        hdr = pd.read_csv(fpath, nrows=0).columns.tolist()
        for col in hdr:
            cl = col.lower()
            if "glove" in cl:
                continue
            has_seg = ("forearm" in cl) or ("hand" in cl)
            has_spd = (
                ("speed" in cl)
                or ("velo" in cl)
                or ("vel_" in cl)
                or cl.endswith("_vel")
            )
            if has_seg and has_spd:
                candidates.append(f"{fname}:{col}")
    if not candidates:
        return (
            None,
            "no forearm/hand linear speed column in joint_velos.csv or landmarks.csv "
            "(only joint angular velocities and 3D landmark positions exist; skipped)",
        )
    return (
        None,
        f"unvalidated candidate column(s) found ({candidates}) with no POI reference; skipped",
    )


def evaluate_mediator_between(
    ath: pd.DataFrame,
    spec: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Evaluate one mediator between pitchers: r(M, MER), r(M, varus_resid), attenuation."""
    mcol = spec["key"]
    adj_xcols = BASE_XCOLS + [mcol]
    req = [VARUS_COL] + adj_xcols
    sa = ath.dropna(subset=req).copy()
    n = len(sa)

    out: dict[str, object] = dict(
        subset=subset_name,
        mediator=mcol,
        label=spec["label"],
        source_column=spec["sig_col"],
        sign_convention=spec["sign_convention"],
        readme_sign_note=spec["readme_sign_note"],
        units=spec["units"],
        n_pitchers=n,
        mean=float(sa[mcol].mean()) if n > 0 else np.nan,
        sd=float(sa[mcol].std(ddof=1)) if n > 1 else np.nan,
        r_with_mer=np.nan,
        r_with_mer_ci_lo=np.nan,
        r_with_mer_ci_hi=np.nan,
        r_with_mer_p=np.nan,
        partial_r_with_mer_ctrl=np.nan,
        partial_r_with_mer_ctrl_ci_lo=np.nan,
        partial_r_with_mer_ctrl_ci_hi=np.nan,
        partial_r_with_mer_ctrl_p=np.nan,
        r_with_varus_resid=np.nan,
        r_with_varus_resid_ci_lo=np.nan,
        r_with_varus_resid_ci_hi=np.nan,
        r_with_varus_resid_p=np.nan,
        partial_r_with_varus_ctrl=np.nan,
        partial_r_with_varus_ctrl_ci_lo=np.nan,
        partial_r_with_varus_ctrl_ci_hi=np.nan,
        partial_r_with_varus_ctrl_p=np.nan,
        b_mer_before=np.nan,
        b_mer_before_ci_lo=np.nan,
        b_mer_before_ci_hi=np.nan,
        b_mer_before_p=np.nan,
        b_mer_after=np.nan,
        b_mer_after_ci_lo=np.nan,
        b_mer_after_ci_hi=np.nan,
        b_mer_after_p=np.nan,
        b_mer_change_before_minus_after=np.nan,
        b_mer_change_ci_lo=np.nan,
        b_mer_change_ci_hi=np.nan,
        attenuation_pct=np.nan,
        attenuation_ci_lo=np.nan,
        attenuation_ci_hi=np.nan,
        attenuation_boot_valid_n=0,
        a_mer_to_mediator=np.nan,
        b_mediator_in_adj=np.nan,
        b_mediator_p=np.nan,
        r2_before=np.nan,
        r2_after=np.nan,
        delta_r2=np.nan,
        mediation_identity_err=np.nan,
        base_max_orth_err=np.nan,
        adj_max_orth_err=np.nan,
    )
    if n < len(adj_xcols) + 3:
        return out

    m = sa[mcol].to_numpy(dtype=float)
    mer = sa[MER_COL].to_numpy(dtype=float)
    y = sa[VARUS_COL].to_numpy(dtype=float)
    C = sa[CONTROL_COLS].to_numpy(dtype=float)

    # Correlations with MER and with varus residual (refit in bootstrap)
    r_mer, r_mer_lo, r_mer_hi, r_mer_p = safe_boot_r_ci(m, mer)
    pr_mer, pr_mer_lo, pr_mer_hi, pr_mer_p = safe_boot_r_ci(m, mer, C)
    r_vr, r_vr_lo, r_vr_hi, r_vr_p = boot_varus_resid_r_ci(m, y, C)
    pr_v, pr_v_lo, pr_v_hi, pr_v_p = safe_boot_r_ci(m, y, C)

    # OLS before vs after adding mediator (on identical complete-case sample)
    fit_base = between_pitcher_joint_ols_ci(sa, VARUS_COL, BASE_XCOLS)
    fit_adj = between_pitcher_joint_ols_ci(sa, VARUS_COL, adj_xcols)
    fit_a = between_pitcher_joint_ols_ci(sa, mcol, BASE_XCOLS)

    b0_info = fit_base["coefs"][MER_COL]
    b1_info = fit_adj["coefs"][MER_COL]
    bm_info = fit_adj["coefs"][mcol]
    a_mer = float(fit_a["coefs"][MER_COL]["beta"])

    b_before = float(b0_info["beta"])
    b_after = float(b1_info["beta"])
    b_med = float(bm_info["beta"])
    b_diff = (
        float(b_before - b_after)
        if np.isfinite(b_before) and np.isfinite(b_after)
        else np.nan
    )
    atten_pct = (
        float(100.0 * (b_before - b_after) / b_before)
        if np.isfinite(b_before) and np.isfinite(b_after) and abs(b_before) > ATTEN_DENOM_TOL
        else np.nan
    )
    med_id_err = (
        float(abs(b_diff - a_mer * b_med))
        if np.isfinite(b_diff) and np.isfinite(a_mer) and np.isfinite(b_med)
        else np.nan
    )

    # Paired pitcher bootstrap for attenuation_pct and (b_before - b_after)
    X_base = sa[BASE_XCOLS].to_numpy(dtype=float)
    X_adj = sa[adj_xcols].to_numpy(dtype=float)

    valid_atten_n = [0]

    def _boot_atten(idx: np.ndarray) -> float:
        bb0 = _solve_centred_scaled_slopes(X_base[idx], y[idx], centre=True)
        bb1 = _solve_centred_scaled_slopes(X_adj[idx], y[idx], centre=True)
        if bb0 is None or bb1 is None:
            return np.nan
        bm0 = float(bb0[0])
        bm1 = float(bb1[0])
        if not (np.isfinite(bm0) and np.isfinite(bm1)) or abs(bm0) <= ATTEN_DENOM_TOL:
            return np.nan
        val = 100.0 * (bm0 - bm1) / bm0
        if np.isfinite(val):
            valid_atten_n[0] += 1
            return float(val)
        return np.nan

    def _boot_b_diff(idx: np.ndarray) -> float:
        bb0 = _solve_centred_scaled_slopes(X_base[idx], y[idx], centre=True)
        bb1 = _solve_centred_scaled_slopes(X_adj[idx], y[idx], centre=True)
        if bb0 is None or bb1 is None:
            return np.nan
        val = float(bb0[0] - bb1[0])
        return val if np.isfinite(val) else np.nan

    att_lo, att_hi = boot_ci(_boot_atten, n, n_boot=N_BOOT, seed=BOOT_SEED)
    diff_lo, diff_hi = boot_ci(_boot_b_diff, n, n_boot=N_BOOT, seed=BOOT_SEED)

    r2_0 = float(fit_base["r2"])
    r2_1 = float(fit_adj["r2"])
    delta_r2 = float(r2_1 - r2_0) if np.isfinite(r2_0) and np.isfinite(r2_1) else np.nan

    out.update(
        r_with_mer=r_mer,
        r_with_mer_ci_lo=r_mer_lo,
        r_with_mer_ci_hi=r_mer_hi,
        r_with_mer_p=r_mer_p,
        partial_r_with_mer_ctrl=pr_mer,
        partial_r_with_mer_ctrl_ci_lo=pr_mer_lo,
        partial_r_with_mer_ctrl_ci_hi=pr_mer_hi,
        partial_r_with_mer_ctrl_p=pr_mer_p,
        r_with_varus_resid=r_vr,
        r_with_varus_resid_ci_lo=r_vr_lo,
        r_with_varus_resid_ci_hi=r_vr_hi,
        r_with_varus_resid_p=r_vr_p,
        partial_r_with_varus_ctrl=pr_v,
        partial_r_with_varus_ctrl_ci_lo=pr_v_lo,
        partial_r_with_varus_ctrl_ci_hi=pr_v_hi,
        partial_r_with_varus_ctrl_p=pr_v_p,
        b_mer_before=b_before,
        b_mer_before_ci_lo=float(b0_info["ci_lo"]),
        b_mer_before_ci_hi=float(b0_info["ci_hi"]),
        b_mer_before_p=float(b0_info["p_value"]),
        b_mer_after=b_after,
        b_mer_after_ci_lo=float(b1_info["ci_lo"]),
        b_mer_after_ci_hi=float(b1_info["ci_hi"]),
        b_mer_after_p=float(b1_info["p_value"]),
        b_mer_change_before_minus_after=b_diff,
        b_mer_change_ci_lo=diff_lo,
        b_mer_change_ci_hi=diff_hi,
        attenuation_pct=atten_pct,
        attenuation_ci_lo=att_lo,
        attenuation_ci_hi=att_hi,
        attenuation_boot_valid_n=int(valid_atten_n[0]),
        a_mer_to_mediator=a_mer,
        b_mediator_in_adj=b_med,
        b_mediator_p=float(bm_info["p_value"]),
        r2_before=r2_0,
        r2_after=r2_1,
        delta_r2=delta_r2,
        mediation_identity_err=med_id_err,
        base_max_orth_err=float(fit_base["max_orth_err"]),
        adj_max_orth_err=float(fit_adj["max_orth_err"]),
    )
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(msg)

    # ---------------- 1. Load POI & metadata ----------------
    poi_fp_val_cols = [spec["poi_fp_col"] for spec in ANGLE_SPECS]
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        MER_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ] + poi_fp_val_cols

    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    meta_cols = ["session_pitch", "session", HEIGHT_COL, MASS_COL, SPEED_COL]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_bool_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_speed"})

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    sess_match_meta = bool((df["session"] == df["meta_session"].astype(str)).all())
    add_bool_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)

    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_speed"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_bool_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    hm_ok = bool(
        df[HEIGHT_COL].notna().all()
        and df[MASS_COL].notna().all()
        and (df[HEIGHT_COL] > 0).all()
        and (df[MASS_COL] > 0).all()
    )
    add_bool_check("meta_height_mass_complete_positive", hm_ok, hm_ok)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    add_bool_check("height_mass_constant_within_session", h_const and m_const, h_const and m_const)

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_unique_per_session", hand_unique, hand_unique)

    varus_med_r = float(df.loc[df["p_throws"] == "R", VARUS_COL].median())
    varus_med_l = float(df.loc[df["p_throws"] == "L", VARUS_COL].median())
    varus_sign_ok = bool(
        np.isfinite(varus_med_r)
        and np.isfinite(varus_med_l)
        and varus_med_r > 0.0
        and varus_med_l > 0.0
    )
    add_bool_check(
        "varus_sign_positive_R_L",
        f"R={varus_med_r:.2f}, L={varus_med_l:.2f} Nm",
        varus_sign_ok,
    )

    mer_med_r = float(df.loc[df["p_throws"] == "R", MER_COL].median())
    mer_med_l = float(df.loc[df["p_throws"] == "L", MER_COL].median())
    mer_sign_ok = bool(
        np.isfinite(mer_med_r)
        and np.isfinite(mer_med_l)
        and mer_med_r > 0.0
        and mer_med_l > 0.0
    )
    add_bool_check(
        "mer_sign_positive_R_L",
        f"R={mer_med_r:.2f}, L={mer_med_l:.2f} deg",
        mer_sign_ok,
    )
    if not (varus_sign_ok and mer_sign_ok):
        stop_with_checks(
            f"STOP: handedness sign inconsistency (varus R={varus_med_r}, L={varus_med_l}; "
            f"MER R={mer_med_r}, L={mer_med_l})."
        )

    # ---------------- 2. Load joint_angles.csv & validate FP/MER signs ----------------
    sig_angle_cols = [spec["sig_col"] for spec in ANGLE_SPECS]
    ang_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
    ] + sig_angle_cols
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang["session_pitch"] = ang["session_pitch"].astype(str)
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    fp_mismatch = 0
    fp_snap_errs_ms: list[float] = []
    ang_meta_rows: list[dict[str, object]] = []

    for row in df[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp.get(sp)
        rec: dict[str, object] = dict(
            session_pitch=sp,
            BR_time=np.nan,
            mer_time_official=np.nan,
            mer_time_argmax=np.nan,
            mer_angle_sig=np.nan,
        )
        for spec in ANGLE_SPECS:
            rec[f"{spec['sig_col']}_fp_sig"] = np.nan

        if g is None or g.empty:
            ang_meta_rows.append(rec)
            continue

        t = g["time"].to_numpy(dtype=float)
        fp_vals = g["fp_poi_time"].dropna().unique()
        br_vals = g["BR_time"].dropna().unique()
        mer_vals = g["MER_time"].dropna().unique()
        fp_t = float(fp_vals[0]) if len(fp_vals) > 0 else np.nan
        br_t = float(br_vals[0]) if len(br_vals) > 0 else np.nan
        mer_t_off = float(mer_vals[0]) if len(mer_vals) > 0 else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            fp_mismatch += 1

        rec["BR_time"] = br_t
        rec["mer_time_official"] = mer_t_off

        if np.isfinite(fp_t):
            i_fp = near(t, fp_t)
            fp_snap_errs_ms.append(abs(float(t[i_fp]) - fp_t) * 1000.0)
            for spec in ANGLE_SPECS:
                sc = spec["sig_col"]
                rec[f"{sc}_fp_sig"] = float(g[sc].iloc[i_fp])

            if np.isfinite(br_t) and br_t > fp_t:
                i_br = near(t, br_t)
                if i_br > i_fp:
                    t_win = t[i_fp : i_br + 1]
                    shz_win = g["shoulder_angle_z"].to_numpy(dtype=float)[i_fp : i_br + 1]
                    fin = np.isfinite(shz_win)
                    if fin.any():
                        idx_max = int(np.argmax(shz_win[fin]))
                        rec["mer_time_argmax"] = float(t_win[fin][idx_max])
                        rec["mer_angle_sig"] = float(shz_win[fin][idx_max])

        ang_meta_rows.append(rec)

    df = df.merge(pd.DataFrame(ang_meta_rows), on="session_pitch", how="left", validate="one_to_one")
    add_bool_check("fp_poi_time_matches_joint_angles", fp_mismatch == 0, fp_mismatch == 0)
    max_fp_snap = float(np.max(fp_snap_errs_ms)) if fp_snap_errs_ms else np.nan
    add_bool_check(
        "fp_joint_angles_snap_max_ms",
        f"{max_fp_snap:.4f}",
        np.isfinite(max_fp_snap) and max_fp_snap < 2.0,
    )

    # Validate MER extraction vs POI & official MER_time
    r_mer_all, mad_mer_all, n_mer_all = match_stats(df["mer_angle_sig"], df[MER_COL])
    r_mer_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "mer_angle_sig"],
        df.loc[df["p_throws"] == "R", MER_COL],
    )
    r_mer_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "mer_angle_sig"],
        df.loc[df["p_throws"] == "L", MER_COL],
    )
    mer_val_ok = bool(
        np.isfinite(r_mer_all)
        and r_mer_all > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_r)
        and r_mer_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_l)
        and r_mer_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "mer_sig_vs_poi",
        f"r={r_mer_all:.6f} (R={r_mer_r:.6f}, L={r_mer_l:.6f}), med|d|={mad_mer_all:.4f} deg (n={n_mer_all})",
        mer_val_ok,
    )

    mer_diff_ms = (df["mer_time_argmax"] - df["mer_time_official"]).dropna() * 1000.0
    mer_time_med_diff = float(np.median(np.abs(mer_diff_ms))) if len(mer_diff_ms) else np.nan
    add_bool_check(
        "mer_time_argmax_vs_official_med_ms",
        f"{mer_time_med_diff:.4f}",
        np.isfinite(mer_time_med_diff) and mer_time_med_diff < 5.0,
    )

    # Validate all 6 mediator angle columns at fp_poi_time vs POI FP columns (overall, R, L)
    angle_val_failed: list[str] = []
    min_angle_r = 1.0
    for spec in ANGLE_SPECS:
        sc = spec["sig_col"]
        pc = spec["poi_fp_col"]
        fp_sig_col = f"{sc}_fp_sig"
        r_a, mad_a, n_a = match_stats(df[fp_sig_col], df[pc])
        r_r, _, _ = match_stats(
            df.loc[df["p_throws"] == "R", fp_sig_col], df.loc[df["p_throws"] == "R", pc]
        )
        r_l, _, _ = match_stats(
            df.loc[df["p_throws"] == "L", fp_sig_col], df.loc[df["p_throws"] == "L", pc]
        )
        ok = bool(
            np.isfinite(r_a)
            and r_a > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(r_r)
            and r_r > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(r_l)
            and r_l > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(mad_a)
            and mad_a < ANGLE_MATCH_MAD_TOL
        )
        add_bool_check(
            f"angle_fp_val_{sc}_vs_{pc}",
            f"r={r_a:.6f} (R={r_r:.6f}, L={r_l:.6f}), med|d|={mad_a:.4f} deg (n={n_a})",
            ok,
        )
        if np.isfinite(r_a):
            min_angle_r = min(min_angle_r, r_a, r_r, r_l)
        if not ok:
            angle_val_failed.append(sc)

    # Explicit sign check documenting shoulder_angle_y positive = abduction (README reversed)
    sh_y_med_r = float(df.loc[df["p_throws"] == "R", "shoulder_angle_y_fp_sig"].median())
    sh_y_med_l = float(df.loc[df["p_throws"] == "L", "shoulder_angle_y_fp_sig"].median())
    sh_y_pos_ok = bool(
        np.isfinite(sh_y_med_r)
        and np.isfinite(sh_y_med_l)
        and sh_y_med_r > 45.0
        and sh_y_med_l > 45.0
    )
    add_bool_check(
        "shoulder_angle_y_positive_abduction_vs_readme_note",
        f"FP med R={sh_y_med_r:.2f}, L={sh_y_med_l:.2f} deg (Abduction (+); README table reversed)",
        sh_y_pos_ok,
    )

    if not mer_val_ok or angle_val_failed or not sh_y_pos_ok:
        stop_with_checks(
            f"STOP: angle/MER validation failed (mer_ok={mer_val_ok}, "
            f"failed_angles={angle_val_failed}, sh_y_pos_ok={sh_y_pos_ok})."
        )

    # ---------------- 3. Load forces_moments.csv & extract varus-peak frame ----------------
    fm_path = DATA_DIR / "full_sig" / "forces_moments.csv"
    if not fm_path.exists():
        add_check("forces_moments_file_exists", str(fm_path), "FAIL")
        stop_with_checks(f"STOP: missing {fm_path}")
    add_bool_check("forces_moments_file_exists", True, True)

    fm_header = pd.read_csv(fm_path, nrows=0).columns.tolist()
    varus_sig_col, fm_candidates = find_elbow_varus_sig_col(fm_header)
    if varus_sig_col is None:
        add_check("elbow_varus_sig_col_found", f"candidates={fm_candidates}", "FAIL")
        stop_with_checks(f"STOP: no unique elbow varus moment column (candidates={fm_candidates}).")
    add_bool_check("elbow_varus_sig_col_found", varus_sig_col, True)

    fm = pd.read_csv(fm_path, usecols=["session_pitch", "time", varus_sig_col])
    fm["session_pitch"] = fm["session_pitch"].astype(str)
    fm = fm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    fm_grp = {k: g for k, g in fm.groupby("session_pitch", sort=False)}

    vp_rows: list[dict[str, object]] = []
    fm_fp_snaps_ms: list[float] = []
    fm_br_snaps_ms: list[float] = []
    vp_ang_snaps_ms: list[float] = []

    for row in df[["session_pitch", "fp_poi_time", "BR_time", "mer_time_argmax"]].itertuples(
        index=False
    ):
        sp = row.session_pitch
        fp_t = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        br_t = float(row.BR_time) if pd.notna(row.BR_time) else np.nan
        mer_t = float(row.mer_time_argmax) if pd.notna(row.mer_time_argmax) else np.nan

        rec_vp: dict[str, object] = dict(
            session_pitch=sp,
            varus_peak_sig=np.nan,
            varus_peak_time=np.nan,
            varus_to_mer_lag_ms=np.nan,
        )
        for spec in ANGLE_SPECS:
            rec_vp[spec["key"]] = np.nan

        g_fm = fm_grp.get(sp)
        g_ang = ang_grp.get(sp)
        if (
            g_fm is None
            or g_fm.empty
            or g_ang is None
            or g_ang.empty
            or not (np.isfinite(fp_t) and np.isfinite(br_t) and br_t > fp_t)
        ):
            vp_rows.append(rec_vp)
            continue

        t_fm = g_fm["time"].to_numpy(dtype=float)
        v_fm = g_fm[varus_sig_col].to_numpy(dtype=float)
        i_fp = near(t_fm, fp_t)
        i_br = near(t_fm, br_t)
        fm_fp_snaps_ms.append(abs(float(t_fm[i_fp]) - fp_t) * 1000.0)
        fm_br_snaps_ms.append(abs(float(t_fm[i_br]) - br_t) * 1000.0)

        if i_br > i_fp:
            t_win = t_fm[i_fp : i_br + 1]
            v_win = v_fm[i_fp : i_br + 1]
            fin = np.isfinite(v_win)
            if fin.any():
                v_fin = v_win[fin]
                t_fin = t_win[fin]
                idx_max = int(np.argmax(v_fin))
                vp_val = float(v_fin[idx_max])
                vp_t = float(t_fin[idx_max])
                rec_vp["varus_peak_sig"] = vp_val
                rec_vp["varus_peak_time"] = vp_t
                if np.isfinite(mer_t):
                    rec_vp["varus_to_mer_lag_ms"] = (mer_t - vp_t) * 1000.0

                t_ang = g_ang["time"].to_numpy(dtype=float)
                i_vp = near(t_ang, vp_t)
                vp_ang_snaps_ms.append(abs(float(t_ang[i_vp]) - vp_t) * 1000.0)
                for spec in ANGLE_SPECS:
                    rec_vp[spec["key"]] = float(g_ang[spec["sig_col"]].iloc[i_vp])

        vp_rows.append(rec_vp)

    df = df.merge(pd.DataFrame(vp_rows), on="session_pitch", how="left", validate="one_to_one")

    max_fm_fp_ms = float(np.max(fm_fp_snaps_ms)) if fm_fp_snaps_ms else np.nan
    max_fm_br_ms = float(np.max(fm_br_snaps_ms)) if fm_br_snaps_ms else np.nan
    max_vp_ang_ms = float(np.max(vp_ang_snaps_ms)) if vp_ang_snaps_ms else np.nan
    add_bool_check(
        "forces_moments_fp_br_snap_ms",
        f"fp_max={max_fm_fp_ms:.4f}, br_max={max_fm_br_ms:.4f}",
        np.isfinite(max_fm_fp_ms)
        and np.isfinite(max_fm_br_ms)
        and max_fm_fp_ms < 2.0
        and max_fm_br_ms < 2.0,
    )
    add_bool_check(
        "varus_peak_to_joint_angles_snap_max_ms",
        f"{max_vp_ang_ms:.4f}",
        np.isfinite(max_vp_ang_ms) and max_vp_ang_ms < 2.0,
    )

    r_vp_all, mad_vp_all, n_vp_all = match_stats(df["varus_peak_sig"], df[VARUS_COL])
    r_vp_r, mad_vp_r, _ = match_stats(
        df.loc[df["p_throws"] == "R", "varus_peak_sig"],
        df.loc[df["p_throws"] == "R", VARUS_COL],
    )
    r_vp_l, mad_vp_l, _ = match_stats(
        df.loc[df["p_throws"] == "L", "varus_peak_sig"],
        df.loc[df["p_throws"] == "L", VARUS_COL],
    )
    varus_sig_ok = bool(
        np.isfinite(r_vp_all)
        and r_vp_all > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_vp_r)
        and r_vp_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_vp_l)
        and r_vp_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "varus_sig_peak_vs_poi",
        (
            f"r={r_vp_all:.6f} (R={r_vp_r:.6f}, L={r_vp_l:.6f}), "
            f"med|d|={mad_vp_all:.4f} Nm (R={mad_vp_r:.4f}, L={mad_vp_l:.4f}, n={n_vp_all})"
        ),
        varus_sig_ok,
    )
    if not varus_sig_ok:
        stop_with_checks(
            f"STOP: {varus_sig_col} peak failed POI validation (r={r_vp_all:.6f}, R={r_vp_r:.6f}, L={r_vp_l:.6f})."
        )

    # Check optional forearm/hand linear speed column (skip cleanly if absent)
    fh_col, fh_reason = detect_validated_forearm_hand_speed_col()
    add_check(
        "forearm_hand_speed_column_check",
        fh_col if fh_col is not None else fh_reason,
        "PASS" if fh_col is not None else "SKIP",
    )

    # ---------------- 4. Pitcher means & varus residual ----------------
    med_keys = [spec["key"] for spec in MEDIATOR_SPECS]
    mean_cols = [VARUS_COL, MER_COL] + CONTROL_COLS + med_keys
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    base_valid = ath[[VARUS_COL] + CONTROL_COLS].notna().all(axis=1)
    y_all = ath.loc[base_valid, VARUS_COL].to_numpy(dtype=float)
    C_all = ath.loc[base_valid, CONTROL_COLS].to_numpy(dtype=float)
    varus_res_all = ols_resid_multi(y_all, C_all)
    ath["varus_resid_nm"] = np.nan
    ath.loc[base_valid, "varus_resid_nm"] = varus_res_all

    C0 = C_all - C_all.mean(axis=0)
    res_orth = float(np.max(np.abs(C0.T @ varus_res_all)))
    res_mean = float(np.mean(varus_res_all))
    add_bool_check(
        "varus_resid_zero_mean_and_orthogonal",
        f"mean={res_mean:.2e}, max|C0'e|={res_orth:.2e}",
        abs(res_mean) < 1e-9 and res_orth < 1e-7,
    )

    # Baseline between-pitcher MER model check
    base_fit = between_pitcher_joint_ols_ci(ath, VARUS_COL, BASE_XCOLS)
    sa_base = ath.dropna(subset=[VARUS_COL] + BASE_XCOLS)
    pr_base, pr_base_lo, pr_base_hi, pr_base_p = safe_boot_r_ci(
        sa_base[MER_COL].to_numpy(dtype=float),
        sa_base[VARUS_COL].to_numpy(dtype=float),
        sa_base[CONTROL_COLS].to_numpy(dtype=float),
    )
    add_bool_check(
        "baseline_between_ols_orthogonality",
        f"max|X0'e|={base_fit['max_orth_err']:.2e}",
        np.isfinite(base_fit["max_orth_err"]) and base_fit["max_orth_err"] < 1e-7,
    )

    # ---------------- 5. Item 1: Between-pitcher mediation screen ----------------
    med_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame]] = [
        ("all", ath),
        ("R", ath[ath["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"]),
    ]
    for subset_name, sub_ath in subsets:
        for spec in MEDIATOR_SPECS:
            med_rows.append(evaluate_mediator_between(sub_ath, spec, subset_name))

    med_df = pd.DataFrame(med_rows)
    all_med = med_df[med_df["subset"] == "all"].sort_values(
        by="attenuation_pct", ascending=False, na_position="last", kind="mergesort"
    )
    rank_map = {m: idx + 1 for idx, m in enumerate(all_med["mediator"].tolist())}
    med_df["rank_attenuation"] = med_df["mediator"].map(rank_map).astype(int)

    subset_order_map = {"all": 0, "R": 1, "L": 2}
    med_df["_sub_ord"] = med_df["subset"].map(subset_order_map)
    med_df = (
        med_df.sort_values(by=["_sub_ord", "rank_attenuation"], kind="mergesort")
        .drop(columns=["_sub_ord"])
        .reset_index(drop=True)
    )
    # Place rank_attenuation first for readability
    ordered_cols = ["rank_attenuation"] + [c for c in med_df.columns if c != "rank_attenuation"]
    med_df = med_df[ordered_cols]

    all_med_ranked = med_df[med_df["subset"] == "all"].reset_index(drop=True)
    max_id_err = float(all_med_ranked["mediation_identity_err"].max())
    max_adj_orth = float(all_med_ranked["adj_max_orth_err"].max())
    add_bool_check(
        "mediation_algebraic_identity_c_minus_cprime_eq_ab",
        f"max_err={max_id_err:.2e}",
        np.isfinite(max_id_err) and max_id_err < 1e-8,
    )
    add_bool_check(
        "adjusted_ols_orthogonality_all_mediators",
        f"max|X0'e|={max_adj_orth:.2e}",
        np.isfinite(max_adj_orth) and max_adj_orth < 1e-7,
    )

    top3_df = all_med_ranked.head(3).copy()
    top3_keys = top3_df["mediator"].tolist()
    spec_by_key = {spec["key"]: spec for spec in MEDIATOR_SPECS}

    # ---------------- 6. Item 3: Split-half (seed=14) for Top 1 (+ Top 2-3 companion) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_bool_check(
        "split_half_sizes_seed14",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict[str, object]] = []
    for rk_idx, mkey in enumerate(top3_keys, start=1):
        spec = spec_by_key[mkey]
        scope = "top1_primary" if rk_idx == 1 else "top2_3_companion"
        for half_name, sess_arr in split_groups:
            res_h = evaluate_mediator_between(ath.loc[sess_arr], spec, half_name)
            split_rows.append(
                dict(
                    scope=scope,
                    rank_full_sample=rk_idx,
                    split_seed=SPLIT_SEED,
                    half=half_name,
                    mediator=res_h["mediator"],
                    label=res_h["label"],
                    n_pitchers=res_h["n_pitchers"],
                    r_with_mer=res_h["r_with_mer"],
                    r_with_mer_ci_lo=res_h["r_with_mer_ci_lo"],
                    r_with_mer_ci_hi=res_h["r_with_mer_ci_hi"],
                    r_with_varus_resid=res_h["r_with_varus_resid"],
                    r_with_varus_resid_ci_lo=res_h["r_with_varus_resid_ci_lo"],
                    r_with_varus_resid_ci_hi=res_h["r_with_varus_resid_ci_hi"],
                    b_mer_before=res_h["b_mer_before"],
                    b_mer_before_ci_lo=res_h["b_mer_before_ci_lo"],
                    b_mer_before_ci_hi=res_h["b_mer_before_ci_hi"],
                    b_mer_after=res_h["b_mer_after"],
                    b_mer_after_ci_lo=res_h["b_mer_after_ci_lo"],
                    b_mer_after_ci_hi=res_h["b_mer_after_ci_hi"],
                    attenuation_pct=res_h["attenuation_pct"],
                    attenuation_ci_lo=res_h["attenuation_ci_lo"],
                    attenuation_ci_hi=res_h["attenuation_ci_hi"],
                    attenuation_boot_valid_n=res_h["attenuation_boot_valid_n"],
                    r2_before=res_h["r2_before"],
                    r2_after=res_h["r2_after"],
                )
            )
    split_df = pd.DataFrame(split_rows)

    # ---------------- 7. Save 4 CSVs ----------------
    checks_df = pd.DataFrame(checks)
    ath.reset_index().to_csv(OUT_DIR / "pitcher_means.csv", index=False, encoding="utf-8-sig")
    med_df.to_csv(
        OUT_DIR / "mediation_between_pitchers.csv", index=False, encoding="utf-8-sig"
    )
    split_df.to_csv(
        OUT_DIR / "split_half_attenuation.csv", index=False, encoding="utf-8-sig"
    )
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Concise stdout (Top 3 attenuation + Top 1 split-half only) ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    lag_med_pitch = float(df["varus_to_mer_lag_ms"].median())
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"forearm/hand speed: SKIPPED"
    )
    print(
        f"Validate: varus_peak ({varus_sig_col}) vs POI r={r_vp_all:.6f} | "
        f"MER vs POI r={r_mer_all:.6f} | 6 angles@FP vs POI min_r={min_angle_r:.6f} | "
        f"vp->ang max_snap={max_vp_ang_ms:.4f} ms | varus->MER lag med={lag_med_pitch:+.2f} ms"
    )

    b_base_mer = base_fit["coefs"][MER_COL]
    print(
        f"Baseline (n={base_fit['n_pitchers']}): varus ~ MER + speed + height + mass -> "
        f"b_MER={b_base_mer['beta']:+.4f} [{b_base_mer['ci_lo']:+.4f}, {b_base_mer['ci_hi']:+.4f}] Nm/deg, "
        f"partial_r={pr_base:+.4f} [{pr_base_lo:+.4f}, {pr_base_hi:+.4f}] (p={pr_base_p:.2e}), "
        f"R2={base_fit['r2']:.4f}"
    )
    print(f"Top 3 mediators by attenuation (screened {len(MEDIATOR_SPECS)}):")
    for _, rrow in top3_df.iterrows():
        print(
            f"  #{int(rrow['rank_attenuation'])} {rrow['mediator']:22s} | "
            f"r_MER={rrow['r_with_mer']:+.3f} [{rrow['r_with_mer_ci_lo']:+.3f},{rrow['r_with_mer_ci_hi']:+.3f}] | "
            f"r_vres={rrow['r_with_varus_resid']:+.3f} [{rrow['r_with_varus_resid_ci_lo']:+.3f},{rrow['r_with_varus_resid_ci_hi']:+.3f}] | "
            f"b_MER: {rrow['b_mer_before']:+.3f}->{rrow['b_mer_after']:+.3f} Nm/deg | "
            f"atten={rrow['attenuation_pct']:+.1f}% [{rrow['attenuation_ci_lo']:+.1f}%, {rrow['attenuation_ci_hi']:+.1f}%] | "
            f"{rrow['label']}"
        )

    top1_key = top3_keys[0]
    h1 = split_df[(split_df["scope"] == "top1_primary") & (split_df["half"] == "half_1")].iloc[0]
    h2 = split_df[(split_df["scope"] == "top1_primary") & (split_df["half"] == "half_2")].iloc[0]
    print(
        f"SplitHalf(seed={SPLIT_SEED}) Top 1 ({top1_key}): "
        f"H1(n={int(h1['n_pitchers'])}) b_MER {h1['b_mer_before']:+.3f}->{h1['b_mer_after']:+.3f}, "
        f"atten={h1['attenuation_pct']:+.1f}% [{h1['attenuation_ci_lo']:+.1f}%, {h1['attenuation_ci_hi']:+.1f}%] | "
        f"H2(n={int(h2['n_pitchers'])}) b_MER {h2['b_mer_before']:+.3f}->{h2['b_mer_after']:+.3f}, "
        f"atten={h2['attenuation_pct']:+.1f}% [{h2['attenuation_ci_lo']:+.1f}%, {h2['attenuation_ci_hi']:+.1f}%]"
    )
    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
