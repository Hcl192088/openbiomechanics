"""Analyze Q8 (FP->mid(FP,MER) glove-shoulder +x velocity vs speed) and Q10 (FP->MER glove-hand relative path length vs peak hand speed).

Implements Questions 8 and 10 EXACTLY as pre-stated in:
  baseball_pitching/結論/細節/完全理解投球動作的缺口地圖.md
  section "2026-12-09 晚間重排：下一輪十題"

Pre-stated definitions (no substitutions if required columns are missing):
  - Shared conventions:
      * Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
      * Pitch speed is `poi_metrics.csv:pitch_speed_mph`.
      * Pitcher ID `session` = prefix of `session_pitch` before '_' (validated vs POI).
      * Native 360 Hz time in `landmarks.csv`; linear interpolation at window endpoints.
      * Landmarks are NOT mirrored for left-handers (`p_throws == "L"`): lab +x is toward
        home plate and +z is up for all pitches (validated per handedness; y-axis handedness
        validated at `BR_time` against `M = diag(1, -1, 1)`).
  - Question 8 (primary: within-pitcher W; secondary: between-pitcher B):
      * Endpoint: time midpoint of FP->MER, `t_mid = 0.5 * (fp_poi_time + MER_time)`.
      * Predictor: `(glove_shoulder_jc_x(t_mid) - glove_shoulder_jc_x(fp_poi_time)) / (t_mid - fp_poi_time)`
        (+x toward home plate, m/s; linear interpolation at endpoints on native 360 Hz time).
      * Target: `pitch_speed_mph` (mph).
      * Controls:
          1. Same-window forward velocity of thorax midpoint
             `0.5 * (thorax_prox_x + thorax_dist_x)` from `fp_poi_time` to `t_mid` (+x toward home, m/s).
          2. FP->MER duration `(MER_time - fp_poi_time) * 1000` (ms).
  - Question 10 (primary: between-pitcher B; secondary: within-pitcher W):
      * Vector: `v(t) = glove_hand_jc_{x,y,z}(t) - glove_wrist_jc_{x,y,z}(t)` in R^3.
        (3D Euclidean step norms are strictly invariant under `M = diag(1, -1, 1)`.)
      * Predictor: cumulative sum over FP->MER (`fp_poi_time` to `MER_time`, native 360 Hz with
        linearly interpolated endpoints) of adjacent-sample 3D displacement lengths
        `sum_k ||v(t_{k+1}) - v(t_k)||_2` (m).
      * Target: existing peak hand speed `pitching_batch_glove_outputs/per_pitch.csv:peak_hand_m_s` (m/s).
      * Controls:
          1. FP->MER duration `(MER_time - fp_poi_time) * 1000` (ms).
          2. Release glove-shoulder abduction from original split-half model
             `pitching_batch_bj_outputs/q209_br_glove_shoulder_abduction_speed_pitches.csv:br_glove_abd_deg`
             (Abduction (+)/Adduction (-), deg).
      * Feasibility guard: if any required landmark column (e.g. `glove_hand_jc_{x,y,z}`) or
        required upstream CSV column is absent, record `SKIP` in `checks.csv`, print the exact
        reason, and skip Q10 without substitution.

Statistical standard:
  - Between pitchers: pitcher means (`groupby("session").mean()`), pitcher bootstrap
    (N = 2000, seed = 0).
  - Within pitcher: pitcher-centred (`x - session_mean`), pitcher-cluster bootstrap
    (N = 2000, seed = 0).
  - Split-half: `sorted(sessions)` shuffled with `np.random.default_rng(31)`, equal halves,
    r + 95% CI per half (within for all feasible questions; also between for Q10 if feasible).

Outputs (4 CSVs) in:
  baseball_pitching/code/py/glove_shoulder_drift_glove_path_outputs/
    1. checks.csv
    2. per_pitch_metrics.csv
    3. models_and_correlations.csv
    4. split_half_within.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_lead_foot_drop_and_release_shoulder import (
    BOOT_SEED,
    DATA_DIR,
    DT_STEP_TOL_S,
    MARKER_HZ,
    N_BOOT,
    SNAP_MAX_TOL_MS,
    SPEED_COL,
    between_ols_beta_per_sd_ci,
    between_pitcher_joint_ols_ci,
    compute_vifs,
    count_varying_pitchers,
    mirror_point_rh,
    near,
    partial_r,
    pearson_r,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_partial_r_multi,
    safe_within_pitcher_r,
    within_ols_beta_per_sd_ci,
    within_pitcher_joint_ols_ci,
)

OUT_DIR = HERE / "glove_shoulder_drift_glove_path_outputs"
SPLIT_SEED = 31
ENDPOINT_BOUND_TOL_S = 1.5e-4  # Matches public event rounding tolerance (0.15 ms)

PEAK_HAND_CSV = HERE / "pitching_batch_glove_outputs" / "per_pitch.csv"
GLOVE_ABD_CSV = (
    HERE / "pitching_batch_bj_outputs" / "q209_br_glove_shoulder_abduction_speed_pitches.csv"
)

# Column identifiers
FP_MER_MS_COL = "fp_mer_ms"

Q8_X_COL = "q8_gsh_vx_m_s"
Q8_C1_COL = "q8_thorax_mid_vx_m_s"
Q8_C2_COL = FP_MER_MS_COL

Q10_X_COL = "q10_glove_hand_rel_path_m"
Q10_Y_COL = "peak_hand_m_s"
Q10_C1_COL = FP_MER_MS_COL
Q10_C2_COL = "br_glove_abd_deg"
Q10_CHORD_COL = "q10_glove_hand_rel_chord_m"
Q10_SEG_LEN_COL = "q10_glove_hand_seg_len_med_m"

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    FP_MER_MS_COL: "FP to MER Duration (Longer (+), ms)",
    Q8_X_COL: (
        "Glove Shoulder X Mean Velocity from FP to Midpoint(FP, MER) "
        "(Toward Home (+)/Away (-), m/s)"
    ),
    Q8_C1_COL: (
        "Thorax Midpoint (Prox/Dist Avg) X Mean Velocity from FP to Midpoint(FP, MER) "
        "(Toward Home (+)/Away (-), m/s)"
    ),
    Q10_Y_COL: "Peak Throwing Hand 3D Speed (Faster (+), m/s)",
    Q10_X_COL: (
        "Glove Hand Relative to Glove Wrist 3D Path Length over FP to MER "
        "(Longer Path (+), m)"
    ),
    Q10_C2_COL: (
        "Glove Shoulder Angle Y at BR (Abduction (+)/Adduction (-), deg)"
    ),
    Q10_CHORD_COL: (
        "Glove Hand Relative to Glove Wrist 3D Net Chord Length over FP to MER (m)"
    ),
    Q10_SEG_LEN_COL: (
        "Median Distance ||glove_hand_jc - glove_wrist_jc|| over FP to MER (m)"
    ),
}

Q8_COEF_UNITS: dict[str, str] = {
    Q8_X_COL: "mph per (m/s)",
    Q8_C1_COL: "mph per (m/s)",
    Q8_C2_COL: "mph per ms",
}

Q10_COEF_UNITS: dict[str, str] = {
    Q10_X_COL: "(m/s) per m",
    Q10_C1_COL: "(m/s) per ms",
    Q10_C2_COL: "(m/s) per deg",
}

MODEL_ROW_COLS: list[str] = [
    "question",
    "level",
    "is_primary_level",
    "analysis_type",
    "is_focal_predictor",
    "target",
    "target_label",
    "predictor",
    "predictor_label",
    "control_cols",
    "units",
    "n_pitches",
    "n_pitchers",
    "n_pitchers_ge2",
    "n_pitchers_varying_x",
    "r",
    "r_ci_lo",
    "r_ci_hi",
    "p_value",
    "beta",
    "beta_ci_lo",
    "beta_ci_hi",
    "beta_se",
    "beta_p",
    "beta_per_sd",
    "beta_per_sd_ci_lo",
    "beta_per_sd_ci_hi",
    "beta_std",
    "predictor_sd",
    "target_sd",
    "vif",
    "model_r2",
    "model_adj_r2",
    "max_orth_err",
]

SPLIT_ROW_COLS: list[str] = [
    "question",
    "sample",
    "split_seed",
    "level",
    "stat_type",
    "target",
    "predictor",
    "predictor_label",
    "control_cols",
    "units",
    "n_pitches",
    "n_pitchers",
    "n_pitchers_ge2",
    "n_pitchers_varying_x",
    "r",
    "ci_lo",
    "ci_hi",
    "beta",
    "beta_ci_lo",
    "beta_ci_hi",
    "beta_per_sd",
    "beta_per_sd_ci_lo",
    "beta_per_sd_ci_hi",
]


def _fmt(val: object, spec: str = "+.3f") -> str:
    """Format finite float safely without raising on NaN/None."""
    if val is None:
        return "nan"
    fval = float(val)
    if not np.isfinite(fval):
        return "nan"
    return format(fval, spec)


def _window_bracket_indices(t: np.ndarray, t_start: float, t_end: float) -> tuple[int, int]:
    """Return inclusive native frame indices bracketing [t_start, t_end]."""
    i_lo = max(0, int(np.searchsorted(t, t_start, side="right")) - 1)
    i_hi = min(len(t) - 1, int(np.searchsorted(t, t_end, side="left")))
    return i_lo, i_hi


def run_question_analysis(
    question_id: str,
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    control_cols: list[str],
    primary_level: str,
    coef_units: dict[str, str],
    split_groups: list[tuple[str, np.ndarray]],
    include_between_split: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Run full within/between correlations + joint OLS and split-half (seed=31) for one question."""
    if primary_level not in {"within", "between"}:
        raise ValueError(f"Unsupported primary_level: {primary_level}")

    xcols = [xcol] + list(control_cols)
    req_cols = [ycol] + xcols
    valid_df = df.dropna(subset=req_cols + ["session"]).copy()
    ctrl_str = ",".join(control_cols)
    ath = valid_df.groupby("session", sort=True)[req_cols].mean()

    model_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []

    # -------- 1. Within-pitcher raw r, partial r, and joint OLS --------
    r_w_raw, lo_w_raw, hi_w_raw, n_ge2_w_raw, n_var_w_raw = safe_within_pitcher_r(
        valid_df, xcol, ycol
    )
    r_w_part, lo_w_part, hi_w_part, n_ge2_w_part, n_var_w_part = (
        safe_within_pitcher_partial_r_multi(valid_df, xcol, ycol, control_cols)
    )
    n_pitches_w = int(len(valid_df))
    n_pitchers_w = int(valid_df["session"].nunique())

    for stat_type, ctrls, rv, lov, hiv, nge2, nvar in [
        ("partial_r", ctrl_str, r_w_part, lo_w_part, hi_w_part, n_ge2_w_part, n_var_w_part),
        ("pearson_r", "", r_w_raw, lo_w_raw, hi_w_raw, n_ge2_w_raw, n_var_w_raw),
    ]:
        model_rows.append(
            dict(
                question=question_id,
                level="within",
                is_primary_level=(primary_level == "within"),
                analysis_type=stat_type,
                is_focal_predictor=True,
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=xcol,
                predictor_label=METRIC_LABELS.get(xcol, xcol),
                control_cols=ctrls,
                units="r",
                n_pitches=n_pitches_w,
                n_pitchers=n_pitchers_w,
                n_pitchers_ge2=nge2,
                n_pitchers_varying_x=nvar,
                r=rv,
                r_ci_lo=lov,
                r_ci_hi=hiv,
                p_value=np.nan,
                beta=np.nan,
                beta_ci_lo=np.nan,
                beta_ci_hi=np.nan,
                beta_se=np.nan,
                beta_p=np.nan,
                beta_per_sd=np.nan,
                beta_per_sd_ci_lo=np.nan,
                beta_per_sd_ci_hi=np.nan,
                beta_std=np.nan,
                predictor_sd=np.nan,
                target_sd=np.nan,
                vif=np.nan,
                model_r2=np.nan,
                model_adj_r2=np.nan,
                max_orth_err=np.nan,
            )
        )

    w_ols = within_pitcher_joint_ols_ci(valid_df, ycol, xcols)
    w_bsd = within_ols_beta_per_sd_ci(valid_df, ycol, xcols)
    Xc_w = np.column_stack(
        [
            (valid_df[c] - valid_df.groupby("session")[c].transform("mean")).to_numpy(dtype=float)
            for c in xcols
        ]
    )
    vifs_w = compute_vifs(Xc_w) if len(valid_df) > len(xcols) else np.full(len(xcols), np.nan)
    for j, col in enumerate(xcols):
        cinfo = w_ols["coefs"][col]
        sinfo = w_bsd[col]
        model_rows.append(
            dict(
                question=question_id,
                level="within",
                is_primary_level=(primary_level == "within"),
                analysis_type="joint_ols",
                is_focal_predictor=(col == xcol),
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=col,
                predictor_label=METRIC_LABELS.get(col, col),
                control_cols=ctrl_str,
                units=coef_units.get(col, ""),
                n_pitches=int(w_ols["n_pitches"]),
                n_pitchers=int(w_ols["n_pitchers"]),
                n_pitchers_ge2=int(w_ols["n_pitchers_ge2"]),
                n_pitchers_varying_x=int(count_varying_pitchers(valid_df, col)),
                r=np.nan,
                r_ci_lo=np.nan,
                r_ci_hi=np.nan,
                p_value=np.nan,
                beta=float(cinfo["beta"]),
                beta_ci_lo=float(cinfo["ci_lo"]),
                beta_ci_hi=float(cinfo["ci_hi"]),
                beta_se=float(cinfo["se"]),
                beta_p=float(cinfo["p_value"]),
                beta_per_sd=float(sinfo["beta_per_sd"]),
                beta_per_sd_ci_lo=float(sinfo["ci_lo"]),
                beta_per_sd_ci_hi=float(sinfo["ci_hi"]),
                beta_std=float(sinfo["beta_std"]),
                predictor_sd=float(sinfo["sd_x"]),
                target_sd=float(sinfo["sd_y"]),
                vif=float(vifs_w[j]) if len(vifs_w) > j else np.nan,
                model_r2=float(w_ols["r2"]),
                model_adj_r2=np.nan,
                max_orth_err=float(w_ols["max_orth_err"]),
            )
        )

    # -------- 2. Between-pitcher raw r, partial r, and joint OLS --------
    x_b = ath[xcol].to_numpy(dtype=float)
    y_b = ath[ycol].to_numpy(dtype=float)
    z_b = np.column_stack([ath[c].to_numpy(dtype=float) for c in control_cols])
    r_b_raw, lo_b_raw, hi_b_raw, pv_b_raw = safe_boot_r_ci(x_b, y_b, None)
    r_b_part, lo_b_part, hi_b_part, pv_b_part = safe_boot_r_ci(x_b, y_b, z_b)
    n_pitchers_b = int(len(ath))

    for stat_type, ctrls, rv, lov, hiv, pv in [
        ("partial_r", ctrl_str, r_b_part, lo_b_part, hi_b_part, pv_b_part),
        ("pearson_r", "", r_b_raw, lo_b_raw, hi_b_raw, pv_b_raw),
    ]:
        model_rows.append(
            dict(
                question=question_id,
                level="between",
                is_primary_level=(primary_level == "between"),
                analysis_type=stat_type,
                is_focal_predictor=True,
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=xcol,
                predictor_label=METRIC_LABELS.get(xcol, xcol),
                control_cols=ctrls,
                units="r",
                n_pitches=n_pitches_w,
                n_pitchers=n_pitchers_b,
                n_pitchers_ge2=np.nan,
                n_pitchers_varying_x=np.nan,
                r=float(rv),
                r_ci_lo=float(lov),
                r_ci_hi=float(hiv),
                p_value=float(pv),
                beta=np.nan,
                beta_ci_lo=np.nan,
                beta_ci_hi=np.nan,
                beta_se=np.nan,
                beta_p=np.nan,
                beta_per_sd=np.nan,
                beta_per_sd_ci_lo=np.nan,
                beta_per_sd_ci_hi=np.nan,
                beta_std=np.nan,
                predictor_sd=np.nan,
                target_sd=np.nan,
                vif=np.nan,
                model_r2=np.nan,
                model_adj_r2=np.nan,
                max_orth_err=np.nan,
            )
        )

    b_ols = between_pitcher_joint_ols_ci(ath, ycol, xcols)
    b_bsd = between_ols_beta_per_sd_ci(ath, ycol, xcols)
    X_b = np.column_stack([ath[c].to_numpy(dtype=float) for c in xcols])
    vifs_b = compute_vifs(X_b) if len(ath) > len(xcols) else np.full(len(xcols), np.nan)
    for j, col in enumerate(xcols):
        cinfo = b_ols["coefs"][col]
        sinfo = b_bsd[col]
        model_rows.append(
            dict(
                question=question_id,
                level="between",
                is_primary_level=(primary_level == "between"),
                analysis_type="joint_ols",
                is_focal_predictor=(col == xcol),
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=col,
                predictor_label=METRIC_LABELS.get(col, col),
                control_cols=ctrl_str,
                units=coef_units.get(col, ""),
                n_pitches=n_pitches_w,
                n_pitchers=int(b_ols["n_pitchers"]),
                n_pitchers_ge2=np.nan,
                n_pitchers_varying_x=np.nan,
                r=np.nan,
                r_ci_lo=np.nan,
                r_ci_hi=np.nan,
                p_value=np.nan,
                beta=float(cinfo["beta"]),
                beta_ci_lo=float(cinfo["ci_lo"]),
                beta_ci_hi=float(cinfo["ci_hi"]),
                beta_se=float(cinfo["se"]),
                beta_p=float(cinfo["p_value"]),
                beta_per_sd=float(sinfo["beta_per_sd"]),
                beta_per_sd_ci_lo=float(sinfo["ci_lo"]),
                beta_per_sd_ci_hi=float(sinfo["ci_hi"]),
                beta_std=float(sinfo["beta_std"]),
                predictor_sd=float(sinfo["sd_x"]),
                target_sd=float(sinfo["sd_y"]),
                vif=float(vifs_b[j]) if len(vifs_b) > j else np.nan,
                model_r2=float(b_ols["r2"]),
                model_adj_r2=float(b_ols["adj_r2"]),
                max_orth_err=float(b_ols["max_orth_err"]),
            )
        )

    # -------- 3. Split-half (seed = 31): within (and optionally between) --------
    split_within_summary: dict[str, dict[str, float]] = {}
    split_between_summary: dict[str, dict[str, float]] = {}

    for sample_name, sess_arr in split_groups:
        sub_df = valid_df[valid_df["session"].isin(sess_arr)]
        n_sub_pitches = int(len(sub_df))
        n_sub_pitchers = int(sub_df["session"].nunique())

        sr_part, slo_part, shi_part, snge2_part, snvar_part = (
            safe_within_pitcher_partial_r_multi(sub_df, xcol, ycol, control_cols)
        )
        sr_raw, slo_raw, shi_raw, snge2_raw, snvar_raw = safe_within_pitcher_r(
            sub_df, xcol, ycol
        )
        sub_ols = within_pitcher_joint_ols_ci(sub_df, ycol, xcols)
        sub_bsd = within_ols_beta_per_sd_ci(sub_df, ycol, xcols)
        fc = sub_ols["coefs"][xcol]
        fs = sub_bsd[xcol]

        split_within_summary[sample_name] = dict(
            partial_r=sr_part,
            partial_lo=slo_part,
            partial_hi=shi_part,
            raw_r=sr_raw,
            raw_lo=slo_raw,
            raw_hi=shi_raw,
            beta=float(fc["beta"]),
            beta_lo=float(fc["ci_lo"]),
            beta_hi=float(fc["ci_hi"]),
            beta_per_sd=float(fs["beta_per_sd"]),
            beta_per_sd_lo=float(fs["ci_lo"]),
            beta_per_sd_hi=float(fs["ci_hi"]),
        )

        for stat_type, ctrls, rv, lov, hiv, bv, blo, bhi, bsdv, bsdlo, bsdhi, nge2, nvar in [
            (
                "partial_r",
                ctrl_str,
                sr_part,
                slo_part,
                shi_part,
                float(fc["beta"]),
                float(fc["ci_lo"]),
                float(fc["ci_hi"]),
                float(fs["beta_per_sd"]),
                float(fs["ci_lo"]),
                float(fs["ci_hi"]),
                snge2_part,
                snvar_part,
            ),
            (
                "pearson_r",
                "",
                sr_raw,
                slo_raw,
                shi_raw,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                snge2_raw,
                snvar_raw,
            ),
        ]:
            split_rows.append(
                dict(
                    question=question_id,
                    sample=sample_name,
                    split_seed=np.nan if sample_name == "full" else SPLIT_SEED,
                    level="within",
                    stat_type=stat_type,
                    target=ycol,
                    predictor=xcol,
                    predictor_label=METRIC_LABELS.get(xcol, xcol),
                    control_cols=ctrls,
                    units=coef_units.get(xcol, ""),
                    n_pitches=n_sub_pitches,
                    n_pitchers=n_sub_pitchers,
                    n_pitchers_ge2=nge2,
                    n_pitchers_varying_x=nvar,
                    r=rv,
                    ci_lo=lov,
                    ci_hi=hiv,
                    beta=bv,
                    beta_ci_lo=blo,
                    beta_ci_hi=bhi,
                    beta_per_sd=bsdv,
                    beta_per_sd_ci_lo=bsdlo,
                    beta_per_sd_ci_hi=bsdhi,
                )
            )

        if include_between_split:
            sub_ath = sub_df.groupby("session", sort=True)[req_cols].mean()
            xb_s = sub_ath[xcol].to_numpy(dtype=float)
            yb_s = sub_ath[ycol].to_numpy(dtype=float)
            zb_s = np.column_stack([sub_ath[c].to_numpy(dtype=float) for c in control_cols])
            br_part, blo_part, bhi_part, _ = safe_boot_r_ci(xb_s, yb_s, zb_s)
            br_raw, blo_raw, bhi_raw, _ = safe_boot_r_ci(xb_s, yb_s, None)
            sub_b_ols = between_pitcher_joint_ols_ci(sub_ath, ycol, xcols)
            sub_b_bsd = between_ols_beta_per_sd_ci(sub_ath, ycol, xcols)
            bfc = sub_b_ols["coefs"][xcol]
            bfs = sub_b_bsd[xcol]

            split_between_summary[sample_name] = dict(
                partial_r=float(br_part),
                partial_lo=float(blo_part),
                partial_hi=float(bhi_part),
                raw_r=float(br_raw),
                raw_lo=float(blo_raw),
                raw_hi=float(bhi_raw),
                beta=float(bfc["beta"]),
                beta_lo=float(bfc["ci_lo"]),
                beta_hi=float(bfc["ci_hi"]),
                beta_per_sd=float(bfs["beta_per_sd"]),
                beta_per_sd_lo=float(bfs["ci_lo"]),
                beta_per_sd_hi=float(bfs["ci_hi"]),
            )

            for stat_type, ctrls, rv, lov, hiv, bv, blo, bhi, bsdv, bsdlo, bsdhi in [
                (
                    "partial_r",
                    ctrl_str,
                    float(br_part),
                    float(blo_part),
                    float(bhi_part),
                    float(bfc["beta"]),
                    float(bfc["ci_lo"]),
                    float(bfc["ci_hi"]),
                    float(bfs["beta_per_sd"]),
                    float(bfs["ci_lo"]),
                    float(bfs["ci_hi"]),
                ),
                (
                    "pearson_r",
                    "",
                    float(br_raw),
                    float(blo_raw),
                    float(bhi_raw),
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ),
            ]:
                split_rows.append(
                    dict(
                        question=question_id,
                        sample=sample_name,
                        split_seed=np.nan if sample_name == "full" else SPLIT_SEED,
                        level="between",
                        stat_type=stat_type,
                        target=ycol,
                        predictor=xcol,
                        predictor_label=METRIC_LABELS.get(xcol, xcol),
                        control_cols=ctrls,
                        units=coef_units.get(xcol, ""),
                        n_pitches=n_sub_pitches,
                        n_pitchers=int(len(sub_ath)),
                        n_pitchers_ge2=np.nan,
                        n_pitchers_varying_x=np.nan,
                        r=rv,
                        ci_lo=lov,
                        ci_hi=hiv,
                        beta=bv,
                        beta_ci_lo=blo,
                        beta_ci_hi=bhi,
                        beta_per_sd=bsdv,
                        beta_per_sd_ci_lo=bsdlo,
                        beta_per_sd_ci_hi=bsdhi,
                    )
                )

    summary_info: dict[str, object] = dict(
        n_pitches=n_pitches_w,
        n_pitchers=n_pitchers_w,
        n_pitchers_ge2=n_ge2_w_part,
        n_pitchers_varying_x=n_var_w_part,
        w_partial_r=r_w_part,
        w_partial_lo=lo_w_part,
        w_partial_hi=hi_w_part,
        w_raw_r=r_w_raw,
        w_raw_lo=lo_w_raw,
        w_raw_hi=hi_w_raw,
        w_beta=float(w_ols["coefs"][xcol]["beta"]),
        w_beta_lo=float(w_ols["coefs"][xcol]["ci_lo"]),
        w_beta_hi=float(w_ols["coefs"][xcol]["ci_hi"]),
        w_beta_per_sd=float(w_bsd[xcol]["beta_per_sd"]),
        w_beta_per_sd_lo=float(w_bsd[xcol]["ci_lo"]),
        w_beta_per_sd_hi=float(w_bsd[xcol]["ci_hi"]),
        b_partial_r=float(r_b_part),
        b_partial_lo=float(lo_b_part),
        b_partial_hi=float(hi_b_part),
        b_raw_r=float(r_b_raw),
        b_raw_lo=float(lo_b_raw),
        b_raw_hi=float(hi_b_raw),
        b_beta=float(b_ols["coefs"][xcol]["beta"]),
        b_beta_lo=float(b_ols["coefs"][xcol]["ci_lo"]),
        b_beta_hi=float(b_ols["coefs"][xcol]["ci_hi"]),
        b_beta_per_sd=float(b_bsd[xcol]["beta_per_sd"]),
        b_beta_per_sd_lo=float(b_bsd[xcol]["ci_lo"]),
        b_beta_per_sd_hi=float(b_bsd[xcol]["ci_hi"]),
        split_within=split_within_summary,
        split_between=split_between_summary,
    )
    return model_rows, split_rows, summary_info


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        print(msg)
        raise SystemExit(msg)

    add_bool_check(
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 31,
    )

    # ---------------- 1. Load POI metrics ----------------
    poi_path = DATA_DIR / "poi" / "poi_metrics.csv"
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(poi_path, usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", f"duplicates={poi_dup}", poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    fp_n_ok = bool((poi["fp_poi_n"].dropna() == 7).all())
    fp_missing = int(poi["fp_poi_time"].isna().sum())
    add_bool_check(
        "fp_poi_time_integrity",
        f"all_range_zero={fp_range_ok}, all_n_eq_7={fp_n_ok}, n_missing={fp_missing}",
        fp_range_ok and fp_n_ok and fp_missing == 0,
    )

    valid_hands = set(poi["p_throws"].dropna().astype(str).unique()).issubset({"R", "L"})
    hand_unique = bool((poi.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check(
        "p_throws_valid_and_unique_per_session",
        f"valid_set={valid_hands}, unique_per_session={hand_unique}",
        valid_hands and hand_unique,
    )

    spd_r = float(poi.loc[poi["p_throws"] == "R", SPEED_COL].median())
    spd_l = float(poi.loc[poi["p_throws"] == "L", SPEED_COL].median())
    add_bool_check(
        "poi_speed_positive_R_L",
        f"speed_med R={spd_r:.2f}/L={spd_l:.2f} mph",
        (spd_r > 50.0) and (spd_l > 50.0),
    )

    if not (poi_dup == 0 and sess_match and fp_range_ok and fp_n_ok and fp_missing == 0 and valid_hands and hand_unique):
        stop_with_checks("STOP: POI integrity or handedness check failed.")

    poi_pids = set(poi["session_pitch"])

    # ---------------- 2. Inspect landmarks.csv & upstream CSV feasibility ----------------
    lm_path = DATA_DIR / "full_sig" / "landmarks.csv"
    if not lm_path.exists():
        stop_with_checks(f"STOP: missing file {lm_path}")

    lm_header = list(pd.read_csv(lm_path, nrows=0).columns)
    core_lm_cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"]
    hand_lm_cols = ["shoulder_jc_y", "glove_shoulder_jc_y"]
    q8_lm_cols = ["glove_shoulder_jc_x", "thorax_prox_x", "thorax_dist_x"]
    q10_lm_cols = [
        "glove_hand_jc_x",
        "glove_hand_jc_y",
        "glove_hand_jc_z",
        "glove_wrist_jc_x",
        "glove_wrist_jc_y",
        "glove_wrist_jc_z",
    ]

    missing_core = [c for c in core_lm_cols if c not in lm_header]
    if missing_core:
        stop_with_checks(f"STOP: missing core columns in landmarks.csv: {missing_core}")

    missing_hand = [c for c in hand_lm_cols if c not in lm_header]
    missing_q8_lm = [c for c in q8_lm_cols if c not in lm_header]
    missing_q10_lm = [c for c in q10_lm_cols if c not in lm_header]

    q8_feasible = len(missing_q8_lm) == 0
    q8_skip_reason = "" if q8_feasible else f"missing landmarks.csv columns {missing_q8_lm}"
    add_check(
        "q8_landmarks_columns_present",
        "all present" if q8_feasible else f"MISSING: {missing_q8_lm}",
        "PASS" if q8_feasible else "SKIP",
    )

    q10_reasons: list[str] = []
    if missing_q10_lm:
        q10_reasons.append(f"missing landmarks.csv columns {missing_q10_lm}")
    add_check(
        "q10_landmarks_columns_present",
        "all present" if not missing_q10_lm else f"MISSING: {missing_q10_lm}",
        "PASS" if not missing_q10_lm else "SKIP",
    )

    peak_hand_ok = False
    if PEAK_HAND_CSV.exists():
        ph_header = list(pd.read_csv(PEAK_HAND_CSV, nrows=0).columns)
        missing_ph = [c for c in ["session_pitch", Q10_Y_COL] if c not in ph_header]
        peak_hand_ok = len(missing_ph) == 0
        if not peak_hand_ok:
            q10_reasons.append(f"missing columns {missing_ph} in {PEAK_HAND_CSV.name}")
        add_check(
            "q10_peak_hand_csv_present",
            "present" if peak_hand_ok else f"MISSING cols {missing_ph}",
            "PASS" if peak_hand_ok else "SKIP",
        )
    else:
        q10_reasons.append(f"missing file {PEAK_HAND_CSV}")
        add_check("q10_peak_hand_csv_present", f"MISSING file {PEAK_HAND_CSV}", "SKIP")

    glove_abd_ok = False
    if GLOVE_ABD_CSV.exists():
        ga_header = list(pd.read_csv(GLOVE_ABD_CSV, nrows=0).columns)
        missing_ga = [c for c in ["session_pitch", Q10_C2_COL] if c not in ga_header]
        glove_abd_ok = len(missing_ga) == 0
        if not glove_abd_ok:
            q10_reasons.append(f"missing columns {missing_ga} in {GLOVE_ABD_CSV.name}")
        add_check(
            "q10_br_glove_abd_csv_present",
            "present" if glove_abd_ok else f"MISSING cols {missing_ga}",
            "PASS" if glove_abd_ok else "SKIP",
        )
    else:
        q10_reasons.append(f"missing file {GLOVE_ABD_CSV}")
        add_check("q10_br_glove_abd_csv_present", f"MISSING file {GLOVE_ABD_CSV}", "SKIP")

    q10_feasible = len(q10_reasons) == 0
    q10_skip_reason = "; ".join(q10_reasons)

    add_bool_check(
        "handedness_check_columns_present",
        "all present" if not missing_hand else f"MISSING: {missing_hand}",
        len(missing_hand) == 0,
    )

    use_lm_cols = list(
        dict.fromkeys(
            core_lm_cols
            + [c for c in hand_lm_cols if c in lm_header]
            + ([c for c in q8_lm_cols if c in lm_header] if q8_feasible else [])
            + ([c for c in q10_lm_cols if c in lm_header] if q10_feasible else [])
        )
    )
    lm = pd.read_csv(lm_path, usecols=lambda c: c in use_lm_cols)
    lm["session_pitch"] = lm["session_pitch"].astype(str)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    lm_match_poi = set(lm_grp.keys()) == poi_pids
    add_bool_check(
        "landmarks_session_pitch_matches_poi",
        f"{len(lm_grp)} vs {len(poi_pids)}",
        lm_match_poi,
    )
    if not lm_match_poi:
        stop_with_checks("STOP: session_pitch mismatch between POI and landmarks.csv.")

    # ---------------- 3. Per-pitch extraction & alignment/handedness checks ----------------
    fp_mismatch = 0
    fp_after_mer = 0
    mer_after_br = 0
    time_non_mono = 0
    raw_hand_br_mismatch = 0
    mirrored_hand_br_mismatch = 0

    fp_snaps_ms: list[float] = []
    mer_snaps_ms: list[float] = []
    br_snaps_ms: list[float] = []
    pitch_med_dts: list[float] = []

    q8_bad_window = 0
    q8_max_step_err_s = 0.0
    q8_lin_errs: list[float] = []
    q8_nearest_vx: list[float] = []
    q8_interp_vx: list[float] = []

    q10_bad_window = 0
    q10_max_step_err_s = 0.0
    q10_mirror_errs: list[float] = []
    q10_tri_violations = 0

    expected_step_s = 1.0 / MARKER_HZ
    rows: list[dict[str, object]] = []

    for row in poi[["session_pitch", "p_throws", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        throws = str(row.p_throws)
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan

        g = lm_grp[sp]
        t_lm = g["time"].to_numpy(dtype=float)
        if len(t_lm) < 2 or not np.all(np.diff(t_lm) > 0.0):
            time_non_mono += 1
        if len(t_lm) >= 2:
            pitch_med_dts.append(float(np.median(np.diff(t_lm))))

        fp_lm = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_lm = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_lm = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_lm) and abs(fp_poi_val - fp_lm) > 1e-4:
            fp_mismatch += 1
        if not (np.isfinite(fp_poi_val) and np.isfinite(mer_lm) and fp_poi_val < mer_lm):
            fp_after_mer += 1
        if not (np.isfinite(mer_lm) and np.isfinite(br_lm) and mer_lm < br_lm):
            mer_after_br += 1

        rec: dict[str, object] = dict(
            session_pitch=sp,
            MER_time=mer_lm,
            BR_time=br_lm,
            lm_fp_snap_ms=np.nan,
            lm_mer_snap_ms=np.nan,
            lm_br_snap_ms=np.nan,
            fp_mer_ms=(mer_lm - fp_poi_val) * 1000.0
            if (np.isfinite(fp_poi_val) and np.isfinite(mer_lm))
            else np.nan,
            q8_valid=False,
            q8_t_mid_s=np.nan,
            q8_half_dt_ms=np.nan,
            q8_gsh_vx_m_s=np.nan,
            q8_thorax_mid_vx_m_s=np.nan,
            q10_valid=False,
            q10_n_steps=np.nan,
            q10_glove_hand_rel_path_m=np.nan,
            q10_glove_hand_rel_chord_m=np.nan,
            q10_glove_hand_seg_len_med_m=np.nan,
        )

        i_fp = near(t_lm, fp_poi_val) if (len(t_lm) > 0 and np.isfinite(fp_poi_val)) else -1
        i_mer = near(t_lm, mer_lm) if (len(t_lm) > 0 and np.isfinite(mer_lm)) else -1
        i_br = near(t_lm, br_lm) if (len(t_lm) > 0 and np.isfinite(br_lm)) else -1

        if i_fp >= 0:
            fp_snap = abs(float(t_lm[i_fp]) - fp_poi_val) * 1000.0
            fp_snaps_ms.append(fp_snap)
            rec["lm_fp_snap_ms"] = fp_snap

        if i_mer >= 0:
            mer_snap = abs(float(t_lm[i_mer]) - mer_lm) * 1000.0
            mer_snaps_ms.append(mer_snap)
            rec["lm_mer_snap_ms"] = mer_snap

        if i_br >= 0:
            br_snap = abs(float(t_lm[i_br]) - br_lm) * 1000.0
            br_snaps_ms.append(br_snap)
            rec["lm_br_snap_ms"] = br_snap

            # Handedness sanity check on unmirrored landmarks at BR_time (y-axis)
            if not missing_hand:
                sh_y = float(g["shoulder_jc_y"].iloc[i_br])
                gsh_y = float(g["glove_shoulder_jc_y"].iloc[i_br])
                dy_raw = sh_y - gsh_y
                expected_sign = -1.0 if throws == "R" else 1.0
                if not np.isfinite(dy_raw) or np.sign(dy_raw) != expected_sign:
                    raw_hand_br_mismatch += 1
                sh_rh = mirror_point_rh(np.array([0.0, sh_y, 0.0]), throws)
                gsh_rh = mirror_point_rh(np.array([0.0, gsh_y, 0.0]), throws)
                if not (sh_rh[1] < gsh_rh[1]):
                    mirrored_hand_br_mismatch += 1

        in_bounds_fp_mer = (
            len(t_lm) >= 2
            and np.isfinite(fp_poi_val)
            and np.isfinite(mer_lm)
            and (t_lm[0] - ENDPOINT_BOUND_TOL_S <= fp_poi_val < mer_lm <= t_lm[-1] + ENDPOINT_BOUND_TOL_S)
        )

        # ---- Question 8: FP -> midpoint(FP, MER) glove_shoulder_jc_x & thorax midpoint +x velocity ----
        if q8_feasible:
            if in_bounds_fp_mer:
                t_mid = 0.5 * (fp_poi_val + mer_lm)
                dt_half = t_mid - fp_poi_val
                i_lo, i_hi = _window_bracket_indices(t_lm, fp_poi_val, t_mid)
                steps = np.diff(t_lm[i_lo : i_hi + 1]) if i_hi > i_lo else np.array([], dtype=float)
                step_err = (
                    float(np.max(np.abs(steps - expected_step_s))) if len(steps) > 0 else 0.0
                )
                gsh_x = g["glove_shoulder_jc_x"].to_numpy(dtype=float)
                th_p = g["thorax_prox_x"].to_numpy(dtype=float)
                th_d = g["thorax_dist_x"].to_numpy(dtype=float)
                sl = slice(i_lo, i_hi + 1)
                finite_ok = bool(
                    np.all(np.isfinite(gsh_x[sl]))
                    and np.all(np.isfinite(th_p[sl]))
                    and np.all(np.isfinite(th_d[sl]))
                )
                if dt_half > 0.0 and step_err < DT_STEP_TOL_S and finite_ok:
                    q8_max_step_err_s = max(q8_max_step_err_s, step_err)
                    t_sub = t_lm[sl]
                    th_mid_sub = 0.5 * (th_p[sl] + th_d[sl])
                    gsh_fp, gsh_mid = np.interp([fp_poi_val, t_mid], t_sub, gsh_x[sl])
                    th_fp, th_mid = np.interp([fp_poi_val, t_mid], t_sub, th_mid_sub)

                    # Linearity identity check: interp(0.5*(prox+dist)) == 0.5*(interp(prox)+interp(dist))
                    tp_fp, tp_mid = np.interp([fp_poi_val, t_mid], t_sub, th_p[sl])
                    td_fp, td_mid = np.interp([fp_poi_val, t_mid], t_sub, th_d[sl])
                    q8_lin_errs.append(
                        max(
                            abs(th_fp - 0.5 * (tp_fp + td_fp)),
                            abs(th_mid - 0.5 * (tp_mid + td_mid)),
                        )
                    )

                    gsh_vx = float((gsh_mid - gsh_fp) / dt_half)
                    th_vx = float((th_mid - th_fp) / dt_half)
                    rec["q8_valid"] = True
                    rec["q8_t_mid_s"] = t_mid
                    rec["q8_half_dt_ms"] = dt_half * 1000.0
                    rec[Q8_X_COL] = gsh_vx
                    rec[Q8_C1_COL] = th_vx

                    # Diagnostic comparison vs nearest-frame midpoint (not used in models)
                    i_mid_near = near(t_lm, t_mid)
                    if i_fp >= 0 and i_mid_near > i_fp and np.isfinite(gsh_x[i_fp]) and np.isfinite(gsh_x[i_mid_near]):
                        dt_near = float(t_lm[i_mid_near] - t_lm[i_fp])
                        if dt_near > 0.0:
                            q8_interp_vx.append(gsh_vx)
                            q8_nearest_vx.append(float((gsh_x[i_mid_near] - gsh_x[i_fp]) / dt_near))
                else:
                    q8_bad_window += 1
            else:
                q8_bad_window += 1

        # ---- Question 10: FP -> MER 3D path length of (glove_hand_jc - glove_wrist_jc) ----
        if q10_feasible:
            if in_bounds_fp_mer:
                i_lo, i_hi = _window_bracket_indices(t_lm, fp_poi_val, mer_lm)
                steps = np.diff(t_lm[i_lo : i_hi + 1]) if i_hi > i_lo else np.array([], dtype=float)
                step_err = (
                    float(np.max(np.abs(steps - expected_step_s))) if len(steps) > 0 else 0.0
                )
                sl = slice(i_lo, i_hi + 1)
                hand_xyz = g[["glove_hand_jc_x", "glove_hand_jc_y", "glove_hand_jc_z"]].to_numpy(
                    dtype=float
                )[sl]
                wrist_xyz = g[["glove_wrist_jc_x", "glove_wrist_jc_y", "glove_wrist_jc_z"]].to_numpy(
                    dtype=float
                )[sl]
                finite_ok = bool(np.all(np.isfinite(hand_xyz)) and np.all(np.isfinite(wrist_xyz)))
                if step_err < DT_STEP_TOL_S and finite_ok:
                    q10_max_step_err_s = max(q10_max_step_err_s, step_err)
                    t_sub = t_lm[sl]
                    rel_sub = hand_xyz - wrist_xyz
                    inside = (t_sub > fp_poi_val) & (t_sub < mer_lm)
                    t_win = np.r_[fp_poi_val, t_sub[inside], mer_lm]
                    v_win = np.column_stack(
                        [np.interp(t_win, t_sub, rel_sub[:, ax]) for ax in range(3)]
                    )
                    diffs = np.diff(v_win, axis=0)
                    step_norms = np.linalg.norm(diffs, axis=1)
                    path_len = float(np.sum(step_norms))
                    chord_len = float(np.linalg.norm(v_win[-1] - v_win[0]))
                    seg_len_med = float(np.median(np.linalg.norm(v_win, axis=1)))

                    # Mirroring invariance check under M = diag(1, -1, 1)
                    v_win_mir = v_win * np.array([1.0, -1.0, 1.0])
                    path_len_mir = float(np.sum(np.linalg.norm(np.diff(v_win_mir, axis=0), axis=1)))
                    q10_mirror_errs.append(abs(path_len - path_len_mir))
                    if path_len + 1e-12 < chord_len:
                        q10_tri_violations += 1

                    rec["q10_valid"] = True
                    rec["q10_n_steps"] = int(len(step_norms))
                    rec[Q10_X_COL] = path_len
                    rec[Q10_CHORD_COL] = chord_len
                    rec[Q10_SEG_LEN_COL] = seg_len_med
                else:
                    q10_bad_window += 1
            else:
                q10_bad_window += 1

        rows.append(rec)

    df = poi.merge(pd.DataFrame(rows), on="session_pitch", how="left", validate="one_to_one")

    # ---------------- 4. Merge Q10 upstream targets/controls (only if Q10 feasible) ----------------
    df[Q10_Y_COL] = np.nan
    df[Q10_C2_COL] = np.nan

    if q10_feasible:
        ph_use = ["session_pitch", Q10_Y_COL]
        ph_hdr = list(pd.read_csv(PEAK_HAND_CSV, nrows=0).columns)
        for extra in ("session", SPEED_COL):
            if extra in ph_hdr:
                ph_use.append(extra)
        ph_df = pd.read_csv(PEAK_HAND_CSV, usecols=ph_use)
        ph_df["session_pitch"] = ph_df["session_pitch"].astype(str)
        ph_dup = int(ph_df["session_pitch"].duplicated().sum())
        add_bool_check("q10_peak_hand_unique_key", f"rows={len(ph_df)}, dup={ph_dup}", ph_dup == 0)

        ga_use = ["session_pitch", Q10_C2_COL]
        ga_hdr = list(pd.read_csv(GLOVE_ABD_CSV, nrows=0).columns)
        for extra in ("session", SPEED_COL, "fp_poi_time"):
            if extra in ga_hdr:
                ga_use.append(extra)
        ga_df = pd.read_csv(GLOVE_ABD_CSV, usecols=ga_use)
        ga_df["session_pitch"] = ga_df["session_pitch"].astype(str)
        ga_dup = int(ga_df["session_pitch"].duplicated().sum())
        add_bool_check("q10_glove_abd_unique_key", f"rows={len(ga_df)}, dup={ga_dup}", ga_dup == 0)

        if ph_dup > 0 or ga_dup > 0:
            stop_with_checks("STOP: duplicate session_pitch in Q10 upstream CSVs.")

        # Validate alignment against POI on overlapping session_pitch
        ph_chk = df[["session_pitch", "session", SPEED_COL]].merge(
            ph_df, on="session_pitch", how="inner", suffixes=("_poi", "_ph")
        )
        ph_sess_ok = (
            bool((ph_chk["session_poi"].astype(str) == ph_chk["session_ph"].astype(str)).all())
            if "session_ph" in ph_chk.columns
            else True
        )
        ph_spd_ok = (
            bool(np.allclose(ph_chk[f"{SPEED_COL}_poi"], ph_chk[f"{SPEED_COL}_ph"], atol=1e-6))
            if f"{SPEED_COL}_ph" in ph_chk.columns
            else True
        )
        add_bool_check(
            "q10_peak_hand_matches_poi",
            f"overlap={len(ph_chk)}/{len(df)}, sess_ok={ph_sess_ok}, speed_ok={ph_spd_ok}",
            len(ph_chk) > 0 and ph_sess_ok and ph_spd_ok,
        )

        ga_chk = df[["session_pitch", "session", SPEED_COL, "fp_poi_time"]].merge(
            ga_df, on="session_pitch", how="inner", suffixes=("_poi", "_ga")
        )
        ga_sess_ok = (
            bool((ga_chk["session_poi"].astype(str) == ga_chk["session_ga"].astype(str)).all())
            if "session_ga" in ga_chk.columns
            else True
        )
        ga_spd_ok = (
            bool(np.allclose(ga_chk[f"{SPEED_COL}_poi"], ga_chk[f"{SPEED_COL}_ga"], atol=1e-6))
            if f"{SPEED_COL}_ga" in ga_chk.columns
            else True
        )
        ga_fp_ok = (
            bool(np.allclose(ga_chk["fp_poi_time_poi"], ga_chk["fp_poi_time_ga"], atol=1e-4))
            if "fp_poi_time_ga" in ga_chk.columns
            else True
        )
        add_bool_check(
            "q10_glove_abd_matches_poi",
            f"overlap={len(ga_chk)}/{len(df)}, sess_ok={ga_sess_ok}, speed_ok={ga_spd_ok}, fp_ok={ga_fp_ok}",
            len(ga_chk) > 0 and ga_sess_ok and ga_spd_ok and ga_fp_ok,
        )

        df = df.drop(columns=[Q10_Y_COL, Q10_C2_COL]).merge(
            ph_df[["session_pitch", Q10_Y_COL]], on="session_pitch", how="left", validate="one_to_one"
        ).merge(
            ga_df[["session_pitch", Q10_C2_COL]], on="session_pitch", how="left", validate="one_to_one"
        )

    df["q8_valid"] = (
        df["q8_valid"].astype(bool)
        & df[Q8_X_COL].notna()
        & df[Q8_C1_COL].notna()
        & df[Q8_C2_COL].notna()
        & df[SPEED_COL].notna()
    )
    df["q10_valid"] = (
        df["q10_valid"].astype(bool)
        & df[Q10_X_COL].notna()
        & df[Q10_Y_COL].notna()
        & df[Q10_C1_COL].notna()
        & df[Q10_C2_COL].notna()
    )

    # ---------------- 5. Alignment, sampling, handedness, and metric sanity checks ----------------
    max_fp_snap = float(np.max(fp_snaps_ms)) if fp_snaps_ms else np.nan
    max_mer_snap = float(np.max(mer_snaps_ms)) if mer_snaps_ms else np.nan
    max_br_snap = float(np.max(br_snaps_ms)) if br_snaps_ms else np.nan
    med_dt_ms = float(np.median(pitch_med_dts)) * 1000.0 if pitch_med_dts else np.nan

    add_bool_check("fp_poi_time_matches_landmarks", f"mismatches={fp_mismatch}", fp_mismatch == 0)
    add_bool_check("landmarks_fp_before_mer", f"violations={fp_after_mer}", fp_after_mer == 0)
    add_bool_check("landmarks_mer_before_br", f"violations={mer_after_br}", mer_after_br == 0)
    add_bool_check(
        "landmarks_time_strictly_increasing", f"violations={time_non_mono}", time_non_mono == 0
    )
    add_bool_check(
        "landmarks_median_dt_360hz_ms",
        f"{med_dt_ms:.4f} ms (expected {1000.0 / MARKER_HZ:.4f} ms)",
        np.isfinite(med_dt_ms) and abs(med_dt_ms - 1000.0 / MARKER_HZ) < 0.05,
    )
    add_bool_check(
        "landmarks_fp_snap_max_ms",
        f"{max_fp_snap:.4f} ms",
        np.isfinite(max_fp_snap) and max_fp_snap < SNAP_MAX_TOL_MS,
    )
    add_bool_check(
        "landmarks_mer_snap_max_ms",
        f"{max_mer_snap:.4f} ms",
        np.isfinite(max_mer_snap) and max_mer_snap < SNAP_MAX_TOL_MS,
    )
    add_bool_check(
        "landmarks_br_snap_max_ms",
        f"{max_br_snap:.4f} ms",
        np.isfinite(max_br_snap) and max_br_snap < SNAP_MAX_TOL_MS,
    )
    if not missing_hand:
        add_bool_check(
            "raw_landmarks_handedness_unmirrored_at_BR",
            f"mismatches={raw_hand_br_mismatch}",
            raw_hand_br_mismatch == 0,
        )
        add_bool_check(
            "mirrored_M_diag_1_neg1_1_canonical_RH_at_BR",
            f"mismatches={mirrored_hand_br_mismatch}",
            mirrored_hand_br_mismatch == 0,
        )

    if fp_mismatch > 0 or fp_after_mer > 0 or time_non_mono > 0:
        stop_with_checks("STOP: event alignment or monotonic time check failed in landmarks.csv.")
    if not missing_hand and (raw_hand_br_mismatch > 0 or mirrored_hand_br_mismatch > 0):
        stop_with_checks(
            f"STOP: landmark handedness check failed at BR (raw={raw_hand_br_mismatch}, "
            f"mirrored={mirrored_hand_br_mismatch})."
        )

    # Q8 checks
    if q8_feasible:
        n_q8_valid = int(df["q8_valid"].sum())
        max_q8_lin_err = float(np.max(q8_lin_errs)) if q8_lin_errs else np.nan
        q8_gsh_r = float(df.loc[df["p_throws"] == "R", Q8_X_COL].median())
        q8_gsh_l = float(df.loc[df["p_throws"] == "L", Q8_X_COL].median())
        q8_th_r = float(df.loc[df["p_throws"] == "R", Q8_C1_COL].median())
        q8_th_l = float(df.loc[df["p_throws"] == "L", Q8_C1_COL].median())
        q8_dur_r = float(df.loc[df["p_throws"] == "R", FP_MER_MS_COL].median())
        q8_dur_l = float(df.loc[df["p_throws"] == "L", FP_MER_MS_COL].median())
        r_interp_near = (
            pearson_r(np.asarray(q8_interp_vx, dtype=float), np.asarray(q8_nearest_vx, dtype=float))
            if len(q8_interp_vx) >= 3
            else np.nan
        )

        add_bool_check(
            "q8_fp_to_mid_window_valid",
            f"valid={n_q8_valid}/{len(df)}, bad_win={q8_bad_window}, "
            f"max_step_err={q8_max_step_err_s*1000:.3f} ms",
            n_q8_valid > 0 and q8_bad_window == 0,
        )
        add_bool_check(
            "q8_thorax_mid_vx_positive_R_L",
            f"med R={q8_th_r:+.3f}, L={q8_th_l:+.3f} m/s",
            np.isfinite(q8_th_r) and np.isfinite(q8_th_l) and q8_th_r > 0.0 and q8_th_l > 0.0,
        )
        add_bool_check(
            "q8_gsh_vx_finite_plausible_R_L",
            f"med R={q8_gsh_r:+.3f}, L={q8_gsh_l:+.3f} m/s",
            np.isfinite(q8_gsh_r)
            and np.isfinite(q8_gsh_l)
            and (-5.0 < q8_gsh_r < 10.0)
            and (-5.0 < q8_gsh_l < 10.0),
        )
        add_bool_check(
            "q8_fp_mer_ms_plausible_R_L",
            f"med R={q8_dur_r:.1f}, L={q8_dur_l:.1f} ms",
            np.isfinite(q8_dur_r)
            and np.isfinite(q8_dur_l)
            and (50.0 < q8_dur_r < 300.0)
            and (50.0 < q8_dur_l < 300.0),
        )
        add_bool_check(
            "q8_thorax_mid_interp_linearity_max_err",
            f"{max_q8_lin_err:.3e}",
            np.isfinite(max_q8_lin_err) and max_q8_lin_err < 1e-12,
        )
        add_check(
            "q8_interp_vs_nearest_mid_r_diagnostic",
            f"r={_fmt(r_interp_near, '.4f')} (n={len(q8_interp_vx)})",
            "INFO",
        )
        if n_q8_valid < 10:
            q8_feasible = False
            q8_skip_reason = f"too few valid Q8 pitches ({n_q8_valid})"
            add_check("q8_feasibility_guard", q8_skip_reason, "SKIP")

    # Q10 checks
    if q10_feasible:
        n_q10_valid = int(df["q10_valid"].sum())
        max_q10_mir_err = float(np.max(q10_mirror_errs)) if q10_mirror_errs else np.nan
        q10_path_r = float(df.loc[df["p_throws"] == "R", Q10_X_COL].median())
        q10_path_l = float(df.loc[df["p_throws"] == "L", Q10_X_COL].median())
        q10_seg_r = float(df.loc[df["p_throws"] == "R", Q10_SEG_LEN_COL].median())
        q10_seg_l = float(df.loc[df["p_throws"] == "L", Q10_SEG_LEN_COL].median())
        q10_ph_r = float(df.loc[df["p_throws"] == "R", Q10_Y_COL].median())
        q10_ph_l = float(df.loc[df["p_throws"] == "L", Q10_Y_COL].median())

        add_bool_check(
            "q10_fp_mer_path_window_valid",
            f"valid={n_q10_valid}/{len(df)}, bad_win={q10_bad_window}, "
            f"max_step_err={q10_max_step_err_s*1000:.3f} ms",
            n_q10_valid > 0 and q10_bad_window == 0,
        )
        add_bool_check(
            "q10_mirror_invariance_max_err",
            f"{max_q10_mir_err:.3e}",
            np.isfinite(max_q10_mir_err) and max_q10_mir_err < 1e-12,
        )
        add_bool_check(
            "q10_path_ge_chord_triangle_ineq",
            f"violations={q10_tri_violations}",
            q10_tri_violations == 0,
        )
        add_bool_check(
            "q10_path_and_seg_len_positive_R_L",
            f"path med R={q10_path_r:.3f}/L={q10_path_l:.3f} m; seg med R={q10_seg_r:.3f}/L={q10_seg_l:.3f} m",
            np.isfinite(q10_path_r)
            and np.isfinite(q10_path_l)
            and q10_path_r > 0.0
            and q10_path_l > 0.0
            and (0.02 < q10_seg_r < 0.30)
            and (0.02 < q10_seg_l < 0.30),
        )
        add_bool_check(
            "q10_peak_hand_positive_R_L",
            f"med R={q10_ph_r:.2f}/L={q10_ph_l:.2f} m/s",
            np.isfinite(q10_ph_r) and np.isfinite(q10_ph_l) and q10_ph_r > 10.0 and q10_ph_l > 10.0,
        )
        if n_q10_valid < 10:
            q10_feasible = False
            q10_skip_reason = f"too few valid Q10 pitches ({n_q10_valid})"
            add_check("q10_feasibility_guard", q10_skip_reason, "SKIP")

    # ---------------- 6. Build deterministic split-half (seed = 31) ----------------
    n_pitchers = int(df["session"].nunique())
    ath_hand = df.groupby("session", sort=True)["p_throws"].first()
    n_r = int((ath_hand == "R").sum())
    n_l = int((ath_hand == "L").sum())
    add_bool_check(
        "sample_counts",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L)",
        len(df) > 0 and n_pitchers > 0,
    )

    sessions = np.array(sorted(df["session"].unique().astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    half_1 = sessions[:half_n]
    half_2 = sessions[half_n:]
    split_groups: list[tuple[str, np.ndarray]] = [
        ("full", sessions),
        ("half_1", half_1),
        ("half_2", half_2),
    ]
    split_ok = (
        len(half_1) > 0
        and len(half_2) > 0
        and len(set(half_1) & set(half_2)) == 0
        and (set(half_1) | set(half_2)) == set(sessions)
    )
    add_bool_check(
        "split_half_sizes_seed31",
        f"H1={len(half_1)}, H2={len(half_2)}, disjoint={len(set(half_1) & set(half_2)) == 0}",
        split_ok,
    )

    # ---------------- 7. Run Question 8 and Question 10 analyses ----------------
    model_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    q8_sum: dict[str, object] | None = None
    q10_sum: dict[str, object] | None = None

    if q8_feasible:
        q8_df = df.loc[df["q8_valid"]].copy()
        m8, s8, q8_sum = run_question_analysis(
            question_id="Q8_fp_mid_glove_shoulder_vx_vs_speed",
            df=q8_df,
            xcol=Q8_X_COL,
            ycol=SPEED_COL,
            control_cols=[Q8_C1_COL, Q8_C2_COL],
            primary_level="within",
            coef_units=Q8_COEF_UNITS,
            split_groups=split_groups,
            include_between_split=False,
        )
        model_rows.extend(m8)
        split_rows.extend(s8)

        # Cross-check Q8 multi-control Schur partial r against direct residualized partial_r
        q8_cc = q8_df.dropna(subset=[Q8_X_COL, SPEED_COL, Q8_C1_COL, Q8_C2_COL])
        xc = (q8_cc[Q8_X_COL] - q8_cc.groupby("session")[Q8_X_COL].transform("mean")).to_numpy(float)
        yc = (q8_cc[SPEED_COL] - q8_cc.groupby("session")[SPEED_COL].transform("mean")).to_numpy(float)
        zc = np.column_stack(
            [
                (q8_cc[c] - q8_cc.groupby("session")[c].transform("mean")).to_numpy(float)
                for c in [Q8_C1_COL, Q8_C2_COL]
            ]
        )
        r_ref_q8 = partial_r(xc, yc, zc)
        err_q8 = abs(float(q8_sum["w_partial_r"]) - r_ref_q8)
        add_bool_check(
            "q8_within_partial_r_schur_vs_resid_err",
            f"{err_q8:.3e}",
            np.isfinite(err_q8) and err_q8 < 1e-12,
        )

    if q10_feasible:
        q10_df = df.loc[df["q10_valid"]].copy()
        m10, s10, q10_sum = run_question_analysis(
            question_id="Q10_fp_mer_glove_hand_rel_path_vs_peak_hand",
            df=q10_df,
            xcol=Q10_X_COL,
            ycol=Q10_Y_COL,
            control_cols=[Q10_C1_COL, Q10_C2_COL],
            primary_level="between",
            coef_units=Q10_COEF_UNITS,
            split_groups=split_groups,
            include_between_split=True,
        )
        model_rows.extend(m10)
        split_rows.extend(s10)

        # Cross-check Q10 multi-control Schur partial r against direct residualized partial_r
        q10_cc = q10_df.dropna(subset=[Q10_X_COL, Q10_Y_COL, Q10_C1_COL, Q10_C2_COL])
        xc = (q10_cc[Q10_X_COL] - q10_cc.groupby("session")[Q10_X_COL].transform("mean")).to_numpy(float)
        yc = (q10_cc[Q10_Y_COL] - q10_cc.groupby("session")[Q10_Y_COL].transform("mean")).to_numpy(float)
        zc = np.column_stack(
            [
                (q10_cc[c] - q10_cc.groupby("session")[c].transform("mean")).to_numpy(float)
                for c in [Q10_C1_COL, Q10_C2_COL]
            ]
        )
        r_ref_q10 = partial_r(xc, yc, zc)
        err_q10 = abs(float(q10_sum["w_partial_r"]) - r_ref_q10)
        add_bool_check(
            "q10_within_partial_r_schur_vs_resid_err",
            f"{err_q10:.3e}",
            np.isfinite(err_q10) and err_q10 < 1e-12,
        )

    # ---------------- 8. Save 4 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "lm_fp_snap_ms",
        "lm_mer_snap_ms",
        "lm_br_snap_ms",
        FP_MER_MS_COL,
        SPEED_COL,
        "q8_valid",
        "q8_t_mid_s",
        "q8_half_dt_ms",
        Q8_X_COL,
        Q8_C1_COL,
        "q10_valid",
        "q10_n_steps",
        Q10_X_COL,
        Q10_CHORD_COL,
        Q10_SEG_LEN_COL,
        Q10_Y_COL,
        Q10_C2_COL,
    ]
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
    df[per_pitch_cols].to_csv(OUT_DIR / "per_pitch_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(model_rows, columns=MODEL_ROW_COLS).to_csv(
        OUT_DIR / "models_and_correlations.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(split_rows, columns=SPLIT_ROW_COLS).to_csv(
        OUT_DIR / "split_half_within.csv", index=False, encoding="utf-8-sig"
    )

    # ---------------- 9. One-line token-efficient stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed_names = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    fail_tag = f" failed={failed_names}" if failed_names else ""

    if q8_sum is not None:
        h1_8 = q8_sum["split_within"]["half_1"]
        h2_8 = q8_sum["split_within"]["half_2"]
        q8_txt = (
            f"Q8(W*,n={q8_sum['n_pitches']}/{q8_sum['n_pitchers']}p): "
            f"W_pr={_fmt(q8_sum['w_partial_r'])}[{_fmt(q8_sum['w_partial_lo'])},{_fmt(q8_sum['w_partial_hi'])}] "
            f"W_bSD={_fmt(q8_sum['w_beta_per_sd'])}[{_fmt(q8_sum['w_beta_per_sd_lo'])},{_fmt(q8_sum['w_beta_per_sd_hi'])}] "
            f"H1={_fmt(h1_8['partial_r'])}[{_fmt(h1_8['partial_lo'])},{_fmt(h1_8['partial_hi'])}] "
            f"H2={_fmt(h2_8['partial_r'])}[{_fmt(h2_8['partial_lo'])},{_fmt(h2_8['partial_hi'])}] "
            f"B_pr={_fmt(q8_sum['b_partial_r'])}[{_fmt(q8_sum['b_partial_lo'])},{_fmt(q8_sum['b_partial_hi'])}]"
        )
    else:
        q8_txt = f"Q8: SKIPPED ({q8_skip_reason})"

    if q10_sum is not None:
        h1_10w = q10_sum["split_within"]["half_1"]
        h2_10w = q10_sum["split_within"]["half_2"]
        h1_10b = q10_sum["split_between"]["half_1"]
        h2_10b = q10_sum["split_between"]["half_2"]
        q10_txt = (
            f"Q10(B*,n={q10_sum['n_pitches']}/{q10_sum['n_pitchers']}p): "
            f"B_pr={_fmt(q10_sum['b_partial_r'])}[{_fmt(q10_sum['b_partial_lo'])},{_fmt(q10_sum['b_partial_hi'])}] "
            f"B_bSD={_fmt(q10_sum['b_beta_per_sd'])}[{_fmt(q10_sum['b_beta_per_sd_lo'])},{_fmt(q10_sum['b_beta_per_sd_hi'])}] "
            f"B_H1={_fmt(h1_10b['partial_r'])}[{_fmt(h1_10b['partial_lo'])},{_fmt(h1_10b['partial_hi'])}] "
            f"B_H2={_fmt(h2_10b['partial_r'])}[{_fmt(h2_10b['partial_lo'])},{_fmt(h2_10b['partial_hi'])}] "
            f"W_pr={_fmt(q10_sum['w_partial_r'])}[{_fmt(q10_sum['w_partial_lo'])},{_fmt(q10_sum['w_partial_hi'])}] "
            f"W_H1={_fmt(h1_10w['partial_r'])}[{_fmt(h1_10w['partial_lo'])},{_fmt(h1_10w['partial_hi'])}] "
            f"W_H2={_fmt(h2_10w['partial_r'])}[{_fmt(h2_10w['partial_lo'])},{_fmt(h2_10w['partial_hi'])}]"
        )
    else:
        q10_txt = f"Q10: SKIPPED ({q10_skip_reason})"

    print(
        f"Checks {n_pass}P/{n_fail}F/{n_skip}S{fail_tag} | {q8_txt} | {q10_txt} | out={OUT_DIR.name}"
    )


if __name__ == "__main__":
    main()
