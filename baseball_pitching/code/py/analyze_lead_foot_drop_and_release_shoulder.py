"""Analyze Q2 (pre-FP lead-foot drop vs CoM) and Q4 (BR shoulder-x LOO deviation vs FP CoM).

Implements Questions 2 and 4 EXACTLY as pre-stated in:
  baseball_pitching/結論/細節/完全理解投球動作的缺口地圖.md
  section "2026-12-09 晚間重排：下一輪十題"

Pre-stated definitions:
  - Shared conventions:
      * Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
      * Pitch speed is `poi_metrics.csv:pitch_speed_mph`.
      * Pitcher ID `session` = prefix of `session_pitch` before '_' (validated vs POI).
      * Native 360 Hz time in `landmarks.csv`; central differences at nearest native frame.
      * Landmarks are NOT mirrored for left-handers (`p_throws == "L"`): lab +x is toward
        home plate and +z is up for all pitches (validated per handedness; y-axis handedness
        validated at BR against `M = diag(1, -1, 1)`).
  - Question 2 (primary: within-pitcher W; secondary: between-pitcher B):
      * Window: last 20 native 360 Hz marker sampling intervals ending at `fp_poi_time`
        (`i_start = i_fp - 20`, `i_end = i_fp`, `dt = t[i_fp] - t[i_fp - 20]`).
      * Predictor: `-( (lead_ankle_jc_z - centerofmass_z)[i_fp]
                       - (lead_ankle_jc_z - centerofmass_z)[i_fp - 20] ) / dt`
        (downward relative to CoM positive, m/s).
      * Target: `pitch_speed_mph` (mph).
      * Controls: same-window mean CoM downward velocity
        `-(centerofmass_z[i_fp] - centerofmass_z[i_fp - 20]) / dt` (m/s)
        and POI `stride_length` (% body height fraction).
  - Question 4 (primary: within-pitcher W; secondary: between-pitcher B):
      * Relative shoulder forward position per pitch:
        `rel_x = shoulder_jc_x(BR_time) - centerofmass_x(fp_poi_time)` (m, + toward home).
      * Predictor: absolute distance from the pitcher's leave-one-out mean of other pitches,
        `|rel_x_i - mean_{j != i}(rel_x_j)|` (m; undefined / NaN if pitcher has < 2 pitches).
      * Target: `pitch_speed_mph` (mph).
      * Control: central-difference `wrist_jc_x` velocity at nearest native frame to `BR_time`
        `(wrist_jc_x[i_br + 1] - wrist_jc_x[i_br - 1]) / (t[i_br + 1] - t[i_br - 1])` (m/s).
      * Between-pitcher (B): pitcher mean of the per-pitch leave-one-out absolute deviation,
        controlling pitcher mean BR `wrist_jc_x` velocity.

Statistical standard:
  - Between pitchers: pitcher means (`groupby("session").mean()`), pitcher bootstrap
    (N = 2000, seed = 0).
  - Within pitcher: pitcher-centred (`x - session_mean`), pitcher-cluster bootstrap
    (N = 2000, seed = 0).
  - Split-half for within links: `sorted(sessions)` shuffled with
    `np.random.default_rng(29)`, equal halves, partial r / raw r / OLS beta + 95% CI per half.

Outputs (4 CSVs) in:
  baseball_pitching/code/py/lead_foot_drop_release_shoulder_outputs/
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

from analyze_kinematic_sequence import (
    count_varying_pitchers,
    within_pitcher_partial_r_multi,
)
from analyze_mer_geometry import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SNAP_MAX_TOL_MS,
    SPEED_COL,
    _solve_centred_scaled_slopes,
    between_pitcher_joint_ols_ci,
    compute_vifs,
    mirror_point_rh,
    near,
    pearson_r,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_partial_r,
    safe_within_pitcher_r,
    within_pitcher_joint_ols_ci,
)
from analyze_separation_closing_sources import (
    boot_ci,
    partial_r,
)

OUT_DIR = HERE / "lead_foot_drop_release_shoulder_outputs"
SPLIT_SEED = 29

MARKER_HZ = 360.0
Q2_STEP_COUNT = 20
DT_STEP_TOL_S = 1e-3  # 1 ms tolerance against native 360 Hz step (2.778 ms)

# Column identifiers
STRIDE_COL = "stride_length"

Q2_X_COL = "q2_rel_ankle_drop_m_s"
Q2_C1_COL = "q2_com_drop_m_s"
Q2_C2_COL = STRIDE_COL
Q2_ABS_ANKLE_COL = "q2_ankle_abs_drop_m_s"

Q4_REL_X_COL = "q4_rel_shoulder_x_m"
Q4_LOO_MEAN_COL = "q4_pitcher_loo_mean_rel_shoulder_x_m"
Q4_X_COL = "q4_shoulder_x_loo_abs_dev_m"
Q4_C1_COL = "q4_br_wrist_vx_m_s"

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    STRIDE_COL: "POI Stride Length (Longer (+), % Body Height Fraction)",
    Q2_X_COL: (
        "Lead Ankle Drop Rate Relative to CoM over Last 20 Frames Before FP "
        "(Downward (+)/Upward (-), m/s)"
    ),
    Q2_C1_COL: (
        "CoM Mean Drop Rate over Last 20 Frames Before FP "
        "(Downward (+)/Upward (-), m/s)"
    ),
    Q2_ABS_ANKLE_COL: (
        "Lead Ankle Absolute Drop Rate over Last 20 Frames Before FP "
        "(Downward (+)/Upward (-), m/s)"
    ),
    Q4_REL_X_COL: (
        "Throwing Shoulder X at BR Relative to CoM X at FP "
        "(Toward Home (+)/Away (-), m)"
    ),
    Q4_LOO_MEAN_COL: (
        "Pitcher Leave-One-Out Mean of BR Shoulder X Relative to FP CoM X "
        "(Toward Home (+)/Away (-), m)"
    ),
    Q4_X_COL: (
        "Abs Distance of BR Shoulder X (Rel. FP CoM) from Pitcher LOO Mean "
        "(Larger Deviation (+), m)"
    ),
    Q4_C1_COL: (
        "Throwing Wrist X Central-Diff Velocity at BR "
        "(Toward Home (+)/Away (-), m/s)"
    ),
}

COEF_UNITS: dict[str, str] = {
    Q2_X_COL: "mph per (m/s)",
    Q2_C1_COL: "mph per (m/s)",
    Q2_C2_COL: "mph per body-height fraction",
    Q4_X_COL: "mph per m",
    Q4_C1_COL: "mph per (m/s)",
}


def safe_within_pitcher_partial_r_multi(
    df: pd.DataFrame, xcol: str, ycol: str, zcols: list[str]
) -> tuple[float, float, float, int, int]:
    """Within-pitcher partial r(x, y | zcols) with sample guards and cluster bootstrap CI."""
    cols = [xcol, ycol] + list(zcols)
    d = df.dropna(subset=cols + ["session"])
    n_var = count_varying_pitchers(d, xcol) if not d.empty else 0
    k_z = len(zcols)
    if (
        len(d) < 5 + k_z
        or int(d["session"].nunique()) < max(4, k_z + 3)
        or n_var < max(2, k_z + 1)
    ):
        return (np.nan, np.nan, np.nan, 0, n_var)
    r, lo, hi, n_ge2 = within_pitcher_partial_r_multi(d, xcol, ycol, list(zcols))
    return float(r), float(lo), float(hi), int(n_ge2), int(n_var)


def within_ols_beta_per_sd_ci(
    df: pd.DataFrame, ycol: str, xcols: list[str]
) -> dict[str, dict[str, float]]:
    """Refit cluster-bootstrap 95% CIs for within-pitcher OLS slopes per 1 within-SD (mph/SD)."""
    cols = [ycol] + list(xcols)
    d = df.dropna(subset=cols + ["session"]).copy()
    k = len(xcols)
    empty = {
        c: dict(
            beta_per_sd=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            beta_std=np.nan,
            sd_x=np.nan,
            sd_y=np.nan,
        )
        for c in xcols
    }
    if len(d) < k + 4:
        return empty

    c_names = [f"_c_{i}" for i in range(len(cols))]
    for cn, orig in zip(c_names, cols):
        d[cn] = d[orig] - d.groupby("session")[orig].transform("mean")

    yc = d[c_names[0]].to_numpy(dtype=float)
    Xc = d[c_names[1:]].to_numpy(dtype=float)
    beta = _solve_centred_scaled_slopes(Xc, yc, centre=False)
    if beta is None:
        return empty

    sd_x = np.std(Xc, axis=0, ddof=1)
    sd_y = float(np.std(yc, ddof=1))

    xtx_list: list[np.ndarray] = []
    xty_list: list[np.ndarray] = []
    n_list: list[int] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        xg = g[c_names[1:]].to_numpy(dtype=float)
        yg = g[c_names[0]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        xtx_list.append(xg.T @ xg)
        xty_list.append(xg.T @ yg)
        n_list.append(len(g))

    xtx_a = np.asarray(xtx_list, dtype=float)
    xty_a = np.asarray(xty_list, dtype=float)
    n_a = np.asarray(n_list, dtype=int)
    can_boot = (len(xtx_a) >= max(4, k + 2)) and (n_ge2 >= max(2, k + 1))

    out: dict[str, dict[str, float]] = {}
    for j, col in enumerate(xcols):
        if can_boot:

            def _cluster_beta_per_sd(idx: np.ndarray, col_idx: int = j) -> float:
                s_xtx = xtx_a[idx].sum(axis=0)
                s_xty = xty_a[idx].sum(axis=0)
                n_b = int(n_a[idx].sum())
                if n_b <= 1:
                    return np.nan
                diag = np.diag(s_xtx)
                if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
                    return np.nan
                scale = np.sqrt(diag)
                corr = s_xtx / np.outer(scale, scale)
                if not np.all(np.isfinite(corr)) or float(np.linalg.cond(corr)) > 1e10:
                    return np.nan
                try:
                    b_scaled = np.linalg.solve(corr, s_xty / scale)
                except np.linalg.LinAlgError:
                    return np.nan
                b_raw = float(b_scaled[col_idx] / scale[col_idx])
                sd_j = float(np.sqrt(s_xtx[col_idx, col_idx] / (n_b - 1)))
                val = b_raw * sd_j
                return val if np.isfinite(val) else np.nan

            lo, hi = boot_ci(_cluster_beta_per_sd, len(xtx_a), n_boot=N_BOOT, seed=BOOT_SEED)
        else:
            lo, hi = (np.nan, np.nan)

        b_sd = float(beta[j] * sd_x[j]) if np.isfinite(sd_x[j]) else np.nan
        b_std = float(b_sd / sd_y) if (np.isfinite(b_sd) and np.isfinite(sd_y) and sd_y > 0.0) else np.nan
        out[col] = dict(
            beta_per_sd=b_sd,
            ci_lo=float(lo),
            ci_hi=float(hi),
            beta_std=b_std,
            sd_x=float(sd_x[j]),
            sd_y=sd_y,
        )
    return out


def between_ols_beta_per_sd_ci(
    ath: pd.DataFrame, ycol: str, xcols: list[str]
) -> dict[str, dict[str, float]]:
    """Refit pitcher-bootstrap 95% CIs for between-pitcher OLS slopes per 1 SD (mph/SD)."""
    cols = [ycol] + list(xcols)
    sa = ath.dropna(subset=cols)
    n = len(sa)
    k = len(xcols)
    empty = {
        c: dict(
            beta_per_sd=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            beta_std=np.nan,
            sd_x=np.nan,
            sd_y=np.nan,
        )
        for c in xcols
    }
    if n < k + 3:
        return empty

    y = sa[ycol].to_numpy(dtype=float)
    X = np.column_stack([sa[c].to_numpy(dtype=float) for c in xcols])
    beta = _solve_centred_scaled_slopes(X, y, centre=True)
    if beta is None:
        return empty

    sd_x = np.std(X, axis=0, ddof=1)
    sd_y = float(np.std(y, ddof=1))

    out: dict[str, dict[str, float]] = {}
    for j, col in enumerate(xcols):

        def _btw_beta_per_sd(idx: np.ndarray, col_idx: int = j) -> float:
            Xi = X[idx]
            yi = y[idx]
            b = _solve_centred_scaled_slopes(Xi, yi, centre=True)
            if b is None:
                return np.nan
            sd_j = float(np.std(Xi[:, col_idx], ddof=1))
            val = float(b[col_idx] * sd_j)
            return val if np.isfinite(val) else np.nan

        lo, hi = boot_ci(_btw_beta_per_sd, n, n_boot=N_BOOT, seed=BOOT_SEED)
        b_sd = float(beta[j] * sd_x[j]) if np.isfinite(sd_x[j]) else np.nan
        b_std = float(b_sd / sd_y) if (np.isfinite(b_sd) and np.isfinite(sd_y) and sd_y > 0.0) else np.nan
        out[col] = dict(
            beta_per_sd=b_sd,
            ci_lo=float(lo),
            ci_hi=float(hi),
            beta_std=b_std,
            sd_x=float(sd_x[j]),
            sd_y=sd_y,
        )
    return out


def analyze_question(
    question_id: str,
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    control_cols: list[str],
    split_groups: list[tuple[str, np.ndarray]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Run full within/between correlations + joint OLS and within split-half for one question."""
    xcols = [xcol] + list(control_cols)
    req_cols = [ycol] + xcols
    valid_df = df.dropna(subset=req_cols + ["session"]).copy()
    ctrl_str = ",".join(control_cols)

    ath = valid_df.groupby("session", sort=True)[req_cols].mean()

    model_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []

    # -------- Full-sample Within (primary) & Between (secondary) --------
    # 1. Within-pitcher raw r and partial r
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
                is_primary_level=True,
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

    # 2. Within-pitcher joint OLS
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
                is_primary_level=True,
                analysis_type="joint_ols",
                is_focal_predictor=(col == xcol),
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=col,
                predictor_label=METRIC_LABELS.get(col, col),
                control_cols=ctrl_str,
                units=COEF_UNITS.get(col, ""),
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

    # 3. Between-pitcher raw r and partial r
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
                is_primary_level=False,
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

    # 4. Between-pitcher joint OLS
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
                is_primary_level=False,
                analysis_type="joint_ols",
                is_focal_predictor=(col == xcol),
                target=ycol,
                target_label=METRIC_LABELS.get(ycol, ycol),
                predictor=col,
                predictor_label=METRIC_LABELS.get(col, col),
                control_cols=ctrl_str,
                units=COEF_UNITS.get(col, ""),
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

    # -------- Split-half for within-pitcher links (seed = 29) --------
    split_summary: dict[str, dict[str, float]] = {}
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

        split_summary[sample_name] = dict(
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
                    units=COEF_UNITS.get(xcol, ""),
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
        split=split_summary,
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
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 29,
    )

    # ---------------- 1. Load POI metrics ----------------
    poi_path = DATA_DIR / "poi" / "poi_metrics.csv"
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        STRIDE_COL,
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
    add_bool_check(
        "fp_poi_time_integrity",
        f"all_range_zero={fp_range_ok}, all_n_eq_7={fp_n_ok}, n_missing={int(poi['fp_poi_time'].isna().sum())}",
        fp_range_ok and fp_n_ok and int(poi["fp_poi_time"].isna().sum()) == 0,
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
    str_r = float(poi.loc[poi["p_throws"] == "R", STRIDE_COL].median())
    str_l = float(poi.loc[poi["p_throws"] == "L", STRIDE_COL].median())
    add_bool_check(
        "poi_speed_and_stride_positive_R_L",
        f"speed_med R={spd_r:.2f}/L={spd_l:.2f} mph; stride_med R={str_r:.3f}/L={str_l:.3f}",
        (spd_r > 50.0) and (spd_l > 50.0) and (0.4 < str_r < 1.3) and (0.4 < str_l < 1.3),
    )

    if not (poi_dup == 0 and sess_match and fp_range_ok and valid_hands and hand_unique):
        stop_with_checks("STOP: POI integrity or handedness check failed.")

    poi_pids = set(poi["session_pitch"])

    # ---------------- 2. Inspect landmarks.csv header & feasibility ----------------
    lm_path = DATA_DIR / "full_sig" / "landmarks.csv"
    if not lm_path.exists():
        stop_with_checks(f"STOP: missing file {lm_path}")

    lm_header = list(pd.read_csv(lm_path, nrows=0).columns)
    core_lm_cols = ["session_pitch", "time", "fp_poi_time", "BR_time"]
    hand_lm_cols = ["shoulder_jc_y", "glove_shoulder_jc_y"]
    q2_lm_cols = ["lead_ankle_jc_z", "centerofmass_z"]
    q4_lm_cols = ["shoulder_jc_x", "centerofmass_x", "wrist_jc_x"]

    missing_core = [c for c in core_lm_cols if c not in lm_header]
    if missing_core:
        stop_with_checks(f"STOP: missing core columns in landmarks.csv: {missing_core}")

    missing_hand = [c for c in hand_lm_cols if c not in lm_header]
    missing_q2 = [c for c in q2_lm_cols if c not in lm_header]
    missing_q4 = [c for c in q4_lm_cols if c not in lm_header]

    q2_feasible = len(missing_q2) == 0
    q4_feasible = len(missing_q4) == 0
    q2_skip_reason = "" if q2_feasible else f"missing landmarks columns {missing_q2}"
    q4_skip_reason = "" if q4_feasible else f"missing landmarks columns {missing_q4}"
    add_check(
        "q2_landmarks_columns_present",
        "all present" if q2_feasible else f"MISSING: {missing_q2}",
        "PASS" if q2_feasible else "SKIP",
    )
    add_check(
        "q4_landmarks_columns_present",
        "all present" if q4_feasible else f"MISSING: {missing_q4}",
        "PASS" if q4_feasible else "SKIP",
    )
    add_bool_check(
        "handedness_check_columns_present",
        "all present" if not missing_hand else f"MISSING: {missing_hand}",
        len(missing_hand) == 0,
    )

    use_lm_cols = list(
        dict.fromkeys(
            core_lm_cols
            + ([c for c in hand_lm_cols if c in lm_header])
            + ([c for c in q2_lm_cols if c in lm_header])
            + ([c for c in q4_lm_cols if c in lm_header])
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
    fp_after_br = 0
    time_non_mono = 0
    raw_hand_br_mismatch = 0
    mirrored_hand_br_mismatch = 0

    fp_snaps_ms: list[float] = []
    br_snaps_ms: list[float] = []
    pitch_med_dts: list[float] = []

    q2_bad_window = 0
    q2_max_step_err_s = 0.0
    q2_max_dt_err_s = 0.0
    q2_identity_errs: list[float] = []

    q4_bad_cdiff = 0
    q4_max_cdiff_err_s = 0.0

    rows: list[dict[str, object]] = []
    expected_step_s = 1.0 / MARKER_HZ
    expected_q2_dt_s = Q2_STEP_COUNT / MARKER_HZ
    expected_cdiff_dt_s = 2.0 / MARKER_HZ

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
        br_lm = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_lm) and abs(fp_poi_val - fp_lm) > 1e-4:
            fp_mismatch += 1
        if not (np.isfinite(fp_poi_val) and np.isfinite(br_lm) and fp_poi_val < br_lm):
            fp_after_br += 1

        rec: dict[str, object] = dict(
            session_pitch=sp,
            BR_time=br_lm,
            lm_fp_snap_ms=np.nan,
            lm_br_snap_ms=np.nan,
            q2_valid=False,
            q2_window_dt_ms=np.nan,
            q2_rel_ankle_drop_m_s=np.nan,
            q2_com_drop_m_s=np.nan,
            q2_ankle_abs_drop_m_s=np.nan,
            q4_rel_shoulder_x_m=np.nan,
            q4_br_wrist_vx_m_s=np.nan,
            q4_br_cdiff_dt_ms=np.nan,
        )

        i_fp = near(t_lm, fp_poi_val) if np.isfinite(fp_poi_val) else -1
        i_br = near(t_lm, br_lm) if np.isfinite(br_lm) else -1

        if i_fp >= 0:
            fp_snap = abs(float(t_lm[i_fp]) - fp_poi_val) * 1000.0
            fp_snaps_ms.append(fp_snap)
            rec["lm_fp_snap_ms"] = fp_snap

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

        # ---- Question 2: last 20 native 360 Hz intervals ending at fp_poi_time ----
        if q2_feasible and i_fp >= 0:
            i_start = i_fp - Q2_STEP_COUNT
            if i_start >= 0:
                steps = np.diff(t_lm[i_start : i_fp + 1])
                dt_q2 = float(t_lm[i_fp] - t_lm[i_start])
                step_err = float(np.max(np.abs(steps - expected_step_s))) if len(steps) == Q2_STEP_COUNT else np.inf
                dt_err = abs(dt_q2 - expected_q2_dt_s)
                ank_0 = float(g["lead_ankle_jc_z"].iloc[i_start])
                ank_1 = float(g["lead_ankle_jc_z"].iloc[i_fp])
                com_0 = float(g["centerofmass_z"].iloc[i_start])
                com_1 = float(g["centerofmass_z"].iloc[i_fp])
                if (
                    len(steps) == Q2_STEP_COUNT
                    and dt_q2 > 0.0
                    and step_err < DT_STEP_TOL_S
                    and dt_err < DT_STEP_TOL_S
                    and all(np.isfinite([ank_0, ank_1, com_0, com_1]))
                ):
                    q2_max_step_err_s = max(q2_max_step_err_s, step_err)
                    q2_max_dt_err_s = max(q2_max_dt_err_s, dt_err)
                    rel_0 = ank_0 - com_0
                    rel_1 = ank_1 - com_1
                    rel_drop = -(rel_1 - rel_0) / dt_q2
                    com_drop = -(com_1 - com_0) / dt_q2
                    ank_drop = -(ank_1 - ank_0) / dt_q2
                    q2_identity_errs.append(abs(ank_drop - (rel_drop + com_drop)))
                    rec["q2_valid"] = True
                    rec["q2_window_dt_ms"] = dt_q2 * 1000.0
                    rec[Q2_X_COL] = rel_drop
                    rec[Q2_C1_COL] = com_drop
                    rec[Q2_ABS_ANKLE_COL] = ank_drop
                else:
                    q2_bad_window += 1
            else:
                q2_bad_window += 1

        # ---- Question 4: shoulder_jc_x(BR) - centerofmass_x(FP) & BR wrist_jc_x central diff ----
        if q4_feasible and i_fp >= 0 and i_br >= 0:
            sh_x_br = float(g["shoulder_jc_x"].iloc[i_br])
            com_x_fp = float(g["centerofmass_x"].iloc[i_fp])
            if np.isfinite(sh_x_br) and np.isfinite(com_x_fp):
                rec[Q4_REL_X_COL] = sh_x_br - com_x_fp

            if 0 < i_br < len(t_lm) - 1:
                dt_cd = float(t_lm[i_br + 1] - t_lm[i_br - 1])
                cd_err = abs(dt_cd - expected_cdiff_dt_s)
                wx_prev = float(g["wrist_jc_x"].iloc[i_br - 1])
                wx_next = float(g["wrist_jc_x"].iloc[i_br + 1])
                if (
                    dt_cd > 0.0
                    and cd_err < DT_STEP_TOL_S
                    and np.isfinite(wx_prev)
                    and np.isfinite(wx_next)
                ):
                    q4_max_cdiff_err_s = max(q4_max_cdiff_err_s, cd_err)
                    rec[Q4_C1_COL] = (wx_next - wx_prev) / dt_cd
                    rec["q4_br_cdiff_dt_ms"] = dt_cd * 1000.0
                else:
                    q4_bad_cdiff += 1
            else:
                q4_bad_cdiff += 1

        rows.append(rec)

    df = poi.merge(pd.DataFrame(rows), on="session_pitch", how="left", validate="one_to_one")
    df["q2_valid"] = (
        df["q2_valid"].astype(bool)
        & df[STRIDE_COL].notna()
        & df[SPEED_COL].notna()
    )

    # ---------------- 4. Compute Q4 leave-one-out absolute deviation per pitcher ----------------
    df["q4_pitcher_n_pitches"] = 0
    df[Q4_LOO_MEAN_COL] = np.nan
    df[Q4_X_COL] = np.nan
    df["q4_valid"] = False
    q4_loo_identity_max_err = np.nan
    n_p1 = 0
    n_p2 = 0
    n_pge3 = 0

    if q4_feasible:
        valid_rel = df[Q4_REL_X_COL].notna()
        grp_sum = df.loc[valid_rel].groupby("session")[Q4_REL_X_COL].transform("sum")
        grp_cnt = df.loc[valid_rel].groupby("session")[Q4_REL_X_COL].transform("count")
        df.loc[valid_rel, "q4_pitcher_n_pitches"] = grp_cnt.astype(int)

        ge2_mask = valid_rel & (df["q4_pitcher_n_pitches"] >= 2)
        n_sub = df.loc[ge2_mask, "q4_pitcher_n_pitches"].to_numpy(dtype=float)
        u_sub = df.loc[ge2_mask, Q4_REL_X_COL].to_numpy(dtype=float)
        sum_sub = grp_sum.reindex(df.index[ge2_mask]).to_numpy(dtype=float)
        loo_mean = (sum_sub - u_sub) / (n_sub - 1.0)
        loo_abs_dev = np.abs(u_sub - loo_mean)
        df.loc[ge2_mask, Q4_LOO_MEAN_COL] = loo_mean
        df.loc[ge2_mask, Q4_X_COL] = loo_abs_dev

        # Exact algebraic identity check: |u_i - mean_{-i}| == (n/(n-1)) * |u_i - mean_all|
        if len(u_sub) > 0:
            mean_all = sum_sub / n_sub
            alt_dev = (n_sub / (n_sub - 1.0)) * np.abs(u_sub - mean_all)
            q4_loo_identity_max_err = float(np.max(np.abs(loo_abs_dev - alt_dev)))

        df["q4_valid"] = (
            df[Q4_X_COL].notna()
            & df[Q4_C1_COL].notna()
            & df[SPEED_COL].notna()
        )
        p_counts = df.loc[valid_rel].groupby("session")[Q4_REL_X_COL].count()
        n_p1 = int((p_counts == 1).sum())
        n_p2 = int((p_counts == 2).sum())
        n_pge3 = int((p_counts >= 3).sum())

    # ---------------- 5. Record alignment, sampling, and handedness sanity checks ----------------
    max_fp_snap = float(np.max(fp_snaps_ms)) if fp_snaps_ms else np.nan
    max_br_snap = float(np.max(br_snaps_ms)) if br_snaps_ms else np.nan
    med_dt_ms = float(np.median(pitch_med_dts)) * 1000.0 if pitch_med_dts else np.nan

    add_bool_check("fp_poi_time_matches_landmarks", f"mismatches={fp_mismatch}", fp_mismatch == 0)
    add_bool_check("landmarks_fp_before_br", f"violations={fp_after_br}", fp_after_br == 0)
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

    if fp_mismatch > 0 or fp_after_br > 0 or time_non_mono > 0:
        stop_with_checks("STOP: event alignment or monotonic time check failed in landmarks.csv.")
    if not missing_hand and (raw_hand_br_mismatch > 0 or mirrored_hand_br_mismatch > 0):
        stop_with_checks(
            f"STOP: landmark handedness check failed at BR (raw={raw_hand_br_mismatch}, "
            f"mirrored={mirrored_hand_br_mismatch})."
        )

    # Q2 checks
    if q2_feasible:
        n_q2_valid = int((df["q2_valid"] & df[STRIDE_COL].notna() & df[SPEED_COL].notna()).sum())
        max_q2_id_err = float(np.max(q2_identity_errs)) if q2_identity_errs else np.nan
        q2_rel_r = float(df.loc[df["p_throws"] == "R", Q2_X_COL].median())
        q2_rel_l = float(df.loc[df["p_throws"] == "L", Q2_X_COL].median())
        q2_com_r = float(df.loc[df["p_throws"] == "R", Q2_C1_COL].median())
        q2_com_l = float(df.loc[df["p_throws"] == "L", Q2_C1_COL].median())

        add_bool_check(
            "q2_20step_window_valid",
            f"valid={n_q2_valid}/{len(df)}, bad_win={q2_bad_window}, "
            f"max_step_err={q2_max_step_err_s*1000:.3f} ms, max_dt_err={q2_max_dt_err_s*1000:.3f} ms",
            n_q2_valid > 0 and q2_bad_window == 0,
        )
        add_bool_check(
            "q2_rel_ankle_drop_positive_R_L",
            f"med R={q2_rel_r:+.3f}, L={q2_rel_l:+.3f} m/s",
            np.isfinite(q2_rel_r) and np.isfinite(q2_rel_l) and q2_rel_r > 0.0 and q2_rel_l > 0.0,
        )
        add_bool_check(
            "q2_com_drop_positive_R_L",
            f"med R={q2_com_r:+.3f}, L={q2_com_l:+.3f} m/s",
            np.isfinite(q2_com_r) and np.isfinite(q2_com_l) and q2_com_r > 0.0 and q2_com_l > 0.0,
        )
        add_bool_check(
            "q2_ankle_abs_eq_rel_plus_com_max_err",
            f"{max_q2_id_err:.3e}",
            np.isfinite(max_q2_id_err) and max_q2_id_err < 1e-12,
        )
        if n_q2_valid < 10:
            q2_feasible = False
            q2_skip_reason = f"too few valid 20-interval pre-FP pitches ({n_q2_valid})"
            add_check("q2_feasibility_guard", q2_skip_reason, "SKIP")

    # Q4 checks
    if q4_feasible:
        n_q4_valid = int(df["q4_valid"].sum())
        n_q4_var = int(count_varying_pitchers(df.loc[df["q4_valid"]], Q4_X_COL))
        q4_relx_r = float(df.loc[df["p_throws"] == "R", Q4_REL_X_COL].median())
        q4_relx_l = float(df.loc[df["p_throws"] == "L", Q4_REL_X_COL].median())
        q4_wvx_r = float(df.loc[df["p_throws"] == "R", Q4_C1_COL].median())
        q4_wvx_l = float(df.loc[df["p_throws"] == "L", Q4_C1_COL].median())

        sub_wvx = df.dropna(subset=[Q4_C1_COL, SPEED_COL])
        r_wvx_all = pearson_r(sub_wvx[Q4_C1_COL].to_numpy(float), sub_wvx[SPEED_COL].to_numpy(float))
        sub_wvx_r = sub_wvx[sub_wvx["p_throws"] == "R"]
        sub_wvx_l = sub_wvx[sub_wvx["p_throws"] == "L"]
        r_wvx_r = pearson_r(sub_wvx_r[Q4_C1_COL].to_numpy(float), sub_wvx_r[SPEED_COL].to_numpy(float))
        r_wvx_l = pearson_r(sub_wvx_l[Q4_C1_COL].to_numpy(float), sub_wvx_l[SPEED_COL].to_numpy(float))

        add_bool_check(
            "q4_br_central_diff_valid",
            f"valid={n_q4_valid}/{len(df)}, bad_cdiff={q4_bad_cdiff}, "
            f"max_cdiff_err={q4_max_cdiff_err_s*1000:.3f} ms",
            n_q4_valid > 0 and q4_bad_cdiff == 0,
        )
        add_bool_check(
            "q4_rel_shoulder_x_positive_R_L",
            f"med R={q4_relx_r:+.3f}, L={q4_relx_l:+.3f} m",
            np.isfinite(q4_relx_r) and np.isfinite(q4_relx_l) and q4_relx_r > 0.0 and q4_relx_l > 0.0,
        )
        add_bool_check(
            "q4_br_wrist_vx_positive_and_tracks_speed_R_L",
            f"med R={q4_wvx_r:.2f}/L={q4_wvx_l:.2f} m/s; r_speed all={r_wvx_all:.3f} (R={r_wvx_r:.3f}, L={r_wvx_l:.3f})",
            (q4_wvx_r > 15.0)
            and (q4_wvx_l > 15.0)
            and (r_wvx_all > 0.5)
            and (r_wvx_r > 0.5)
            and (r_wvx_l > 0.5),
        )
        add_bool_check(
            "q4_loo_identity_max_err",
            f"{q4_loo_identity_max_err:.3e}",
            np.isfinite(q4_loo_identity_max_err) and q4_loo_identity_max_err < 1e-12,
        )
        add_check(
            "q4_pitcher_pitch_count_breakdown",
            f"n1={n_p1}, n2={n_p2}, n>=3={n_pge3}, varying_x_pitchers={n_q4_var}",
            "INFO",
        )
        if n_q4_valid < 10 or n_q4_var < 4:
            q4_feasible = False
            q4_skip_reason = (
                f"too few valid pitches ({n_q4_valid}) or varying pitchers ({n_q4_var})"
            )
            add_check("q4_feasibility_guard", q4_skip_reason, "SKIP")

    # ---------------- 6. Build deterministic split-half (seed = 29) ----------------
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
        "split_half_sizes_seed29",
        f"H1={len(half_1)}, H2={len(half_2)}, disjoint={len(set(half_1) & set(half_2)) == 0}",
        split_ok,
    )

    # ---------------- 7. Run Question 2 and Question 4 analyses ----------------
    model_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    q2_sum: dict[str, object] | None = None
    q4_sum: dict[str, object] | None = None

    if q2_feasible:
        q2_df = df.loc[df["q2_valid"]].copy()
        m2, s2, q2_sum = analyze_question(
            question_id="Q2_lead_foot_drop_vs_speed",
            df=q2_df,
            xcol=Q2_X_COL,
            ycol=SPEED_COL,
            control_cols=[Q2_C1_COL, Q2_C2_COL],
            split_groups=split_groups,
        )
        model_rows.extend(m2)
        split_rows.extend(s2)

        # Cross-check Q2 multi-control Schur partial r against direct residualized partial_r
        q2_cc = q2_df.dropna(subset=[Q2_X_COL, SPEED_COL, Q2_C1_COL, Q2_C2_COL])
        xc = (q2_cc[Q2_X_COL] - q2_cc.groupby("session")[Q2_X_COL].transform("mean")).to_numpy(float)
        yc = (q2_cc[SPEED_COL] - q2_cc.groupby("session")[SPEED_COL].transform("mean")).to_numpy(float)
        zc = np.column_stack(
            [
                (q2_cc[c] - q2_cc.groupby("session")[c].transform("mean")).to_numpy(float)
                for c in [Q2_C1_COL, Q2_C2_COL]
            ]
        )
        r_ref_q2 = partial_r(xc, yc, zc)
        err_q2 = abs(float(q2_sum["w_partial_r"]) - r_ref_q2)
        add_bool_check(
            "q2_within_partial_r_schur_vs_resid_err",
            f"{err_q2:.3e}",
            np.isfinite(err_q2) and err_q2 < 1e-12,
        )
    else:
        print(f"SKIP Q2: infeasible ({q2_skip_reason}).")

    if q4_feasible:
        q4_df = df.loc[df["q4_valid"]].copy()
        m4, s4, q4_sum = analyze_question(
            question_id="Q4_release_shoulder_x_dev_vs_speed",
            df=q4_df,
            xcol=Q4_X_COL,
            ycol=SPEED_COL,
            control_cols=[Q4_C1_COL],
            split_groups=split_groups,
        )
        model_rows.extend(m4)
        split_rows.extend(s4)

        # Cross-check Q4 1-control Schur partial r against analyze_mer_geometry's helper
        r_ref_q4, lo_ref_q4, hi_ref_q4, _ = safe_within_pitcher_partial_r(
            q4_df, Q4_X_COL, SPEED_COL, Q4_C1_COL
        )
        err_q4_r = abs(float(q4_sum["w_partial_r"]) - r_ref_q4)
        err_q4_ci = max(
            abs(float(q4_sum["w_partial_lo"]) - lo_ref_q4),
            abs(float(q4_sum["w_partial_hi"]) - hi_ref_q4),
        )
        add_bool_check(
            "q4_within_partial_r_multi_vs_single_err",
            f"r_err={err_q4_r:.3e}, ci_err={err_q4_ci:.3e}",
            np.isfinite(err_q4_r) and err_q4_r < 1e-12 and np.isfinite(err_q4_ci) and err_q4_ci < 1e-12,
        )
    else:
        print(f"SKIP Q4: infeasible ({q4_skip_reason}).")

    # ---------------- 8. Save <=4 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        "fp_poi_time",
        "BR_time",
        "lm_fp_snap_ms",
        "lm_br_snap_ms",
        SPEED_COL,
        STRIDE_COL,
        "q2_valid",
        "q2_window_dt_ms",
        Q2_X_COL,
        Q2_C1_COL,
        Q2_ABS_ANKLE_COL,
        "q4_valid",
        "q4_pitcher_n_pitches",
        Q4_REL_X_COL,
        Q4_LOO_MEAN_COL,
        Q4_X_COL,
        Q4_C1_COL,
        "q4_br_cdiff_dt_ms",
    ]
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
    df[per_pitch_cols].to_csv(OUT_DIR / "per_pitch_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(model_rows).to_csv(
        OUT_DIR / "models_and_correlations.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(split_rows).to_csv(
        OUT_DIR / "split_half_within.csv", index=False, encoding="utf-8-sig"
    )

    # ---------------- 9. Token-efficient stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed_names = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP (failed={failed_names}) | "
        f"snap_max fp={max_fp_snap:.3f}ms br={max_br_snap:.3f}ms | "
        f"hand_br_err raw={raw_hand_br_mismatch} mir={mirrored_hand_br_mismatch} | "
        f"n={len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L)"
    )

    def _print_q(tag: str, info: dict[str, object], beta_unit: str) -> None:
        sp = info["split"]
        h1 = sp["half_1"]
        h2 = sp["half_2"]
        print(
            f"{tag} [W primary n={info['n_pitches']}/{info['n_pitchers']}p, varX={info['n_pitchers_varying_x']}]: "
            f"partial_r={info['w_partial_r']:+.3f} [{info['w_partial_lo']:+.3f},{info['w_partial_hi']:+.3f}] "
            f"(raw_r={info['w_raw_r']:+.3f} [{info['w_raw_lo']:+.3f},{info['w_raw_hi']:+.3f}]) | "
            f"b={info['w_beta']:+.3f} [{info['w_beta_lo']:+.3f},{info['w_beta_hi']:+.3f}] {beta_unit} "
            f"({info['w_beta_per_sd']:+.3f} [{info['w_beta_per_sd_lo']:+.3f},{info['w_beta_per_sd_hi']:+.3f}] mph/SD) | "
            f"B partial_r={info['b_partial_r']:+.3f} [{info['b_partial_lo']:+.3f},{info['b_partial_hi']:+.3f}] "
            f"(b={info['b_beta']:+.3f} [{info['b_beta_lo']:+.3f},{info['b_beta_hi']:+.3f}])"
        )
        print(
            f"{tag} [W split-half seed={SPLIT_SEED}]: "
            f"H1 partial_r={h1['partial_r']:+.3f} [{h1['partial_lo']:+.3f},{h1['partial_hi']:+.3f}] "
            f"(raw={h1['raw_r']:+.3f} [{h1['raw_lo']:+.3f},{h1['raw_hi']:+.3f}]) | "
            f"H2 partial_r={h2['partial_r']:+.3f} [{h2['partial_lo']:+.3f},{h2['partial_hi']:+.3f}] "
            f"(raw={h2['raw_r']:+.3f} [{h2['raw_lo']:+.3f},{h2['raw_hi']:+.3f}])"
        )

    if q2_sum is not None:
        _print_q("Q2", q2_sum, "mph/(m/s)")
    if q4_sum is not None:
        _print_q("Q4", q4_sum, "mph/m")
    print(f"Outputs (4 CSVs): {OUT_DIR}")


if __name__ == "__main__":
    main()
