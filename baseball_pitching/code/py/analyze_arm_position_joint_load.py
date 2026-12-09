"""Analyze whether POI arm positions alter elbow/shoulder joint load at equal speed & size.

Research question:
  At the same pitch speed and body size, do pre-stated POI arm positions change
  throwing-arm joint load (elbow varus moment and shoulder internal rotation
  moment)?

Reuses load normalisation, speed-adjustment, and statistical helpers from
`analyze_elbow_varus_efficiency.py` (see `結論/細節/肘內翻力矩與球速的取捨.md`):
  - Normalised load = raw POI moment (Nm) / (`session_mass_kg * session_height_m`),
    units `Nm/(kg*m)` (exact normalisation from `analyze_elbow_varus_efficiency.py`).
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata).
  - Foot plant (FP) validation uses `fp_poi_time` / `fp_poi_range_ms` strictly
    (never `fp_10_time` / `fp_100_time`). All outcomes and positions are POI-only.
  - Pitcher / pitcher-cluster bootstrap: N = 2000, seed = 0.
  - Split-half: sorted sessions shuffled with `np.random.default_rng(51)` for any
    (outcome, position, level) whose between or within CI excludes 0.

Outcomes (POI):
  - `elbow_varus_moment` (raw Nm & normalised Nm/(kg*m))
  - `shoulder_internal_rotation_moment` (raw Nm & normalised Nm/(kg*m))

Pre-stated positions (POI):
  - P1: `shoulder_external_rotation_fp` ("late arm" = lower ER at FP)
  - P2: `max_shoulder_horizontal_abduction`
  - P3: `shoulder_abduction_fp`
  - P4: `max_shoulder_external_rotation` (MER; reproduces prior MER-varus finding)

Models:
  - Between pitchers (pitcher means):
      `load ~ position + pitch_speed_mph + session_height_m + session_mass_kg`
    (fit on normalised load for primary standardised beta & normalised slope, and
    in parallel on raw Nm load for raw slope in Nm per deg; companion speed-only
    normalised model and speed-efficiency residual r from varus note also logged).
  - Within pitcher (pitcher-centred, exact pitcher-cluster bootstrap):
      `load ~ position + pitch_speed_mph`
    (fit on normalised load and raw Nm load).
  - Context: between- and within-pitcher `r(position, pitch_speed_mph)`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/arm_position_joint_load_outputs/
    1. `arm_position_load_models.csv`
    2. `split_half.csv`
    3. `checks.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats as sps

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
    VARUS_NORM_COL,
    boot_ci,
    boot_eff_r_ci,
    partial_r,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)

OUT_DIR = HERE / "arm_position_joint_load_outputs"
SPLIT_SEED = 51

SHD_IR_COL = "shoulder_internal_rotation_moment"
SHD_IR_NORM_COL = "shoulder_ir_norm_nm_per_kgm"
HEIGHT_COL = "session_height_m"
MASS_COL = "session_mass_kg"

OUTCOMES: list[dict[str, str]] = [
    dict(key="elbow_varus", raw_col=VARUS_COL, norm_col=VARUS_NORM_COL),
    dict(key="shoulder_ir", raw_col=SHD_IR_COL, norm_col=SHD_IR_NORM_COL),
]

POSITIONS: list[dict[str, str]] = [
    dict(
        id="P1",
        col="shoulder_external_rotation_fp",
        note="late arm = lower ER at FP",
    ),
    dict(
        id="P2",
        col="max_shoulder_horizontal_abduction",
        note="peak shoulder horizontal abduction",
    ),
    dict(
        id="P3",
        col="shoulder_abduction_fp",
        note="shoulder abduction at FP",
    ),
    dict(
        id="P4",
        col="max_shoulder_external_rotation",
        note="MER / layback (reproduces prior varus finding)",
    ),
]

LOCAL_LABELS: dict[str, str] = {
    **METRIC_LABELS,
    SHD_IR_COL: "Peak Shoulder Internal Rotation Moment (Internal (+)/External (-), Nm)",
    SHD_IR_NORM_COL: (
        "Normalized Shoulder Internal Rotation Moment (Internal (+), Nm/(kg*m))"
    ),
    "shoulder_external_rotation_fp": (
        "Shoulder External Rotation at FP (External (+)/Internal (-), lower = late arm, deg)"
    ),
    "max_shoulder_horizontal_abduction": (
        "Max Shoulder Horizontal Abduction (Horizontal Ab (+)/Adduction (-), deg)"
    ),
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
}

# Prior finding anchors from 結論/細節/肘內翻力矩與球速的取捨.md (P4 MER vs elbow_varus_moment)
PRIOR_P4_REF = dict(
    btw_raw_slope=-0.70,
    btw_partial_r=-0.46,
    btw_r_eff=0.45,
    wtn_raw_slope=0.15,
)


def ci_excludes_zero(lo: float, hi: float) -> bool:
    """Return True iff finite 95% CI strictly excludes 0."""
    return bool(np.isfinite(lo) and np.isfinite(hi) and ((lo > 0.0) or (hi < 0.0)))


def _solve_centred_ols_raw_and_std(
    X: np.ndarray, y: np.ndarray, centre: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve OLS via SD-scaled normal equations.

    Returns (beta_raw, beta_std, sd_x, ztz) or None if ill-conditioned.
    """
    if centre:
        X0 = X - X.mean(axis=0)
        y0 = y - y.mean()
    else:
        X0 = X
        y0 = y

    sd_x = np.sqrt(np.mean(X0 * X0, axis=0))
    sd_y = float(np.sqrt(np.mean(y0 * y0)))
    if (
        not np.all(np.isfinite(sd_x))
        or np.any(sd_x <= 0.0)
        or not np.isfinite(sd_y)
        or sd_y <= 0.0
    ):
        return None

    Z = X0 / sd_x
    ztz = Z.T @ Z
    if not np.all(np.isfinite(ztz)) or float(np.linalg.cond(ztz)) > 1e10:
        return None

    try:
        beta_z = np.linalg.solve(ztz, Z.T @ y0)
    except np.linalg.LinAlgError:
        return None

    beta_raw = beta_z / sd_x
    beta_std = beta_z / sd_y
    if not (np.all(np.isfinite(beta_raw)) and np.all(np.isfinite(beta_std))):
        return None
    return beta_raw, beta_std, sd_x, ztz


def between_pitcher_ols_target(
    ath: pd.DataFrame, ycol: str, xcols: list[str], target_idx: int = 0
) -> dict[str, float | int]:
    """Between-pitcher OLS for `ycol ~ xcols`, returning target raw slope & std beta + bootstrap CIs."""
    cols = [ycol] + list(xcols)
    sa = ath.dropna(subset=cols)
    n = len(sa)
    k = len(xcols)
    dfree = n - k - 1
    out: dict[str, float | int] = dict(
        n_pitchers=n,
        dfree=dfree,
        slope=np.nan,
        slope_ci_lo=np.nan,
        slope_ci_hi=np.nan,
        std_beta=np.nan,
        std_beta_ci_lo=np.nan,
        std_beta_ci_hi=np.nan,
        analytic_p=np.nan,
        r2=np.nan,
        max_orth_err=np.nan,
    )
    if n < k + 3:
        return out

    y = sa[ycol].to_numpy(dtype=float)
    X = np.column_stack([sa[c].to_numpy(dtype=float) for c in xcols])
    solved = _solve_centred_ols_raw_and_std(X, y, centre=True)
    if solved is None:
        return out
    beta_raw, beta_std, sd_x, ztz = solved

    X0 = X - X.mean(axis=0)
    y0 = y - y.mean()
    resid = y0 - X0 @ beta_raw
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(y0, y0))
    r2 = float(1.0 - rss / tss) if tss > 0.0 else np.nan
    max_orth_err = float(np.max(np.abs(X0.T @ resid))) if len(resid) > 0 else np.nan

    p_val = np.nan
    if dfree > 0:
        try:
            inv_ztz = np.linalg.inv(ztz)
            var_raw = float(inv_ztz[target_idx, target_idx]) / float(
                sd_x[target_idx] ** 2
            ) * (rss / dfree)
            se = float(np.sqrt(max(var_raw, 0.0)))
            if se > 0.0 and np.isfinite(se):
                t_stat = float(beta_raw[target_idx] / se)
                p_val = float(2.0 * sps.t.sf(abs(t_stat), dfree))
        except np.linalg.LinAlgError:
            pass

    def _btw_raw(idx: np.ndarray) -> float:
        res = _solve_centred_ols_raw_and_std(X[idx], y[idx], centre=True)
        return float(res[0][target_idx]) if res is not None else np.nan

    def _btw_std(idx: np.ndarray) -> float:
        res = _solve_centred_ols_raw_and_std(X[idx], y[idx], centre=True)
        return float(res[1][target_idx]) if res is not None else np.nan

    raw_lo, raw_hi = boot_ci(_btw_raw, n, n_boot=N_BOOT, seed=BOOT_SEED)
    std_lo, std_hi = boot_ci(_btw_std, n, n_boot=N_BOOT, seed=BOOT_SEED)

    out.update(
        slope=float(beta_raw[target_idx]),
        slope_ci_lo=raw_lo,
        slope_ci_hi=raw_hi,
        std_beta=float(beta_std[target_idx]),
        std_beta_ci_lo=std_lo,
        std_beta_ci_hi=std_hi,
        analytic_p=p_val,
        r2=r2,
        max_orth_err=max_orth_err,
    )
    return out


def within_pitcher_ols_target(
    df: pd.DataFrame, ycol: str, xcols: list[str], target_idx: int = 0
) -> dict[str, float | int]:
    """Within-pitcher (pitcher-centred) OLS with exact pitcher-cluster bootstrap CIs."""
    cols = [ycol] + list(xcols)
    d = df.dropna(subset=cols + ["session"]).copy()
    k = len(xcols)
    out: dict[str, float | int] = dict(
        n_pitches=0,
        n_pitchers=0,
        n_pitchers_ge2=0,
        dfree=0,
        slope=np.nan,
        slope_ci_lo=np.nan,
        slope_ci_hi=np.nan,
        std_beta=np.nan,
        std_beta_ci_lo=np.nan,
        std_beta_ci_hi=np.nan,
        analytic_p=np.nan,
        r2=np.nan,
        max_orth_err=np.nan,
    )
    if d.empty:
        return out

    c_names = [f"_c_{i}" for i in range(len(cols))]
    for cn, orig in zip(c_names, cols):
        d[cn] = d[orig] - d.groupby("session")[orig].transform("mean")

    yc = d[c_names[0]].to_numpy(dtype=float)
    Xc = d[c_names[1:]].to_numpy(dtype=float)
    n_pitches = len(d)
    n_pitchers = int(d["session"].nunique())
    dfree = n_pitches - n_pitchers - k
    out.update(n_pitches=n_pitches, n_pitchers=n_pitchers, dfree=dfree)

    solved = _solve_centred_ols_raw_and_std(Xc, yc, centre=False)
    if solved is None:
        return out
    beta_raw, beta_std, sd_x, ztz = solved

    resid = yc - Xc @ beta_raw
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(yc, yc))
    r2 = float(1.0 - rss / tss) if tss > 0.0 else np.nan
    max_orth_err = float(np.max(np.abs(Xc.T @ resid))) if len(resid) > 0 else np.nan

    p_val = np.nan
    if dfree > 0:
        try:
            inv_ztz = np.linalg.inv(ztz)
            var_raw = float(inv_ztz[target_idx, target_idx]) / float(
                sd_x[target_idx] ** 2
            ) * (rss / dfree)
            se = float(np.sqrt(max(var_raw, 0.0)))
            if se > 0.0 and np.isfinite(se):
                t_stat = float(beta_raw[target_idx] / se)
                p_val = float(2.0 * sps.t.sf(abs(t_stat), dfree))
        except np.linalg.LinAlgError:
            pass

    # Exact per-pitcher sufficient statistics (sorted by session for determinism)
    xtx_list: list[np.ndarray] = []
    xty_list: list[np.ndarray] = []
    yty_list: list[float] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        xg = g[c_names[1:]].to_numpy(dtype=float)
        yg = g[c_names[0]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        xtx_list.append(xg.T @ xg)
        xty_list.append(xg.T @ yg)
        yty_list.append(float(np.dot(yg, yg)))

    xtx_a = np.asarray(xtx_list, dtype=float)
    xty_a = np.asarray(xty_list, dtype=float)
    yty_a = np.asarray(yty_list, dtype=float)
    can_boot = (len(xtx_a) >= max(4, k + 2)) and (n_ge2 >= max(2, k + 1))

    if can_boot:

        def _cluster_solve(idx: np.ndarray) -> tuple[float, float]:
            s_xtx = xtx_a[idx].sum(axis=0)
            s_xty = xty_a[idx].sum(axis=0)
            s_yty = float(yty_a[idx].sum())
            diag = np.diag(s_xtx)
            if (
                not np.all(np.isfinite(diag))
                or np.any(diag <= 0.0)
                or not np.isfinite(s_yty)
                or s_yty <= 0.0
            ):
                return (np.nan, np.nan)
            scale = np.sqrt(diag)
            corr = s_xtx / np.outer(scale, scale)
            if not np.all(np.isfinite(corr)) or float(np.linalg.cond(corr)) > 1e10:
                return (np.nan, np.nan)
            try:
                b_scaled = np.linalg.solve(corr, s_xty / scale)
            except np.linalg.LinAlgError:
                return (np.nan, np.nan)
            b_raw = float(b_scaled[target_idx] / scale[target_idx])
            b_std = float(b_scaled[target_idx] / np.sqrt(s_yty))
            if not (np.isfinite(b_raw) and np.isfinite(b_std)):
                return (np.nan, np.nan)
            return b_raw, b_std

        raw_lo, raw_hi = boot_ci(
            lambda idx: _cluster_solve(idx)[0], len(xtx_a), n_boot=N_BOOT, seed=BOOT_SEED
        )
        std_lo, std_hi = boot_ci(
            lambda idx: _cluster_solve(idx)[1], len(xtx_a), n_boot=N_BOOT, seed=BOOT_SEED
        )
    else:
        raw_lo = raw_hi = std_lo = std_hi = np.nan

    out.update(
        n_pitchers_ge2=n_ge2,
        slope=float(beta_raw[target_idx]),
        slope_ci_lo=raw_lo,
        slope_ci_hi=raw_hi,
        std_beta=float(beta_std[target_idx]),
        std_beta_ci_lo=std_lo,
        std_beta_ci_hi=std_hi,
        analytic_p=p_val,
        r2=r2,
        max_orth_err=max_orth_err,
    )
    return out


def within_pitcher_partial_r_ci(
    df: pd.DataFrame, xcol: str, ycol: str, zcol: str
) -> tuple[float, float, float, int]:
    """Within-pitcher partial r(x, y | z) via exact Schur-complement cluster bootstrap."""
    d = df.dropna(subset=[xcol, ycol, zcol, "session"]).copy()
    if len(d) < 5 or int(d["session"].nunique()) < 4:
        return (np.nan, np.nan, np.nan, 0)

    xc = d[xcol] - d.groupby("session")[xcol].transform("mean")
    yc = d[ycol] - d.groupby("session")[ycol].transform("mean")
    zc = d[zcol] - d.groupby("session")[zcol].transform("mean")
    r = partial_r(
        xc.to_numpy(dtype=float),
        yc.to_numpy(dtype=float),
        zc.to_numpy(dtype=float),
    )

    d = d.assign(_xc=xc, _yc=yc, _zc=zc)
    grams: list[np.ndarray] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        v = g[["_xc", "_yc", "_zc"]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        grams.append(v.T @ v)
    if len(grams) < 4 or n_ge2 < 3:
        return (r, np.nan, np.nan, n_ge2)
    grams_a = np.asarray(grams, dtype=float)

    def _cluster_pr(idx: np.ndarray) -> float:
        s = grams_a[idx].sum(axis=0)
        szz = float(s[2, 2])
        if szz <= 0.0 or not np.isfinite(szz):
            return np.nan
        sxx_z = float(s[0, 0] - (s[0, 2] * s[0, 2]) / szz)
        syy_z = float(s[1, 1] - (s[1, 2] * s[1, 2]) / szz)
        if sxx_z <= 0.0 or syy_z <= 0.0:
            return np.nan
        sxy_z = float(s[0, 1] - (s[0, 2] * s[1, 2]) / szz)
        return float(sxy_z / np.sqrt(sxx_z * syy_z))

    lo, hi = boot_ci(_cluster_pr, len(grams_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, n_ge2


def eval_between_pair(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    outcome: dict[str, str],
    pos: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Fit between-pitcher normalised & raw load models and context stats."""
    raw_col = outcome["raw_col"]
    norm_col = outcome["norm_col"]
    pcol = pos["col"]

    x_full = [pcol, SPEED_COL, HEIGHT_COL, MASS_COL]
    fit_norm = between_pitcher_ols_target(sub_ath, norm_col, x_full, target_idx=0)
    fit_raw = between_pitcher_ols_target(sub_ath, raw_col, x_full, target_idx=0)
    fit_norm_spd = between_pitcher_ols_target(
        sub_ath, norm_col, [pcol, SPEED_COL], target_idx=0
    )

    sa_full = sub_ath.dropna(subset=[norm_col, raw_col] + x_full)
    if len(sa_full) >= 7:
        pv = sa_full[pcol].to_numpy(dtype=float)
        z_shm = sa_full[[SPEED_COL, HEIGHT_COL, MASS_COL]].to_numpy(dtype=float)
        pr_n, pr_n_lo, pr_n_hi, _ = safe_boot_r_ci(
            pv, sa_full[norm_col].to_numpy(dtype=float), z_shm
        )
        pr_r, pr_r_lo, pr_r_hi, _ = safe_boot_r_ci(
            pv, sa_full[raw_col].to_numpy(dtype=float), z_shm
        )
    else:
        pr_n = pr_n_lo = pr_n_hi = np.nan
        pr_r = pr_r_lo = pr_r_hi = np.nan

    sa_spd = sub_ath.dropna(subset=[pcol, SPEED_COL, norm_col, raw_col])
    if len(sa_spd) >= 5:
        pv_s = sa_spd[pcol].to_numpy(dtype=float)
        sp_s = sa_spd[SPEED_COL].to_numpy(dtype=float)
        yn_s = sa_spd[norm_col].to_numpy(dtype=float)
        yr_s = sa_spd[raw_col].to_numpy(dtype=float)
        r_spd, r_spd_lo, r_spd_hi, _ = safe_boot_r_ci(pv_s, sp_s)
        r_ln, r_ln_lo, r_ln_hi, _ = safe_boot_r_ci(pv_s, yn_s)
        r_lr, r_lr_lo, r_lr_hi, _ = safe_boot_r_ci(pv_s, yr_s)
        r_eff, r_eff_lo, r_eff_hi, _, _, _ = boot_eff_r_ci(pv_s, sp_s, yn_s)
    else:
        r_spd = r_spd_lo = r_spd_hi = np.nan
        r_ln = r_ln_lo = r_ln_hi = np.nan
        r_lr = r_lr_lo = r_lr_hi = np.nan
        r_eff = r_eff_lo = r_eff_hi = np.nan

    n_pitches_valid = int(sub_df.dropna(subset=[norm_col, raw_col] + x_full).shape[0])
    return dict(
        subset=subset_name,
        outcome=outcome["key"],
        outcome_raw_col=raw_col,
        outcome_norm_col=norm_col,
        outcome_label=LOCAL_LABELS[norm_col],
        position_id=pos["id"],
        position=pcol,
        position_label=LOCAL_LABELS[pcol],
        level="between_pitchers",
        model_formula="load ~ position + pitch_speed_mph + session_height_m + session_mass_kg",
        n_pitchers=int(fit_norm["n_pitchers"]),
        n_pitches=n_pitches_valid,
        n_pitchers_ge2=np.nan,
        std_beta=float(fit_norm["std_beta"]),
        std_beta_ci_lo=float(fit_norm["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit_norm["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit_norm["std_beta_ci_lo"]), float(fit_norm["std_beta_ci_hi"])
        ),
        norm_slope_nm_per_kgm_deg=float(fit_norm["slope"]),
        norm_slope_ci_lo=float(fit_norm["slope_ci_lo"]),
        norm_slope_ci_hi=float(fit_norm["slope_ci_hi"]),
        partial_r_norm=pr_n,
        partial_r_norm_ci_lo=pr_n_lo,
        partial_r_norm_ci_hi=pr_n_hi,
        r2_norm=float(fit_norm["r2"]),
        analytic_p_norm=float(fit_norm["analytic_p"]),
        max_orth_err_norm=float(fit_norm["max_orth_err"]),
        raw_slope_nm_per_deg=float(fit_raw["slope"]),
        raw_slope_ci_lo=float(fit_raw["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit_raw["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit_raw["slope_ci_lo"]), float(fit_raw["slope_ci_hi"])
        ),
        raw_std_beta=float(fit_raw["std_beta"]),
        raw_std_beta_ci_lo=float(fit_raw["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit_raw["std_beta_ci_hi"]),
        partial_r_raw=pr_r,
        partial_r_raw_ci_lo=pr_r_lo,
        partial_r_raw_ci_hi=pr_r_hi,
        r2_raw=float(fit_raw["r2"]),
        analytic_p_raw=float(fit_raw["analytic_p"]),
        max_orth_err_raw=float(fit_raw["max_orth_err"]),
        std_beta_norm_spd_only=float(fit_norm_spd["std_beta"]),
        std_beta_norm_spd_only_ci_lo=float(fit_norm_spd["std_beta_ci_lo"]),
        std_beta_norm_spd_only_ci_hi=float(fit_norm_spd["std_beta_ci_hi"]),
        r_eff_speed_given_load_norm=r_eff,
        r_eff_ci_lo=r_eff_lo,
        r_eff_ci_hi=r_eff_hi,
        r_pos_speed=r_spd,
        r_pos_speed_ci_lo=r_spd_lo,
        r_pos_speed_ci_hi=r_spd_hi,
        r_pos_load_norm=r_ln,
        r_pos_load_norm_ci_lo=r_ln_lo,
        r_pos_load_norm_ci_hi=r_ln_hi,
        r_pos_load_raw=r_lr,
        r_pos_load_raw_ci_lo=r_lr_lo,
        r_pos_load_raw_ci_hi=r_lr_hi,
    )


def eval_within_pair(
    sub_df: pd.DataFrame,
    outcome: dict[str, str],
    pos: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Fit within-pitcher (pitcher-centred) normalised & raw load models and context stats."""
    raw_col = outcome["raw_col"]
    norm_col = outcome["norm_col"]
    pcol = pos["col"]

    x_wtn = [pcol, SPEED_COL]
    fit_norm = within_pitcher_ols_target(sub_df, norm_col, x_wtn, target_idx=0)
    fit_raw = within_pitcher_ols_target(sub_df, raw_col, x_wtn, target_idx=0)

    pr_n, pr_n_lo, pr_n_hi, _ = within_pitcher_partial_r_ci(
        sub_df, pcol, norm_col, SPEED_COL
    )
    pr_r, pr_r_lo, pr_r_hi, _ = within_pitcher_partial_r_ci(
        sub_df, pcol, raw_col, SPEED_COL
    )
    r_spd, r_spd_lo, r_spd_hi, _, _ = safe_within_pitcher_r(sub_df, pcol, SPEED_COL)
    r_ln, r_ln_lo, r_ln_hi, _, _ = safe_within_pitcher_r(sub_df, pcol, norm_col)
    r_lr, r_lr_lo, r_lr_hi, _, _ = safe_within_pitcher_r(sub_df, pcol, raw_col)

    return dict(
        subset=subset_name,
        outcome=outcome["key"],
        outcome_raw_col=raw_col,
        outcome_norm_col=norm_col,
        outcome_label=LOCAL_LABELS[norm_col],
        position_id=pos["id"],
        position=pcol,
        position_label=LOCAL_LABELS[pcol],
        level="within_pitcher",
        model_formula="load ~ position + pitch_speed_mph (pitcher-centred)",
        n_pitchers=int(fit_norm["n_pitchers"]),
        n_pitches=int(fit_norm["n_pitches"]),
        n_pitchers_ge2=int(fit_norm["n_pitchers_ge2"]),
        std_beta=float(fit_norm["std_beta"]),
        std_beta_ci_lo=float(fit_norm["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit_norm["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit_norm["std_beta_ci_lo"]), float(fit_norm["std_beta_ci_hi"])
        ),
        norm_slope_nm_per_kgm_deg=float(fit_norm["slope"]),
        norm_slope_ci_lo=float(fit_norm["slope_ci_lo"]),
        norm_slope_ci_hi=float(fit_norm["slope_ci_hi"]),
        partial_r_norm=pr_n,
        partial_r_norm_ci_lo=pr_n_lo,
        partial_r_norm_ci_hi=pr_n_hi,
        r2_norm=float(fit_norm["r2"]),
        analytic_p_norm=float(fit_norm["analytic_p"]),
        max_orth_err_norm=float(fit_norm["max_orth_err"]),
        raw_slope_nm_per_deg=float(fit_raw["slope"]),
        raw_slope_ci_lo=float(fit_raw["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit_raw["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit_raw["slope_ci_lo"]), float(fit_raw["slope_ci_hi"])
        ),
        raw_std_beta=float(fit_raw["std_beta"]),
        raw_std_beta_ci_lo=float(fit_raw["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit_raw["std_beta_ci_hi"]),
        partial_r_raw=pr_r,
        partial_r_raw_ci_lo=pr_r_lo,
        partial_r_raw_ci_hi=pr_r_hi,
        r2_raw=float(fit_raw["r2"]),
        analytic_p_raw=float(fit_raw["analytic_p"]),
        max_orth_err_raw=float(fit_raw["max_orth_err"]),
        std_beta_norm_spd_only=np.nan,
        std_beta_norm_spd_only_ci_lo=np.nan,
        std_beta_norm_spd_only_ci_hi=np.nan,
        r_eff_speed_given_load_norm=np.nan,
        r_eff_ci_lo=np.nan,
        r_eff_ci_hi=np.nan,
        r_pos_speed=r_spd,
        r_pos_speed_ci_lo=r_spd_lo,
        r_pos_speed_ci_hi=r_spd_hi,
        r_pos_load_norm=r_ln,
        r_pos_load_norm_ci_lo=r_ln_lo,
        r_pos_load_norm_ci_hi=r_ln_hi,
        r_pos_load_raw=r_lr,
        r_pos_load_raw_ci_lo=r_lr_lo,
        r_pos_load_raw_ci_hi=r_lr_hi,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    # ---------------- 1. Load POI & metadata ----------------
    pos_cols = [p["col"] for p in POSITIONS]
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        SHD_IR_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ] + pos_cols
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")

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
        MASS_COL,
        HEIGHT_COL,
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

    # Exact load normalisation from analyze_elbow_varus_efficiency.py: moment / (mass_kg * height_m)
    df["bw_x_h_kgm"] = df[MASS_COL] * df[HEIGHT_COL]
    df.loc[~(df["bw_x_h_kgm"] > 0), "bw_x_h_kgm"] = np.nan
    df[VARUS_NORM_COL] = df[VARUS_COL] / df["bw_x_h_kgm"]
    df[SHD_IR_NORM_COL] = df[SHD_IR_COL] / df["bw_x_h_kgm"]

    bwh_const = bool(
        (df.groupby("session")["bw_x_h_kgm"].nunique(dropna=True) <= 1).all()
    )
    add_check("bw_x_h_constant_within_session", bwh_const, bwh_const)

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    # ---------------- 2. Validate outcomes & positions by handedness ----------------
    outcome_val_parts: list[str] = []
    all_loads_sign_ok = True
    for oc in OUTCOMES:
        rc = oc["raw_col"]
        nc = oc["norm_col"]
        n_ok = int(df[rc].notna().sum())
        med_r = float(df.loc[df["p_throws"] == "R", rc].median())
        med_l = float(df.loc[df["p_throws"] == "L", rc].median())
        min_r = float(df.loc[df["p_throws"] == "R", rc].min())
        min_l = float(df.loc[df["p_throws"] == "L", rc].min())
        med_nr = float(df.loc[df["p_throws"] == "R", nc].median())
        med_nl = float(df.loc[df["p_throws"] == "L", nc].median())
        sign_ok = bool(
            np.isfinite(med_r) and np.isfinite(med_l) and med_r > 0.0 and med_l > 0.0
        )
        all_loads_sign_ok = all_loads_sign_ok and sign_ok
        add_check(f"{oc['key']}_n_non_missing", f"{n_ok}/{len(df)}", n_ok > 0)
        add_check(
            f"{oc['key']}_sign_positive_R_L",
            f"R={med_r:.2f} (min={min_r:.2f}), L={med_l:.2f} (min={min_l:.2f}) Nm; "
            f"norm R={med_nr:.3f}, L={med_nl:.3f} Nm/(kg*m)",
            sign_ok,
        )
        outcome_val_parts.append(
            f"{oc['key']} n={n_ok}/{len(df)} med R={med_r:.1f}/L={med_l:.1f} Nm "
            f"(norm {med_nr:.3f}/{med_nl:.3f})"
        )

    for pos in POSITIONS:
        pcol = pos["col"]
        n_ok = int(df[pcol].notna().sum())
        med_r = float(df.loc[df["p_throws"] == "R", pcol].median())
        med_l = float(df.loc[df["p_throws"] == "L", pcol].median())
        pos_ok = bool(n_ok > 0 and np.isfinite(med_r) and np.isfinite(med_l))
        if pcol != "shoulder_external_rotation_fp":
            pos_ok = bool(pos_ok and med_r > 0.0 and med_l > 0.0)
        add_check(
            f"{pos['id']}_{pcol}_R_L",
            f"n={n_ok}/{len(df)}, med R={med_r:.2f}, L={med_l:.2f} deg",
            pos_ok,
        )

    print(
        f"Validate loads: {' | '.join(outcome_val_parts)} | "
        f"sign_consistent={'PASS' if all_loads_sign_ok else 'FAIL'}"
    )
    if not all_loads_sign_ok:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: inconsistent or non-positive load medians by handedness.")

    # ---------------- 3. Pitcher-mean table ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        "bw_x_h_kgm",
        SPEED_COL,
        VARUS_COL,
        VARUS_NORM_COL,
        SHD_IR_COL,
        SHD_IR_NORM_COL,
    ] + pos_cols
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    # ---------------- 4. Fit between- & within-pitcher models ----------------
    model_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        for oc in OUTCOMES:
            for pos in POSITIONS:
                model_rows.append(
                    eval_between_pair(sub_ath, sub_df, oc, pos, subset_name)
                )
                model_rows.append(
                    eval_within_pair(sub_df, oc, pos, subset_name)
                )

    models_df = pd.DataFrame(model_rows)

    all_models = models_df[models_df["subset"] == "all"]
    max_orth_all = float(
        np.nanmax(
            np.concatenate(
                [
                    all_models["max_orth_err_norm"].to_numpy(dtype=float),
                    all_models["max_orth_err_raw"].to_numpy(dtype=float),
                ]
            )
        )
    )
    add_check(
        "ols_normal_eq_orthogonality",
        f"max|X^T r|={max_orth_all:.2e}",
        np.isfinite(max_orth_all) and max_orth_all < 1e-7,
    )

    # ---------------- 5. P4 MER -> varus reproduction check vs prior note ----------------
    p4_btw = all_models[
        (all_models["outcome"] == "elbow_varus")
        & (all_models["position_id"] == "P4")
        & (all_models["level"] == "between_pitchers")
    ].iloc[0]
    p4_wtn = all_models[
        (all_models["outcome"] == "elbow_varus")
        & (all_models["position_id"] == "P4")
        & (all_models["level"] == "within_pitcher")
    ].iloc[0]

    p4_btw_slope_ok = bool(
        abs(float(p4_btw["raw_slope_nm_per_deg"]) - PRIOR_P4_REF["btw_raw_slope"]) < 0.02
    )
    p4_btw_pr_ok = bool(
        abs(float(p4_btw["partial_r_raw"]) - PRIOR_P4_REF["btw_partial_r"]) < 0.02
    )
    p4_btw_eff_ok = bool(
        abs(float(p4_btw["r_eff_speed_given_load_norm"]) - PRIOR_P4_REF["btw_r_eff"]) < 0.02
    )
    p4_wtn_slope_ok = bool(
        abs(float(p4_wtn["raw_slope_nm_per_deg"]) - PRIOR_P4_REF["wtn_raw_slope"]) < 0.02
    )
    add_check(
        "p4_mer_varus_repro_btw_raw_slope",
        f"{p4_btw['raw_slope_nm_per_deg']:+.3f} [{p4_btw['raw_slope_ci_lo']:+.3f},{p4_btw['raw_slope_ci_hi']:+.3f}] "
        f"(ref {PRIOR_P4_REF['btw_raw_slope']:+.2f})",
        p4_btw_slope_ok,
    )
    add_check(
        "p4_mer_varus_repro_btw_partial_r",
        f"{p4_btw['partial_r_raw']:+.3f} (ref {PRIOR_P4_REF['btw_partial_r']:+.2f})",
        p4_btw_pr_ok,
    )
    add_check(
        "p4_mer_varus_repro_btw_r_eff",
        f"{p4_btw['r_eff_speed_given_load_norm']:+.3f} [{p4_btw['r_eff_ci_lo']:+.3f},{p4_btw['r_eff_ci_hi']:+.3f}] "
        f"(ref {PRIOR_P4_REF['btw_r_eff']:+.2f})",
        p4_btw_eff_ok,
    )
    add_check(
        "p4_mer_varus_repro_wtn_raw_slope",
        f"{p4_wtn['raw_slope_nm_per_deg']:+.3f} [{p4_wtn['raw_slope_ci_lo']:+.3f},{p4_wtn['raw_slope_ci_hi']:+.3f}] "
        f"(ref {PRIOR_P4_REF['wtn_raw_slope']:+.2f})",
        p4_wtn_slope_ok,
    )

    # ---------------- 6. Split-half (sorted sessions, default_rng(51)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed51",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    outcome_map = {oc["key"]: oc for oc in OUTCOMES}
    pos_map = {p["id"]: p for p in POSITIONS}

    triggered = all_models[
        all_models["std_beta_ci_excl_0"].astype(bool)
        | all_models["raw_slope_ci_excl_0"].astype(bool)
    ]

    split_rows: list[dict[str, object]] = []
    for _, row in triggered.iterrows():
        oc = outcome_map[str(row["outcome"])]
        pos = pos_map[str(row["position_id"])]
        lvl = str(row["level"])
        std_ex = bool(row["std_beta_ci_excl_0"])
        raw_ex = bool(row["raw_slope_ci_excl_0"])
        trig_by = "both" if (std_ex and raw_ex) else ("std_beta" if std_ex else "raw_slope")

        half_recs: list[dict[str, object]] = []
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr]
            sub_d = df[df["session"].isin(sess_arr)]
            if lvl == "between_pitchers":
                res = eval_between_pair(sub_a, sub_d, oc, pos, half_name)
            else:
                res = eval_within_pair(sub_d, oc, pos, half_name)

            half_recs.append(
                dict(
                    outcome=oc["key"],
                    outcome_label=LOCAL_LABELS[oc["norm_col"]],
                    position_id=pos["id"],
                    position=pos["col"],
                    position_label=LOCAL_LABELS[pos["col"]],
                    level=lvl,
                    triggered_by=trig_by,
                    half=half_name,
                    n_pitchers=res["n_pitchers"],
                    n_pitches=res["n_pitches"],
                    n_pitchers_ge2=res["n_pitchers_ge2"],
                    std_beta=res["std_beta"],
                    std_beta_ci_lo=res["std_beta_ci_lo"],
                    std_beta_ci_hi=res["std_beta_ci_hi"],
                    std_beta_ci_excl_0=res["std_beta_ci_excl_0"],
                    norm_slope_nm_per_kgm_deg=res["norm_slope_nm_per_kgm_deg"],
                    norm_slope_ci_lo=res["norm_slope_ci_lo"],
                    norm_slope_ci_hi=res["norm_slope_ci_hi"],
                    raw_slope_nm_per_deg=res["raw_slope_nm_per_deg"],
                    raw_slope_ci_lo=res["raw_slope_ci_lo"],
                    raw_slope_ci_hi=res["raw_slope_ci_hi"],
                    raw_slope_ci_excl_0=res["raw_slope_ci_excl_0"],
                    raw_std_beta=res["raw_std_beta"],
                    raw_std_beta_ci_lo=res["raw_std_beta_ci_lo"],
                    raw_std_beta_ci_hi=res["raw_std_beta_ci_hi"],
                    partial_r_norm=res["partial_r_norm"],
                    partial_r_norm_ci_lo=res["partial_r_norm_ci_lo"],
                    partial_r_norm_ci_hi=res["partial_r_norm_ci_hi"],
                    partial_r_raw=res["partial_r_raw"],
                    partial_r_raw_ci_lo=res["partial_r_raw_ci_lo"],
                    partial_r_raw_ci_hi=res["partial_r_raw_ci_hi"],
                    r_pos_speed=res["r_pos_speed"],
                    r_pos_speed_ci_lo=res["r_pos_speed_ci_lo"],
                    r_pos_speed_ci_hi=res["r_pos_speed_ci_hi"],
                )
            )

        h1, h2 = half_recs[0], half_recs[1]
        std_pass = bool(
            h1["std_beta_ci_excl_0"]
            and h2["std_beta_ci_excl_0"]
            and (np.sign(float(h1["std_beta"])) == np.sign(float(h2["std_beta"])))
        )
        raw_pass = bool(
            h1["raw_slope_ci_excl_0"]
            and h2["raw_slope_ci_excl_0"]
            and (
                np.sign(float(h1["raw_slope_nm_per_deg"]))
                == np.sign(float(h2["raw_slope_nm_per_deg"]))
            )
        )
        for rec in half_recs:
            rec["std_beta_both_halves_excl_0_same_sign"] = std_pass
            rec["raw_slope_both_halves_excl_0_same_sign"] = raw_pass
            split_rows.append(rec)

    split_cols = [
        "outcome",
        "outcome_label",
        "position_id",
        "position",
        "position_label",
        "level",
        "triggered_by",
        "half",
        "n_pitchers",
        "n_pitches",
        "n_pitchers_ge2",
        "std_beta",
        "std_beta_ci_lo",
        "std_beta_ci_hi",
        "std_beta_ci_excl_0",
        "norm_slope_nm_per_kgm_deg",
        "norm_slope_ci_lo",
        "norm_slope_ci_hi",
        "raw_slope_nm_per_deg",
        "raw_slope_ci_lo",
        "raw_slope_ci_hi",
        "raw_slope_ci_excl_0",
        "raw_std_beta",
        "raw_std_beta_ci_lo",
        "raw_std_beta_ci_hi",
        "partial_r_norm",
        "partial_r_norm_ci_lo",
        "partial_r_norm_ci_hi",
        "partial_r_raw",
        "partial_r_raw_ci_lo",
        "partial_r_raw_ci_hi",
        "r_pos_speed",
        "r_pos_speed_ci_lo",
        "r_pos_speed_ci_hi",
        "std_beta_both_halves_excl_0_same_sign",
        "raw_slope_both_halves_excl_0_same_sign",
    ]
    split_df = pd.DataFrame(split_rows, columns=split_cols)

    # ---------------- 7. Save CSVs (3 files) ----------------
    checks_df = pd.DataFrame(checks)
    models_df.to_csv(
        OUT_DIR / "arm_position_load_models.csv", index=False, encoding="utf-8-sig"
    )
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"norm=moment/(mass_kg*height_m) [Nm/(kg*m)]"
    )
    print(
        f"P4 MER->varus repro: btw raw={p4_btw['raw_slope_nm_per_deg']:+.3f} "
        f"[{p4_btw['raw_slope_ci_lo']:+.3f},{p4_btw['raw_slope_ci_hi']:+.3f}] Nm/deg (ref -0.70), "
        f"pr={p4_btw['partial_r_raw']:+.3f} (ref -0.46), "
        f"r_eff={p4_btw['r_eff_speed_given_load_norm']:+.3f} (ref +0.45) | "
        f"wtn raw={p4_wtn['raw_slope_nm_per_deg']:+.3f} "
        f"[{p4_wtn['raw_slope_ci_lo']:+.3f},{p4_wtn['raw_slope_ci_hi']:+.3f}] Nm/deg (ref +0.15)"
    )

    for oc in OUTCOMES:
        for pos in POSITIONS:
            b = all_models[
                (all_models["outcome"] == oc["key"])
                & (all_models["position_id"] == pos["id"])
                & (all_models["level"] == "between_pitchers")
            ].iloc[0]
            w = all_models[
                (all_models["outcome"] == oc["key"])
                & (all_models["position_id"] == pos["id"])
                & (all_models["level"] == "within_pitcher")
            ].iloc[0]
            b_flag = "*" if (b["std_beta_ci_excl_0"] or b["raw_slope_ci_excl_0"]) else " "
            w_flag = "*" if (w["std_beta_ci_excl_0"] or w["raw_slope_ci_excl_0"]) else " "
            print(
                f"[{oc['key']:11s}] {pos['id']} {pos['col']:33s} | "
                f"btw{b_flag} stdB={b['std_beta']:+.3f}[{b['std_beta_ci_lo']:+.3f},{b['std_beta_ci_hi']:+.3f}] "
                f"raw={b['raw_slope_nm_per_deg']:+.3f}[{b['raw_slope_ci_lo']:+.3f},{b['raw_slope_ci_hi']:+.3f}]Nm/d "
                f"r_spd={b['r_pos_speed']:+.3f} | "
                f"wtn{w_flag} stdB={w['std_beta']:+.3f}[{w['std_beta_ci_lo']:+.3f},{w['std_beta_ci_hi']:+.3f}] "
                f"raw={w['raw_slope_nm_per_deg']:+.3f}[{w['raw_slope_ci_lo']:+.3f},{w['raw_slope_ci_hi']:+.3f}]Nm/d "
                f"r_spd={w['r_pos_speed']:+.3f}"
            )

    if split_df.empty:
        print(f"SplitHalf(seed={SPLIT_SEED}): no position CI excluded 0.")
    else:
        for (oc_k, pid, lvl), grp in split_df.groupby(
            ["outcome", "position_id", "level"], sort=False
        ):
            h1 = grp[grp["half"] == "half_1"].iloc[0]
            h2 = grp[grp["half"] == "half_2"].iloc[0]
            print(
                f"SplitHalf(seed={SPLIT_SEED}) [{oc_k:11s}] {pid} {lvl:16s} ({h1['triggered_by']}): "
                f"H1(n={int(h1['n_pitchers'])}) stdB={h1['std_beta']:+.3f}[{h1['std_beta_ci_lo']:+.3f},{h1['std_beta_ci_hi']:+.3f}] "
                f"raw={h1['raw_slope_nm_per_deg']:+.3f}[{h1['raw_slope_ci_lo']:+.3f},{h1['raw_slope_ci_hi']:+.3f}] | "
                f"H2(n={int(h2['n_pitchers'])}) stdB={h2['std_beta']:+.3f}[{h2['std_beta_ci_lo']:+.3f},{h2['std_beta_ci_hi']:+.3f}] "
                f"raw={h2['raw_slope_nm_per_deg']:+.3f}[{h2['raw_slope_ci_lo']:+.3f},{h2['raw_slope_ci_hi']:+.3f}] | "
                f"pass_std={bool(h1['std_beta_both_halves_excl_0_same_sign'])} "
                f"pass_raw={bool(h1['raw_slope_both_halves_excl_0_same_sign'])}"
            )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
