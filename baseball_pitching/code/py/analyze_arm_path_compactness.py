"""Analyze whether PKH->FP arm-path compactness ("short" vs "long") relates to pitch speed or joint load.

Research question:
  Does a "short/compact" vs "long" throwing-arm path during the PKH->FP
  take-away window (`[pkh_time, fp_poi_time]`) relate to pitch speed
  (`pitch_speed_mph`) or throwing-arm joint load (`elbow_varus_moment` and
  `shoulder_internal_rotation_moment`)?

Prior overlap check (結論/細節):
  - No prior note examines PKH->FP take-away arm-path compactness (A1, A2) vs
    pitch speed or throwing-arm joint load.
  - Glove-elbow notes (e.g. `控制抬腳屈曲後的手套肘淨功與落地屈肘.md`,
    `跨步手套肘淨功與落地屈肘.md`) analyze the glove arm (`glove_elbow_angle_x`),
    not the throwing arm.
  - Throwing-arm elbow-flexion notes examine later events (`最大外旋肘屈曲與放球本壘向腕速.md`
    at MER; `放球投球肘屈曲與球速.md` at BR; `落地前臂旋前與球速.md` uses
    `elbow_flexion_fp` only as a covariate).
  - `放球時手臂與肩旋轉平面與球速.md` screened FP elbow flexion vs speed (no load,
    no PKH->FP path); `肘內翻力矩與球速的取捨.md` screened between-pitcher FP elbow
    flexion against varus speed-efficiency residual only (no shoulder IR, no
    within-pitcher model, no A1/A2).
  - `analyze_arm_position_joint_load.py` analyzed POI shoulder positions P1-P4
    vs joint load; this script reuses its statistical helpers and load
    normalisation without duplicating P1-P4.

Data & convention rules (per AGENTS.md):
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Left-handers (`p_throws == "L"`): `joint_angles.csv` is mirrored to the
    right-handed convention; `landmarks.csv` is NOT mirrored. Euclidean 3D
    segment and hand-to-shoulder distances are invariant under y-reflection
    `M = diag(1, -1, 1)` (explicitly verified in `checks.csv`).
  - `elbow_angle_x` sign (README.md): Flexion (+) / Extension (-).
  - Load normalisation (from `analyze_arm_position_joint_load.py`):
    raw POI moment (Nm) / (`session_mass_kg * session_height_m`), units `Nm/(kg*m)`.
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata).
  - Pitcher / pitcher-cluster bootstrap: N = 2000, seed = 0.
  - Split-half: sorted sessions shuffled with `np.random.default_rng(52)` for any
    all-pitcher primary CI excluding 0.

Pre-stated predictors (per pitch, window `[pkh_time, fp_poi_time]`):
  - A1 (`min_elbow_flexion_pkh_fp`): min `elbow_angle_x` in `[pkh_time, fp_poi_time]`
    (Flexion (+)/Extension (-); lower = more extended / longer take-away).
  - A2 (`max_hand_shoulder_dist_norm_pkh_fp`): max `||hand_jc - shoulder_jc||`
    in `[pkh_time, fp_poi_time]` normalised by pitcher median arm length
    (`||elbow_jc - shoulder_jc|| + ||wrist_jc - elbow_jc|| + ||hand_jc - wrist_jc||`,
    per-pitch median in `[pkh_time, fp_poi_time]` then median per pitcher;
    higher = longer / less compact arm path).
  - A3 (`elbow_flexion_fp`): POI `elbow_flexion_fp` (validated vs `joint_angles.csv`
    `elbow_angle_x` at `fp_poi_time`).

Outcomes & models (between pitchers & within pitcher):
  1. `pitch_speed`: unadjusted `pitch_speed_mph ~ metric` (r, slope, std_beta).
  2. `pitch_speed_ctrl`: partial r & OLS for `pitch_speed_mph` controlling
     `pkh_fp_ms` and `elbow_flexion_fp` (A3) for A1 & A2; controlling `pkh_fp_ms`
     only for A3 (since A3 is the predictor).
  3. `elbow_varus` & `shoulder_ir`: normalised `Nm/(kg*m)` and raw `Nm` load
     controlling `pitch_speed_mph + session_height_m + session_mass_kg` between
     pitchers, and `pitch_speed_mph` within pitcher.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/arm_path_compactness_outputs/
    1. `arm_path_compactness_models.csv`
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

from analyze_arm_position_joint_load import (
    BOOT_SEED,
    DATA_DIR,
    HEIGHT_COL,
    LOCAL_LABELS,
    MASS_COL,
    N_BOOT,
    OUTCOMES as LOAD_OUTCOMES,
    SHD_IR_COL,
    SHD_IR_NORM_COL,
    SPEED_COL,
    VARUS_COL,
    VARUS_NORM_COL,
    between_pitcher_ols_target,
    boot_eff_r_ci,
    ci_excludes_zero,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
    within_pitcher_ols_target,
    within_pitcher_partial_r_ci,
)
from analyze_kinematic_sequence import near, within_pitcher_partial_r_multi

OUT_DIR = HERE / "arm_path_compactness_outputs"
SPLIT_SEED = 52

A1_COL = "min_elbow_flexion_pkh_fp"
A2_COL = "max_hand_shoulder_dist_norm_pkh_fp"
A3_COL = "elbow_flexion_fp"
DUR_COL = "pkh_fp_ms"

LM_POINTS = ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc")

METRICS: list[dict[str, str]] = [
    dict(
        id="A1",
        col=A1_COL,
        unit="deg",
        note="min elbow flexion in [pkh_time, fp_poi_time]; lower = more extended",
    ),
    dict(
        id="A2",
        col=A2_COL,
        unit="arm_len",
        note="max |hand_jc - shoulder_jc| in [pkh_time, fp_poi_time] / pitcher median arm length",
    ),
    dict(
        id="A3",
        col=A3_COL,
        unit="deg",
        note="POI elbow_flexion_fp (validated vs joint_angles elbow_angle_x at fp_poi_time)",
    ),
]

METRIC_LABELS: dict[str, str] = {
    **LOCAL_LABELS,
    A1_COL: "Min Elbow Flexion PKH-to-FP (Flexion (+)/Extension (-), lower = more extended, deg)",
    A2_COL: (
        "Max Hand-to-Shoulder Distance PKH-to-FP "
        "(Longer (+)/More Compact (-), fraction of arm length)"
    ),
    A3_COL: "Elbow Flexion at FP (Flexion (+)/Extension (-), deg)",
    DUR_COL: "PKH-to-FP Duration (ms)",
    "pitch_speed_ctrl": (
        "Pitch Speed (mph, controlled for PKH-to-FP duration and FP elbow flexion)"
    ),
}


def safe_within_pitcher_partial_r(
    df: pd.DataFrame, xcol: str, ycol: str, zcols: list[str]
) -> tuple[float, float, float, int]:
    """Within-pitcher partial r(x, y | zcols) reusing exact cluster-bootstrap helpers."""
    if not zcols:
        r, lo, hi, n_ge2, _ = safe_within_pitcher_r(df, xcol, ycol)
        return r, lo, hi, n_ge2
    if len(zcols) == 1:
        return within_pitcher_partial_r_ci(df, xcol, ycol, zcols[0])

    cols = [xcol, ycol] + list(zcols)
    d = df.dropna(subset=cols + ["session"])
    if len(d) < 5 + len(zcols) or int(d["session"].nunique()) < 4:
        return (np.nan, np.nan, np.nan, 0)
    n_ge2 = int((d.groupby("session").size() >= 2).sum())
    if n_ge2 < max(3, len(zcols) + 1):
        return (np.nan, np.nan, np.nan, n_ge2)
    return within_pitcher_partial_r_multi(d, xcol, ycol, list(zcols))


def _speed_ctrl_cols(metric_col: str) -> list[str]:
    """Pre-stated speed covariates: PKH->FP duration and A3 (duration only when metric is A3)."""
    return [DUR_COL] if metric_col == A3_COL else [DUR_COL, A3_COL]


def eval_speed_between(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    subset_name: str,
    controlled: bool,
) -> dict[str, object]:
    """Evaluate between-pitcher pitch-speed association (unadjusted or controlled)."""
    mcol = metric["col"]
    zcols = _speed_ctrl_cols(mcol) if controlled else []
    xcols = [mcol] + zcols
    fit = between_pitcher_ols_target(sub_ath, SPEED_COL, xcols, target_idx=0)

    sa = sub_ath.dropna(subset=[SPEED_COL] + xcols)
    if len(sa) >= 4 + len(zcols):
        xv = sa[mcol].to_numpy(dtype=float)
        yv = sa[SPEED_COL].to_numpy(dtype=float)
        zv = sa[zcols].to_numpy(dtype=float) if zcols else None
        pr, pr_lo, pr_hi, _ = safe_boot_r_ci(xv, yv, zv)
    else:
        pr = pr_lo = pr_hi = np.nan

    # Companion single-covariate partial r's for A1 & A2 in controlled speed rows
    pr_dur = pr_dur_lo = pr_dur_hi = np.nan
    pr_a3 = pr_a3_lo = pr_a3_hi = np.nan
    if controlled:
        sa_dur = sub_ath.dropna(subset=[SPEED_COL, mcol, DUR_COL])
        if len(sa_dur) >= 5:
            pr_dur, pr_dur_lo, pr_dur_hi, _ = safe_boot_r_ci(
                sa_dur[mcol].to_numpy(dtype=float),
                sa_dur[SPEED_COL].to_numpy(dtype=float),
                sa_dur[[DUR_COL]].to_numpy(dtype=float),
            )
        if mcol != A3_COL:
            sa_a3 = sub_ath.dropna(subset=[SPEED_COL, mcol, A3_COL])
            if len(sa_a3) >= 5:
                pr_a3, pr_a3_lo, pr_a3_hi, _ = safe_boot_r_ci(
                    sa_a3[mcol].to_numpy(dtype=float),
                    sa_a3[SPEED_COL].to_numpy(dtype=float),
                    sa_a3[[A3_COL]].to_numpy(dtype=float),
                )

    n_pitches_valid = int(sub_df.dropna(subset=[SPEED_COL] + xcols).shape[0])
    outcome_key = "pitch_speed_ctrl" if controlled else "pitch_speed"
    formula = (
        f"{SPEED_COL} ~ {' + '.join(xcols)}"
        if controlled
        else f"{SPEED_COL} ~ {mcol}"
    )
    if controlled and mcol == A3_COL:
        formula += " (A3 is predictor)"

    return dict(
        subset=subset_name,
        outcome=outcome_key,
        outcome_raw_col=SPEED_COL,
        outcome_norm_col=SPEED_COL,
        outcome_label=METRIC_LABELS[outcome_key if controlled else SPEED_COL],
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
        norm_slope=np.nan,
        norm_slope_ci_lo=np.nan,
        norm_slope_ci_hi=np.nan,
        raw_slope=float(fit["slope"]),
        raw_slope_ci_lo=float(fit["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        raw_slope_unit=f"mph/{metric['unit']}",
        raw_std_beta=float(fit["std_beta"]),
        raw_std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        partial_r_raw=pr,
        partial_r_raw_ci_lo=pr_lo,
        partial_r_raw_ci_hi=pr_hi,
        r2_primary=float(fit["r2"]),
        analytic_p_primary=float(fit["analytic_p"]),
        max_orth_err_primary=float(fit["max_orth_err"]),
        r2_raw=float(fit["r2"]),
        analytic_p_raw=float(fit["analytic_p"]),
        max_orth_err_raw=float(fit["max_orth_err"]),
        partial_r_ctrl_dur=pr_dur,
        partial_r_ctrl_dur_ci_lo=pr_dur_lo,
        partial_r_ctrl_dur_ci_hi=pr_dur_hi,
        partial_r_ctrl_a3=pr_a3,
        partial_r_ctrl_a3_ci_lo=pr_a3_lo,
        partial_r_ctrl_a3_ci_hi=pr_a3_hi,
        std_beta_norm_spd_only=np.nan,
        std_beta_norm_spd_only_ci_lo=np.nan,
        std_beta_norm_spd_only_ci_hi=np.nan,
        r_eff_speed_given_load_norm=np.nan,
        r_eff_ci_lo=np.nan,
        r_eff_ci_hi=np.nan,
        r_metric_speed=pr if not controlled else np.nan,
        r_metric_speed_ci_lo=pr_lo if not controlled else np.nan,
        r_metric_speed_ci_hi=pr_hi if not controlled else np.nan,
        r_metric_load_norm=np.nan,
        r_metric_load_norm_ci_lo=np.nan,
        r_metric_load_norm_ci_hi=np.nan,
        r_metric_load_raw=np.nan,
        r_metric_load_raw_ci_lo=np.nan,
        r_metric_load_raw_ci_hi=np.nan,
    )


def eval_speed_within(
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    subset_name: str,
    controlled: bool,
) -> dict[str, object]:
    """Evaluate within-pitcher pitch-speed association (unadjusted or controlled)."""
    mcol = metric["col"]
    zcols = _speed_ctrl_cols(mcol) if controlled else []
    xcols = [mcol] + zcols
    fit = within_pitcher_ols_target(sub_df, SPEED_COL, xcols, target_idx=0)
    pr, pr_lo, pr_hi, _ = safe_within_pitcher_partial_r(sub_df, mcol, SPEED_COL, zcols)

    pr_dur = pr_dur_lo = pr_dur_hi = np.nan
    pr_a3 = pr_a3_lo = pr_a3_hi = np.nan
    if controlled:
        pr_dur, pr_dur_lo, pr_dur_hi, _ = safe_within_pitcher_partial_r(
            sub_df, mcol, SPEED_COL, [DUR_COL]
        )
        if mcol != A3_COL:
            pr_a3, pr_a3_lo, pr_a3_hi, _ = safe_within_pitcher_partial_r(
                sub_df, mcol, SPEED_COL, [A3_COL]
            )

    outcome_key = "pitch_speed_ctrl" if controlled else "pitch_speed"
    formula = (
        f"{SPEED_COL} ~ {' + '.join(xcols)} (pitcher-centred)"
        if controlled
        else f"{SPEED_COL} ~ {mcol} (pitcher-centred)"
    )
    if controlled and mcol == A3_COL:
        formula += " [A3 is predictor]"

    return dict(
        subset=subset_name,
        outcome=outcome_key,
        outcome_raw_col=SPEED_COL,
        outcome_norm_col=SPEED_COL,
        outcome_label=METRIC_LABELS[outcome_key if controlled else SPEED_COL],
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
        norm_slope=np.nan,
        norm_slope_ci_lo=np.nan,
        norm_slope_ci_hi=np.nan,
        raw_slope=float(fit["slope"]),
        raw_slope_ci_lo=float(fit["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        raw_slope_unit=f"mph/{metric['unit']}",
        raw_std_beta=float(fit["std_beta"]),
        raw_std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        partial_r_raw=pr,
        partial_r_raw_ci_lo=pr_lo,
        partial_r_raw_ci_hi=pr_hi,
        r2_primary=float(fit["r2"]),
        analytic_p_primary=float(fit["analytic_p"]),
        max_orth_err_primary=float(fit["max_orth_err"]),
        r2_raw=float(fit["r2"]),
        analytic_p_raw=float(fit["analytic_p"]),
        max_orth_err_raw=float(fit["max_orth_err"]),
        partial_r_ctrl_dur=pr_dur,
        partial_r_ctrl_dur_ci_lo=pr_dur_lo,
        partial_r_ctrl_dur_ci_hi=pr_dur_hi,
        partial_r_ctrl_a3=pr_a3,
        partial_r_ctrl_a3_ci_lo=pr_a3_lo,
        partial_r_ctrl_a3_ci_hi=pr_a3_hi,
        std_beta_norm_spd_only=np.nan,
        std_beta_norm_spd_only_ci_lo=np.nan,
        std_beta_norm_spd_only_ci_hi=np.nan,
        r_eff_speed_given_load_norm=np.nan,
        r_eff_ci_lo=np.nan,
        r_eff_ci_hi=np.nan,
        r_metric_speed=pr if not controlled else np.nan,
        r_metric_speed_ci_lo=pr_lo if not controlled else np.nan,
        r_metric_speed_ci_hi=pr_hi if not controlled else np.nan,
        r_metric_load_norm=np.nan,
        r_metric_load_norm_ci_lo=np.nan,
        r_metric_load_norm_ci_hi=np.nan,
        r_metric_load_raw=np.nan,
        r_metric_load_raw_ci_lo=np.nan,
        r_metric_load_raw_ci_hi=np.nan,
    )


def eval_load_between(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    outcome: dict[str, str],
    metric: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Fit between-pitcher normalised & raw joint-load models (exact load-script spec)."""
    raw_col = outcome["raw_col"]
    norm_col = outcome["norm_col"]
    mcol = metric["col"]

    x_full = [mcol, SPEED_COL, HEIGHT_COL, MASS_COL]
    fit_norm = between_pitcher_ols_target(sub_ath, norm_col, x_full, target_idx=0)
    fit_raw = between_pitcher_ols_target(sub_ath, raw_col, x_full, target_idx=0)
    fit_norm_spd = between_pitcher_ols_target(
        sub_ath, norm_col, [mcol, SPEED_COL], target_idx=0
    )

    sa_full = sub_ath.dropna(subset=[norm_col, raw_col] + x_full)
    if len(sa_full) >= 7:
        mv = sa_full[mcol].to_numpy(dtype=float)
        z_shm = sa_full[[SPEED_COL, HEIGHT_COL, MASS_COL]].to_numpy(dtype=float)
        pr_n, pr_n_lo, pr_n_hi, _ = safe_boot_r_ci(
            mv, sa_full[norm_col].to_numpy(dtype=float), z_shm
        )
        pr_r, pr_r_lo, pr_r_hi, _ = safe_boot_r_ci(
            mv, sa_full[raw_col].to_numpy(dtype=float), z_shm
        )
    else:
        pr_n = pr_n_lo = pr_n_hi = np.nan
        pr_r = pr_r_lo = pr_r_hi = np.nan

    sa_spd = sub_ath.dropna(subset=[mcol, SPEED_COL, norm_col, raw_col])
    if len(sa_spd) >= 5:
        mv_s = sa_spd[mcol].to_numpy(dtype=float)
        sp_s = sa_spd[SPEED_COL].to_numpy(dtype=float)
        yn_s = sa_spd[norm_col].to_numpy(dtype=float)
        yr_s = sa_spd[raw_col].to_numpy(dtype=float)
        r_spd, r_spd_lo, r_spd_hi, _ = safe_boot_r_ci(mv_s, sp_s)
        r_ln, r_ln_lo, r_ln_hi, _ = safe_boot_r_ci(mv_s, yn_s)
        r_lr, r_lr_lo, r_lr_hi, _ = safe_boot_r_ci(mv_s, yr_s)
        r_eff, r_eff_lo, r_eff_hi, _, _, _ = boot_eff_r_ci(mv_s, sp_s, yn_s)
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
        outcome_label=METRIC_LABELS[norm_col],
        metric_id=metric["id"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="between_pitchers",
        controls="pitch_speed_mph + session_height_m + session_mass_kg",
        model_formula="load ~ metric + pitch_speed_mph + session_height_m + session_mass_kg",
        n_pitchers=int(fit_norm["n_pitchers"]),
        n_pitches=n_pitches_valid,
        n_pitchers_ge2=np.nan,
        primary_r=pr_n,
        primary_r_ci_lo=pr_n_lo,
        primary_r_ci_hi=pr_n_hi,
        primary_r_ci_excl_0=ci_excludes_zero(pr_n_lo, pr_n_hi),
        std_beta=float(fit_norm["std_beta"]),
        std_beta_ci_lo=float(fit_norm["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit_norm["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit_norm["std_beta_ci_lo"]), float(fit_norm["std_beta_ci_hi"])
        ),
        norm_slope=float(fit_norm["slope"]),
        norm_slope_ci_lo=float(fit_norm["slope_ci_lo"]),
        norm_slope_ci_hi=float(fit_norm["slope_ci_hi"]),
        raw_slope=float(fit_raw["slope"]),
        raw_slope_ci_lo=float(fit_raw["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit_raw["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit_raw["slope_ci_lo"]), float(fit_raw["slope_ci_hi"])
        ),
        raw_slope_unit=f"Nm/{metric['unit']}",
        raw_std_beta=float(fit_raw["std_beta"]),
        raw_std_beta_ci_lo=float(fit_raw["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit_raw["std_beta_ci_hi"]),
        partial_r_raw=pr_r,
        partial_r_raw_ci_lo=pr_r_lo,
        partial_r_raw_ci_hi=pr_r_hi,
        r2_primary=float(fit_norm["r2"]),
        analytic_p_primary=float(fit_norm["analytic_p"]),
        max_orth_err_primary=float(fit_norm["max_orth_err"]),
        r2_raw=float(fit_raw["r2"]),
        analytic_p_raw=float(fit_raw["analytic_p"]),
        max_orth_err_raw=float(fit_raw["max_orth_err"]),
        partial_r_ctrl_dur=np.nan,
        partial_r_ctrl_dur_ci_lo=np.nan,
        partial_r_ctrl_dur_ci_hi=np.nan,
        partial_r_ctrl_a3=np.nan,
        partial_r_ctrl_a3_ci_lo=np.nan,
        partial_r_ctrl_a3_ci_hi=np.nan,
        std_beta_norm_spd_only=float(fit_norm_spd["std_beta"]),
        std_beta_norm_spd_only_ci_lo=float(fit_norm_spd["std_beta_ci_lo"]),
        std_beta_norm_spd_only_ci_hi=float(fit_norm_spd["std_beta_ci_hi"]),
        r_eff_speed_given_load_norm=r_eff,
        r_eff_ci_lo=r_eff_lo,
        r_eff_ci_hi=r_eff_hi,
        r_metric_speed=r_spd,
        r_metric_speed_ci_lo=r_spd_lo,
        r_metric_speed_ci_hi=r_spd_hi,
        r_metric_load_norm=r_ln,
        r_metric_load_norm_ci_lo=r_ln_lo,
        r_metric_load_norm_ci_hi=r_ln_hi,
        r_metric_load_raw=r_lr,
        r_metric_load_raw_ci_lo=r_lr_lo,
        r_metric_load_raw_ci_hi=r_lr_hi,
    )


def eval_load_within(
    sub_df: pd.DataFrame,
    outcome: dict[str, str],
    metric: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Fit within-pitcher normalised & raw joint-load models (exact load-script spec)."""
    raw_col = outcome["raw_col"]
    norm_col = outcome["norm_col"]
    mcol = metric["col"]

    x_wtn = [mcol, SPEED_COL]
    fit_norm = within_pitcher_ols_target(sub_df, norm_col, x_wtn, target_idx=0)
    fit_raw = within_pitcher_ols_target(sub_df, raw_col, x_wtn, target_idx=0)

    pr_n, pr_n_lo, pr_n_hi, _ = within_pitcher_partial_r_ci(
        sub_df, mcol, norm_col, SPEED_COL
    )
    pr_r, pr_r_lo, pr_r_hi, _ = within_pitcher_partial_r_ci(
        sub_df, mcol, raw_col, SPEED_COL
    )
    r_spd, r_spd_lo, r_spd_hi, _, _ = safe_within_pitcher_r(sub_df, mcol, SPEED_COL)
    r_ln, r_ln_lo, r_ln_hi, _, _ = safe_within_pitcher_r(sub_df, mcol, norm_col)
    r_lr, r_lr_lo, r_lr_hi, _, _ = safe_within_pitcher_r(sub_df, mcol, raw_col)

    return dict(
        subset=subset_name,
        outcome=outcome["key"],
        outcome_raw_col=raw_col,
        outcome_norm_col=norm_col,
        outcome_label=METRIC_LABELS[norm_col],
        metric_id=metric["id"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="within_pitcher",
        controls="pitch_speed_mph",
        model_formula="load ~ metric + pitch_speed_mph (pitcher-centred)",
        n_pitchers=int(fit_norm["n_pitchers"]),
        n_pitches=int(fit_norm["n_pitches"]),
        n_pitchers_ge2=int(fit_norm["n_pitchers_ge2"]),
        primary_r=pr_n,
        primary_r_ci_lo=pr_n_lo,
        primary_r_ci_hi=pr_n_hi,
        primary_r_ci_excl_0=ci_excludes_zero(pr_n_lo, pr_n_hi),
        std_beta=float(fit_norm["std_beta"]),
        std_beta_ci_lo=float(fit_norm["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit_norm["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit_norm["std_beta_ci_lo"]), float(fit_norm["std_beta_ci_hi"])
        ),
        norm_slope=float(fit_norm["slope"]),
        norm_slope_ci_lo=float(fit_norm["slope_ci_lo"]),
        norm_slope_ci_hi=float(fit_norm["slope_ci_hi"]),
        raw_slope=float(fit_raw["slope"]),
        raw_slope_ci_lo=float(fit_raw["slope_ci_lo"]),
        raw_slope_ci_hi=float(fit_raw["slope_ci_hi"]),
        raw_slope_ci_excl_0=ci_excludes_zero(
            float(fit_raw["slope_ci_lo"]), float(fit_raw["slope_ci_hi"])
        ),
        raw_slope_unit=f"Nm/{metric['unit']}",
        raw_std_beta=float(fit_raw["std_beta"]),
        raw_std_beta_ci_lo=float(fit_raw["std_beta_ci_lo"]),
        raw_std_beta_ci_hi=float(fit_raw["std_beta_ci_hi"]),
        partial_r_raw=pr_r,
        partial_r_raw_ci_lo=pr_r_lo,
        partial_r_raw_ci_hi=pr_r_hi,
        r2_primary=float(fit_norm["r2"]),
        analytic_p_primary=float(fit_norm["analytic_p"]),
        max_orth_err_primary=float(fit_norm["max_orth_err"]),
        r2_raw=float(fit_raw["r2"]),
        analytic_p_raw=float(fit_raw["analytic_p"]),
        max_orth_err_raw=float(fit_raw["max_orth_err"]),
        partial_r_ctrl_dur=np.nan,
        partial_r_ctrl_dur_ci_lo=np.nan,
        partial_r_ctrl_dur_ci_hi=np.nan,
        partial_r_ctrl_a3=np.nan,
        partial_r_ctrl_a3_ci_lo=np.nan,
        partial_r_ctrl_a3_ci_hi=np.nan,
        std_beta_norm_spd_only=np.nan,
        std_beta_norm_spd_only_ci_lo=np.nan,
        std_beta_norm_spd_only_ci_hi=np.nan,
        r_eff_speed_given_load_norm=np.nan,
        r_eff_ci_lo=np.nan,
        r_eff_ci_hi=np.nan,
        r_metric_speed=r_spd,
        r_metric_speed_ci_lo=r_spd_lo,
        r_metric_speed_ci_hi=r_spd_hi,
        r_metric_load_norm=r_ln,
        r_metric_load_norm_ci_lo=r_ln_lo,
        r_metric_load_norm_ci_hi=r_ln_hi,
        r_metric_load_raw=r_lr,
        r_metric_load_raw_ci_lo=r_lr_lo,
        r_metric_load_raw_ci_hi=r_lr_hi,
    )


def _both_halves_pass(
    h1: dict[str, object], h2: dict[str, object], est_key: str, excl_key: str
) -> bool:
    v1 = float(h1[est_key])
    v2 = float(h2[est_key])
    return bool(
        bool(h1[excl_key])
        and bool(h2[excl_key])
        and np.isfinite(v1)
        and np.isfinite(v2)
        and (np.sign(v1) == np.sign(v2))
    )


def _med_iqr(s: pd.Series) -> tuple[float, float]:
    vals = s.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan)
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return float(med), float(q75 - q25)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        SHD_IR_COL,
        A3_COL,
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
    sess_match_meta = bool(
        (df["session"].astype(str) == df["meta_session"].astype(str)).all()
    )
    add_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)

    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_pitch_speed_mph"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    # Exact load normalisation from analyze_arm_position_joint_load.py: Nm/(kg*m)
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

    # ---------------- 2. Extract A1 (joint_angles) & A2 (landmarks) over [pkh_time, fp_poi_time] ----------------
    ja_cols = ["session_pitch", "time", "elbow_angle_x", "pkh_time", "fp_poi_time"]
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

    poi_pids = set(df["session_pitch"])
    ja_match_poi = set(ja_grp.keys()) == poi_pids
    add_check("joint_angles_pitches_match_poi", f"{len(ja_grp)}/{len(poi_pids)}", ja_match_poi)
    if not ja_match_poi:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: session_pitch mismatch between POI and joint_angles.csv.")

    lm_xyz_cols = [f"{p}_{ax}" for p in LM_POINTS for ax in ("x", "y", "z")]
    lm_cols = ["session_pitch", "time", "pkh_time", "fp_poi_time"] + lm_xyz_cols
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
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: session_pitch mismatch between POI and landmarks.csv.")

    poi_fp_map = dict(zip(df["session_pitch"], df["fp_poi_time"].to_numpy(dtype=float)))
    hand_map = dict(zip(df["session_pitch"], df["p_throws"].astype(str)))
    sess_map = dict(zip(df["session_pitch"], df["session"].astype(str)))

    per_pitch_rows: list[dict[str, object]] = []
    pitcher_arm_len_frames: dict[str, list[np.ndarray]] = {}

    max_ja_fp_diff = 0.0
    max_lm_fp_diff = 0.0
    max_pkh_cross_diff = 0.0
    max_ja_event_dt_ms = 0.0
    max_lm_event_dt_ms = 0.0
    n_invalid_window = 0
    n_ja_nan_win = 0
    n_lm_nan_win = 0
    max_lh_mirror_err = 0.0
    max_arm_len_full_vs_win_diff = 0.0

    for pid in df["session_pitch"]:
        ga = ja_grp[pid]
        gl = lm_grp[pid]
        fp_poi = float(poi_fp_map[pid])
        p_hand = hand_map[pid]
        sess = sess_map[pid]

        t_ja = ga["time"].to_numpy(dtype=float)
        ef_ja = ga["elbow_angle_x"].to_numpy(dtype=float)
        pkh_ja = float(ga["pkh_time"].iloc[0])
        fp_ja = float(ga["fp_poi_time"].iloc[0])

        t_lm = gl["time"].to_numpy(dtype=float)
        pkh_lm = float(gl["pkh_time"].iloc[0])
        fp_lm = float(gl["fp_poi_time"].iloc[0])

        if np.isfinite(fp_ja) and np.isfinite(fp_poi):
            max_ja_fp_diff = max(max_ja_fp_diff, abs(fp_ja - fp_poi))
        if np.isfinite(fp_lm) and np.isfinite(fp_poi):
            max_lm_fp_diff = max(max_lm_fp_diff, abs(fp_lm - fp_poi))
        if np.isfinite(pkh_ja) and np.isfinite(pkh_lm):
            max_pkh_cross_diff = max(max_pkh_cross_diff, abs(pkh_ja - pkh_lm))

        if not (np.isfinite(pkh_ja) and np.isfinite(fp_poi) and pkh_ja < fp_poi):
            n_invalid_window += 1
            per_pitch_rows.append(
                dict(
                    session_pitch=pid,
                    pkh_time=pkh_ja,
                    pkh_fp_ms=np.nan,
                    elbow_angle_x_fp_ja=np.nan,
                    min_elbow_flexion_pkh_fp=np.nan,
                    max_hand_shoulder_dist_m=np.nan,
                    arm_len_pitch_med_m=np.nan,
                    arm_len_pitch_iqr_m=np.nan,
                )
            )
            continue

        # Joint-angle window [pkh_time, fp_poi_time]
        s0_ja = near(t_ja, pkh_ja)
        ifp_ja = near(t_ja, fp_poi)
        max_ja_event_dt_ms = max(
            max_ja_event_dt_ms,
            1000.0 * abs(t_ja[s0_ja] - pkh_ja),
            1000.0 * abs(t_ja[ifp_ja] - fp_poi),
        )
        if ifp_ja < s0_ja:
            n_invalid_window += 1
            a1_val = np.nan
            ef_fp_ja = np.nan
        else:
            ef_win = ef_ja[s0_ja : ifp_ja + 1]
            ef_fp_ja = float(ef_ja[ifp_ja])
            if not np.all(np.isfinite(ef_win)):
                n_ja_nan_win += 1
                a1_val = float(np.nanmin(ef_win)) if np.any(np.isfinite(ef_win)) else np.nan
            else:
                a1_val = float(np.min(ef_win))

        # Landmark window [pkh_time, fp_poi_time]
        s0_lm = near(t_lm, pkh_lm)
        ifp_lm = near(t_lm, fp_poi)
        max_lm_event_dt_ms = max(
            max_lm_event_dt_ms,
            1000.0 * abs(t_lm[s0_lm] - pkh_lm),
            1000.0 * abs(t_lm[ifp_lm] - fp_poi),
        )
        if ifp_lm < s0_lm:
            n_invalid_window += 1
            max_hs_m = np.nan
            arm_med_m = np.nan
            arm_iqr_m = np.nan
        else:
            shd_all = gl[["shoulder_jc_x", "shoulder_jc_y", "shoulder_jc_z"]].to_numpy(dtype=float)
            elb_all = gl[["elbow_jc_x", "elbow_jc_y", "elbow_jc_z"]].to_numpy(dtype=float)
            wri_all = gl[["wrist_jc_x", "wrist_jc_y", "wrist_jc_z"]].to_numpy(dtype=float)
            hnd_all = gl[["hand_jc_x", "hand_jc_y", "hand_jc_z"]].to_numpy(dtype=float)

            sl = slice(s0_lm, ifp_lm + 1)
            shd = shd_all[sl]
            elb = elb_all[sl]
            wri = wri_all[sl]
            hnd = hnd_all[sl]

            d_hs = np.linalg.norm(hnd - shd, axis=1)
            d_se = np.linalg.norm(elb - shd, axis=1)
            d_ew = np.linalg.norm(wri - elb, axis=1)
            d_wh = np.linalg.norm(hnd - wri, axis=1)
            arm_win = d_se + d_ew + d_wh

            # Explicit left-hander y-reflection invariance check (M = diag(1, -1, 1))
            if p_hand == "L":
                hnd_m = hnd.copy()
                shd_m = shd.copy()
                hnd_m[:, 1] *= -1.0
                shd_m[:, 1] *= -1.0
                d_hs_m = np.linalg.norm(hnd_m - shd_m, axis=1)
                fin_m = np.isfinite(d_hs) & np.isfinite(d_hs_m)
                if np.any(fin_m):
                    max_lh_mirror_err = max(
                        max_lh_mirror_err, float(np.max(np.abs(d_hs[fin_m] - d_hs_m[fin_m])))
                    )

            if not (np.all(np.isfinite(d_hs)) and np.all(np.isfinite(arm_win))):
                n_lm_nan_win += 1

            fin_hs = d_hs[np.isfinite(d_hs)]
            fin_arm = arm_win[np.isfinite(arm_win)]
            max_hs_m = float(np.max(fin_hs)) if len(fin_hs) > 0 else np.nan
            if len(fin_arm) > 0:
                q25, med_a, q75 = np.percentile(fin_arm, [25.0, 50.0, 75.0])
                arm_med_m = float(med_a)
                arm_iqr_m = float(q75 - q25)
                pitcher_arm_len_frames.setdefault(sess, []).append(fin_arm)
            else:
                arm_med_m = np.nan
                arm_iqr_m = np.nan

            # Sensitivity check: full-trace vs PKH->FP window median arm length
            arm_all = (
                np.linalg.norm(elb_all - shd_all, axis=1)
                + np.linalg.norm(wri_all - elb_all, axis=1)
                + np.linalg.norm(hnd_all - wri_all, axis=1)
            )
            fin_all = arm_all[np.isfinite(arm_all)]
            if len(fin_all) > 0 and np.isfinite(arm_med_m):
                max_arm_len_full_vs_win_diff = max(
                    max_arm_len_full_vs_win_diff,
                    abs(float(np.median(fin_all)) - arm_med_m),
                )

        per_pitch_rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh_ja,
                pkh_fp_ms=1000.0 * (fp_poi - pkh_ja),
                elbow_angle_x_fp_ja=ef_fp_ja,
                min_elbow_flexion_pkh_fp=a1_val,
                max_hand_shoulder_dist_m=max_hs_m,
                arm_len_pitch_med_m=arm_med_m,
                arm_len_pitch_iqr_m=arm_iqr_m,
            )
        )

    feat_df = pd.DataFrame(per_pitch_rows)
    df = df.merge(feat_df, on="session_pitch", how="left", validate="one_to_one")

    # Pitcher median arm length (median of per-pitch medians; also verify vs pooled-frame median)
    df["arm_len_pitcher_med_m"] = df.groupby("session")["arm_len_pitch_med_m"].transform("median")
    df.loc[~(df["arm_len_pitcher_med_m"] > 0), "arm_len_pitcher_med_m"] = np.nan
    df[A2_COL] = df["max_hand_shoulder_dist_m"] / df["arm_len_pitcher_med_m"]

    pooled_med_map = {
        sess: float(np.median(np.concatenate(arrs)))
        for sess, arrs in pitcher_arm_len_frames.items()
        if arrs
    }
    pooled_series = df["session"].map(pooled_med_map)
    max_arm_len_pitch_vs_pooled = float(
        np.nanmax(np.abs(df["arm_len_pitcher_med_m"] - pooled_series))
    )
    max_arm_len_within_dev = float(
        np.nanmax(np.abs(df["arm_len_pitch_med_m"] - df["arm_len_pitcher_med_m"]))
    )

    # ---------------- 3. Sanity & handedness checks ----------------
    add_check("event_fp_ja_matches_poi", f"max|diff|={max_ja_fp_diff:.6f} s", max_ja_fp_diff < 1e-4)
    add_check("event_fp_lm_matches_poi", f"max|diff|={max_lm_fp_diff:.6f} s", max_lm_fp_diff < 1e-4)
    add_check(
        "event_pkh_lm_matches_ja", f"max|diff|={max_pkh_cross_diff:.6f} s", max_pkh_cross_diff < 1e-4
    )
    add_check("event_ja_nearest_dt_ms", f"max={max_ja_event_dt_ms:.3f} ms", max_ja_event_dt_ms < 2.0)
    add_check("event_lm_nearest_dt_ms", f"max={max_lm_event_dt_ms:.3f} ms", max_lm_event_dt_ms < 2.0)
    add_check("pkh_fp_windows_valid", f"invalid={n_invalid_window}", n_invalid_window == 0)
    add_check("pkh_fp_ja_no_nans", f"n_pitches_with_nan={n_ja_nan_win}", n_ja_nan_win == 0)
    add_check("pkh_fp_lm_no_nans", f"n_pitches_with_nan={n_lm_nan_win}", n_lm_nan_win == 0)
    add_check(
        "lh_landmarks_distance_mirror_invariant",
        f"max|diff|={max_lh_mirror_err:.2e} m",
        max_lh_mirror_err < 1e-12,
    )
    add_check(
        "arm_length_full_vs_pkh_fp_diff_m",
        f"max|diff|={max_arm_len_full_vs_win_diff:.5f} m",
        max_arm_len_full_vs_win_diff < 0.02,
    )
    add_check(
        "arm_length_pitch_med_vs_pooled_frame_med_m",
        f"max|diff|={max_arm_len_pitch_vs_pooled:.5f} m, max_within_dev={max_arm_len_within_dev:.5f} m",
        np.isfinite(max_arm_len_pitch_vs_pooled) and max_arm_len_pitch_vs_pooled < 0.01,
    )

    # Validate POI A3 vs joint_angles elbow_angle_x at fp_poi_time by handedness
    a3_diff_r = float((df.loc[df["p_throws"] == "R", A3_COL] - df.loc[df["p_throws"] == "R", "elbow_angle_x_fp_ja"]).abs().max())
    a3_diff_l = float((df.loc[df["p_throws"] == "L", A3_COL] - df.loc[df["p_throws"] == "L", "elbow_angle_x_fp_ja"]).abs().max())
    a3_diff_max = max(a3_diff_r, a3_diff_l)
    add_check(
        "a3_poi_matches_joint_angles_fp_R_L",
        f"max|diff| R={a3_diff_r:.4f} deg, L={a3_diff_l:.4f} deg",
        np.isfinite(a3_diff_max) and a3_diff_max < 0.25,
    )

    # Mathematical bound: A1 (min in [PKH, FP]) <= A3 (at FP)
    a1_gt_a3_n = int((df[A1_COL] > df[A3_COL] + 0.25).sum())
    add_check("a1_le_a3_within_tol", f"violations={a1_gt_a3_n}", a1_gt_a3_n == 0)

    # Validate load signs by handedness
    all_loads_sign_ok = True
    for oc in LOAD_OUTCOMES:
        rc = oc["raw_col"]
        nc = oc["norm_col"]
        n_ok = int(df[rc].notna().sum())
        med_r = float(df.loc[df["p_throws"] == "R", rc].median())
        med_l = float(df.loc[df["p_throws"] == "L", rc].median())
        med_nr = float(df.loc[df["p_throws"] == "R", nc].median())
        med_nl = float(df.loc[df["p_throws"] == "L", nc].median())
        sign_ok = bool(np.isfinite(med_r) and np.isfinite(med_l) and med_r > 0.0 and med_l > 0.0)
        all_loads_sign_ok = all_loads_sign_ok and sign_ok
        add_check(
            f"{oc['key']}_sign_positive_R_L",
            f"n={n_ok}/{len(df)}, R={med_r:.2f}/L={med_l:.2f} Nm (norm {med_nr:.3f}/{med_nl:.3f})",
            sign_ok,
        )
    if not all_loads_sign_ok:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: inconsistent or non-positive load medians by handedness.")

    # Validate metric ranges & handedness consistency
    arm_r = float(df.loc[df["p_throws"] == "R", "arm_len_pitcher_med_m"].median())
    arm_l = float(df.loc[df["p_throws"] == "L", "arm_len_pitcher_med_m"].median())
    add_check(
        "arm_length_median_R_L_m",
        f"R={arm_r:.3f} m, L={arm_l:.3f} m",
        (0.50 < arm_r < 1.10) and (0.50 < arm_l < 1.10),
    )

    for m in METRICS:
        mcol = m["col"]
        n_ok = int(df[mcol].notna().sum())
        med_r = float(df.loc[df["p_throws"] == "R", mcol].median())
        med_l = float(df.loc[df["p_throws"] == "L", mcol].median())
        vmin = float(df[mcol].min())
        vmax = float(df[mcol].max())
        if m["id"] == "A2":
            ok = bool(
                n_ok == len(df)
                and 0.4 < med_r < 1.05
                and 0.4 < med_l < 1.05
                and vmin > 0.0
                and vmax < 1.15
            )
        else:
            ok = bool(n_ok == len(df) and np.isfinite(med_r) and np.isfinite(med_l) and med_r > 0.0 and med_l > 0.0)
        add_check(
            f"{m['id']}_{mcol}_R_L",
            f"n={n_ok}/{len(df)}, R={med_r:.3f}, L={med_l:.3f}, range=[{vmin:.3f}, {vmax:.3f}] {m['unit']}",
            ok,
        )

    # ---------------- 4. Pitcher-mean table & A1-A2 coherence ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        "bw_x_h_kgm",
        SPEED_COL,
        VARUS_COL,
        VARUS_NORM_COL,
        SHD_IR_COL,
        SHD_IR_NORM_COL,
        DUR_COL,
        "arm_len_pitcher_med_m",
        "max_hand_shoulder_dist_m",
        A1_COL,
        A2_COL,
        A3_COL,
    ]
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    sa_12 = ath.dropna(subset=[A1_COL, A2_COL])
    r12_btw, r12_btw_lo, r12_btw_hi, _ = safe_boot_r_ci(
        sa_12[A1_COL].to_numpy(dtype=float), sa_12[A2_COL].to_numpy(dtype=float)
    )
    r12_wtn, r12_wtn_lo, r12_wtn_hi, _, _ = safe_within_pitcher_r(df, A1_COL, A2_COL)
    add_check(
        "a1_a2_inverse_coherence",
        f"btw r={r12_btw:+.3f}[{r12_btw_lo:+.3f},{r12_btw_hi:+.3f}], "
        f"wtn r={r12_wtn:+.3f}[{r12_wtn_lo:+.3f},{r12_wtn_hi:+.3f}]",
        np.isfinite(r12_btw) and r12_btw < 0.0 and np.isfinite(r12_wtn) and r12_wtn < 0.0,
    )

    # Log descriptive medians & IQRs in checks.csv for traceability
    a1_med, a1_iqr = _med_iqr(df[A1_COL])
    a2_med, a2_iqr = _med_iqr(df[A2_COL])
    a3_med, a3_iqr = _med_iqr(df[A3_COL])
    dur_med, dur_iqr = _med_iqr(df[DUR_COL])
    arm_med, arm_iqr = _med_iqr(ath["arm_len_pitcher_med_m"])
    add_check(
        "desc_pitches_med_iqr",
        f"A1={a1_med:.1f}[{a1_iqr:.1f}]deg, A2={a2_med:.3f}[{a2_iqr:.3f}], "
        f"A3={a3_med:.1f}[{a3_iqr:.1f}]deg, dur={dur_med:.1f}[{dur_iqr:.1f}]ms, "
        f"armLen={arm_med:.3f}[{arm_iqr:.3f}]m",
        True,
    )

    # ---------------- 5. Fit between- & within-pitcher models ----------------
    model_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        # Speed: unadjusted & controlled (PKH->FP duration + A3)
        for controlled in (False, True):
            for m in METRICS:
                model_rows.append(
                    eval_speed_between(sub_ath, sub_df, m, subset_name, controlled)
                )
                model_rows.append(
                    eval_speed_within(sub_df, m, subset_name, controlled)
                )
        # Joint loads: elbow varus & shoulder internal rotation
        for oc in LOAD_OUTCOMES:
            for m in METRICS:
                model_rows.append(
                    eval_load_between(sub_ath, sub_df, oc, m, subset_name)
                )
                model_rows.append(
                    eval_load_within(sub_df, oc, m, subset_name)
                )

    models_df = pd.DataFrame(model_rows)

    all_models = models_df[models_df["subset"] == "all"]
    max_orth_all = float(
        np.nanmax(
            np.concatenate(
                [
                    all_models["max_orth_err_primary"].to_numpy(dtype=float),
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

    # ---------------- 6. Split-half (sorted sessions, default_rng(52)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed52",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    load_outcome_map = {oc["key"]: oc for oc in LOAD_OUTCOMES}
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
            sub_d = df[df["session"].isin(sess_arr)]
            if oc_key in ("pitch_speed", "pitch_speed_ctrl"):
                ctrl = oc_key == "pitch_speed_ctrl"
                if lvl == "between_pitchers":
                    res = eval_speed_between(sub_a, sub_d, m, half_name, ctrl)
                else:
                    res = eval_speed_within(sub_d, m, half_name, ctrl)
            else:
                oc = load_outcome_map[oc_key]
                if lvl == "between_pitchers":
                    res = eval_load_between(sub_a, sub_d, oc, m, half_name)
                else:
                    res = eval_load_within(sub_d, oc, m, half_name)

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
                    norm_slope=res["norm_slope"],
                    norm_slope_ci_lo=res["norm_slope_ci_lo"],
                    norm_slope_ci_hi=res["norm_slope_ci_hi"],
                    raw_slope=res["raw_slope"],
                    raw_slope_ci_lo=res["raw_slope_ci_lo"],
                    raw_slope_ci_hi=res["raw_slope_ci_hi"],
                    raw_slope_ci_excl_0=res["raw_slope_ci_excl_0"],
                    raw_slope_unit=res["raw_slope_unit"],
                    partial_r_raw=res["partial_r_raw"],
                    partial_r_raw_ci_lo=res["partial_r_raw_ci_lo"],
                    partial_r_raw_ci_hi=res["partial_r_raw_ci_hi"],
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
        "norm_slope",
        "norm_slope_ci_lo",
        "norm_slope_ci_hi",
        "raw_slope",
        "raw_slope_ci_lo",
        "raw_slope_ci_hi",
        "raw_slope_ci_excl_0",
        "raw_slope_unit",
        "partial_r_raw",
        "partial_r_raw_ci_lo",
        "partial_r_raw_ci_hi",
        "primary_r_both_halves_excl_0_same_sign",
        "std_beta_both_halves_excl_0_same_sign",
        "raw_slope_both_halves_excl_0_same_sign",
    ]
    split_df = pd.DataFrame(split_rows, columns=split_cols)

    # ---------------- 7. Save CSVs (3 files) ----------------
    checks_df = pd.DataFrame(checks)
    models_df.to_csv(
        OUT_DIR / "arm_path_compactness_models.csv", index=False, encoding="utf-8-sig"
    )
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"A3-JA max|diff|={a3_diff_max:.3f}deg | LH mirror err={max_lh_mirror_err:.1e}"
    )
    print(
        f"Metrics med[IQR]: A1={a1_med:.1f}[{a1_iqr:.1f}]deg | "
        f"A2={a2_med:.3f}[{a2_iqr:.3f}] (armLen={arm_med:.3f}m) | "
        f"A3={a3_med:.1f}[{a3_iqr:.1f}]deg | dur={dur_med:.1f}[{dur_iqr:.1f}]ms | "
        f"r(A1,A2) btw={r12_btw:+.3f} wtn={r12_wtn:+.3f}"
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
            f"[speed     ] {mid} {m['col']:33s} | "
            f"btw{f_sb} r={sb['primary_r']:+.3f}[{sb['primary_r_ci_lo']:+.3f},{sb['primary_r_ci_hi']:+.3f}] "
            f"pr{f_cb}={cb['primary_r']:+.3f}[{cb['primary_r_ci_lo']:+.3f},{cb['primary_r_ci_hi']:+.3f}] | "
            f"wtn{f_sw} r={sw['primary_r']:+.3f}[{sw['primary_r_ci_lo']:+.3f},{sw['primary_r_ci_hi']:+.3f}] "
            f"pr{f_cw}={cw['primary_r']:+.3f}[{cw['primary_r_ci_lo']:+.3f},{cw['primary_r_ci_hi']:+.3f}]"
        )

    for oc in LOAD_OUTCOMES:
        for m in METRICS:
            mid = m["id"]
            b = _get(oc["key"], mid, "between_pitchers")
            w = _get(oc["key"], mid, "within_pitcher")
            fb = "*" if (b["primary_r_ci_excl_0"] or b["std_beta_ci_excl_0"] or b["raw_slope_ci_excl_0"]) else " "
            fw = "*" if (w["primary_r_ci_excl_0"] or w["std_beta_ci_excl_0"] or w["raw_slope_ci_excl_0"]) else " "
            print(
                f"[{oc['key']:11s}] {mid} {m['col']:33s} | "
                f"btw{fb} stdB={b['std_beta']:+.3f}[{b['std_beta_ci_lo']:+.3f},{b['std_beta_ci_hi']:+.3f}] "
                f"pr={b['primary_r']:+.3f} raw={b['raw_slope']:+.2f}[{b['raw_slope_ci_lo']:+.2f},{b['raw_slope_ci_hi']:+.2f}]{b['raw_slope_unit']} | "
                f"wtn{fw} stdB={w['std_beta']:+.3f}[{w['std_beta_ci_lo']:+.3f},{w['std_beta_ci_hi']:+.3f}] "
                f"pr={w['primary_r']:+.3f} raw={w['raw_slope']:+.2f}[{w['raw_slope_ci_lo']:+.2f},{w['raw_slope_ci_hi']:+.2f}]{w['raw_slope_unit']}"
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
                f"SplitHalf(seed={SPLIT_SEED}) [{oc_k:16s}] {mid} {lvl:16s} ({h1['triggered_by']}): "
                f"H1(n={int(h1['n_pitchers'])}) r={h1['primary_r']:+.3f}[{h1['primary_r_ci_lo']:+.3f},{h1['primary_r_ci_hi']:+.3f}] "
                f"stdB={h1['std_beta']:+.3f}[{h1['std_beta_ci_lo']:+.3f},{h1['std_beta_ci_hi']:+.3f}] | "
                f"H2(n={int(h2['n_pitchers'])}) r={h2['primary_r']:+.3f}[{h2['primary_r_ci_lo']:+.3f},{h2['primary_r_ci_hi']:+.3f}] "
                f"stdB={h2['std_beta']:+.3f}[{h2['std_beta_ci_lo']:+.3f},{h2['std_beta_ci_hi']:+.3f}] | "
                f"pass_r={bool(h1['primary_r_both_halves_excl_0_same_sign'])} "
                f"pass_std={bool(h1['std_beta_both_halves_excl_0_same_sign'])}"
            )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
