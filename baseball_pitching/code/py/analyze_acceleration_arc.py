"""Analyze the pitching "acceleration arc" (FP->BR 3D hand path length) in OBP.

Research question / external claim (Tread Athletics / Ben Brewster, 2026):
  "Acceleration arc" = 3D path length of the throwing hand from foot plant
  (`fp_poi_time`) to ball release (`BR_time`), expressed in metres (`ARC`) or as
  a fraction of height (`ARC_H = ARC / session_height_m`). The external claim
  states that:
    1. Acceleration arc is a composite of trunk timing (staying closed at
       landing), hip-shoulder separation, scapular retraction, shoulder layback,
       trunk flexion into release, and lever (arm) length (plus FP->BR timing).
    2. Pitchers reach high velocity either with a short arc + very high ground
       reaction force (GRF), or a long arc + lower GRF (a negative ARC x GRF
       interaction / compensation trade-off, and negative r(ARC_H, leadGRF)).

Pre-stated tests (100 pitchers, 411 pitches; pitcher bootstrap N=2000, seed=0):
  1. ARC = sum ||Delta hand_jc|| (landmarks.csv, 360 Hz) from fp_poi_time to
     BR_time (m); ARC_H = ARC / session_height_m. Sensitivity: wrist_jc path
     (WRIST_ARC, WRIST_ARC_H). Report median / IQR.
  2. Speed: between pitchers (pitcher means; unadjusted and partial | height,
     mass) and within pitcher (pitcher-centred, cluster bootstrap).
  3. Composite claim: between- and within-pitcher r of ARC_H with pre-stated
     components:
       - torso_rotation_fp (lower = more closed at FP)
       - rotation_hip_shoulder_separation_fp
       - max_shoulder_horizontal_abduction (scap retraction proxy)
       - max_shoulder_external_rotation (layback)
       - torso_anterior_tilt_br (trunk flexion into release; sign-checked vs
         joint_angles.csv torso_angle_x at BR_time for R and L)
       - arm_length_m (shoulder->elbow->wrist->hand, per-pitcher median)
       - fp_br_ms (FP->BR duration)
     Then standardised between-pitcher OLS: ARC_H ~ all 7 components (betas,
     95% CIs, R^2, adj R^2).
  4. Trade-off claim: lead peak GRF resultant / BW (POI `lead_grf_mag_max` / BW,
     and sensitivity `force_plate.csv` FP->BR peak resultant / BW) and rear peak
     GRF resultant / BW (POI `rear_grf_mag_max` / BW, and PKH->FP companion).
     Between pitchers: `speed ~ ARC_H + leadGRF + ARC_H*leadGRF` (z-scored;
     negative interaction = compensation), plus `r(ARC_H, leadGRF)` (claim
     implies negative).
  5. Split-half (sorted sessions, `np.random.default_rng(56)`) for:
       - `r(ARC_H, speed | height, mass)` between pitchers
       - `r(ARC, speed)` within pitcher
       - `ARC_H * leadGRF` interaction in z-scored `speed ~ ARC_H + leadGRF +
         ARC_H*leadGRF` between pitchers.

Data & convention rules (per AGENTS.md):
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Left-handers (`p_throws == "L"`): `joint_angles.csv` is mirrored to the
    right-handed convention; `landmarks.csv` is NOT mirrored. Euclidean 3D step
    lengths ||Delta p|| and segment lengths are invariant under y-reflection
    M = diag(1, -1, 1) (explicitly verified in `checks.csv`).
  - `force_plate.csv` (1,080 Hz, 403 pitches) is aggregated per `session_pitch`
    and merged on `session_pitch` only (never joined on `session_pitch + time`
    with 360 Hz marker tables).
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & meta).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/acceleration_arc_outputs/
    1. `per_pitch.csv`
    2. `acceleration_arc_models.csv`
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
    near,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
    within_pitcher_ols_target,
)
from analyze_arm_position_joint_load import boot_ci
from analyze_kinematic_sequence import pearson_r

OUT_DIR = HERE / "acceleration_arc_outputs"
SPLIT_SEED = 56
G_ACCEL = 9.80665

# Primary and sensitivity arc columns
ARC_COL = "arc_m"
ARC_H_COL = "arc_over_height"
WRIST_ARC_COL = "wrist_arc_m"
WRIST_ARC_H_COL = "wrist_arc_over_height"

# Pre-stated Test 3 component columns
TORSO_ROT_FP_COL = "torso_rotation_fp"
SEP_FP_COL = "rotation_hip_shoulder_separation_fp"
SCAP_RET_COL = "max_shoulder_horizontal_abduction"
LAYBACK_COL = "max_shoulder_external_rotation"
TORSO_FLEX_BR_COL = "torso_anterior_tilt_br"
ARM_LEN_COL = "arm_length_m"
ARM_LEN_H_COL = "arm_length_over_height"
FP_BR_MS_COL = "fp_br_ms"

COMP_COLS: list[str] = [
    TORSO_ROT_FP_COL,
    SEP_FP_COL,
    SCAP_RET_COL,
    LAYBACK_COL,
    TORSO_FLEX_BR_COL,
    ARM_LEN_COL,
    FP_BR_MS_COL,
]

COMP_COLS_ARM_H: list[str] = [
    TORSO_ROT_FP_COL,
    SEP_FP_COL,
    SCAP_RET_COL,
    LAYBACK_COL,
    TORSO_FLEX_BR_COL,
    ARM_LEN_H_COL,
    FP_BR_MS_COL,
]

# Pre-stated Test 4 GRF columns
LEAD_GRF_POI_COL = "lead_grf_poi_bw"
REAR_GRF_POI_COL = "rear_grf_poi_bw"
LEAD_GRF_FPBR_COL = "lead_grf_fp_br_bw"
REAR_GRF_PKHFP_COL = "rear_grf_pkh_fp_bw"

LM_POINTS = ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc")

ARC_METRICS: list[dict[str, str]] = [
    dict(id="ARC", col=ARC_COL, unit="m", group="primary"),
    dict(id="ARC_H", col=ARC_H_COL, unit="height", group="primary"),
    dict(id="WRIST_ARC", col=WRIST_ARC_COL, unit="m", group="sensitivity"),
    dict(id="WRIST_ARC_H", col=WRIST_ARC_H_COL, unit="height", group="sensitivity"),
]

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
    ARC_COL: "Acceleration Arc Hand Path FP-to-BR (3D sum |Delta hand_jc|, m)",
    ARC_H_COL: "Acceleration Arc / Height (3D hand path FP-to-BR / height, fraction of height)",
    WRIST_ARC_COL: "Wrist Path Length FP-to-BR (3D sum |Delta wrist_jc|, m)",
    WRIST_ARC_H_COL: "Wrist Path Length / Height (3D wrist path FP-to-BR / height, fraction of height)",
    TORSO_ROT_FP_COL: (
        "Torso Rotation at FP (Toward Home/Open (+)/Away/Closed (-), "
        "lower = more closed, deg)"
    ),
    SEP_FP_COL: (
        "Hip-Shoulder Separation at FP (Separation (+)/Closing (-), deg)"
    ),
    SCAP_RET_COL: (
        "Max Shoulder Horizontal Abduction (Horizontal Ab (+)/Adduction (-), "
        "scap retraction proxy, deg)"
    ),
    LAYBACK_COL: (
        "Max Shoulder External Rotation (External (+)/Internal (-), layback, deg)"
    ),
    TORSO_FLEX_BR_COL: (
        "Torso Anterior Tilt at BR (Flexion (+)/Extension (-), "
        "trunk flexion into release, deg)"
    ),
    ARM_LEN_COL: "Pitcher Median Arm Length (shoulder->elbow->wrist->hand, m)",
    ARM_LEN_H_COL: "Pitcher Median Arm Length / Height (fraction of height)",
    FP_BR_MS_COL: "FP-to-BR Duration (BR_time - fp_poi_time, ms)",
    LEAD_GRF_POI_COL: "Lead Peak GRF Resultant / BW (POI lead_grf_mag_max / BW, BW)",
    REAR_GRF_POI_COL: "Rear Peak GRF Resultant / BW (POI rear_grf_mag_max / BW, BW)",
    LEAD_GRF_FPBR_COL: "Lead Peak GRF Resultant FP-to-BR / BW (force_plate [fp_poi, BR], BW)",
    REAR_GRF_PKHFP_COL: "Rear Peak GRF Resultant PKH-to-FP / BW (force_plate [pkh, fp_poi], BW)",
}

MODEL_ROW_COLS: list[str] = [
    "section",
    "subset",
    "level",
    "model_id",
    "outcome",
    "predictor",
    "predictor_label",
    "controls",
    "model_formula",
    "n_pitchers",
    "n_pitches",
    "n_pitchers_ge2",
    "median",
    "iqr",
    "q25",
    "q75",
    "mean",
    "sd",
    "r",
    "r_ci_lo",
    "r_ci_hi",
    "r_ci_excl_0",
    "r_analytic_p",
    "slope",
    "slope_ci_lo",
    "slope_ci_hi",
    "slope_ci_excl_0",
    "slope_unit",
    "std_beta",
    "std_beta_ci_lo",
    "std_beta_ci_hi",
    "std_beta_ci_excl_0",
    "ols_analytic_p",
    "r2",
    "r2_ci_lo",
    "r2_ci_hi",
    "adj_r2",
    "delta_r2",
    "vif",
    "max_orth_err",
    "is_prestated_split_half",
    "both_halves_excl_0_same_sign",
]


def _blank_row(**kwargs: object) -> dict[str, object]:
    """Return a unified model-table row with defaults for unused fields."""
    row: dict[str, object] = {
        "section": "",
        "subset": "all",
        "level": "",
        "model_id": "",
        "outcome": "",
        "predictor": "",
        "predictor_label": "",
        "controls": "none",
        "model_formula": "",
        "n_pitchers": np.nan,
        "n_pitches": np.nan,
        "n_pitchers_ge2": np.nan,
        "median": np.nan,
        "iqr": np.nan,
        "q25": np.nan,
        "q75": np.nan,
        "mean": np.nan,
        "sd": np.nan,
        "r": np.nan,
        "r_ci_lo": np.nan,
        "r_ci_hi": np.nan,
        "r_ci_excl_0": np.nan,
        "r_analytic_p": np.nan,
        "slope": np.nan,
        "slope_ci_lo": np.nan,
        "slope_ci_hi": np.nan,
        "slope_ci_excl_0": np.nan,
        "slope_unit": "",
        "std_beta": np.nan,
        "std_beta_ci_lo": np.nan,
        "std_beta_ci_hi": np.nan,
        "std_beta_ci_excl_0": np.nan,
        "ols_analytic_p": np.nan,
        "r2": np.nan,
        "r2_ci_lo": np.nan,
        "r2_ci_hi": np.nan,
        "adj_r2": np.nan,
        "delta_r2": np.nan,
        "vif": np.nan,
        "max_orth_err": np.nan,
        "is_prestated_split_half": False,
        "both_halves_excl_0_same_sign": np.nan,
    }
    row.update(kwargs)
    return row


def _desc_row(
    series: pd.Series,
    col: str,
    level: str,
    subset: str,
    n_pitchers: int,
    n_pitches: int,
) -> dict[str, object]:
    """Build a Test 1 descriptive summary row (median, IQR, Q25, Q75, mean, SD)."""
    vals = series.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        q25 = med = q75 = iqr = mn = sd = np.nan
    else:
        q25, med, q75 = [float(v) for v in np.percentile(vals, [25.0, 50.0, 75.0])]
        iqr = float(q75 - q25)
        mn = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else np.nan
    return _blank_row(
        section="test1_descriptives",
        subset=subset,
        level=level,
        model_id=f"desc_{col}_{level}",
        outcome=col,
        predictor=col,
        predictor_label=METRIC_LABELS.get(col, col),
        n_pitchers=n_pitchers,
        n_pitches=n_pitches,
        median=med,
        iqr=iqr,
        q25=q25,
        q75=q75,
        mean=mn,
        sd=sd,
    )


def eval_between_pair(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    ycol: str,
    xcol: str,
    zcols: list[str],
    *,
    section: str,
    model_id: str,
    subset: str,
    slope_unit: str,
) -> dict[str, object]:
    """Evaluate between-pitcher association `ycol ~ xcol + zcols` with pitcher bootstrap CIs."""
    xcols = [xcol] + list(zcols)
    fit = between_pitcher_ols_target(sub_ath, ycol, xcols, target_idx=0)

    sa = sub_ath.dropna(subset=[ycol] + xcols)
    if len(sa) >= 4 + len(zcols):
        xv = sa[xcol].to_numpy(dtype=float)
        yv = sa[ycol].to_numpy(dtype=float)
        zv = sa[zcols].to_numpy(dtype=float) if zcols else None
        r_val, r_lo, r_hi, r_p = safe_boot_r_ci(xv, yv, zv)
    else:
        r_val = r_lo = r_hi = r_p = np.nan

    n_pitches_valid = int(sub_df.dropna(subset=[ycol] + xcols).shape[0])
    formula = f"{ycol} ~ {' + '.join(xcols)}"
    return _blank_row(
        section=section,
        subset=subset,
        level="between_pitchers",
        model_id=model_id,
        outcome=ycol,
        predictor=xcol,
        predictor_label=METRIC_LABELS.get(xcol, xcol),
        controls=" + ".join(zcols) if zcols else "none",
        model_formula=formula,
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=n_pitches_valid,
        r=float(r_val),
        r_ci_lo=float(r_lo),
        r_ci_hi=float(r_hi),
        r_ci_excl_0=ci_excludes_zero(r_lo, r_hi),
        r_analytic_p=float(r_p),
        slope=float(fit["slope"]),
        slope_ci_lo=float(fit["slope_ci_lo"]),
        slope_ci_hi=float(fit["slope_ci_hi"]),
        slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        slope_unit=slope_unit,
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        ols_analytic_p=float(fit["analytic_p"]),
        r2=float(fit["r2"]),
        max_orth_err=float(fit["max_orth_err"]),
    )


def eval_within_pair(
    sub_df: pd.DataFrame,
    ycol: str,
    xcol: str,
    *,
    section: str,
    model_id: str,
    subset: str,
    slope_unit: str,
) -> dict[str, object]:
    """Evaluate within-pitcher (pitcher-centred) association `ycol ~ xcol`."""
    fit = within_pitcher_ols_target(sub_df, ycol, [xcol], target_idx=0)
    r_val, r_lo, r_hi, n_ge2, _ = safe_within_pitcher_r(sub_df, xcol, ycol)
    return _blank_row(
        section=section,
        subset=subset,
        level="within_pitcher",
        model_id=model_id,
        outcome=ycol,
        predictor=xcol,
        predictor_label=METRIC_LABELS.get(xcol, xcol),
        controls="pitcher_centred",
        model_formula=f"{ycol} ~ {xcol} (pitcher-centred)",
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=int(fit["n_pitches"]),
        n_pitchers_ge2=int(n_ge2),
        r=float(r_val),
        r_ci_lo=float(r_lo),
        r_ci_hi=float(r_hi),
        r_ci_excl_0=ci_excludes_zero(r_lo, r_hi),
        r_analytic_p=float(fit["analytic_p"]),
        slope=float(fit["slope"]),
        slope_ci_lo=float(fit["slope_ci_lo"]),
        slope_ci_hi=float(fit["slope_ci_hi"]),
        slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        slope_unit=slope_unit,
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        ols_analytic_p=float(fit["analytic_p"]),
        r2=float(fit["r2"]),
        max_orth_err=float(fit["max_orth_err"]),
    )


def _ols_r2_from_arrays(X: np.ndarray, y: np.ndarray) -> float:
    """Return OLS R^2 for centred design matrix X and target y."""
    X0 = X - X.mean(axis=0)
    y0 = y - y.mean()
    tss = float(np.dot(y0, y0))
    if not np.isfinite(tss) or tss <= 0.0:
        return np.nan
    sd_x = np.sqrt(np.mean(X0 * X0, axis=0))
    if not np.all(np.isfinite(sd_x)) or np.any(sd_x <= 0.0):
        return np.nan
    Z = X0 / sd_x
    ztz = Z.T @ Z
    if not np.all(np.isfinite(ztz)) or float(np.linalg.cond(ztz)) > 1e10:
        return np.nan
    try:
        bz = np.linalg.solve(ztz, Z.T @ y0)
    except np.linalg.LinAlgError:
        return np.nan
    resid = y0 - Z @ bz
    return float(1.0 - float(np.dot(resid, resid)) / tss)


def _compute_vifs(X: np.ndarray) -> np.ndarray:
    """Compute variance inflation factors for columns of X."""
    k = X.shape[1]
    if k < 2:
        return np.ones(k, dtype=float)
    corr = np.corrcoef(X, rowvar=False)
    if not np.all(np.isfinite(corr)):
        return np.full(k, np.nan, dtype=float)
    try:
        inv_c = np.linalg.inv(corr)
        return np.diag(inv_c).astype(float)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan, dtype=float)


def eval_composite_ols(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    ycol: str,
    xcols: list[str],
    *,
    model_id: str,
    subset: str = "all",
) -> list[dict[str, object]]:
    """Standardised between-pitcher OLS: `ycol ~ all components`, with bootstrap CIs & R^2."""
    sa = sub_ath.dropna(subset=[ycol] + list(xcols))
    n = len(sa)
    k = len(xcols)
    dfree = n - k - 1
    n_pitches_valid = int(sub_df.dropna(subset=[ycol] + list(xcols)).shape[0])
    formula = f"{ycol} ~ {' + '.join(xcols)}"

    X_arr = sa[xcols].to_numpy(dtype=float) if n > 0 else np.empty((0, k))
    y_arr = sa[ycol].to_numpy(dtype=float) if n > 0 else np.empty(0)
    vifs = _compute_vifs(X_arr) if n >= k + 2 else np.full(k, np.nan, dtype=float)

    if n >= k + 3:
        r2_val = _ols_r2_from_arrays(X_arr, y_arr)
        r2_lo, r2_hi = boot_ci(
            lambda idx: _ols_r2_from_arrays(X_arr[idx], y_arr[idx]),
            n,
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )
        adj_r2 = (
            float(1.0 - (1.0 - r2_val) * (n - 1) / dfree)
            if (dfree > 0 and np.isfinite(r2_val))
            else np.nan
        )
    else:
        r2_val = r2_lo = r2_hi = adj_r2 = np.nan

    rows: list[dict[str, object]] = []
    for j, col in enumerate(xcols):
        fit = between_pitcher_ols_target(sub_ath, ycol, xcols, target_idx=j)
        other_cols = [c for c in xcols if c != col]
        if n >= k + 3:
            pr, pr_lo, pr_hi, pr_p = safe_boot_r_ci(
                sa[col].to_numpy(dtype=float),
                sa[ycol].to_numpy(dtype=float),
                sa[other_cols].to_numpy(dtype=float),
            )
        else:
            pr = pr_lo = pr_hi = pr_p = np.nan

        rows.append(
            _blank_row(
                section="test3_composite_ols",
                subset=subset,
                level="between_pitchers",
                model_id=model_id,
                outcome=ycol,
                predictor=col,
                predictor_label=METRIC_LABELS.get(col, col),
                controls="other_composite_components",
                model_formula=formula,
                n_pitchers=int(fit["n_pitchers"]),
                n_pitches=n_pitches_valid,
                r=float(pr),
                r_ci_lo=float(pr_lo),
                r_ci_hi=float(pr_hi),
                r_ci_excl_0=ci_excludes_zero(pr_lo, pr_hi),
                r_analytic_p=float(pr_p),
                slope=float(fit["slope"]),
                slope_ci_lo=float(fit["slope_ci_lo"]),
                slope_ci_hi=float(fit["slope_ci_hi"]),
                slope_ci_excl_0=ci_excludes_zero(
                    float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
                ),
                slope_unit=f"height/{col}",
                std_beta=float(fit["std_beta"]),
                std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
                std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
                std_beta_ci_excl_0=ci_excludes_zero(
                    float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
                ),
                ols_analytic_p=float(fit["analytic_p"]),
                r2=float(r2_val),
                r2_ci_lo=float(r2_lo),
                r2_ci_hi=float(r2_hi),
                adj_r2=float(adj_r2),
                vif=float(vifs[j]),
                max_orth_err=float(fit["max_orth_err"]),
            )
        )
    return rows


def _solve_z_interaction(
    y: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    extras: np.ndarray | None = None,
) -> dict[str, object] | None:
    """Fit z-scored interaction OLS: y ~ 1 + z(x1) + z(x2) + z(x1)*z(x2) [+ z(extras)].

    Standardisation uses sample SD (ddof=1) on the current sample so bootstrap
    resamples properly account for mean/SD sampling uncertainty.
    Returns raw-outcome slopes (`beta_raw`: mph per SD or SD*SD), standardised
    slopes (`beta_std`: SD_y per SD or SD*SD), analytic p-values, R^2, adj R^2,
    delta_R^2 (interaction over additive), partial r of interaction, and max|Z^T r|.
    """
    n = len(y)
    k_extra = 0 if extras is None else extras.shape[1]
    p_cols = 4 + k_extra  # intercept + z1 + z2 + z12 + extras
    dfree = n - p_cols
    if dfree <= 1:
        return None

    sd_y = float(np.std(y, ddof=1))
    sd_1 = float(np.std(x1, ddof=1))
    sd_2 = float(np.std(x2, ddof=1))
    if not (
        np.isfinite(sd_y)
        and sd_y > 0.0
        and np.isfinite(sd_1)
        and sd_1 > 0.0
        and np.isfinite(sd_2)
        and sd_2 > 0.0
    ):
        return None

    z1 = (x1 - float(np.mean(x1))) / sd_1
    z2 = (x2 - float(np.mean(x2))) / sd_2
    z12 = z1 * z2

    cols = [np.ones(n, dtype=float), z1, z2, z12]
    if extras is not None and k_extra > 0:
        for j in range(k_extra):
            ej = extras[:, j]
            sd_e = float(np.std(ej, ddof=1))
            if not np.isfinite(sd_e) or sd_e <= 0.0:
                return None
            cols.append((ej - float(np.mean(ej))) / sd_e)

    Z = np.column_stack(cols)
    ztz = Z.T @ Z
    if not np.all(np.isfinite(ztz)) or float(np.linalg.cond(ztz)) > 1e10:
        return None

    try:
        beta_raw = np.linalg.solve(ztz, Z.T @ y)
        inv_ztz = np.linalg.inv(ztz)
    except np.linalg.LinAlgError:
        return None

    if not np.all(np.isfinite(beta_raw)):
        return None

    beta_std = beta_raw / sd_y
    resid = y - Z @ beta_raw
    rss = float(np.dot(resid, resid))
    y0 = y - float(np.mean(y))
    tss = float(np.dot(y0, y0))
    if not np.isfinite(tss) or tss <= 0.0:
        return None

    r2 = float(1.0 - rss / tss)
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / dfree)
    max_orth = float(np.max(np.abs(Z.T @ resid)))

    # Additive model (drop interaction column index 3) for delta_R^2 & partial r
    add_idx = [i for i in range(p_cols) if i != 3]
    Z_add = Z[:, add_idx]
    try:
        b_add = np.linalg.solve(Z_add.T @ Z_add, Z_add.T @ y)
        r_add = y - Z_add @ b_add
        rss_add = float(np.dot(r_add, r_add))
        r2_add = float(1.0 - rss_add / tss)
        delta_r2 = float(r2 - r2_add)
        b_int_on_add = np.linalg.solve(Z_add.T @ Z_add, Z_add.T @ z12)
        r_z12 = z12 - Z_add @ b_int_on_add
        pr_int = pearson_r(r_z12, r_add)
    except np.linalg.LinAlgError:
        delta_r2 = np.nan
        pr_int = np.nan

    p_vals = np.full(p_cols, np.nan, dtype=float)
    s2 = rss / dfree
    for j in range(p_cols):
        se = float(np.sqrt(max(float(inv_ztz[j, j]) * s2, 0.0)))
        if se > 0.0 and np.isfinite(se):
            t_stat = float(beta_raw[j] / se)
            p_vals[j] = float(2.0 * sps.t.sf(abs(t_stat), dfree))

    return dict(
        beta_raw=beta_raw,
        beta_std=beta_std,
        p_vals=p_vals,
        r2=r2,
        adj_r2=adj_r2,
        delta_r2=delta_r2,
        pr_int=pr_int,
        max_orth_err=max_orth,
    )


def eval_tradeoff_interaction(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    x1col: str,
    x2col: str,
    *,
    model_id: str,
    subset: str = "all",
    section: str = "test4_tradeoff_interaction",
    extra_zcols: list[str] | None = None,
    interaction_only: bool = False,
) -> list[dict[str, object]]:
    """Fit between-pitcher z-scored `speed ~ x1 + x2 + x1*x2 [+ extras]` with bootstrap CIs."""
    extras_list = list(extra_zcols) if extra_zcols else []
    req = [SPEED_COL, x1col, x2col] + extras_list
    sa = sub_ath.dropna(subset=req)
    n = len(sa)
    n_pitches_valid = int(sub_df.dropna(subset=req).shape[0])

    formula = f"{SPEED_COL} ~ z({x1col}) + z({x2col}) + z({x1col})*z({x2col})"
    if extras_list:
        formula += " + " + " + ".join(f"z({c})" for c in extras_list)
    ctrl_str = " + ".join(extras_list) if extras_list else "none"

    term_specs: list[tuple[int, str, str, str]] = [
        (1, x1col, METRIC_LABELS.get(x1col, x1col), "mph/SD"),
        (2, x2col, METRIC_LABELS.get(x2col, x2col), "mph/SD"),
        (
            3,
            f"{x1col}_x_{x2col}",
            f"Interaction z({x1col}) * z({x2col}) (negative = compensation)",
            "mph/(SD*SD)",
        ),
    ]
    if interaction_only:
        term_specs = [term_specs[2]]

    if n < 6 + len(extras_list):
        return [
            _blank_row(
                section=section,
                subset=subset,
                level="between_pitchers",
                model_id=model_id,
                outcome=SPEED_COL,
                predictor=pname,
                predictor_label=plabel,
                controls=ctrl_str,
                model_formula=formula,
                n_pitchers=n,
                n_pitches=n_pitches_valid,
                slope_unit=sunit,
            )
            for _, pname, plabel, sunit in term_specs
        ]

    y_arr = sa[SPEED_COL].to_numpy(dtype=float)
    x1_arr = sa[x1col].to_numpy(dtype=float)
    x2_arr = sa[x2col].to_numpy(dtype=float)
    ex_arr = (
        sa[extras_list].to_numpy(dtype=float) if extras_list else None
    )

    fit = _solve_z_interaction(y_arr, x1_arr, x2_arr, ex_arr)
    if fit is None:
        return [
            _blank_row(
                section=section,
                subset=subset,
                level="between_pitchers",
                model_id=model_id,
                outcome=SPEED_COL,
                predictor=pname,
                predictor_label=plabel,
                controls=ctrl_str,
                model_formula=formula,
                n_pitchers=n,
                n_pitches=n_pitches_valid,
                slope_unit=sunit,
            )
            for _, pname, plabel, sunit in term_specs
        ]

    # Single bootstrap draw sequence (seed=0, N=2000) for all terms, R^2, and interaction partial r
    rng = np.random.default_rng(BOOT_SEED)
    b_raw_mat = np.full((N_BOOT, 4), np.nan, dtype=float)
    b_std_mat = np.full((N_BOOT, 4), np.nan, dtype=float)
    r2_boot = np.full(N_BOOT, np.nan, dtype=float)
    pr_int_boot = np.full(N_BOOT, np.nan, dtype=float)

    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        ex_b = ex_arr[idx] if ex_arr is not None else None
        res_b = _solve_z_interaction(y_arr[idx], x1_arr[idx], x2_arr[idx], ex_b)
        if res_b is not None:
            b_raw_mat[b] = np.asarray(res_b["beta_raw"], dtype=float)[:4]
            b_std_mat[b] = np.asarray(res_b["beta_std"], dtype=float)[:4]
            r2_boot[b] = float(res_b["r2"])
            pr_int_boot[b] = float(res_b["pr_int"])

    def _ci_1d(arr: np.ndarray) -> tuple[float, float]:
        fin = arr[np.isfinite(arr)]
        if len(fin) <= 20:
            return (np.nan, np.nan)
        lo, hi = np.percentile(fin, [2.5, 97.5])
        return float(lo), float(hi)

    r2_lo, r2_hi = _ci_1d(r2_boot)
    pr_int_lo, pr_int_hi = _ci_1d(pr_int_boot)

    b_raw = np.asarray(fit["beta_raw"], dtype=float)
    b_std = np.asarray(fit["beta_std"], dtype=float)
    p_vals = np.asarray(fit["p_vals"], dtype=float)

    out_rows: list[dict[str, object]] = []
    for idx_t, pname, plabel, sunit in term_specs:
        raw_lo, raw_hi = _ci_1d(b_raw_mat[:, idx_t])
        std_lo, std_hi = _ci_1d(b_std_mat[:, idx_t])
        is_int = idx_t == 3
        out_rows.append(
            _blank_row(
                section=section,
                subset=subset,
                level="between_pitchers",
                model_id=model_id,
                outcome=SPEED_COL,
                predictor=pname,
                predictor_label=plabel,
                controls=ctrl_str,
                model_formula=formula,
                n_pitchers=n,
                n_pitches=n_pitches_valid,
                r=float(fit["pr_int"]) if is_int else np.nan,
                r_ci_lo=pr_int_lo if is_int else np.nan,
                r_ci_hi=pr_int_hi if is_int else np.nan,
                r_ci_excl_0=ci_excludes_zero(pr_int_lo, pr_int_hi) if is_int else np.nan,
                r_analytic_p=float(p_vals[idx_t]) if is_int else np.nan,
                slope=float(b_raw[idx_t]),
                slope_ci_lo=raw_lo,
                slope_ci_hi=raw_hi,
                slope_ci_excl_0=ci_excludes_zero(raw_lo, raw_hi),
                slope_unit=sunit,
                std_beta=float(b_std[idx_t]),
                std_beta_ci_lo=std_lo,
                std_beta_ci_hi=std_hi,
                std_beta_ci_excl_0=ci_excludes_zero(std_lo, std_hi),
                ols_analytic_p=float(p_vals[idx_t]),
                r2=float(fit["r2"]),
                r2_ci_lo=r2_lo,
                r2_ci_hi=r2_hi,
                adj_r2=float(fit["adj_r2"]),
                delta_r2=float(fit["delta_r2"]) if is_int else np.nan,
                max_orth_err=float(fit["max_orth_err"]),
            )
        )
    return out_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(
            dict(check=name, value=str(value), status="PASS" if ok else "FAIL")
        )

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        TORSO_ROT_FP_COL,
        SEP_FP_COL,
        SCAP_RET_COL,
        LAYBACK_COL,
        TORSO_FLEX_BR_COL,
        "lead_grf_mag_max",
        "rear_grf_mag_max",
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

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    hand_unique = bool(
        (df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all()
    )
    add_check("height_constant_within_session", h_const, h_const)
    add_check("mass_constant_within_session", m_const, m_const)
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    df["bw_n"] = df[MASS_COL] * G_ACCEL
    df[LEAD_GRF_POI_COL] = df["lead_grf_mag_max"] / df["bw_n"]
    df[REAR_GRF_POI_COL] = df["rear_grf_mag_max"] / df["bw_n"]

    # ---------------- 2. Load landmarks (360 Hz): ARC, WRIST_ARC, arm length ----------------
    lm_xyz_cols = [f"{p}_{ax}" for p in LM_POINTS for ax in ("x", "y", "z")]
    lm_cols = ["session_pitch", "time", "fp_poi_time", "BR_time"] + lm_xyz_cols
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

    poi_pids = set(df["session_pitch"])
    lm_match_poi = set(lm_grp.keys()) == poi_pids
    add_check(
        "landmarks_pitches_match_poi", f"{len(lm_grp)}/{len(poi_pids)}", lm_match_poi
    )
    if not lm_match_poi:
        pd.DataFrame(checks).to_csv(
            OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig"
        )
        raise SystemExit("STOP: session_pitch mismatch between POI and landmarks.csv.")

    poi_fp_map = dict(
        zip(df["session_pitch"], df["fp_poi_time"].to_numpy(dtype=float))
    )
    hand_map = dict(zip(df["session_pitch"], df["p_throws"].astype(str)))
    sess_map = dict(zip(df["session_pitch"], df["session"].astype(str)))

    lm_rows: list[dict[str, object]] = []
    pitcher_arm_len_frames: dict[str, list[np.ndarray]] = {}

    max_lm_fp_diff = 0.0
    max_lm_event_dt_ms = 0.0
    n_invalid_lm_win = 0
    n_lm_nan_win = 0
    max_lh_mirror_err = 0.0
    max_arm_len_full_vs_win_diff = 0.0
    n_triangle_fail = 0
    dt_step_ms_list: list[float] = []

    for pid in df["session_pitch"]:
        gl = lm_grp[pid]
        fp_poi = float(poi_fp_map[pid])
        p_hand = hand_map[pid]
        sess = sess_map[pid]

        t_lm = gl["time"].to_numpy(dtype=float)
        fp_lm = float(gl["fp_poi_time"].iloc[0])
        br_lm = float(gl["BR_time"].iloc[0])

        if np.isfinite(fp_lm) and np.isfinite(fp_poi):
            max_lm_fp_diff = max(max_lm_fp_diff, abs(fp_lm - fp_poi))

        if not (np.isfinite(fp_poi) and np.isfinite(br_lm) and fp_poi < br_lm):
            n_invalid_lm_win += 1
            lm_rows.append(
                dict(
                    session_pitch=pid,
                    BR_time=br_lm,
                    fp_br_ms=np.nan,
                    n_frames_fp_br=0,
                    arc_m=np.nan,
                    wrist_arc_m=np.nan,
                    hand_chord_fp_br_m=np.nan,
                    arc_tortuosity=np.nan,
                    arm_len_pitch_med_m=np.nan,
                )
            )
            continue

        i_fp = near(t_lm, fp_poi)
        i_br = near(t_lm, br_lm)
        max_lm_event_dt_ms = max(
            max_lm_event_dt_ms,
            1000.0 * abs(t_lm[i_fp] - fp_poi),
            1000.0 * abs(t_lm[i_br] - br_lm),
        )

        if i_br <= i_fp:
            n_invalid_lm_win += 1
            lm_rows.append(
                dict(
                    session_pitch=pid,
                    BR_time=br_lm,
                    fp_br_ms=1000.0 * (br_lm - fp_poi),
                    n_frames_fp_br=0,
                    arc_m=np.nan,
                    wrist_arc_m=np.nan,
                    hand_chord_fp_br_m=np.nan,
                    arc_tortuosity=np.nan,
                    arm_len_pitch_med_m=np.nan,
                )
            )
            continue

        sl = slice(i_fp, i_br + 1)
        t_win = t_lm[sl]
        if len(t_win) >= 2:
            dt_step_ms_list.append(float(np.median(np.diff(t_win)) * 1000.0))

        shd_all = gl[["shoulder_jc_x", "shoulder_jc_y", "shoulder_jc_z"]].to_numpy(
            dtype=float
        )
        elb_all = gl[["elbow_jc_x", "elbow_jc_y", "elbow_jc_z"]].to_numpy(dtype=float)
        wri_all = gl[["wrist_jc_x", "wrist_jc_y", "wrist_jc_z"]].to_numpy(dtype=float)
        hnd_all = gl[["hand_jc_x", "hand_jc_y", "hand_jc_z"]].to_numpy(dtype=float)

        shd = shd_all[sl]
        elb = elb_all[sl]
        wri = wri_all[sl]
        hnd = hnd_all[sl]

        win_ok = bool(
            np.all(np.isfinite(shd))
            and np.all(np.isfinite(elb))
            and np.all(np.isfinite(wri))
            and np.all(np.isfinite(hnd))
        )
        if not win_ok:
            n_lm_nan_win += 1

        dh = np.diff(hnd, axis=0)
        dw = np.diff(wri, axis=0)
        step_h = np.linalg.norm(dh, axis=1)
        step_w = np.linalg.norm(dw, axis=1)

        arc_val = float(np.sum(step_h)) if np.all(np.isfinite(step_h)) else np.nan
        w_arc_val = float(np.sum(step_w)) if np.all(np.isfinite(step_w)) else np.nan
        chord_val = (
            float(np.linalg.norm(hnd[-1] - hnd[0]))
            if (np.all(np.isfinite(hnd[0])) and np.all(np.isfinite(hnd[-1])))
            else np.nan
        )
        tort_val = (
            float(arc_val / chord_val)
            if (np.isfinite(arc_val) and np.isfinite(chord_val) and chord_val > 0.0)
            else np.nan
        )
        if np.isfinite(arc_val) and np.isfinite(chord_val) and (arc_val + 1e-12 < chord_val):
            n_triangle_fail += 1

        # Explicit left-hander y-reflection invariance check: M = diag(1, -1, 1)
        if p_hand == "L" and np.isfinite(arc_val) and np.isfinite(w_arc_val):
            hnd_m = hnd.copy()
            wri_m = wri.copy()
            hnd_m[:, 1] *= -1.0
            wri_m[:, 1] *= -1.0
            arc_m_ref = float(np.sum(np.linalg.norm(np.diff(hnd_m, axis=0), axis=1)))
            w_arc_m_ref = float(np.sum(np.linalg.norm(np.diff(wri_m, axis=0), axis=1)))
            max_lh_mirror_err = max(
                max_lh_mirror_err,
                abs(arc_val - arc_m_ref),
                abs(w_arc_val - w_arc_m_ref),
            )

        # Arm length: shoulder->elbow->wrist->hand
        arm_win = (
            np.linalg.norm(elb - shd, axis=1)
            + np.linalg.norm(wri - elb, axis=1)
            + np.linalg.norm(hnd - wri, axis=1)
        )
        fin_arm = arm_win[np.isfinite(arm_win)]
        if len(fin_arm) > 0:
            arm_med_m = float(np.median(fin_arm))
            pitcher_arm_len_frames.setdefault(sess, []).append(fin_arm)
        else:
            arm_med_m = np.nan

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

        lm_rows.append(
            dict(
                session_pitch=pid,
                BR_time=br_lm,
                fp_br_ms=1000.0 * (br_lm - fp_poi),
                n_frames_fp_br=int(i_br - i_fp + 1),
                arc_m=arc_val,
                wrist_arc_m=w_arc_val,
                hand_chord_fp_br_m=chord_val,
                arc_tortuosity=tort_val,
                arm_len_pitch_med_m=arm_med_m,
            )
        )

    df = df.merge(
        pd.DataFrame(lm_rows), on="session_pitch", how="left", validate="one_to_one"
    )
    df[ARC_H_COL] = df[ARC_COL] / df[HEIGHT_COL]
    df[WRIST_ARC_H_COL] = df[WRIST_ARC_COL] / df[HEIGHT_COL]

    # Per-pitcher median arm length (median of per-pitch medians; checked vs pooled frames)
    df[ARM_LEN_COL] = df.groupby("session")["arm_len_pitch_med_m"].transform("median")
    df.loc[~(df[ARM_LEN_COL] > 0), ARM_LEN_COL] = np.nan
    df[ARM_LEN_H_COL] = df[ARM_LEN_COL] / df[HEIGHT_COL]

    pooled_arm_map = {
        sess: float(np.median(np.concatenate(arrs)))
        for sess, arrs in pitcher_arm_len_frames.items()
        if arrs
    }
    max_arm_pitch_vs_pooled = float(
        np.nanmax(np.abs(df[ARM_LEN_COL] - df["session"].map(pooled_arm_map)))
    )

    med_dt_ms = float(np.median(dt_step_ms_list)) if dt_step_ms_list else np.nan
    add_check(
        "landmarks_fp_matches_poi",
        f"max|diff|={max_lm_fp_diff:.6f} s",
        max_lm_fp_diff < 1e-4,
    )
    add_check(
        "landmarks_nearest_event_dt_ms",
        f"max={max_lm_event_dt_ms:.3f} ms, med_step={med_dt_ms:.3f} ms",
        max_lm_event_dt_ms < 2.0 and np.isfinite(med_dt_ms) and abs(med_dt_ms - 1000.0 / 360.0) < 0.05,
    )
    add_check("fp_br_lm_windows_valid", f"invalid={n_invalid_lm_win}", n_invalid_lm_win == 0)
    add_check("fp_br_lm_no_nans", f"n_pitches_with_nan={n_lm_nan_win}", n_lm_nan_win == 0)
    add_check(
        "arc_ge_straight_chord",
        f"n_fail={n_triangle_fail}",
        n_triangle_fail == 0,
    )
    add_check(
        "lh_arc_path_mirror_invariant",
        f"max|diff|={max_lh_mirror_err:.2e} m",
        max_lh_mirror_err < 1e-12,
    )
    add_check(
        "arm_length_consistency_m",
        f"full_vs_win={max_arm_len_full_vs_win_diff:.5f} m, pitch_vs_pooled={max_arm_pitch_vs_pooled:.5f} m",
        max_arm_len_full_vs_win_diff < 0.02 and max_arm_pitch_vs_pooled < 0.01,
    )

    # ---------------- 3. Cross-check torso angles against joint_angles.csv ----------------
    ja_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "BR_time",
        "torso_angle_x",
        "torso_angle_z",
    ]
    ja = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv",
        usecols=lambda c: c in ja_cols,
        dtype={"session_pitch": str},
    )
    require_cols(ja, ja_cols, "joint_angles.csv")
    ja = ja.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ja_grp = {k: g for k, g in ja.groupby("session_pitch", sort=False)}
    ja_match_poi = set(ja_grp.keys()) == poi_pids
    add_check(
        "joint_angles_pitches_match_poi", f"{len(ja_grp)}/{len(poi_pids)}", ja_match_poi
    )

    br_map = dict(zip(df["session_pitch"], df["BR_time"].to_numpy(dtype=float)))
    ja_rows: list[dict[str, object]] = []
    max_ja_br_diff = 0.0
    for pid in df["session_pitch"]:
        if pid not in ja_grp:
            ja_rows.append(
                dict(
                    session_pitch=pid,
                    torso_angle_x_br_ja=np.nan,
                    torso_angle_z_fp_ja=np.nan,
                )
            )
            continue
        ga = ja_grp[pid]
        t_ja = ga["time"].to_numpy(dtype=float)
        fp_poi = float(poi_fp_map[pid])
        br_lm = float(br_map[pid])
        br_ja = float(ga["BR_time"].iloc[0])
        if np.isfinite(br_ja) and np.isfinite(br_lm):
            max_ja_br_diff = max(max_ja_br_diff, abs(br_ja - br_lm))
        i_fp = near(t_ja, fp_poi)
        i_br = near(t_ja, br_lm)
        ja_rows.append(
            dict(
                session_pitch=pid,
                torso_angle_x_br_ja=float(ga["torso_angle_x"].iloc[i_br]),
                torso_angle_z_fp_ja=float(ga["torso_angle_z"].iloc[i_fp]),
            )
        )

    df = df.merge(
        pd.DataFrame(ja_rows), on="session_pitch", how="left", validate="one_to_one"
    )
    add_check(
        "event_br_ja_matches_lm", f"max|diff|={max_ja_br_diff:.6f} s", max_ja_br_diff < 1e-4
    )

    # Verify sign & value agreement of POI torso_anterior_tilt_br vs torso_angle_x(BR) by R/L
    sub_br = df.dropna(subset=[TORSO_FLEX_BR_COL, "torso_angle_x_br_ja"])
    r_br_all = pearson_r(
        sub_br[TORSO_FLEX_BR_COL].to_numpy(dtype=float),
        sub_br["torso_angle_x_br_ja"].to_numpy(dtype=float),
    )
    diff_br_r = float(
        (
            sub_br.loc[sub_br["p_throws"] == "R", TORSO_FLEX_BR_COL]
            - sub_br.loc[sub_br["p_throws"] == "R", "torso_angle_x_br_ja"]
        )
        .abs()
        .max()
    )
    diff_br_l = float(
        (
            sub_br.loc[sub_br["p_throws"] == "L", TORSO_FLEX_BR_COL]
            - sub_br.loc[sub_br["p_throws"] == "L", "torso_angle_x_br_ja"]
        )
        .abs()
        .max()
    )
    med_br_r = float(sub_br.loc[sub_br["p_throws"] == "R", TORSO_FLEX_BR_COL].median())
    med_br_l = float(sub_br.loc[sub_br["p_throws"] == "L", TORSO_FLEX_BR_COL].median())
    add_check(
        "torso_anterior_tilt_br_matches_torso_angle_x_R_L",
        f"r={r_br_all:.5f}, max|diff| R={diff_br_r:.3f} L={diff_br_l:.3f} deg, med R={med_br_r:+.1f} L={med_br_l:+.1f}",
        np.isfinite(r_br_all)
        and r_br_all > 0.999
        and max(diff_br_r, diff_br_l) < 0.5
        and med_br_r > 0.0
        and med_br_l > 0.0,
    )

    # Verify POI torso_rotation_fp vs torso_angle_z(FP) by R/L
    sub_rot = df.dropna(subset=[TORSO_ROT_FP_COL, "torso_angle_z_fp_ja"])
    diff_rot_r = float(
        (
            sub_rot.loc[sub_rot["p_throws"] == "R", TORSO_ROT_FP_COL]
            - sub_rot.loc[sub_rot["p_throws"] == "R", "torso_angle_z_fp_ja"]
        )
        .abs()
        .max()
    )
    diff_rot_l = float(
        (
            sub_rot.loc[sub_rot["p_throws"] == "L", TORSO_ROT_FP_COL]
            - sub_rot.loc[sub_rot["p_throws"] == "L", "torso_angle_z_fp_ja"]
        )
        .abs()
        .max()
    )
    add_check(
        "torso_rotation_fp_matches_torso_angle_z_R_L",
        f"max|diff| R={diff_rot_r:.4f} L={diff_rot_l:.4f} deg",
        max(diff_rot_r, diff_rot_l) < 0.25,
    )

    # ---------------- 4. Load force_plate.csv (1,080 Hz) & cross-check POI GRF ----------------
    fp_cols = [
        "session_pitch",
        "time",
        "rear_force_x",
        "rear_force_y",
        "rear_force_z",
        "lead_force_x",
        "lead_force_y",
        "lead_force_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    fp = pd.read_csv(
        DATA_DIR / "full_sig" / "force_plate.csv",
        usecols=lambda c: c in fp_cols,
        dtype={"session_pitch": str},
    )
    require_cols(fp, fp_cols, "force_plate.csv")
    fp_dup_t = int(fp.duplicated(["session_pitch", "time"]).sum())
    add_check("force_plate_unique_pitch_time", fp_dup_t == 0, fp_dup_t == 0)
    fp = fp.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    fp_grp = {k: g for k, g in fp.groupby("session_pitch", sort=False)}

    fp_subset_ok = set(fp_grp.keys()).issubset(poi_pids)
    add_check(
        "force_plate_pitches_subset_poi",
        f"{len(fp_grp)}/{len(poi_pids)} (missing={len(poi_pids) - len(fp_grp)})",
        fp_subset_ok and len(fp_grp) >= 400,
    )

    fp_rows: list[dict[str, object]] = []
    max_fp_event_diff = 0.0
    max_fp_nearest_dt_ms = 0.0
    n_fp_nan_win = 0

    for pid in df["session_pitch"]:
        if pid not in fp_grp:
            fp_rows.append(
                dict(
                    session_pitch=pid,
                    lead_grf_fp_br_max_n=np.nan,
                    lead_grf_full_max_n=np.nan,
                    rear_grf_pkh_fp_max_n=np.nan,
                    rear_grf_full_max_n=np.nan,
                )
            )
            continue

        gf = fp_grp[pid]
        t_fp = gf["time"].to_numpy(dtype=float)
        fp_poi = float(poi_fp_map[pid])
        br_lm = float(br_map[pid])
        fp_tbl = float(gf["fp_poi_time"].iloc[0])
        br_tbl = float(gf["BR_time"].iloc[0])
        pkh_tbl = float(gf["pkh_time"].iloc[0])

        if np.isfinite(fp_tbl) and np.isfinite(fp_poi):
            max_fp_event_diff = max(max_fp_event_diff, abs(fp_tbl - fp_poi))
        if np.isfinite(br_tbl) and np.isfinite(br_lm):
            max_fp_event_diff = max(max_fp_event_diff, abs(br_tbl - br_lm))

        lead_xyz = gf[["lead_force_x", "lead_force_y", "lead_force_z"]].to_numpy(
            dtype=float
        )
        rear_xyz = gf[["rear_force_x", "rear_force_y", "rear_force_z"]].to_numpy(
            dtype=float
        )
        lead_mag = np.linalg.norm(lead_xyz, axis=1)
        rear_mag = np.linalg.norm(rear_xyz, axis=1)

        lead_full = float(np.nanmax(lead_mag)) if np.any(np.isfinite(lead_mag)) else np.nan
        rear_full = float(np.nanmax(rear_mag)) if np.any(np.isfinite(rear_mag)) else np.nan

        if np.isfinite(fp_poi) and np.isfinite(br_lm) and fp_poi < br_lm:
            i_fp = near(t_fp, fp_poi)
            i_br = near(t_fp, br_lm)
            max_fp_nearest_dt_ms = max(
                max_fp_nearest_dt_ms,
                1000.0 * abs(t_fp[i_fp] - fp_poi),
                1000.0 * abs(t_fp[i_br] - br_lm),
            )
            l_win = lead_mag[i_fp : i_br + 1]
            if not np.all(np.isfinite(l_win)):
                n_fp_nan_win += 1
            lead_fp_br = float(np.nanmax(l_win)) if np.any(np.isfinite(l_win)) else np.nan
        else:
            lead_fp_br = np.nan

        if np.isfinite(pkh_tbl) and np.isfinite(fp_poi) and pkh_tbl < fp_poi:
            i_pkh = near(t_fp, pkh_tbl)
            i_fp = near(t_fp, fp_poi)
            r_win = rear_mag[i_pkh : i_fp + 1]
            rear_pkh_fp = float(np.nanmax(r_win)) if np.any(np.isfinite(r_win)) else np.nan
        else:
            rear_pkh_fp = np.nan

        fp_rows.append(
            dict(
                session_pitch=pid,
                lead_grf_fp_br_max_n=lead_fp_br,
                lead_grf_full_max_n=lead_full,
                rear_grf_pkh_fp_max_n=rear_pkh_fp,
                rear_grf_full_max_n=rear_full,
            )
        )

    df = df.merge(
        pd.DataFrame(fp_rows), on="session_pitch", how="left", validate="one_to_one"
    )
    df[LEAD_GRF_FPBR_COL] = df["lead_grf_fp_br_max_n"] / df["bw_n"]
    df[REAR_GRF_PKHFP_COL] = df["rear_grf_pkh_fp_max_n"] / df["bw_n"]

    add_check(
        "force_plate_events_match_poi_lm",
        f"max|diff|={max_fp_event_diff:.6f} s, nearest_dt={max_fp_nearest_dt_ms:.3f} ms",
        max_fp_event_diff < 1e-4 and max_fp_nearest_dt_ms < 1.5,
    )
    add_check("force_plate_fp_br_no_nans", f"n_pitches_with_nan={n_fp_nan_win}", n_fp_nan_win == 0)

    n_poi_lead_pos = int((df["lead_grf_mag_max"] > 0).sum())
    n_poi_rear_pos = int((df["rear_grf_mag_max"] > 0).sum())
    n_poi_lead_nonpos = int((df["lead_grf_mag_max"].notna() & (df["lead_grf_mag_max"] <= 0)).sum())
    n_poi_rear_nonpos = int((df["rear_grf_mag_max"].notna() & (df["rear_grf_mag_max"] <= 0)).sum())
    add_check(
        "poi_grf_valid_counts",
        f"lead>0:{n_poi_lead_pos}, rear>0:{n_poi_rear_pos}, nonpos=({n_poi_lead_nonpos},{n_poi_rear_nonpos})",
        n_poi_lead_pos >= 400 and n_poi_rear_pos >= 400 and n_poi_lead_nonpos == 0 and n_poi_rear_nonpos == 0,
    )

    sub_lg_full = df.dropna(subset=["lead_grf_mag_max", "lead_grf_full_max_n"])
    r_lg_full = pearson_r(
        sub_lg_full["lead_grf_mag_max"].to_numpy(dtype=float),
        sub_lg_full["lead_grf_full_max_n"].to_numpy(dtype=float),
    )
    sub_lg_win = df.dropna(subset=["lead_grf_mag_max", "lead_grf_fp_br_max_n"])
    r_lg_win = pearson_r(
        sub_lg_win["lead_grf_mag_max"].to_numpy(dtype=float),
        sub_lg_win["lead_grf_fp_br_max_n"].to_numpy(dtype=float),
    )
    sub_rg_full = df.dropna(subset=["rear_grf_mag_max", "rear_grf_full_max_n"])
    r_rg_full = pearson_r(
        sub_rg_full["rear_grf_mag_max"].to_numpy(dtype=float),
        sub_rg_full["rear_grf_full_max_n"].to_numpy(dtype=float),
    )
    add_check(
        "grf_poi_vs_force_plate_corr",
        f"lead_full r={r_lg_full:.5f}, lead_fp_br r={r_lg_win:.5f}, rear_full r={r_rg_full:.5f}",
        np.isfinite(r_lg_full) and r_lg_full > 0.99 and np.isfinite(r_rg_full) and r_rg_full > 0.99,
    )

    # Check ARC vs WRIST_ARC correlation and handedness sanity
    sub_aw = df.dropna(subset=[ARC_COL, WRIST_ARC_COL, ARC_H_COL, WRIST_ARC_H_COL])
    r_arc_wrist = pearson_r(
        sub_aw[ARC_COL].to_numpy(dtype=float), sub_aw[WRIST_ARC_COL].to_numpy(dtype=float)
    )
    r_arch_wristh = pearson_r(
        sub_aw[ARC_H_COL].to_numpy(dtype=float),
        sub_aw[WRIST_ARC_H_COL].to_numpy(dtype=float),
    )
    add_check(
        "arc_vs_wrist_arc_corr",
        f"r(ARC,WRIST)={r_arc_wrist:.4f}, r(ARC_H,WRIST_H)={r_arch_wristh:.4f}",
        np.isfinite(r_arc_wrist) and r_arc_wrist > 0.95,
    )

    # ---------------- 5. Pitcher-mean table ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        SPEED_COL,
        ARC_COL,
        ARC_H_COL,
        WRIST_ARC_COL,
        WRIST_ARC_H_COL,
        "hand_chord_fp_br_m",
        "arc_tortuosity",
        TORSO_ROT_FP_COL,
        SEP_FP_COL,
        SCAP_RET_COL,
        LAYBACK_COL,
        TORSO_FLEX_BR_COL,
        ARM_LEN_COL,
        ARM_LEN_H_COL,
        FP_BR_MS_COL,
        LEAD_GRF_POI_COL,
        REAR_GRF_POI_COL,
        LEAD_GRF_FPBR_COL,
        REAR_GRF_PKHFP_COL,
    ]
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    n_grf_pitchers = int(ath[LEAD_GRF_POI_COL].notna().sum())
    n_grf_fpbr_pitchers = int(ath[LEAD_GRF_FPBR_COL].notna().sum())

    add_check(
        "sample_sizes",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L), grf_pitchers={n_grf_pitchers} (fp_br={n_grf_fpbr_pitchers})",
        len(df) == 411 and n_pitchers == 100,
    )

    # High-velocity pitcher descriptive context (claim mentions 95+ mph)
    n_ge95 = int((ath[SPEED_COL] >= 95.0).sum())
    n_ge90 = int((ath[SPEED_COL] >= 90.0).sum())
    hi90 = ath[(ath[SPEED_COL] >= 90.0)].dropna(subset=[ARC_H_COL, LEAD_GRF_POI_COL])
    r_hi90 = (
        pearson_r(
            hi90[ARC_H_COL].to_numpy(dtype=float),
            hi90[LEAD_GRF_POI_COL].to_numpy(dtype=float),
        )
        if len(hi90) >= 4
        else np.nan
    )
    add_check(
        "high_velo_pitchers_context",
        f"mean>=95mph: n={n_ge95}; mean>=90mph: n={n_ge90} (grf_n={len(hi90)}, r(ARC_H,leadGRF)={r_hi90:+.3f})",
        True,
    )

    # ---------------- 6. Build model rows ----------------
    model_rows: list[dict[str, object]] = []

    # --- Test 1: Descriptives (median / IQR) ---
    for m in ARC_METRICS:
        col = m["col"]
        model_rows.append(_desc_row(df[col], col, "pitch", "all", n_pitchers, len(df)))
        model_rows.append(_desc_row(ath[col], col, "pitcher_mean", "all", n_pitchers, len(df)))
        for hand in ("R", "L"):
            sd_h = df[df["p_throws"] == hand]
            sa_h = ath[ath["p_throws"] == hand]
            model_rows.append(
                _desc_row(sd_h[col], col, "pitch", hand, len(sa_h), len(sd_h))
            )

    for col in (
        FP_BR_MS_COL,
        ARM_LEN_COL,
        LEAD_GRF_POI_COL,
        LEAD_GRF_FPBR_COL,
        REAR_GRF_POI_COL,
    ):
        model_rows.append(
            _desc_row(
                ath[col],
                col,
                "pitcher_mean",
                "all",
                int(ath[col].notna().sum()),
                int(df[col].notna().sum()),
            )
        )

    # --- Test 2: Speed vs ARC, ARC_H, WRIST_ARC, WRIST_ARC_H ---
    subsets_rl: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]
    for m in ARC_METRICS:
        mid = m["id"]
        col = m["col"]
        unit = m["unit"]
        run_subsets = subsets_rl if m["group"] == "primary" else [subsets_rl[0]]
        for subset_name, sub_ath, sub_df in run_subsets:
            model_rows.append(
                eval_between_pair(
                    sub_ath,
                    sub_df,
                    SPEED_COL,
                    col,
                    [],
                    section="test2_speed",
                    model_id=f"speed_{mid}_btw_unadj",
                    subset=subset_name,
                    slope_unit=f"mph/{unit}",
                )
            )
            model_rows.append(
                eval_between_pair(
                    sub_ath,
                    sub_df,
                    SPEED_COL,
                    col,
                    [HEIGHT_COL, MASS_COL],
                    section="test2_speed",
                    model_id=f"speed_{mid}_btw_ctrl_hm",
                    subset=subset_name,
                    slope_unit=f"mph/{unit}",
                )
            )
            model_rows.append(
                eval_within_pair(
                    sub_df,
                    SPEED_COL,
                    col,
                    section="test2_speed",
                    model_id=f"speed_{mid}_wtn",
                    subset=subset_name,
                    slope_unit=f"mph/{unit}",
                )
            )

    # --- Test 3: Composite claim (correlations + full standardised OLS) ---
    for comp in COMP_COLS + [ARM_LEN_H_COL]:
        model_rows.append(
            eval_between_pair(
                ath,
                df,
                ARC_H_COL,
                comp,
                [],
                section="test3_composite_corr",
                model_id=f"comp_{comp}_btw",
                subset="all",
                slope_unit=f"height/{comp}",
            )
        )
        model_rows.append(
            eval_within_pair(
                df,
                ARC_H_COL,
                comp,
                section="test3_composite_corr",
                model_id=f"comp_{comp}_wtn",
                subset="all",
                slope_unit=f"height/{comp}",
            )
        )

    # Primary pre-stated OLS: ARC_H ~ all 7 components (between, standardised)
    model_rows.extend(
        eval_composite_ols(
            ath, df, ARC_H_COL, COMP_COLS, model_id="composite_ols_primary", subset="all"
        )
    )
    # Companion sensitivity OLS: arm_length_over_height in place of arm_length_m
    model_rows.extend(
        eval_composite_ols(
            ath,
            df,
            ARC_H_COL,
            COMP_COLS_ARM_H,
            model_id="composite_ols_arm_h_sens",
            subset="all",
        )
    )

    # --- Test 4: Trade-off claim (GRF correlations + z-scored interaction) ---
    for grf_col, tag in (
        (LEAD_GRF_POI_COL, "lead_poi"),
        (LEAD_GRF_FPBR_COL, "lead_fp_br"),
        (REAR_GRF_POI_COL, "rear_poi"),
        (REAR_GRF_PKHFP_COL, "rear_pkh_fp"),
    ):
        # r(ARC_H, GRF) between & within (claim implies negative)
        model_rows.append(
            eval_between_pair(
                ath,
                df,
                grf_col,
                ARC_H_COL,
                [],
                section="test4_grf_corr",
                model_id=f"arch_vs_{tag}_btw",
                subset="all",
                slope_unit="BW/height",
            )
        )
        model_rows.append(
            eval_within_pair(
                df,
                grf_col,
                ARC_H_COL,
                section="test4_grf_corr",
                model_id=f"arch_vs_{tag}_wtn",
                subset="all",
                slope_unit="BW/height",
            )
        )
        # Context: r(GRF, speed) between & within
        model_rows.append(
            eval_between_pair(
                ath,
                df,
                SPEED_COL,
                grf_col,
                [],
                section="test4_grf_corr",
                model_id=f"speed_vs_{tag}_btw",
                subset="all",
                slope_unit="mph/BW",
            )
        )
        model_rows.append(
            eval_within_pair(
                df,
                SPEED_COL,
                grf_col,
                section="test4_grf_corr",
                model_id=f"speed_vs_{tag}_wtn",
                subset="all",
                slope_unit="mph/BW",
            )
        )

    # Primary interaction: speed ~ ARC_H + leadGRF + ARC_H*leadGRF (z-scored)
    model_rows.extend(
        eval_tradeoff_interaction(
            ath, df, ARC_H_COL, LEAD_GRF_POI_COL, model_id="tradeoff_lead_poi"
        )
    )
    # Sensitivity: force_plate FP->BR lead GRF
    model_rows.extend(
        eval_tradeoff_interaction(
            ath, df, ARC_H_COL, LEAD_GRF_FPBR_COL, model_id="tradeoff_lead_fp_br"
        )
    )
    # Sensitivity: controlling height & mass
    model_rows.extend(
        eval_tradeoff_interaction(
            ath,
            df,
            ARC_H_COL,
            LEAD_GRF_POI_COL,
            model_id="tradeoff_lead_poi_ctrl_hm",
            extra_zcols=[HEIGHT_COL, MASS_COL],
        )
    )
    # Companion: rear GRF interaction
    model_rows.extend(
        eval_tradeoff_interaction(
            ath, df, ARC_H_COL, REAR_GRF_POI_COL, model_id="tradeoff_rear_poi"
        )
    )

    # --- Test 5: Split-half (sorted sessions, np.random.default_rng(56)) ---
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed56",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) == 50 and len(split_groups[1][1]) == 50,
    )

    split_summary: dict[str, tuple[dict[str, object], dict[str, object]]] = {}

    def _run_split(
        key: str,
        fn,
        est_key: str,
        excl_key: str,
        is_prestated: bool,
    ) -> None:
        h_recs: list[dict[str, object]] = []
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr]
            sub_d = df[df["session"].isin(sess_arr)]
            rec = fn(half_name, sub_a, sub_d)
            rec["section"] = "test5_split_half"
            rec["is_prestated_split_half"] = is_prestated
            h_recs.append(rec)
        passed = _both_halves_pass(h_recs[0], h_recs[1], est_key, excl_key)
        for rec in h_recs:
            rec["both_halves_excl_0_same_sign"] = passed
            model_rows.append(rec)
        split_summary[key] = (h_recs[0], h_recs[1])

    # Pre-stated split-half 1: r(ARC_H, speed | height, mass) between
    _run_split(
        "arch_speed_btw_hm",
        lambda hn, sa, sd: eval_between_pair(
            sa,
            sd,
            SPEED_COL,
            ARC_H_COL,
            [HEIGHT_COL, MASS_COL],
            section="test5_split_half",
            model_id="split_arch_speed_btw_hm",
            subset=hn,
            slope_unit="mph/height",
        ),
        "r",
        "r_ci_excl_0",
        True,
    )
    # Pre-stated split-half 2: r(ARC, speed) within
    _run_split(
        "arc_speed_wtn",
        lambda hn, sa, sd: eval_within_pair(
            sd,
            SPEED_COL,
            ARC_COL,
            section="test5_split_half",
            model_id="split_arc_speed_wtn",
            subset=hn,
            slope_unit="mph/m",
        ),
        "r",
        "r_ci_excl_0",
        True,
    )
    # Pre-stated split-half 3: ARC_H x leadGRF interaction (z-scored, between)
    _run_split(
        "tradeoff_int_lead_poi",
        lambda hn, sa, sd: eval_tradeoff_interaction(
            sa,
            sd,
            ARC_H_COL,
            LEAD_GRF_POI_COL,
            model_id="split_tradeoff_int_lead_poi",
            subset=hn,
            section="test5_split_half",
            interaction_only=True,
        )[0],
        "std_beta",
        "std_beta_ci_excl_0",
        True,
    )
    # Companion split-half: force_plate FP->BR interaction & r(ARC_H, leadGRF)
    _run_split(
        "tradeoff_int_lead_fp_br",
        lambda hn, sa, sd: eval_tradeoff_interaction(
            sa,
            sd,
            ARC_H_COL,
            LEAD_GRF_FPBR_COL,
            model_id="split_tradeoff_int_lead_fp_br",
            subset=hn,
            section="test5_split_half",
            interaction_only=True,
        )[0],
        "std_beta",
        "std_beta_ci_excl_0",
        False,
    )
    _run_split(
        "arch_leadgrf_btw",
        lambda hn, sa, sd: eval_between_pair(
            sa,
            sd,
            LEAD_GRF_POI_COL,
            ARC_H_COL,
            [],
            section="test5_split_half",
            model_id="split_arch_leadgrf_btw",
            subset=hn,
            slope_unit="BW/height",
        ),
        "r",
        "r_ci_excl_0",
        False,
    )

    models_df = pd.DataFrame(model_rows)[MODEL_ROW_COLS]

    # OLS orthogonality check across all OLS fits
    orth_vals = models_df["max_orth_err"].to_numpy(dtype=float)
    orth_fin = orth_vals[np.isfinite(orth_vals)]
    max_orth_all = float(np.max(orth_fin)) if len(orth_fin) > 0 else np.nan
    add_check(
        "ols_normal_eq_orthogonality",
        f"max|X^T r|={max_orth_all:.2e}",
        np.isfinite(max_orth_all) and max_orth_all < 1e-7,
    )

    # ---------------- 7. Save 3 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        HEIGHT_COL,
        MASS_COL,
        "bw_n",
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
        "BR_time",
        FP_BR_MS_COL,
        "n_frames_fp_br",
        ARC_COL,
        ARC_H_COL,
        WRIST_ARC_COL,
        WRIST_ARC_H_COL,
        "hand_chord_fp_br_m",
        "arc_tortuosity",
        TORSO_ROT_FP_COL,
        SEP_FP_COL,
        SCAP_RET_COL,
        LAYBACK_COL,
        TORSO_FLEX_BR_COL,
        "torso_angle_x_br_ja",
        "torso_angle_z_fp_ja",
        "arm_len_pitch_med_m",
        ARM_LEN_COL,
        ARM_LEN_H_COL,
        "lead_grf_mag_max",
        "rear_grf_mag_max",
        LEAD_GRF_POI_COL,
        REAR_GRF_POI_COL,
        "lead_grf_fp_br_max_n",
        LEAD_GRF_FPBR_COL,
        "lead_grf_full_max_n",
        "rear_grf_pkh_fp_max_n",
        REAR_GRF_PKHFP_COL,
        "rear_grf_full_max_n",
    ]
    checks_df = pd.DataFrame(checks)
    df[per_pitch_cols].to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    models_df.to_csv(
        OUT_DIR / "acceleration_arc_models.csv", index=False, encoding="utf-8-sig"
    )
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | N={len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L), "
        f"FP_GRF={len(fp_grp)} pitches ({n_grf_pitchers} pitchers) | "
        f"LH_mirror={max_lh_mirror_err:.1e}m | torsoBR_r={r_br_all:.4f} | leadGRF_fpbr_r={r_lg_win:.4f}"
    )

    arc_med, arc_iqr = _med_iqr(df[ARC_COL])
    arch_med, arch_iqr = _med_iqr(df[ARC_H_COL])
    warc_med, warc_iqr = _med_iqr(df[WRIST_ARC_COL])
    warch_med, warch_iqr = _med_iqr(df[WRIST_ARC_H_COL])
    print(
        f"T1 Desc med[IQR] (pitches): ARC={arc_med:.3f}[{arc_iqr:.3f}]m "
        f"ARC_H={arch_med:.3f}[{arch_iqr:.3f}] ({100*arch_med:.1f}%H) | "
        f"WRIST={warc_med:.3f}[{warc_iqr:.3f}]m WRIST_H={warch_med:.3f}[{warch_iqr:.3f}] | "
        f"r(ARC,WRIST)={r_arc_wrist:.3f}"
    )

    def _row(mid: str, subset: str = "all", pred: str | None = None) -> pd.Series:
        m = (models_df["model_id"] == mid) & (models_df["subset"] == subset)
        if pred is not None:
            m = m & (models_df["predictor"] == pred)
        return models_df[m].iloc[0]

    for m in ARC_METRICS:
        mid = m["id"]
        bu = _row(f"speed_{mid}_btw_unadj")
        bc = _row(f"speed_{mid}_btw_ctrl_hm")
        wt = _row(f"speed_{mid}_wtn")
        f1 = "*" if bu["r_ci_excl_0"] else " "
        f2 = "*" if bc["r_ci_excl_0"] else " "
        f3 = "*" if wt["r_ci_excl_0"] else " "
        print(
            f"T2 Speed {mid:11s} | btw{f1} r={bu['r']:+.3f}[{bu['r_ci_lo']:+.3f},{bu['r_ci_hi']:+.3f}] | "
            f"btw|HM{f2} pr={bc['r']:+.3f}[{bc['r_ci_lo']:+.3f},{bc['r_ci_hi']:+.3f}] | "
            f"wtn{f3} r={wt['r']:+.3f}[{wt['r_ci_lo']:+.3f},{wt['r_ci_hi']:+.3f}] b={wt['slope']:+.2f}"
        )

    ols_rows = models_df[
        (models_df["model_id"] == "composite_ols_primary") & (models_df["subset"] == "all")
    ]
    ols_r2 = float(ols_rows["r2"].iloc[0])
    ols_r2_lo = float(ols_rows["r2_ci_lo"].iloc[0])
    ols_r2_hi = float(ols_rows["r2_ci_hi"].iloc[0])
    ols_adj = float(ols_rows["adj_r2"].iloc[0])
    print(
        f"T3 Composite OLS ARC_H ~ 7 comps (n={int(ols_rows['n_pitchers'].iloc[0])}): "
        f"R2={ols_r2:.3f}[{ols_r2_lo:.3f},{ols_r2_hi:.3f}] adjR2={ols_adj:.3f}"
    )
    for comp in COMP_COLS:
        cb = _row(f"comp_{comp}_btw")
        cw = _row(f"comp_{comp}_wtn")
        co = _row("composite_ols_primary", pred=comp)
        fb = "*" if cb["r_ci_excl_0"] else " "
        fw = "*" if cw["r_ci_excl_0"] else " "
        fo = "*" if co["std_beta_ci_excl_0"] else " "
        w_str = (
            f"wtn{fw} r={cw['r']:+.3f}[{cw['r_ci_lo']:+.3f},{cw['r_ci_hi']:+.3f}]"
            if np.isfinite(cw["r"])
            else "wtn  N/A(const)            "
        )
        print(
            f"   {comp:35s} | btw{fb} r={cb['r']:+.3f}[{cb['r_ci_lo']:+.3f},{cb['r_ci_hi']:+.3f}] | "
            f"{w_str} | OLS_b{fo}={co['std_beta']:+.3f}[{co['std_beta_ci_lo']:+.3f},{co['std_beta_ci_hi']:+.3f}] p={co['ols_analytic_p']:.3g}"
        )

    for tag, lbl in (
        ("lead_poi", "leadGRF(POI) "),
        ("lead_fp_br", "leadGRF(FPBR)"),
        ("rear_poi", "rearGRF(POI) "),
    ):
        rc = _row(f"arch_vs_{tag}_btw")
        rw = _row(f"arch_vs_{tag}_wtn")
        rs = _row(f"speed_vs_{tag}_btw")
        f1 = "*" if rc["r_ci_excl_0"] else " "
        f2 = "*" if rw["r_ci_excl_0"] else " "
        print(
            f"T4 Corr {lbl}: btw{f1} r(ARC_H,GRF)={rc['r']:+.3f}[{rc['r_ci_lo']:+.3f},{rc['r_ci_hi']:+.3f}] | "
            f"wtn{f2} r={rw['r']:+.3f}[{rw['r_ci_lo']:+.3f},{rw['r_ci_hi']:+.3f}] | "
            f"btw r(GRF,spd)={rs['r']:+.3f}[{rs['r_ci_lo']:+.3f},{rs['r_ci_hi']:+.3f}]"
        )

    for mid, gcol, lbl in (
        ("tradeoff_lead_poi", LEAD_GRF_POI_COL, "leadPOI   "),
        ("tradeoff_lead_fp_br", LEAD_GRF_FPBR_COL, "leadFPBR  "),
        ("tradeoff_lead_poi_ctrl_hm", LEAD_GRF_POI_COL, "leadPOI|HM"),
        ("tradeoff_rear_poi", REAR_GRF_POI_COL, "rearPOI   "),
    ):
        r1 = _row(mid, pred=ARC_H_COL)
        r2 = _row(mid, pred=gcol)
        ri = _row(mid, pred=f"{ARC_H_COL}_x_{gcol}")
        fi = "*" if ri["std_beta_ci_excl_0"] else " "
        print(
            f"T4 Inter {lbl} (n={int(ri['n_pitchers'])}): "
            f"b_ARC_H={r1['std_beta']:+.3f} b_GRF={r2['std_beta']:+.3f} | "
            f"b_int{fi}={ri['std_beta']:+.3f}[{ri['std_beta_ci_lo']:+.3f},{ri['std_beta_ci_hi']:+.3f}] "
            f"({ri['slope']:+.2f}mph) p={ri['ols_analytic_p']:.3g} R2={ri['r2']:.3f} dR2={ri['delta_r2']:+.3f}"
        )

    for key, label, ek, lo_k, hi_k in (
        ("arch_speed_btw_hm", "r(ARC_H,spd|H,M) btw", "r", "r_ci_lo", "r_ci_hi"),
        ("arc_speed_wtn", "r(ARC,spd)       wtn", "r", "r_ci_lo", "r_ci_hi"),
        (
            "tradeoff_int_lead_poi",
            "b_int ARC_H*leadGRF ",
            "std_beta",
            "std_beta_ci_lo",
            "std_beta_ci_hi",
        ),
    ):
        h1, h2 = split_summary[key]
        print(
            f"T5 SplitHalf(seed={SPLIT_SEED}) {label}: "
            f"H1(n={int(h1['n_pitchers'])})={h1[ek]:+.3f}[{h1[lo_k]:+.3f},{h1[hi_k]:+.3f}] | "
            f"H2(n={int(h2['n_pitchers'])})={h2[ek]:+.3f}[{h2[lo_k]:+.3f},{h2[hi_k]:+.3f}] | "
            f"pass={bool(h1['both_halves_excl_0_same_sign'])}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs: per_pitch.csv, acceleration_arc_models.csv, checks.csv)")


if __name__ == "__main__":
    main()
