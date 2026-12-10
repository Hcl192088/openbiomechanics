"""Analyze OBP release extension vs pitch speed and its 4-component decomposition.

Research question:
  Does release extension (how far toward home plate the throwing hand is at
  ball release relative to the rubber proxy) relate to pitch speed
  (`pitch_speed_mph`) in OBP, and which mechanical components build extension
  between pitchers and within a pitcher?

Prior overlap check (`結論/細節`):
  - `MLB身高固定下extension與四縫線球速.md`: 2025 MLB Statcast FF (678 pitchers,
    >=100 FF) found no height-controlled between-pitcher gain of release speed
    with release extension (-0.16 mph/ft, 95% CI [-0.69, +0.37], p = 0.554;
    status: 不支持). This script tests the analogous OBP lab-measured extension
    (between controlling height and within pitcher) and decomposes its sources.
  - `放球腕點散布的肩中心與手臂來源.md`: OBP (411 pitches, 100 pitchers) decomposed
    lab-frame `wrist_jc` at `BR_time` into `shoulder_jc` + (`wrist_jc - shoulder_jc`)
    + 2*cov. Along x (toward home), shoulder center accounted for 61% [54, 69]
    within-pitcher and 71% between-pitcher of wrist x variance (wrist-rel-shoulder
    24% [21, 27] within, 2*cov +16% [+6, +23]); within-pitcher lab wrist x vs
    speed crossed 0. Distinct from this script: lab-frame wrist (no rubber proxy),
    2-part split rather than E1-E4, and no height-controlled between speed test.
  - `以前踝為原點的放球肩位置變異.md`: OBP (411/100) evaluated
    `shoulder_jc_x(BR_time) - lead_ankle_jc_x(fp_poi_time)` (= E2 + E3 here).
    Referencing to FP lead ankle cut between-pitcher variance to 0.350
    [0.249, 0.488] of lab variance, while within-pitcher variance ratio was
    1.094 [0.864, 1.400].
  - `落地肩位置與放球腕相對肩位置.md`: OBP (411/100) tested `shoulder_jc_x(FP)` vs
    `wrist_jc_x(BR) - shoulder_jc_x(BR)` (arm reach analogous to E4): within
    r = +0.029 [-0.087, +0.138], between r = +0.285 [+0.079, +0.469].
  - `抬腳最高點重心前速與放球肩位置.md` (& `抬腳重心前速與放球位置及煞車的分半確認.md`):
    OBP (410/100) linked PKH COM forward velocity to lab `shoulder_jc_x(BR)`
    (within r = +0.260 [+0.161, +0.367], between r = -0.103 [-0.273, +0.068]).
  - Other `放球腕` notes in `結論/細節` address lateral/vertical position, wrist
    velocity, scatter by level, or follow-through rather than forward release
    extension (e.g. `放球腕相對肩側向位置與球速.md`, `放球腕垂直速度與球速.md`,
    `落地重心高度與放球腕相對肩高度.md`, `最大外旋肩外展與放球腕相對肩高度.md`,
    `放球本壘向腕速與隨揮肩淨功.md`, `放球肩與腕側向抵銷及球速.md`,
    `高中與大學投手的放球腕點散布.md`).

Data & convention rules (per AGENTS.md):
  - Lab +x points toward home plate for all pitches (both R and L pitchers;
    y-mirroring M = diag(1, -1, 1) leaves x invariant).
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Events: `pkh_time` (PKH), `fp_poi_time` (FP), `BR_time` (BR), matched to
    nearest 360 Hz frame in `landmarks.csv`.
  - Pelvis centre x = `0.5 * (lead_hip_x + rear_hip_x)` (project convention).
  - Rear ankle at PKH (`rear_ankle_jc_x`) serves as rubber proxy (verified in
    `landmarks.csv`; no heel/toe markers exist in `landmarks.csv`).
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata).
  - Pitcher / pitcher-cluster bootstrap: N = 2000, seed = 0.
  - Split-half: sorted sessions shuffled with `np.random.default_rng(55)` for
    `r(extension, speed | height)` between and `r(extension, speed)` within
    (plus companion rows).

Pre-stated definitions (all lab +x toward home plate, metres):
  - `extension_m`               = `hand_jc_x(BR) - rear_ankle_jc_x(PKH)`
  - `extension_over_height`     = `extension_m / session_height_m`
  - `E1_stride_m`               = `lead_ankle_jc_x(FP) - rear_ankle_jc_x(PKH)`
  - `E2_pelvis_to_lead_ankle_m` = `pelvis_center_x(BR) - lead_ankle_jc_x(FP)`
  - `E3_trunk_lean_m`           = `shoulder_jc_x(BR) - pelvis_center_x(BR)`
  - `E4_arm_reach_m`            = `hand_jc_x(BR) - shoulder_jc_x(BR)`
  Exact identity: `E1 + E2 + E3 + E4 == extension_m` (verified per pitch).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/release_extension_outputs/
    1. `release_extension_models.csv`
    2. `release_extension_variance_decomp.csv`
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
    near,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
    within_pitcher_ols_target,
)
from analyze_arm_position_joint_load import boot_ci

OUT_DIR = HERE / "release_extension_outputs"
SPLIT_SEED = 55
M_TO_FT = 3.280839895013123

EXT_COL = "extension_m"
EXT_H_COL = "extension_over_height"
E1_COL = "E1_stride_m"
E2_COL = "E2_pelvis_to_lead_ankle_m"
E3_COL = "E3_trunk_lean_m"
E4_COL = "E4_arm_reach_m"

E1_H_COL = "E1_stride_over_height"
E2_H_COL = "E2_pelvis_to_lead_ankle_over_height"
E3_H_COL = "E3_trunk_lean_over_height"
E4_H_COL = "E4_arm_reach_over_height"

COMP_COLS = [E1_COL, E2_COL, E3_COL, E4_COL]
COMP_H_COLS = [E1_H_COL, E2_H_COL, E3_H_COL, E4_H_COL]
COMP_IDS = ["E1", "E2", "E3", "E4"]

LM_REQ_COLS = [
    "session_pitch",
    "time",
    "pkh_time",
    "fp_poi_time",
    "BR_time",
    "hand_jc_x",
    "shoulder_jc_x",
    "lead_hip_x",
    "rear_hip_x",
    "lead_ankle_jc_x",
    "rear_ankle_jc_x",
]

METRICS: list[dict[str, str]] = [
    dict(
        id="EXT",
        group="primary",
        col=EXT_COL,
        unit="m",
        note="hand_jc_x(BR) - rear_ankle_jc_x(PKH)",
    ),
    dict(
        id="EXT_H",
        group="primary_norm",
        col=EXT_H_COL,
        unit="height",
        note="(hand_jc_x(BR) - rear_ankle_jc_x(PKH)) / session_height_m",
    ),
    dict(
        id="E1",
        group="component",
        col=E1_COL,
        unit="m",
        note="lead_ankle_jc_x(FP) - rear_ankle_jc_x(PKH)",
    ),
    dict(
        id="E2",
        group="component",
        col=E2_COL,
        unit="m",
        note="pelvis_center_x(BR) - lead_ankle_jc_x(FP)",
    ),
    dict(
        id="E3",
        group="component",
        col=E3_COL,
        unit="m",
        note="shoulder_jc_x(BR) - pelvis_center_x(BR)",
    ),
    dict(
        id="E4",
        group="component",
        col=E4_COL,
        unit="m",
        note="hand_jc_x(BR) - shoulder_jc_x(BR)",
    ),
    dict(
        id="E1_H",
        group="component_norm",
        col=E1_H_COL,
        unit="height",
        note="E1_stride_m / session_height_m",
    ),
    dict(
        id="E2_H",
        group="component_norm",
        col=E2_H_COL,
        unit="height",
        note="E2_pelvis_to_lead_ankle_m / session_height_m",
    ),
    dict(
        id="E3_H",
        group="component_norm",
        col=E3_H_COL,
        unit="height",
        note="E3_trunk_lean_m / session_height_m",
    ),
    dict(
        id="E4_H",
        group="component_norm",
        col=E4_H_COL,
        unit="height",
        note="E4_arm_reach_m / session_height_m",
    ),
]

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    HEIGHT_COL: "Pitcher Height (m)",
    EXT_COL: (
        "Release Extension (Toward Home (+)/Away (-), "
        "hand_jc_x(BR) - rear_ankle_jc_x(PKH), m)"
    ),
    EXT_H_COL: (
        "Release Extension / Height (Toward Home (+)/Away (-), "
        "fraction of height)"
    ),
    E1_COL: (
        "E1 Stride (Toward Home (+)/Away (-), "
        "lead_ankle_jc_x(FP) - rear_ankle_jc_x(PKH), m)"
    ),
    E2_COL: (
        "E2 Pelvis-to-Lead-Ankle (Pelvis Ahead (+)/Behind (-) Lead Ankle at FP, "
        "pelvis_center_x(BR) - lead_ankle_jc_x(FP), m)"
    ),
    E3_COL: (
        "E3 Trunk Lean (Toward Home (+)/Away (-), "
        "shoulder_jc_x(BR) - pelvis_center_x(BR), m)"
    ),
    E4_COL: (
        "E4 Arm Reach (Toward Home (+)/Away (-), "
        "hand_jc_x(BR) - shoulder_jc_x(BR), m)"
    ),
    E1_H_COL: "E1 Stride / Height (Toward Home (+)/Away (-), fraction of height)",
    E2_H_COL: (
        "E2 Pelvis-to-Lead-Ankle / Height "
        "(Pelvis Ahead (+)/Behind (-) Lead Ankle at FP, fraction of height)"
    ),
    E3_H_COL: "E3 Trunk Lean / Height (Toward Home (+)/Away (-), fraction of height)",
    E4_H_COL: "E4 Arm Reach / Height (Toward Home (+)/Away (-), fraction of height)",
}


def _ols_resid_1d(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return OLS residual of y regressed on [1, z]."""
    z0 = z - z.mean()
    denom = float(np.dot(z0, z0))
    y0 = y - y.mean()
    if denom <= 0.0 or not np.isfinite(denom):
        return np.full_like(y, np.nan, dtype=float)
    slope = float(np.dot(z0, y0) / denom)
    return y0 - slope * z0


def eval_speed_between(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    subset_name: str,
    control_height: bool,
) -> dict[str, object]:
    """Evaluate between-pitcher speed association (unadjusted or controlling height)."""
    mcol = metric["col"]
    zcols = [HEIGHT_COL] if control_height else []
    xcols = [mcol] + zcols
    fit = between_pitcher_ols_target(sub_ath, SPEED_COL, xcols, target_idx=0)

    sa = sub_ath.dropna(subset=[SPEED_COL] + xcols)
    if len(sa) >= 4 + len(zcols):
        xv = sa[mcol].to_numpy(dtype=float)
        yv = sa[SPEED_COL].to_numpy(dtype=float)
        zv = sa[zcols].to_numpy(dtype=float) if zcols else None
        r_val, r_lo, r_hi, r_p = safe_boot_r_ci(xv, yv, zv)
    else:
        r_val = r_lo = r_hi = r_p = np.nan

    # Height correlation context on same pitchers (unadjusted rows)
    r_h = r_h_lo = r_h_hi = np.nan
    sa_h = sub_ath.dropna(subset=[mcol, HEIGHT_COL])
    if len(sa_h) >= 4:
        r_h, r_h_lo, r_h_hi, _ = safe_boot_r_ci(
            sa_h[mcol].to_numpy(dtype=float),
            sa_h[HEIGHT_COL].to_numpy(dtype=float),
        )

    n_pitches_valid = int(sub_df.dropna(subset=[SPEED_COL] + xcols).shape[0])
    formula = (
        f"{SPEED_COL} ~ {mcol} + {HEIGHT_COL}"
        if control_height
        else f"{SPEED_COL} ~ {mcol}"
    )

    return dict(
        subset=subset_name,
        metric_id=metric["id"],
        metric_group=metric["group"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="between_pitchers",
        controls=HEIGHT_COL if control_height else "none",
        model_formula=formula,
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=n_pitches_valid,
        n_pitchers_ge2=np.nan,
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
        slope_unit=f"mph/{metric['unit']}",
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        r2=float(fit["r2"]),
        ols_analytic_p=float(fit["analytic_p"]),
        max_orth_err=float(fit["max_orth_err"]),
        r_with_height=float(r_h),
        r_with_height_ci_lo=float(r_h_lo),
        r_with_height_ci_hi=float(r_h_hi),
        is_prestated_split_half=False,
        r_both_halves_excl_0_same_sign=np.nan,
    )


def eval_speed_within(
    sub_df: pd.DataFrame,
    metric: dict[str, str],
    subset_name: str,
) -> dict[str, object]:
    """Evaluate within-pitcher (pitcher-centred) speed association."""
    mcol = metric["col"]
    fit = within_pitcher_ols_target(sub_df, SPEED_COL, [mcol], target_idx=0)
    r_val, r_lo, r_hi, n_ge2, _ = safe_within_pitcher_r(sub_df, mcol, SPEED_COL)

    return dict(
        subset=subset_name,
        metric_id=metric["id"],
        metric_group=metric["group"],
        metric=mcol,
        metric_unit=metric["unit"],
        metric_label=METRIC_LABELS[mcol],
        level="within_pitcher",
        controls="pitcher_centred",
        model_formula=f"{SPEED_COL} ~ {mcol} (pitcher-centred)",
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
        slope_unit=f"mph/{metric['unit']}",
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        r2=float(fit["r2"]),
        ols_analytic_p=float(fit["analytic_p"]),
        max_orth_err=float(fit["max_orth_err"]),
        r_with_height=np.nan,
        r_with_height_ci_lo=np.nan,
        r_with_height_ci_hi=np.nan,
        is_prestated_split_half=False,
        r_both_halves_excl_0_same_sign=np.nan,
    )


def variance_decomp_between(
    sub_ath: pd.DataFrame,
    target_key: str,
    target_col: str,
    comp_cols: list[str],
    unit: str,
    subset_name: str,
    resid_height: bool = False,
) -> list[dict[str, object]]:
    """Between-pitcher variance shares cov(Y, E_k) / var(Y) with pitcher bootstrap CIs."""
    req = [target_col] + list(comp_cols) + ([HEIGHT_COL] if resid_height else [])
    sa = sub_ath.dropna(subset=req)
    n = len(sa)
    min_n = 5 if resid_height else 4

    y_raw = sa[target_col].to_numpy(dtype=float)
    E_raw = sa[comp_cols].to_numpy(dtype=float)  # (n, 4)
    h_raw = sa[HEIGHT_COL].to_numpy(dtype=float) if resid_height else None

    if n >= min_n:
        if resid_height and h_raw is not None:
            y0 = _ols_resid_1d(y_raw, h_raw)
            E0 = np.column_stack([_ols_resid_1d(E_raw[:, k], h_raw) for k in range(len(comp_cols))])
        else:
            y0 = y_raw - y_raw.mean()
            E0 = E_raw - E_raw.mean(axis=0)
        syy = float(np.dot(y0, y0))
        target_sd = float(np.sqrt(syy / (n - 1))) if (n > 1 and syy >= 0.0) else np.nan
    else:
        y0 = np.empty(0, dtype=float)
        E0 = np.empty((0, len(comp_cols)), dtype=float)
        syy = np.nan
        target_sd = np.nan

    rows: list[dict[str, object]] = []
    for k, (cid, ccol) in enumerate(zip(COMP_IDS, comp_cols)):
        comp_mean = float(np.mean(E_raw[:, k])) if n > 0 else np.nan
        comp_med, comp_iqr = _med_iqr(sa[ccol]) if n > 0 else (np.nan, np.nan)

        if n >= min_n and np.isfinite(syy) and syy > 0.0:
            ek0 = E0[:, k]
            skk = float(np.dot(ek0, ek0))
            syk = float(np.dot(y0, ek0))
            comp_sd = float(np.sqrt(skk / (n - 1))) if n > 1 else np.nan
            cov_share = syk / syy
            own_share = skk / syy
            cross_share = (syk - skk) / syy
            r_ce = syk / np.sqrt(syy * skk) if skk > 0.0 else np.nan

            def _make_boot_fn(col_idx: int, kind: str):
                def _fn(idx: np.ndarray) -> float:
                    yb_raw = y_raw[idx]
                    eb_raw = E_raw[idx, col_idx]
                    if resid_height and h_raw is not None:
                        hb = h_raw[idx]
                        yb = _ols_resid_1d(yb_raw, hb)
                        eb = _ols_resid_1d(eb_raw, hb)
                        if not (np.all(np.isfinite(yb)) and np.all(np.isfinite(eb))):
                            return np.nan
                    else:
                        yb = yb_raw - yb_raw.mean()
                        eb = eb_raw - eb_raw.mean()
                    dyy = float(np.dot(yb, yb))
                    if dyy <= 0.0 or not np.isfinite(dyy):
                        return np.nan
                    dyk = float(np.dot(yb, eb))
                    dkk = float(np.dot(eb, eb))
                    if kind == "cov":
                        return dyk / dyy
                    if kind == "own":
                        return dkk / dyy
                    if kind == "cross":
                        return (dyk - dkk) / dyy
                    return dyk / np.sqrt(dyy * dkk) if dkk > 0.0 else np.nan

                return _fn

            cov_lo, cov_hi = boot_ci(_make_boot_fn(k, "cov"), n, n_boot=N_BOOT, seed=BOOT_SEED)
            own_lo, own_hi = boot_ci(_make_boot_fn(k, "own"), n, n_boot=N_BOOT, seed=BOOT_SEED)
            crs_lo, crs_hi = boot_ci(_make_boot_fn(k, "cross"), n, n_boot=N_BOOT, seed=BOOT_SEED)
            rce_lo, rce_hi = boot_ci(_make_boot_fn(k, "r"), n, n_boot=N_BOOT, seed=BOOT_SEED)
        else:
            comp_sd = cov_share = own_share = cross_share = r_ce = np.nan
            cov_lo = cov_hi = own_lo = own_hi = crs_lo = crs_hi = rce_lo = rce_hi = np.nan

        rows.append(
            dict(
                subset=subset_name,
                target=target_key,
                target_col=target_col,
                level="between_pitchers",
                controls=HEIGHT_COL if resid_height else "none",
                unit=unit,
                component_id=cid,
                component_col=ccol,
                component_label=METRIC_LABELS[ccol],
                n_pitchers=n,
                n_pitches=np.nan,
                n_pitchers_ge2=np.nan,
                target_sd=target_sd,
                component_mean=comp_mean,
                component_median=comp_med,
                component_iqr=comp_iqr,
                component_sd=comp_sd,
                cov_share=cov_share,
                cov_share_ci_lo=cov_lo,
                cov_share_ci_hi=cov_hi,
                cov_share_pct=100.0 * cov_share if np.isfinite(cov_share) else np.nan,
                cov_share_ci_lo_pct=100.0 * cov_lo if np.isfinite(cov_lo) else np.nan,
                cov_share_ci_hi_pct=100.0 * cov_hi if np.isfinite(cov_hi) else np.nan,
                own_var_share=own_share,
                own_var_share_ci_lo=own_lo,
                own_var_share_ci_hi=own_hi,
                cross_cov_share=cross_share,
                cross_cov_share_ci_lo=crs_lo,
                cross_cov_share_ci_hi=crs_hi,
                r_with_target=r_ce,
                r_with_target_ci_lo=rce_lo,
                r_with_target_ci_hi=rce_hi,
            )
        )
    return rows


def variance_decomp_within(
    sub_df: pd.DataFrame,
    target_key: str,
    target_col: str,
    comp_cols: list[str],
    unit: str,
    subset_name: str,
) -> list[dict[str, object]]:
    """Within-pitcher (pitcher-centred) variance shares cov(Y, E_k) / var(Y) with cluster bootstrap CIs."""
    req = [target_col] + list(comp_cols) + ["session"]
    d = sub_df.dropna(subset=req).copy()
    n_pitches = len(d)
    n_pitchers = int(d["session"].nunique()) if not d.empty else 0

    if n_pitches > 0:
        d["_yc"] = d[target_col] - d.groupby("session")[target_col].transform("mean")
        for k, ccol in enumerate(comp_cols):
            d[f"_ec_{k}"] = d[ccol] - d.groupby("session")[ccol].transform("mean")

        syy_list: list[float] = []
        syk_list: list[np.ndarray] = []
        skk_list: list[np.ndarray] = []
        n_ge2 = 0
        ec_names = [f"_ec_{k}" for k in range(len(comp_cols))]
        for _, g in d.groupby("session", sort=True):
            yg = g["_yc"].to_numpy(dtype=float)
            Eg = g[ec_names].to_numpy(dtype=float)
            if len(g) >= 2:
                n_ge2 += 1
            syy_list.append(float(np.dot(yg, yg)))
            syk_list.append(Eg.T @ yg)
            skk_list.append(np.sum(Eg * Eg, axis=0))

        syy_a = np.asarray(syy_list, dtype=float)
        syk_a = np.asarray(syk_list, dtype=float)
        skk_a = np.asarray(skk_list, dtype=float)

        tot_syy = float(syy_a.sum())
        dfree = n_pitches - n_pitchers
        target_sd = float(np.sqrt(tot_syy / dfree)) if (dfree > 0 and tot_syy >= 0.0) else np.nan
        can_boot = (len(syy_a) >= 4) and (n_ge2 >= 3) and (tot_syy > 0.0)
    else:
        n_ge2 = 0
        syy_a = np.empty(0, dtype=float)
        syk_a = np.empty((0, len(comp_cols)), dtype=float)
        skk_a = np.empty((0, len(comp_cols)), dtype=float)
        tot_syy = np.nan
        dfree = 0
        target_sd = np.nan
        can_boot = False

    rows: list[dict[str, object]] = []
    for k, (cid, ccol) in enumerate(zip(COMP_IDS, comp_cols)):
        comp_mean = float(d[ccol].mean()) if n_pitches > 0 else np.nan
        comp_med, comp_iqr = _med_iqr(d[ccol]) if n_pitches > 0 else (np.nan, np.nan)

        if n_pitches > 0 and np.isfinite(tot_syy) and tot_syy > 0.0:
            tot_syk = float(syk_a[:, k].sum())
            tot_skk = float(skk_a[:, k].sum())
            comp_sd = float(np.sqrt(tot_skk / dfree)) if dfree > 0 else np.nan
            cov_share = tot_syk / tot_syy
            own_share = tot_skk / tot_syy
            cross_share = (tot_syk - tot_skk) / tot_syy
            r_ce = tot_syk / np.sqrt(tot_syy * tot_skk) if tot_skk > 0.0 else np.nan

            if can_boot:

                def _make_cl_fn(col_idx: int, kind: str):
                    def _fn(idx: np.ndarray) -> float:
                        dyy = float(syy_a[idx].sum())
                        if dyy <= 0.0 or not np.isfinite(dyy):
                            return np.nan
                        dyk = float(syk_a[idx, col_idx].sum())
                        dkk = float(skk_a[idx, col_idx].sum())
                        if kind == "cov":
                            return dyk / dyy
                        if kind == "own":
                            return dkk / dyy
                        if kind == "cross":
                            return (dyk - dkk) / dyy
                        return dyk / np.sqrt(dyy * dkk) if dkk > 0.0 else np.nan

                    return _fn

                n_cl = len(syy_a)
                cov_lo, cov_hi = boot_ci(_make_cl_fn(k, "cov"), n_cl, n_boot=N_BOOT, seed=BOOT_SEED)
                own_lo, own_hi = boot_ci(_make_cl_fn(k, "own"), n_cl, n_boot=N_BOOT, seed=BOOT_SEED)
                crs_lo, crs_hi = boot_ci(_make_cl_fn(k, "cross"), n_cl, n_boot=N_BOOT, seed=BOOT_SEED)
                rce_lo, rce_hi = boot_ci(_make_cl_fn(k, "r"), n_cl, n_boot=N_BOOT, seed=BOOT_SEED)
            else:
                cov_lo = cov_hi = own_lo = own_hi = crs_lo = crs_hi = rce_lo = rce_hi = np.nan
        else:
            comp_sd = cov_share = own_share = cross_share = r_ce = np.nan
            cov_lo = cov_hi = own_lo = own_hi = crs_lo = crs_hi = rce_lo = rce_hi = np.nan

        rows.append(
            dict(
                subset=subset_name,
                target=target_key,
                target_col=target_col,
                level="within_pitcher",
                controls="pitcher_centred",
                unit=unit,
                component_id=cid,
                component_col=ccol,
                component_label=METRIC_LABELS[ccol],
                n_pitchers=n_pitchers,
                n_pitches=n_pitches,
                n_pitchers_ge2=n_ge2,
                target_sd=target_sd,
                component_mean=comp_mean,
                component_median=comp_med,
                component_iqr=comp_iqr,
                component_sd=comp_sd,
                cov_share=cov_share,
                cov_share_ci_lo=cov_lo,
                cov_share_ci_hi=cov_hi,
                cov_share_pct=100.0 * cov_share if np.isfinite(cov_share) else np.nan,
                cov_share_ci_lo_pct=100.0 * cov_lo if np.isfinite(cov_lo) else np.nan,
                cov_share_ci_hi_pct=100.0 * cov_hi if np.isfinite(cov_hi) else np.nan,
                own_var_share=own_share,
                own_var_share_ci_lo=own_lo,
                own_var_share_ci_hi=own_hi,
                cross_cov_share=cross_share,
                cross_cov_share_ci_lo=crs_lo,
                cross_cov_share_ci_hi=crs_hi,
                r_with_target=r_ce,
                r_with_target_ci_lo=rce_lo,
                r_with_target_ci_hi=rce_hi,
            )
        )
    return rows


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
        "stride_length",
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
    add_check("height_constant_within_session", h_const, h_const)
    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    # ---------------- 2. Load landmarks & inspect schema ----------------
    lm_path = DATA_DIR / "full_sig" / "landmarks.csv"
    lm_header = list(pd.read_csv(lm_path, nrows=0).columns)
    pelvis_hdr = [c for c in lm_header if "pelvis" in c.lower()]
    rear_foot_hdr = [
        c for c in lm_header
        if "rear" in c.lower() and any(k in c.lower() for k in ("ankle", "heel", "toe", "foot"))
    ]
    add_check(
        "landmarks_header_pelvis_and_rear_foot_cols",
        f"pelvis={pelvis_hdr}; rear_foot={rear_foot_hdr}",
        "rear_ankle_jc_x" in lm_header and "lead_hip_x" in lm_header and "rear_hip_x" in lm_header,
    )

    lm = pd.read_csv(
        lm_path,
        usecols=lambda c: c in LM_REQ_COLS,
        dtype={"session_pitch": str},
    )
    require_cols(lm, LM_REQ_COLS, "landmarks.csv")

    lm_dup_t = int(lm.duplicated(["session_pitch", "time"]).sum())
    add_check("landmarks_unique_pitch_time", lm_dup_t == 0, lm_dup_t == 0)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    poi_pids = set(df["session_pitch"])
    lm_match_poi = set(lm_grp.keys()) == poi_pids
    add_check("landmarks_pitches_match_poi", f"{len(lm_grp)}/{len(poi_pids)}", lm_match_poi)
    if not lm_match_poi:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: session_pitch mismatch between POI and landmarks.csv.")

    # ---------------- 3. Extract release extension & E1-E4 per pitch ----------------
    poi_fp_map = dict(zip(df["session_pitch"], df["fp_poi_time"].to_numpy(dtype=float)))

    per_pitch_rows: list[dict[str, object]] = []
    max_lm_fp_diff = 0.0
    max_event_dt_ms = 0.0
    n_bad_order = 0
    n_nonfinite = 0

    for pid in df["session_pitch"]:
        gl = lm_grp[pid]
        t = gl["time"].to_numpy(dtype=float)
        fp_poi = float(poi_fp_map[pid])
        pkh_t = float(gl["pkh_time"].iloc[0])
        fp_lm = float(gl["fp_poi_time"].iloc[0])
        br_t = float(gl["BR_time"].iloc[0])

        if np.isfinite(fp_lm) and np.isfinite(fp_poi):
            max_lm_fp_diff = max(max_lm_fp_diff, abs(fp_lm - fp_poi))

        if not (np.isfinite(pkh_t) and np.isfinite(fp_poi) and np.isfinite(br_t) and (pkh_t < fp_poi < br_t)):
            n_bad_order += 1
            per_pitch_rows.append(
                dict(
                    session_pitch=pid,
                    pkh_time=pkh_t,
                    BR_time=br_t,
                    rear_ankle_x_pkh=np.nan,
                    lead_ankle_x_fp=np.nan,
                    pelvis_center_x_br=np.nan,
                    shoulder_x_br=np.nan,
                    hand_x_br=np.nan,
                )
            )
            continue

        i_pkh = near(t, pkh_t)
        i_fp = near(t, fp_poi)
        i_br = near(t, br_t)
        max_event_dt_ms = max(
            max_event_dt_ms,
            1000.0 * abs(t[i_pkh] - pkh_t),
            1000.0 * abs(t[i_fp] - fp_poi),
            1000.0 * abs(t[i_br] - br_t),
        )
        if not (i_pkh < i_fp < i_br):
            n_bad_order += 1

        rear_ank_pkh = float(gl["rear_ankle_jc_x"].iloc[i_pkh])
        lead_ank_fp = float(gl["lead_ankle_jc_x"].iloc[i_fp])
        lead_hip_br = float(gl["lead_hip_x"].iloc[i_br])
        rear_hip_br = float(gl["rear_hip_x"].iloc[i_br])
        pelvis_br = 0.5 * (lead_hip_br + rear_hip_br)
        shd_br = float(gl["shoulder_jc_x"].iloc[i_br])
        hand_br = float(gl["hand_jc_x"].iloc[i_br])

        vals = (rear_ank_pkh, lead_ank_fp, pelvis_br, shd_br, hand_br)
        if not all(np.isfinite(vals)):
            n_nonfinite += 1

        per_pitch_rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh_t,
                BR_time=br_t,
                rear_ankle_x_pkh=rear_ank_pkh,
                lead_ankle_x_fp=lead_ank_fp,
                pelvis_center_x_br=pelvis_br,
                shoulder_x_br=shd_br,
                hand_x_br=hand_br,
            )
        )

    feat_df = pd.DataFrame(per_pitch_rows)
    df = df.merge(feat_df, on="session_pitch", how="left", validate="one_to_one")

    # Pre-stated extension and 4-component decomposition (all +x toward home, m)
    df[EXT_COL] = df["hand_x_br"] - df["rear_ankle_x_pkh"]
    df[E1_COL] = df["lead_ankle_x_fp"] - df["rear_ankle_x_pkh"]
    df[E2_COL] = df["pelvis_center_x_br"] - df["lead_ankle_x_fp"]
    df[E3_COL] = df["shoulder_x_br"] - df["pelvis_center_x_br"]
    df[E4_COL] = df["hand_x_br"] - df["shoulder_x_br"]

    h_series = df[HEIGHT_COL]
    df[EXT_H_COL] = df[EXT_COL] / h_series
    df[E1_H_COL] = df[E1_COL] / h_series
    df[E2_H_COL] = df[E2_COL] / h_series
    df[E3_H_COL] = df[E3_COL] / h_series
    df[E4_H_COL] = df[E4_COL] / h_series

    # ---------------- 4. Sanity, telescoping & handedness checks ----------------
    add_check("event_fp_lm_matches_poi", f"max|diff|={max_lm_fp_diff:.6f} s", max_lm_fp_diff < 1e-4)
    add_check("event_order_pkh_lt_fp_lt_br", f"bad_order={n_bad_order}", n_bad_order == 0)
    add_check("event_lm_nearest_dt_ms", f"max={max_event_dt_ms:.3f} ms", max_event_dt_ms < 2.0)
    add_check("landmark_values_all_finite", f"nonfinite_pitches={n_nonfinite}", n_nonfinite == 0)

    sum_e = df[E1_COL] + df[E2_COL] + df[E3_COL] + df[E4_COL]
    max_tele_err_m = float(np.nanmax(np.abs(sum_e - df[EXT_COL])))
    add_check(
        "telescoping_identity_E1_to_E4_eq_extension_m",
        f"max|sum(E)-ext|={max_tele_err_m:.2e} m",
        np.isfinite(max_tele_err_m) and max_tele_err_m < 1e-12,
    )

    sum_eh = df[E1_H_COL] + df[E2_H_COL] + df[E3_H_COL] + df[E4_H_COL]
    max_tele_err_h = float(np.nanmax(np.abs(sum_eh - df[EXT_H_COL])))
    add_check(
        "telescoping_identity_E1_to_E4_over_height",
        f"max|sum(E/H)-ext/H|={max_tele_err_h:.2e}",
        np.isfinite(max_tele_err_h) and max_tele_err_h < 1e-12,
    )

    # Cross-check E1/height against POI stride_length (% body height fraction)
    valid_sl = df.dropna(subset=[E1_H_COL, "stride_length"])
    r_e1_sl = float(valid_sl[E1_H_COL].corr(valid_sl["stride_length"]))
    med_diff_sl = float((valid_sl[E1_H_COL] - valid_sl["stride_length"]).median())
    add_check(
        "e1_over_height_vs_poi_stride_length",
        f"r={r_e1_sl:.4f}, med(E1/H - stride_length)={med_diff_sl:+.4f}",
        np.isfinite(r_e1_sl) and r_e1_sl > 0.85,
    )

    # Handedness consistency checks (lab +x toward home for both R and L)
    range_bounds: dict[str, tuple[float, float]] = {
        EXT_COL: (1.20, 2.80),
        EXT_H_COL: (0.65, 1.50),
        E1_COL: (0.90, 2.20),
        E2_COL: (-0.90, 0.50),
        E3_COL: (0.05, 0.90),
        E4_COL: (0.15, 1.10),
    }
    for col, (lo_b, hi_b) in range_bounds.items():
        n_ok = int(df[col].notna().sum())
        med_r = float(df.loc[df["p_throws"] == "R", col].median())
        med_l = float(df.loc[df["p_throws"] == "L", col].median())
        vmin = float(df[col].min())
        vmax = float(df[col].max())
        ok = bool(
            n_ok == len(df)
            and lo_b < med_r < hi_b
            and lo_b < med_l < hi_b
            and abs(med_r - med_l) < 0.25
        )
        add_check(
            f"handedness_consistency_{col}",
            f"n={n_ok}/{len(df)}, R={med_r:+.3f}, L={med_l:+.3f}, range=[{vmin:+.3f}, {vmax:+.3f}]",
            ok,
        )

    # ---------------- 5. Pitcher-mean table & descriptives ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        SPEED_COL,
        "stride_length",
        EXT_COL,
        EXT_H_COL,
        *COMP_COLS,
        *COMP_H_COLS,
    ]
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    ext_med, ext_iqr = _med_iqr(df[EXT_COL])
    exth_med, exth_iqr = _med_iqr(df[EXT_H_COL])
    e1_med, e1_iqr = _med_iqr(df[E1_COL])
    e2_med, e2_iqr = _med_iqr(df[E2_COL])
    e3_med, e3_iqr = _med_iqr(df[E3_COL])
    e4_med, e4_iqr = _med_iqr(df[E4_COL])
    r_ext_h, r_ext_h_lo, r_ext_h_hi, _ = safe_boot_r_ci(
        ath[EXT_COL].to_numpy(dtype=float),
        ath[HEIGHT_COL].to_numpy(dtype=float),
    )
    add_check(
        "desc_pitches_med_iqr",
        f"ext={ext_med:.3f}[{ext_iqr:.3f}]m ({ext_med*M_TO_FT:.2f}ft), "
        f"ext/H={exth_med:.3f}[{exth_iqr:.3f}], "
        f"E1={e1_med:+.3f}[{e1_iqr:.3f}]m, E2={e2_med:+.3f}[{e2_iqr:.3f}]m, "
        f"E3={e3_med:+.3f}[{e3_iqr:.3f}]m, E4={e4_med:+.3f}[{e4_iqr:.3f}]m, "
        f"btw r(ext,H)={r_ext_h:+.3f}[{r_ext_h_lo:+.3f},{r_ext_h_hi:+.3f}]",
        True,
    )

    # ---------------- 6. Speed models (between unadj, between|height, within) ----------------
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    model_rows: list[dict[str, object]] = []
    for subset_name, sub_ath, sub_df in subsets:
        for m in METRICS:
            model_rows.append(
                eval_speed_between(sub_ath, sub_df, m, subset_name, control_height=False)
            )
            model_rows.append(
                eval_speed_between(sub_ath, sub_df, m, subset_name, control_height=True)
            )
            model_rows.append(eval_speed_within(sub_df, m, subset_name))

    # ---------------- 7. Split-half (sorted sessions, default_rng(55)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed55",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    metric_by_id = {m["id"]: m for m in METRICS}

    # Pre-stated split-half targets plus companion extension/component rows
    split_specs: list[tuple[str, str, bool, bool]] = [
        # (metric_id, level, control_height, is_prestated)
        ("EXT", "between_pitchers", True, True),
        ("EXT", "within_pitcher", False, True),
        ("EXT", "between_pitchers", False, False),
        ("EXT_H", "between_pitchers", False, False),
        ("EXT_H", "within_pitcher", False, False),
    ]
    # Also include any E1-E4 all-pitcher speed row whose r CI excludes 0
    base_models_df = pd.DataFrame(model_rows)
    comp_trig = base_models_df[
        (base_models_df["subset"] == "all")
        & (base_models_df["metric_group"] == "component")
        & base_models_df["r_ci_excl_0"].astype(bool)
    ]
    seen_specs = {(s[0], s[1], s[2]) for s in split_specs}
    for _, rrow in comp_trig.iterrows():
        key = (
            str(rrow["metric_id"]),
            str(rrow["level"]),
            str(rrow["controls"]) == HEIGHT_COL,
        )
        if key not in seen_specs:
            split_specs.append((*key, False))
            seen_specs.add(key)

    split_summary: dict[tuple[str, str, str], tuple[dict[str, object], dict[str, object]]] = {}
    for mid, lvl, ctrl_h, is_pre in split_specs:
        m = metric_by_id[mid]
        h_recs: list[dict[str, object]] = []
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr]
            sub_d = df[df["session"].isin(sess_arr)]
            if lvl == "between_pitchers":
                rec = eval_speed_between(sub_a, sub_d, m, half_name, control_height=ctrl_h)
            else:
                rec = eval_speed_within(sub_d, m, half_name)
            rec["is_prestated_split_half"] = is_pre
            h_recs.append(rec)

        r_pass = _both_halves_pass(h_recs[0], h_recs[1], "r", "r_ci_excl_0")
        for rec in h_recs:
            rec["r_both_halves_excl_0_same_sign"] = r_pass
            model_rows.append(rec)
        split_summary[(mid, lvl, str(h_recs[0]["controls"]))] = (h_recs[0], h_recs[1])

    models_df = pd.DataFrame(model_rows)

    all_orth = models_df.loc[models_df["subset"] == "all", "max_orth_err"].to_numpy(dtype=float)
    max_orth_all = float(np.nanmax(all_orth)) if len(all_orth) > 0 else np.nan
    add_check(
        "ols_normal_eq_orthogonality",
        f"max|X^T r|={max_orth_all:.2e}",
        np.isfinite(max_orth_all) and max_orth_all < 1e-7,
    )

    # ---------------- 8. Variance decomposition (cov method, between & within) ----------------
    var_rows: list[dict[str, object]] = []
    for subset_name, sub_ath, sub_df in subsets:
        # Primary: extension_m = E1 + E2 + E3 + E4
        var_rows.extend(
            variance_decomp_between(
                sub_ath, "extension_m", EXT_COL, COMP_COLS, "m", subset_name, resid_height=False
            )
        )
        var_rows.extend(
            variance_decomp_between(
                sub_ath,
                "extension_m_resid_height",
                EXT_COL,
                COMP_COLS,
                "m",
                subset_name,
                resid_height=True,
            )
        )
        var_rows.extend(
            variance_decomp_within(
                sub_df, "extension_m", EXT_COL, COMP_COLS, "m", subset_name
            )
        )
        # Height-normalized: extension_over_height = E1/H + E2/H + E3/H + E4/H
        var_rows.extend(
            variance_decomp_between(
                sub_ath,
                "extension_over_height",
                EXT_H_COL,
                COMP_H_COLS,
                "height",
                subset_name,
                resid_height=False,
            )
        )
        var_rows.extend(
            variance_decomp_within(
                sub_df,
                "extension_over_height",
                EXT_H_COL,
                COMP_H_COLS,
                "height",
                subset_name,
            )
        )

    var_df = pd.DataFrame(var_rows)
    share_sums = var_df.groupby(["subset", "target", "level", "controls"])["cov_share"].sum()
    max_share_sum_err = float(np.nanmax(np.abs(share_sums.to_numpy(dtype=float) - 1.0)))
    add_check(
        "variance_share_sum_equals_one",
        f"max|sum(share)-1|={max_share_sum_err:.2e} across {len(share_sums)} blocks",
        np.isfinite(max_share_sum_err) and max_share_sum_err < 1e-12,
    )

    # ---------------- 9. Save CSVs (3 files) ----------------
    checks_df = pd.DataFrame(checks)
    models_df.to_csv(
        OUT_DIR / "release_extension_models.csv", index=False, encoding="utf-8-sig"
    )
    var_df.to_csv(
        OUT_DIR / "release_extension_variance_decomp.csv", index=False, encoding="utf-8-sig"
    )
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 10. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"max|sum(E)-ext|={max_tele_err_m:.1e}m | max_dt={max_event_dt_ms:.2f}ms | "
        f"r(E1/H,poi_stride)={r_e1_sl:.3f}"
    )
    print(
        f"Desc med[IQR]: ext={ext_med:.3f}[{ext_iqr:.3f}]m ({ext_med*M_TO_FT:.2f}ft) "
        f"ext/H={exth_med:.3f}[{exth_iqr:.3f}] | "
        f"E1={e1_med:+.3f} E2={e2_med:+.3f} E3={e3_med:+.3f} E4={e4_med:+.3f}m | "
        f"btw r(ext,H)={r_ext_h:+.3f}[{r_ext_h_lo:+.3f},{r_ext_h_hi:+.3f}]"
    )

    all_m = models_df[models_df["subset"] == "all"]

    def _get_m(mid: str, lvl: str, ctrl: str) -> pd.Series:
        return all_m[
            (all_m["metric_id"] == mid)
            & (all_m["level"] == lvl)
            & (all_m["controls"] == ctrl)
        ].iloc[0]

    for mid in ("EXT", "EXT_H", "E1", "E2", "E3", "E4"):
        bu = _get_m(mid, "between_pitchers", "none")
        bh = _get_m(mid, "between_pitchers", HEIGHT_COL)
        wt = _get_m(mid, "within_pitcher", "pitcher_centred")
        f_bu = "*" if bu["r_ci_excl_0"] else " "
        f_bh = "*" if bh["r_ci_excl_0"] else " "
        f_wt = "*" if wt["r_ci_excl_0"] else " "
        print(
            f"[speed] {mid:5s} {bu['metric']:26s} | "
            f"btw{f_bu} r={bu['r']:+.3f}[{bu['r_ci_lo']:+.3f},{bu['r_ci_hi']:+.3f}] | "
            f"btw|H{f_bh} pr={bh['r']:+.3f}[{bh['r_ci_lo']:+.3f},{bh['r_ci_hi']:+.3f}] "
            f"b={bh['slope']:+.2f} | "
            f"wtn{f_wt} r={wt['r']:+.3f}[{wt['r_ci_lo']:+.3f},{wt['r_ci_hi']:+.3f}] "
            f"b={wt['slope']:+.2f} {wt['slope_unit']}"
        )

    all_v = var_df[var_df["subset"] == "all"]
    for tgt, lvl, tag in (
        ("extension_m", "between_pitchers", "VarShare btw ext_m  "),
        ("extension_m_resid_height", "between_pitchers", "VarShare btw ext|H  "),
        ("extension_m", "within_pitcher", "VarShare wtn ext_m  "),
        ("extension_over_height", "between_pitchers", "VarShare btw ext/H  "),
    ):
        g = all_v[(all_v["target"] == tgt) & (all_v["level"] == lvl)]
        parts = [
            f"{r['component_id']}={r['cov_share_pct']:+5.1f}%[{r['cov_share_ci_lo_pct']:+5.1f},{r['cov_share_ci_hi_pct']:+5.1f}]"
            for _, r in g.iterrows()
        ]
        tot_pct = float(g["cov_share_pct"].sum())
        sd_val = float(g["target_sd"].iloc[0])
        u_str = str(g["unit"].iloc[0])
        print(f"{tag} (SD={sd_val:.3f}{u_str}, sum={tot_pct:.1f}%): " + " | ".join(parts))

    for key, label in (
        (("EXT", "between_pitchers", HEIGHT_COL), "r(ext,speed|H) btw"),
        (("EXT", "within_pitcher", "pitcher_centred"), "r(ext,speed)   wtn"),
    ):
        h1, h2 = split_summary[key]
        print(
            f"SplitHalf(seed={SPLIT_SEED}) {label}: "
            f"H1(n={int(h1['n_pitchers'])}) r={h1['r']:+.3f}[{h1['r_ci_lo']:+.3f},{h1['r_ci_hi']:+.3f}] | "
            f"H2(n={int(h2['n_pitchers'])}) r={h2['r']:+.3f}[{h2['r_ci_lo']:+.3f},{h2['r_ci_hi']:+.3f}] | "
            f"pass={bool(h1['r_both_halves_excl_0_same_sign'])}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
