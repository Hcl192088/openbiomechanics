"""Separate 'torso waits' (A) vs 'foot lands early' (B) timing readings of delayed torso onset.

Context (`結論/細節/肩髖分離大小的來源.md`, last section):
  Pitchers with later torso onset (as % of PKH->FP) reach larger max hip-shoulder
  separation, later torso velocity peak relative to FP, and less shoulder ER at FP.
  Because all prior timing metrics were FP-referenced, two readings are confounded:
    (A) "Torso waits"      : longer pelvis-onset -> torso-onset (and peak-to-peak) interval.
    (B) "Foot lands early" : FP (`fp_poi_time`) occurs earlier relative to the rotation sequence.

Reuses:
  - `separation_buildup_outputs/per_pitch.csv`
  - `torso_onset_delay_outputs/per_pitch.csv`
  - `joint_velos.csv` (for `pelvis_velo_z` peak time in `[pkh_time, BR_time]`)
  - Helpers from `analyze_torso_onset_delay.py` / `analyze_separation_sources.py`
  Event times use `pkh_time`, `fp_poi_time` (never `fp_10_time`/`fp_100_time`), `BR_time`;
  360 Hz nearest-sample alignment; left-handers already mirrored in full-signal velos/angles.

Pre-stated FP-free (A) and FP-relative (B) timing variables, per pitch:
  - A1_onset_lag_ms           = 1000 * (torso_onset_time - pelvis_onset_time)
  - A2_peak_lag_ms            = 1000 * (t_torso_velo_peak - t_pelvis_velo_peak)
  - A3_onset_lag_pct_pel_br   = 100  * (torso_onset_time - pelvis_onset_time) / (BR_time - pelvis_onset_time)
  - B1_fp_minus_pel_onset_ms  = 1000 * (fp_poi_time - pelvis_onset_time)
  - B2_br_minus_fp_ms         = 1000 * (BR_time - fp_poi_time)
  - B3_fp_pct_pel_br          = 100  * (fp_poi_time - pelvis_onset_time) / (BR_time - pelvis_onset_time)
  Algebraic link: torso_onset - FP = A1 - B1; B1 + B2 = BR - pelvis_onset.

Analyses (between = pitcher means, within = pitcher-centred, pitcher bootstrap N=2000 seed=0):
  1. Bivariate r of A1..A3, B1..B3 with `sep_max`, `shoulder_er_fp`, `pitch_speed_mph`.
  2. Joint model `sep_max ~ A1 + B1` (standardized betas, between & within, bootstrap CI).
  3. Joint model `shoulder_er_fp ~ A1 + B1` (standardized betas, between & within, bootstrap CI).
  4. Split-half (sorted sessions, `np.random.default_rng(39)`) for `sep_max ~ A1 + B1` betas.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/torso_wait_vs_early_landing_outputs/
    1. per_pitch.csv
    2. correlations.csv
    3. joint_models_and_split_half.csv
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

from analyze_separation_closing_sources import r_pvalue
from analyze_torso_onset_delay import (
    BASE_PER_PITCH_PATH as BUILDUP_PER_PITCH_PATH,
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    OUT_DIR as DELAY_OUT_DIR,
    SPEED_COL,
    boot_r_ci,
    eval_corr_row,
    fmt_ci,
    fmt_val,
    interpolate_isolated_single_nans,
    near,
    pct_ci,
    require_cols,
    within_pitcher_partial_r,
)

DELAY_PER_PITCH_PATH = DELAY_OUT_DIR / "per_pitch.csv"
OUT_DIR = HERE / "torso_wait_vs_early_landing_outputs"
SPLIT_SEED = 39

A1_COL = "A1_onset_lag_ms"
A2_COL = "A2_peak_lag_ms"
A3_COL = "A3_onset_lag_pct_pel_br"
B1_COL = "B1_fp_minus_pel_onset_ms"
B2_COL = "B2_br_minus_fp_ms"
B3_COL = "B3_fp_pct_pel_br"

TIMING_SPECS: list[tuple[str, str]] = [
    (A1_COL, "A_torso_waits"),
    (A2_COL, "A_torso_waits"),
    (A3_COL, "A_torso_waits"),
    (B1_COL, "B_early_landing"),
    (B2_COL, "B_early_landing"),
    (B3_COL, "B_early_landing"),
]
TIMING_VARS: list[str] = [m for m, _ in TIMING_SPECS]
TIMING_GROUP: dict[str, str] = dict(TIMING_SPECS)

OUTCOMES: list[str] = [
    "sep_max",
    "shoulder_er_fp",
    SPEED_COL,
]

METRIC_CONVENTIONS: dict[str, str] = {
    A1_COL: "Torso Onset minus Pelvis Onset (ms; + = torso starts rotating after pelvis; FP-free)",
    A2_COL: "Torso Velo Z Peak minus Pelvis Velo Z Peak in PKH->BR (ms; + = torso peaks after pelvis; FP-free)",
    A3_COL: "(Torso Onset - Pelvis Onset) as % of Pelvis Onset->BR (%; + = longer torso wait; FP-free)",
    B1_COL: "FP (fp_poi_time) minus Pelvis Onset (ms; + = FP after pelvis onset; smaller = earlier landing)",
    B2_COL: "BR minus FP (fp_poi_time) Duration (ms; larger = earlier landing relative to BR)",
    B3_COL: "FP Position as % of Pelvis Onset->BR (%; 0%=pelvis onset, 100%=BR; smaller = earlier landing)",
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    "shoulder_er_fp": "Shoulder Angle Z at FP: External (+)/Internal (-) Rotation (deg)",
    SPEED_COL: "Pitch Speed (mph)",
    "torso_onset_pct_pkh_fp": (
        "Torso Velo Z Onset (>20% PKH->BR Peak; Toward (+) Home Plate) as % of PKH->FP (0%=PKH, 100%=FP)"
    ),
}

JOINT_PARAM_NAMES: tuple[str, ...] = (
    "beta_A1_std",
    "beta_B1_std",
    "b_A1_raw",
    "b_B1_raw",
    "partial_r_A1",
    "partial_r_B1",
    "r2",
    "r_A1_B1",
    "vif",
)


def eval_timing_corr_row(
    ath_df: pd.DataFrame,
    pitch_df: pd.DataFrame,
    sample: str,
    section: str,
    target: str,
    metric: str,
) -> dict:
    """Reuse `eval_corr_row` from `analyze_torso_onset_delay` with local conventions."""
    row = eval_corr_row(ath_df, pitch_df, sample, section, target, metric)
    row["candidate_group"] = TIMING_GROUP.get(metric, "reference")
    row["metric_convention"] = METRIC_CONVENTIONS.get(metric, "")
    return row


def _solve_joint_from_gram(gram: np.ndarray) -> tuple[float, ...]:
    """Solve 2-predictor centred OLS Y ~ X1 + X2 from 3x3 centred Gram matrix [X1, X2, Y].

    Returns:
      (beta1_std, beta2_std, b1_raw, b2_raw, pr1, pr2, r2, r12, vif)
    """
    s11 = float(gram[0, 0])
    s22 = float(gram[1, 1])
    syy = float(gram[2, 2])
    s12 = float(gram[0, 1])
    s1y = float(gram[0, 2])
    s2y = float(gram[1, 2])

    if not np.isfinite([s11, s22, syy, s12, s1y, s2y]).all():
        return (np.nan,) * len(JOINT_PARAM_NAMES)
    if s11 <= 0.0 or s22 <= 0.0 or syy <= 0.0:
        return (np.nan,) * len(JOINT_PARAM_NAMES)

    det = s11 * s22 - s12 * s12
    if det <= 1e-18 * s11 * s22:
        return (np.nan,) * len(JOINT_PARAM_NAMES)

    b1_raw = (s22 * s1y - s12 * s2y) / det
    b2_raw = (s11 * s2y - s12 * s1y) / det
    beta1_std = b1_raw * float(np.sqrt(s11 / syy))
    beta2_std = b2_raw * float(np.sqrt(s22 / syy))
    r2 = (b1_raw * s1y + b2_raw * s2y) / syy
    r12 = s12 / float(np.sqrt(s11 * s22))
    vif = (1.0 / (1.0 - r12 * r12)) if abs(r12) < 1.0 else np.nan

    s11_2 = s11 - (s12 * s12) / s22
    syy_2 = syy - (s2y * s2y) / s22
    s1y_2 = s1y - (s12 * s2y) / s22
    pr1 = (s1y_2 / float(np.sqrt(s11_2 * syy_2))) if (s11_2 > 0.0 and syy_2 > 0.0) else np.nan

    s22_1 = s22 - (s12 * s12) / s11
    syy_1 = syy - (s1y * s1y) / s11
    s2y_1 = s2y - (s12 * s1y) / s11
    pr2 = (s2y_1 / float(np.sqrt(s22_1 * syy_1))) if (s22_1 > 0.0 and syy_1 > 0.0) else np.nan

    return (beta1_std, beta2_std, b1_raw, b2_raw, pr1, pr2, r2, r12, vif)


def _boot_two_sided_p(vals: np.ndarray) -> float:
    v = vals[np.isfinite(vals)]
    if len(v) <= 20:
        return np.nan
    return float(2.0 * min(np.mean(v <= 0.0), np.mean(v >= 0.0)))


def _joint_param_notes(x1_col: str, x2_col: str, y_col: str) -> dict[str, str]:
    return {
        "beta_A1_std": f"standardized SD({y_col})/SD({x1_col}) controlling {x2_col}",
        "beta_B1_std": f"standardized SD({y_col})/SD({x2_col}) controlling {x1_col}",
        "b_A1_raw": f"{y_col} per ms of {x1_col} controlling {x2_col}",
        "b_B1_raw": f"{y_col} per ms of {x2_col} controlling {x1_col}",
        "partial_r_A1": f"partial r({x1_col}, {y_col} | {x2_col})",
        "partial_r_B1": f"partial r({x2_col}, {y_col} | {x1_col})",
        "r2": f"model R^2 for {y_col} ~ {x1_col} + {x2_col}",
        "r_A1_B1": f"predictor correlation r({x1_col}, {x2_col})",
        "vif": f"variance inflation factor 1 / (1 - r({x1_col}, {x2_col})^2)",
    }


def fit_joint_between(
    ath_df: pd.DataFrame,
    y_col: str,
    x1_col: str,
    x2_col: str,
    sample: str,
    section: str,
) -> tuple[list[dict], dict[str, tuple[float, float, float, float]]]:
    """Between-pitcher OLS joint model Y ~ X1 + X2 with pitcher bootstrap CIs."""
    d = ath_df.dropna(subset=[x1_col, x2_col, y_col])
    x1 = d[x1_col].to_numpy(dtype=float)
    x2 = d[x2_col].to_numpy(dtype=float)
    y = d[y_col].to_numpy(dtype=float)
    n = len(y)

    def fit_idx(idx: np.ndarray) -> tuple[float, ...]:
        v = np.column_stack(
            [
                x1[idx] - x1[idx].mean(),
                x2[idx] - x2[idx].mean(),
                y[idx] - y[idx].mean(),
            ]
        )
        return _solve_joint_from_gram(v.T @ v)

    point = fit_idx(np.arange(n))
    rng = np.random.default_rng(BOOT_SEED)
    b_mat = np.array([fit_idx(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)

    # Exact OLS p-values (df = n - 3 for slopes, F(2, n-3) for R^2, df = n - 2 for r12)
    b1_raw, b2_raw = point[2], point[3]
    r2_val, r12_val = point[6], point[7]
    p_b1 = p_b2 = p_r2 = np.nan
    p_r12 = r_pvalue(r12_val, n - 2)

    if n > 3 and np.isfinite([b1_raw, b2_raw]).all():
        x1m = x1 - x1.mean()
        x2m = x2 - x2.mean()
        ym = y - y.mean()
        s11 = float(np.dot(x1m, x1m))
        s22 = float(np.dot(x2m, x2m))
        s12 = float(np.dot(x1m, x2m))
        det = s11 * s22 - s12 * s12
        e = ym - b1_raw * x1m - b2_raw * x2m
        rss = float(np.dot(e, e))
        mse = rss / (n - 3)
        if det > 0.0 and mse >= 0.0:
            se1 = float(np.sqrt(mse * s22 / det))
            se2 = float(np.sqrt(mse * s11 / det))
            p_b1 = float(2.0 * sps.t.sf(abs(b1_raw / se1), n - 3)) if se1 > 0.0 else np.nan
            p_b2 = float(2.0 * sps.t.sf(abs(b2_raw / se2), n - 3)) if se2 > 0.0 else np.nan
        if np.isfinite(r2_val) and 0.0 <= r2_val < 1.0:
            f_stat = (r2_val / 2.0) / ((1.0 - r2_val) / (n - 3))
            p_r2 = float(sps.f.sf(f_stat, 2, n - 3))

    p_ols_map = {
        "beta_A1_std": p_b1,
        "beta_B1_std": p_b2,
        "b_A1_raw": p_b1,
        "b_B1_raw": p_b2,
        "partial_r_A1": p_b1,
        "partial_r_B1": p_b2,
        "r2": p_r2,
        "r_A1_B1": p_r12,
        "vif": np.nan,
    }
    signed_params = {
        "beta_A1_std",
        "beta_B1_std",
        "b_A1_raw",
        "b_B1_raw",
        "partial_r_A1",
        "partial_r_B1",
        "r_A1_B1",
    }
    notes = _joint_param_notes(x1_col, x2_col, y_col)

    rows: list[dict] = []
    summary: dict[str, tuple[float, float, float, float]] = {}
    for col_idx, pname in enumerate(JOINT_PARAM_NAMES):
        est = float(point[col_idx])
        lo, hi = pct_ci(b_mat[:, col_idx])
        p_ols = p_ols_map[pname]
        p_boot = _boot_two_sided_p(b_mat[:, col_idx]) if pname in signed_params else np.nan
        summary[pname] = (est, lo, hi, p_ols)
        rows.append(
            dict(
                sample=sample,
                section=section,
                level="between",
                outcome=y_col,
                x1_var=x1_col,
                x2_var=x2_col,
                parameter=pname,
                n_pitchers=n,
                n_pitches=np.nan,
                n_pitchers_ge2=np.nan,
                estimate=est,
                ci_lo=lo,
                ci_hi=hi,
                p_ols=p_ols,
                p_boot=p_boot,
                units_or_note=notes[pname],
            )
        )
    return rows, summary


def fit_joint_within(
    pitch_df: pd.DataFrame,
    y_col: str,
    x1_col: str,
    x2_col: str,
    sample: str,
    section: str,
) -> tuple[list[dict], dict[str, tuple[float, float, float, float]]]:
    """Within-pitcher (pitcher-centred) joint model Y ~ X1 + X2 with pitcher-cluster bootstrap."""
    d = pitch_df.dropna(subset=[x1_col, x2_col, y_col]).copy()
    x1c = d[x1_col] - d.groupby("session")[x1_col].transform("mean")
    x2c = d[x2_col] - d.groupby("session")[x2_col].transform("mean")
    yc = d[y_col] - d.groupby("session")[y_col].transform("mean")
    d = d.assign(_x1c=x1c, _x2c=x2c, _yc=yc)

    grams: list[np.ndarray] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        v = g[["_x1c", "_x2c", "_yc"]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        grams.append(v.T @ v)

    n_pitchers = len(grams)
    n_pitches = len(d)
    grams_a = np.asarray(grams, dtype=float)

    point = _solve_joint_from_gram(grams_a.sum(axis=0)) if n_pitchers > 0 else (np.nan,) * len(JOINT_PARAM_NAMES)
    rng = np.random.default_rng(BOOT_SEED)
    b_mat = (
        np.array(
            [_solve_joint_from_gram(grams_a[rng.integers(0, n_pitchers, n_pitchers)].sum(axis=0)) for _ in range(N_BOOT)],
            dtype=float,
        )
        if n_pitchers > 0
        else np.full((0, len(JOINT_PARAM_NAMES)), np.nan)
    )

    signed_params = {
        "beta_A1_std",
        "beta_B1_std",
        "b_A1_raw",
        "b_B1_raw",
        "partial_r_A1",
        "partial_r_B1",
        "r_A1_B1",
    }
    notes = _joint_param_notes(x1_col, x2_col, y_col)

    rows: list[dict] = []
    summary: dict[str, tuple[float, float, float, float]] = {}
    for col_idx, pname in enumerate(JOINT_PARAM_NAMES):
        est = float(point[col_idx])
        lo, hi = pct_ci(b_mat[:, col_idx]) if len(b_mat) > 0 else (np.nan, np.nan)
        p_boot = _boot_two_sided_p(b_mat[:, col_idx]) if (len(b_mat) > 0 and pname in signed_params) else np.nan
        summary[pname] = (est, lo, hi, p_boot)
        rows.append(
            dict(
                sample=sample,
                section=section,
                level="within",
                outcome=y_col,
                x1_var=x1_col,
                x2_var=x2_col,
                parameter=pname,
                n_pitchers=n_pitchers,
                n_pitches=n_pitches,
                n_pitchers_ge2=n_ge2,
                estimate=est,
                ci_lo=lo,
                ci_hi=hi,
                p_ols=np.nan,
                p_boot=p_boot,
                units_or_note=notes[pname],
            )
        )
    return rows, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append((name, str(value), bool(ok)))

    # ---------------- Load reused per-pitch tables & joint_velos ----------------
    if not BUILDUP_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing buildup per-pitch table: {BUILDUP_PER_PITCH_PATH}")
    if not DELAY_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing delay per-pitch table: {DELAY_PER_PITCH_PATH}")

    buildup_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "pkh_time",
        "fp_poi_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "pelvis_velo_z_peak",
        "torso_velo_z_peak",
        "pelvis_onset_time",
        "torso_onset_time",
        "pelvis_onset_pct_pkh_fp",
        "torso_onset_pct_pkh_fp",
        "onset_lag_ms",
    ]
    buildup = pd.read_csv(
        BUILDUP_PER_PITCH_PATH,
        usecols=lambda c: c in buildup_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(buildup, buildup_cols, str(BUILDUP_PER_PITCH_PATH))

    delay_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "pkh_time",
        "fp_poi_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "pelvis_onset_time",
        "torso_onset_time",
        "t_torso_velo_peak",
        "torso_peak_rel_fp_ms",
        "shoulder_er_fp",
    ]
    delay = pd.read_csv(
        DELAY_PER_PITCH_PATH,
        usecols=lambda c: c in delay_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(delay, delay_cols, str(DELAY_PER_PITCH_PATH))

    buildup_pids = set(buildup["session_pitch"])
    delay_pids = set(delay["session_pitch"])
    add_check("n_pitches_buildup", len(buildup), len(buildup) == 411)
    add_check("delay_matches_buildup", len(delay_pids), delay_pids == buildup_pids)
    if delay_pids != buildup_pids:
        raise SystemExit("STOP: session_pitch mismatch between buildup and delay per_pitch.csv")

    # Cross-check overlapping columns between the two reused per_pitch tables
    chk_m = buildup.merge(delay, on="session_pitch", suffixes=("_b", "_d"), validate="one_to_one")
    str_ok = bool(
        (chk_m["session_b"].astype(str) == chk_m["session_d"].astype(str)).all()
        and (chk_m["p_throws_b"].astype(str) == chk_m["p_throws_d"].astype(str)).all()
    )
    num_shared = [
        SPEED_COL,
        "pkh_time",
        "fp_poi_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "pelvis_onset_time",
        "torso_onset_time",
    ]
    max_shared_diff = max(float(np.max(np.abs(chk_m[f"{c}_b"] - chk_m[f"{c}_d"]))) for c in num_shared)
    add_check("buildup_vs_delay_shared_cols", f"str={str_ok}, max|d|={max_shared_diff:.2e}", str_ok and max_shared_diff < 1e-6)

    base = buildup.merge(
        delay[["session_pitch", "t_torso_velo_peak", "torso_peak_rel_fp_ms", "shoulder_er_fp"]],
        on="session_pitch",
        how="inner",
        validate="one_to_one",
    )
    base["session_from_id"] = base["session_pitch"].astype(str).str.split("_").str[0]
    sess_match = bool((base["session"].astype(str) == base["session_from_id"]).all())
    add_check("session_from_id_matches_base", sess_match, sess_match)
    base["session"] = base["session_from_id"]
    base = base.drop(columns=["session_from_id"])

    # Load pelvis_velo_z from joint_velos.csv to extract t_pelvis_velo_peak in [pkh_time, BR_time]
    vel_cols = [
        "session_pitch",
        "time",
        "pelvis_velo_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    vel = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_velos.csv",
        usecols=lambda c: c in vel_cols,
        dtype={"session_pitch": str},
    )
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}
    add_check("velos_matches_base", len(vel_grp), set(vel_grp.keys()) == buildup_pids)
    if set(vel_grp.keys()) != buildup_pids:
        raise SystemExit("STOP: session_pitch mismatch between base per_pitch and joint_velos.csv")

    # ---------------- Per-pitch pelvis peak & A1..A3 / B1..B3 extraction ----------------
    rows: list[dict] = []
    max_vel_time_diff = 0.0
    max_event_dt_vel = 0.0
    total_interp_frames = 0
    n_pitches_interp = 0

    for rec in base.itertuples(index=False):
        pid = rec.session_pitch
        gv = vel_grp[pid]

        pkh = float(rec.pkh_time)
        fp = float(rec.fp_poi_time)
        br = float(rec.BR_time)
        pel_on = float(rec.pelvis_onset_time)
        tor_on = float(rec.torso_onset_time)
        t_tor_pk = float(rec.t_torso_velo_peak)

        if np.isnan([pkh, fp, br, pel_on, tor_on, t_tor_pk]).any() or not (pkh < fp < br):
            raise SystemExit(f"STOP: invalid event/onset/peak times for {pid}")

        for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
            val = float(gv[col_name].iloc[0])
            if not np.isfinite(val):
                raise SystemExit(f"STOP: NaN {col_name} in joint_velos for {pid}")
            max_vel_time_diff = max(max_vel_time_diff, abs(val - ref_val))

        tv = gv["time"].to_numpy(dtype=float)
        pv_raw = gv["pelvis_velo_z"].to_numpy(dtype=float)
        i_pkh_v = near(tv, pkh)
        i_fp_v = near(tv, fp)
        i_br_v = near(tv, br)
        max_event_dt_vel = max(
            max_event_dt_vel,
            float(abs(tv[i_pkh_v] - pkh)),
            float(abs(tv[i_fp_v] - fp)),
            float(abs(tv[i_br_v] - br)),
        )
        if not (i_pkh_v < i_br_v):
            raise SystemExit(f"STOP: invalid velocity PKH->BR indices for {pid}")

        pv, n_interp = interpolate_isolated_single_nans(pv_raw, i_pkh_v, i_br_v, pid, "pelvis_velo_z")
        if n_interp > 0:
            total_interp_frames += n_interp
            n_pitches_interp += 1

        seg_pv = pv[i_pkh_v : i_br_v + 1]
        i_pk = i_pkh_v + int(np.argmax(seg_pv))
        t_pel_pk = float(tv[i_pk])
        pel_pk_val = float(pv[i_pk])

        pel_to_br_s = br - pel_on
        pel_to_br_ms = 1000.0 * pel_to_br_s
        a1_ms = 1000.0 * (tor_on - pel_on)
        a2_ms = 1000.0 * (t_tor_pk - t_pel_pk)
        a3_pct = (100.0 * (tor_on - pel_on) / pel_to_br_s) if pel_to_br_s > 0.0 else np.nan
        b1_ms = 1000.0 * (fp - pel_on)
        b2_ms = 1000.0 * (br - fp)
        b3_pct = (100.0 * (fp - pel_on) / pel_to_br_s) if pel_to_br_s > 0.0 else np.nan

        rows.append(
            {
                "session_pitch": pid,
                "t_pelvis_velo_peak": t_pel_pk,
                "pelvis_velo_z_peak_fullsig": pel_pk_val,
                "pel_to_br_ms": pel_to_br_ms,
                A1_COL: a1_ms,
                A2_COL: a2_ms,
                A3_COL: a3_pct,
                B1_COL: b1_ms,
                B2_COL: b2_ms,
                B3_COL: b3_pct,
            }
        )

    per_pitch = base.merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")

    # ---------------- Validation & identity checks ----------------
    add_check("event_time_base_vs_velos_s", f"{max_vel_time_diff:.6f}", max_vel_time_diff < 1e-6)
    add_check("event_align_velos_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < 1.0 / 360.0)
    add_check("isolated_nan_pel_velo_interp", f"{total_interp_frames}f/{n_pitches_interp}p", True)

    max_pel_pk_diff = float(np.max(np.abs(per_pitch["pelvis_velo_z_peak_fullsig"] - per_pitch["pelvis_velo_z_peak"])))
    add_check("pelvis_velo_peak_matches_buildup", f"max|d|={max_pel_pk_diff:.2e}", max_pel_pk_diff < 1e-6)

    max_a1_diff = float(np.max(np.abs(per_pitch[A1_COL] - per_pitch["onset_lag_ms"])))
    add_check("A1_matches_onset_lag_ms", f"max|d|={max_a1_diff:.2e}", max_a1_diff < 1e-6)

    max_b12_diff = float(np.max(np.abs((per_pitch[B1_COL] + per_pitch[B2_COL]) - per_pitch["pel_to_br_ms"])))
    add_check("B1_plus_B2_eq_pel_to_br_ms", f"max|d|={max_b12_diff:.2e}", max_b12_diff < 1e-9)

    pel_lt_br = bool((per_pitch["pel_to_br_ms"] > 0.0).all())
    add_check("all_pelvis_onset_before_br", pel_lt_br, pel_lt_br)

    check_cols = TIMING_VARS + OUTCOMES + ["torso_onset_pct_pkh_fp"]
    nan_counts = {c: int(per_pitch[c].isna().sum()) for c in check_cols}
    add_check("metric_nans", nan_counts, all(v == 0 for v in nan_counts.values()))

    # ---------------- Pitcher means ----------------
    num_cols = list(
        dict.fromkeys(
            OUTCOMES
            + TIMING_VARS
            + [
                "pel_to_br_ms",
                "torso_onset_pct_pkh_fp",
                "pelvis_onset_pct_pkh_fp",
                "torso_peak_rel_fp_ms",
            ]
        )
    )
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- Analysis 1: Correlations with sep_max, shoulder_er_fp, pitch_speed_mph ----------------
    corr_rows: list[dict] = []
    for var in TIMING_VARS:
        for outcome in OUTCOMES:
            corr_rows.append(eval_timing_corr_row(ath, per_pitch, "full", "primary", outcome, var))

    # Diagnostic collinearity & reference vs confounded torso_onset_pct_pkh_fp
    for m1, m2 in ((A1_COL, B1_COL), (A2_COL, B1_COL), (A3_COL, B3_COL)):
        corr_rows.append(eval_timing_corr_row(ath, per_pitch, "full", "collinearity", m2, m1))
    for var in TIMING_VARS:
        corr_rows.append(
            eval_timing_corr_row(ath, per_pitch, "full", "reference_vs_torso_onset_pct", "torso_onset_pct_pkh_fp", var)
        )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- Analyses 2 & 3: Joint models Y ~ A1 + B1 ----------------
    joint_rows: list[dict] = []
    joint_summaries: dict[tuple[str, str, str], dict] = {}

    for outcome in ("sep_max", "shoulder_er_fp"):
        b_rows, b_sum = fit_joint_between(ath, outcome, A1_COL, B1_COL, "full", "joint_full")
        w_rows, w_sum = fit_joint_within(per_pitch, outcome, A1_COL, B1_COL, "full", "joint_full")
        joint_rows.extend(b_rows)
        joint_rows.extend(w_rows)
        joint_summaries[("full", outcome, "between")] = b_sum
        joint_summaries[("full", outcome, "within")] = w_sum

    # Self-consistency check: partial_r from joint Gram solver vs reference partial_r helpers
    pr_err_max = 0.0
    for outcome in ("sep_max", "shoulder_er_fp"):
        b_sum = joint_summaries[("full", outcome, "between")]
        w_sum = joint_summaries[("full", outcome, "within")]
        for x_col, z_col, pname in (
            (A1_COL, B1_COL, "partial_r_A1"),
            (B1_COL, A1_COL, "partial_r_B1"),
        ):
            sub_a = ath.dropna(subset=[x_col, outcome, z_col])
            r_ref_b, _, _, _ = boot_r_ci(
                sub_a[x_col].to_numpy(dtype=float),
                sub_a[outcome].to_numpy(dtype=float),
                sub_a[[z_col]].to_numpy(dtype=float),
            )
            r_ref_w, _, _, _ = within_pitcher_partial_r(per_pitch, x_col, outcome, z_col)
            pr_err_max = max(pr_err_max, abs(b_sum[pname][0] - r_ref_b), abs(w_sum[pname][0] - r_ref_w))
    add_check("joint_partial_r_matches_ref", f"max|d|={pr_err_max:.2e}", pr_err_max < 1e-12)

    # ---------------- Analysis 4: Split-half (sorted sessions, default_rng(39)) on sep_max ~ A1 + B1 ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    split_counts: dict[str, int] = {}
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        split_counts[half_name] = len(sub_a)
        b_rows, b_sum = fit_joint_between(sub_a, "sep_max", A1_COL, B1_COL, half_name, "split_half_sep_max")
        w_rows, w_sum = fit_joint_within(sub_p, "sep_max", A1_COL, B1_COL, half_name, "split_half_sep_max")
        joint_rows.extend(b_rows)
        joint_rows.extend(w_rows)
        joint_summaries[(half_name, "sep_max", "between")] = b_sum
        joint_summaries[(half_name, "sep_max", "within")] = w_sum

    joint_df = pd.DataFrame(joint_rows)

    # ---------------- Save CSVs (3 files) ----------------
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    joint_df.to_csv(OUT_DIR / "joint_models_and_split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    n_pass = sum(1 for _, _, ok in checks if ok)
    failed = [name for name, _, ok in checks if not ok]
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"interp_pel_velo_nan={total_interp_frames}f/{n_pitches_interp}p"
    )

    def m_sd(col: str, fmt: str = ".1f") -> str:
        s = ath[col]
        sd_fmt = fmt.lstrip("+")
        return f"{s.mean():{fmt}}+/-{s.std():{sd_fmt}}"

    def med_iqr(col: str, fmt: str = ".1f") -> str:
        q25, q50, q75 = np.nanpercentile(per_pitch[col].to_numpy(dtype=float), [25, 50, 75])
        return f"{q50:{fmt}}({q25:{fmt}}..{q75:{fmt}})"

    print(
        f"PitcherMean+/-SD: A1={m_sd(A1_COL,'+.1f')}ms A2={m_sd(A2_COL,'+.1f')}ms A3={m_sd(A3_COL,'+.1f')}% | "
        f"B1={m_sd(B1_COL,'+.1f')}ms B2={m_sd(B2_COL,'.1f')}ms B3={m_sd(B3_COL,'+.1f')}% | "
        f"pel->BR={m_sd('pel_to_br_ms','.1f')}ms"
    )
    print(
        f"PitchMed(IQR): A1={med_iqr(A1_COL,'+.1f')} A2={med_iqr(A2_COL,'+.1f')} A3={med_iqr(A3_COL,'+.1f')}% | "
        f"B1={med_iqr(B1_COL,'+.1f')} B2={med_iqr(B2_COL,'.1f')} B3={med_iqr(B3_COL,'+.1f')}%"
    )

    r_ab = corr_df[(corr_df["section"] == "collinearity") & (corr_df["metric"] == A1_COL) & (corr_df["target"] == B1_COL)].iloc[0]
    ref_parts = []
    for var, tag in ((A1_COL, "A1"), (A2_COL, "A2"), (A3_COL, "A3"), (B1_COL, "B1"), (B2_COL, "B2"), (B3_COL, "B3")):
        rr = corr_df[(corr_df["section"] == "reference_vs_torso_onset_pct") & (corr_df["metric"] == var)].iloc[0]
        ref_parts.append(f"{tag}={fmt_val(rr['r_between'])}")
    print(
        f"Collinearity(A1,B1): btw={fmt_ci(r_ab['r_between'], r_ab['r_between_lo'], r_ab['r_between_hi'])} "
        f"win={fmt_ci(r_ab['r_within'], r_ab['r_within_lo'], r_ab['r_within_hi'])} | "
        f"r_btw(T_onset%, A/B): {' '.join(ref_parts)}"
    )

    print("CorrBetween (pitcher means, r [95% CI]):")
    for var in TIMING_VARS:
        parts = []
        for outcome, tag in (("sep_max", "sep"), ("shoulder_er_fp", "shER"), (SPEED_COL, "spd")):
            r = corr_df[
                (corr_df["section"] == "primary") & (corr_df["metric"] == var) & (corr_df["target"] == outcome)
            ].iloc[0]
            parts.append(f"{tag}={fmt_ci(r['r_between'], r['r_between_lo'], r['r_between_hi'])}")
        print(f"  {var:25s} | {' | '.join(parts)}")

    print("CorrWithin (pitcher-centred, r [95% CI]):")
    for var in TIMING_VARS:
        parts = []
        for outcome, tag in (("sep_max", "sep"), ("shoulder_er_fp", "shER"), (SPEED_COL, "spd")):
            r = corr_df[
                (corr_df["section"] == "primary") & (corr_df["metric"] == var) & (corr_df["target"] == outcome)
            ].iloc[0]
            parts.append(f"{tag}={fmt_ci(r['r_within'], r['r_within_lo'], r['r_within_hi'])}")
        print(f"  {var:25s} | {' | '.join(parts)}")

    print("JointModel (Y ~ A1_onset_lag_ms + B1_fp_minus_pel_onset_ms | std beta [95% CI]):")
    for outcome in ("sep_max", "shoulder_er_fp"):
        for lvl, tag in (("between", "btw"), ("within", "win")):
            js = joint_summaries[("full", outcome, lvl)]
            b1, b1_lo, b1_hi, p1 = js["beta_A1_std"]
            b2, b2_lo, b2_hi, p2 = js["beta_B1_std"]
            r2_v = js["r2"][0]
            r12_v = js["r_A1_B1"][0]
            vif_v = js["vif"][0]
            p_str = f" p=({p1:.3g},{p2:.3g})" if lvl == "between" else ""
            print(
                f"  {outcome:14s} {tag} | bA1={fmt_ci(b1, b1_lo, b1_hi)} | bB1={fmt_ci(b2, b2_lo, b2_hi)} | "
                f"R2={r2_v:.3f} r12={fmt_val(r12_v)} VIF={vif_v:.2f}{p_str}"
            )

    print(f"SplitHalf (seed={SPLIT_SEED}, sep_max ~ A1 + B1 | std beta [95% CI]):")
    for lvl, tag in (("between", "btw"), ("within", "win")):
        h1 = joint_summaries[("half_1", "sep_max", lvl)]
        h2 = joint_summaries[("half_2", "sep_max", lvl)]
        print(
            f"  {tag} | H1(n={split_counts['half_1']}): "
            f"bA1={fmt_ci(*h1['beta_A1_std'][:3])} bB1={fmt_ci(*h1['beta_B1_std'][:3])} R2={h1['r2'][0]:.3f} | "
            f"H2(n={split_counts['half_2']}): "
            f"bA1={fmt_ci(*h2['beta_A1_std'][:3])} bB1={fmt_ci(*h2['beta_B1_std'][:3])} R2={h2['r2'][0]:.3f}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
