"""Analyze kinematic/timing correlates and mediation of delayed torso rotation onset.

Finding to explain (`結論/細節/肩髖分離大小的來源.md`, last section):
  Pitchers whose torso starts rotating later (as % of PKH->FP) reach larger peak
  hip-shoulder separation (between-pitcher r = +0.30, split-half passed), while
  pelvis onset timing is unrelated.

Definitions (reusing `separation_buildup_outputs/per_pitch.csv` and statistical helpers
from `analyze_separation_sources.py` / `analyze_separation_buildup.py`):
  - Event times: PKH = `pkh_time`, FP = `fp_poi_time` (never `fp_10_time`/`fp_100_time`),
    BR = `BR_time`; 360 Hz nearest-sample alignment. Left-handers are already mirrored
    to right-handed convention in full-signal joint angles and velocities (`README.md`,
    `AGENTS.md`).
  - Onset outcomes (reused from `separation_buildup_outputs/per_pitch.csv`):
      torso_onset_pct_pkh_fp = 100 * (torso_onset_time - pkh_time) / (fp_poi_time - pkh_time)
      onset_lag_ms           = 1000 * (torso_onset_time - pelvis_onset_time)
    where onset is the first sample strictly after PKH (in PKH->BR) where axial
    rotational velocity (`pelvis_velo_z` / `torso_velo_z`) exceeds 20% of its PKH->BR peak.
  - Pre-stated candidates ONLY (10 metrics in 5 groups; between = pitcher means,
    within = pitcher-centred; pitcher bootstrap N=2000, seed=0):
      1. Torso counter-rotation (`torso_angle_z`, toward home plate (+) / closed (-)):
         - `torso_pkh`        : `torso_angle_z` at `pkh_time` (deg)
         - `torso_min_pkh_fp` : min(`torso_angle_z`) in `[pkh_time, fp_poi_time]` (deg)
      2. Stride duration & length:
         - `pkh_to_fp_ms`     : `1000 * (fp_poi_time - pkh_time)` (ms)
         - `stride_length`    : POI `stride_length` (fraction of body height)
      3. Torso rotational velocity peak & timing:
         - `max_torso_rotational_velo` : POI peak `torso_velo_z` (deg/s)
         - `torso_peak_rel_fp_ms`      : `1000 * (t_torso_velo_peak - fp_poi_time)` (ms; + after FP)
      4. Arm posture at FP:
         - `glove_shoulder_ha_fp` : `glove_shoulder_angle_x` at `fp_poi_time` (deg; sign verified vs POI/README)
         - `shoulder_er_fp`       : `shoulder_angle_z` at `fp_poi_time` (deg; ER (+) / IR (-))
      5. Torso tilt at FP:
         - `torso_lat_tilt_fp` : `torso_angle_y` at `fp_poi_time` (deg; Glove (+) / Throwing (-))
         - `torso_ant_tilt_fp` : `torso_angle_x` at `fp_poi_time` (deg; Flexion (+) / Extension (-))
  - Mediation (between-pitcher means, product of coefficients, bootstrap N=2000 seed=0):
      `torso_onset_pct_pkh_fp -> sep_max -> pitch_speed_mph` (plus `onset_lag_ms` companion).
  - Partial correlation (between & within, bootstrap N=2000 seed=0):
      `r(torso_onset, max_torso_rotational_velo | sep_max)`.
  - Split-half: sorted sessions shuffled with `np.random.default_rng(38)` for the top 2
    candidates ranked by full-sample `|r_between|` with `torso_onset_pct_pkh_fp`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/torso_onset_delay_outputs/
    1. per_pitch.csv
    2. correlations_and_split_half.csv
    3. mediation_and_partial.csv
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

from analyze_separation_buildup import OUT_DIR as BUILDUP_OUT_DIR
from analyze_separation_sources import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_r_ci,
    fmt_ci,
    fmt_val,
    near,
    pct_ci,
    pearson_r,
    require_cols,
    within_pitcher_partial_r,
    within_pitcher_r,
)

BASE_PER_PITCH_PATH = BUILDUP_OUT_DIR / "per_pitch.csv"
OUT_DIR = HERE / "torso_onset_delay_outputs"
SPLIT_SEED = 38

ONSET_TARGETS: list[str] = [
    "torso_onset_pct_pkh_fp",
    "onset_lag_ms",
]

# Pre-stated candidates ONLY (10 candidates across 5 groups; no exploratory search)
CANDIDATE_SPECS: list[tuple[str, str]] = [
    ("torso_pkh", "1_torso_counter_rotation"),
    ("torso_min_pkh_fp", "1_torso_counter_rotation"),
    ("pkh_to_fp_ms", "2_duration_and_stride"),
    ("stride_length", "2_duration_and_stride"),
    ("max_torso_rotational_velo", "3_torso_velo_peak"),
    ("torso_peak_rel_fp_ms", "3_torso_velo_peak"),
    ("glove_shoulder_ha_fp", "4_arms_at_fp"),
    ("shoulder_er_fp", "4_arms_at_fp"),
    ("torso_lat_tilt_fp", "5_torso_tilt_at_fp"),
    ("torso_ant_tilt_fp", "5_torso_tilt_at_fp"),
]
CANDIDATES: list[str] = [c for c, _ in CANDIDATE_SPECS]
CANDIDATE_GROUP: dict[str, str] = dict(CANDIDATE_SPECS)

METRIC_CONVENTIONS: dict[str, str] = {
    "torso_onset_pct_pkh_fp": (
        "Torso Velo Z Onset (>20% PKH->BR Peak; Toward (+) Home Plate) as % of PKH->FP (0%=PKH, 100%=FP)"
    ),
    "onset_lag_ms": "Rotation Onset Lag (Torso - Pelvis, ms; + = torso starts after pelvis)",
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    "sep_gain": "Separation Gain PKH->t_maxsep: sep_max - sep_pkh (deg; + = separation built)",
    "torso_pkh": "Torso Angle Z at PKH: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)",
    "torso_min_pkh_fp": (
        "Min Torso Angle Z in PKH->FP: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "pkh_to_fp_ms": "PKH to FP Duration: 1000 * (fp_poi_time - pkh_time) (ms)",
    "stride_length": "POI Stride Length (fraction of body height; e.g., 0.83 = 83% BH; README labels %body height)",
    "max_torso_rotational_velo": (
        "POI Peak Torso Axial Rotation Velocity (torso_velo_z; Toward (+) Home Plate, deg/s)"
    ),
    "torso_peak_rel_fp_ms": (
        "Time of Peak torso_velo_z (PKH->BR) Relative to FP: 1000 * (t_peak - fp_poi_time) (ms; + = after FP)"
    ),
    "glove_shoulder_ha_fp": (
        "Glove Shoulder Angle X at FP: Horizontal Ab (+)/Adduction (-) (deg; empirically checked vs POI & README)"
    ),
    "shoulder_er_fp": "Shoulder Angle Z at FP: External (+)/Internal (-) Rotation (deg)",
    "torso_lat_tilt_fp": "Torso Angle Y at FP: Glove Side (+)/Throwing Side (-) Lateral Flexion (deg)",
    "torso_ant_tilt_fp": "Torso Angle X at FP: Flexion/Anterior Tilt (+)/Extension (-) (deg)",
    SPEED_COL: "Pitch Speed (mph)",
}


def interpolate_isolated_single_nans(
    vals: np.ndarray,
    i_start: int,
    i_end: int,
    pid: str,
    col_name: str,
) -> tuple[np.ndarray, int]:
    """Linear-interpolate isolated single NaN frames inside [i_start, i_end].

    Stops only if a contiguous NaN gap (>=2 frames) or boundary NaN without finite
    flanking samples occurs inside [i_start, i_end].
    """
    seg_indices = np.arange(i_start, i_end + 1)
    bad_idx = seg_indices[np.isnan(vals[seg_indices])]
    if len(bad_idx) == 0:
        return vals, 0

    out = vals.copy()
    n_tot = len(out)
    for k in bad_idx:
        if k <= 0 or k + 1 >= n_tot:
            # Supervisor 2026-12-09: 1371_2 has a NaN at the first frame; copy the nearest finite neighbour and log.
            nb = k + 1 if k <= 0 else k - 1
            if not np.isfinite(out[nb]):
                raise SystemExit(f"STOP: boundary NaN in {col_name} for {pid} at idx={k}")
            out[k] = out[nb]
            print(f"Note: edge-filled boundary NaN in {col_name} for {pid} at idx={k}")
            continue
        if not (np.isfinite(out[k - 1]) and np.isfinite(out[k + 1])):
            raise SystemExit(
                f"STOP: non-isolated NaN gap in {col_name} within PKH->BR for {pid} at idx={k}"
            )

    good_idx = np.flatnonzero(np.isfinite(out))
    out[bad_idx] = np.interp(bad_idx, good_idx, out[good_idx])
    print(
        f"Note: linear-interpolated {len(bad_idx)} isolated single NaN frame(s) in "
        f"{col_name} for {pid} (idx={bad_idx.tolist()})"
    )
    return out, int(len(bad_idx))


def eval_corr_row(
    ath_df: pd.DataFrame,
    pitch_df: pd.DataFrame,
    sample: str,
    section: str,
    target: str,
    metric: str,
    selection_rank: float = np.nan,
) -> dict:
    """Compute between-pitcher and within-pitcher correlations with bootstrap CIs."""
    sub_a = ath_df.dropna(subset=[metric, target])
    r_b, lo_b, hi_b, p_b = boot_r_ci(
        sub_a[metric].to_numpy(dtype=float),
        sub_a[target].to_numpy(dtype=float),
        None,
    )
    r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(pitch_df, metric, target)
    return dict(
        sample=sample,
        section=section,
        selection_rank=selection_rank,
        target=target,
        metric=metric,
        candidate_group=CANDIDATE_GROUP.get(metric, "other"),
        metric_convention=METRIC_CONVENTIONS.get(metric, ""),
        n_pitchers=len(sub_a),
        n_pitches=int(pitch_df.dropna(subset=[metric, target]).shape[0]),
        n_pitchers_ge2=n_ge2,
        r_between=r_b,
        r_between_lo=lo_b,
        r_between_hi=hi_b,
        p_between=p_b,
        r_within=r_w,
        r_within_lo=lo_w,
        r_within_hi=hi_w,
    )


def between_mediation(
    ath_df: pd.DataFrame,
    x_col: str,
    m_col: str,
    y_col: str,
) -> tuple[list[dict], dict]:
    """Between-pitcher OLS mediation X -> M -> Y (product of coefficients, bootstrap CI).

    Equations on pitcher means:
      M = i_M + a * X + e_M
      Y = i_Y + c_prime * X + b * M + e_Y
      Y = i_T + c * X + e_T
    Identity: c == c_prime + a * b (and c_std == c_prime_std + a_std * b_std).
    """
    d = ath_df.dropna(subset=[x_col, m_col, y_col])
    x = d[x_col].to_numpy(dtype=float)
    m = d[m_col].to_numpy(dtype=float)
    y = d[y_col].to_numpy(dtype=float)
    n = len(x)

    def fit_one(idx: np.ndarray) -> tuple[float, ...]:
        xi, mi, yi = x[idx], m[idx], y[idx]
        sx = float(np.std(xi, ddof=1))
        sm = float(np.std(mi, ddof=1))
        sy = float(np.std(yi, ddof=1))
        if not (np.isfinite(sx) and np.isfinite(sm) and np.isfinite(sy)) or sx <= 0.0 or sm <= 0.0 or sy <= 0.0:
            return (np.nan,) * 10
        xm = xi - xi.mean()
        mm = mi - mi.mean()
        ym = yi - yi.mean()
        sxx = float(np.dot(xm, xm))
        smm = float(np.dot(mm, mm))
        sxm = float(np.dot(xm, mm))
        sxy = float(np.dot(xm, ym))
        smy = float(np.dot(mm, ym))
        det = sxx * smm - sxm * sxm
        if sxx <= 0.0 or det <= 1e-18 * sxx * smm:
            return (np.nan,) * 10
        a = sxm / sxx  # slope M on X
        c = sxy / sxx  # total slope Y on X
        c_prime = (smm * sxy - sxm * smy) / det
        b = (-sxm * sxy + sxx * smy) / det
        ab = a * b
        a_std = a * (sx / sm)
        b_std = b * (sm / sy)
        ab_std = a_std * b_std
        c_prime_std = c_prime * (sx / sy)
        c_std = c * (sx / sy)
        return (a, b, ab, c_prime, c, a_std, b_std, ab_std, c_prime_std, c_std)

    point = fit_one(np.arange(n))
    a, b, ab, c_prime, c, a_std, b_std, ab_std, c_prime_std, c_std = point

    rng = np.random.default_rng(BOOT_SEED)
    b_mat = np.array([fit_one(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)

    # Exact OLS t-test p-values for a, c (df=n-2) and b, c_prime (df=n-3)
    xm0 = x - x.mean()
    mm0 = m - m.mean()
    ym0 = y - y.mean()
    sxx0 = float(np.dot(xm0, xm0))
    smm0 = float(np.dot(mm0, mm0))
    sxm0 = float(np.dot(xm0, mm0))
    det0 = sxx0 * smm0 - sxm0 * sxm0

    if n > 3 and sxx0 > 0.0 and det0 > 0.0:
        e_a = mm0 - a * xm0
        se_a = float(np.sqrt(np.dot(e_a, e_a) / (n - 2) / sxx0))
        p_a = float(2.0 * sps.t.sf(abs(a / se_a), n - 2)) if se_a > 0.0 else np.nan

        e_c = ym0 - c * xm0
        se_c = float(np.sqrt(np.dot(e_c, e_c) / (n - 2) / sxx0))
        p_c = float(2.0 * sps.t.sf(abs(c / se_c), n - 2)) if se_c > 0.0 else np.nan

        e_y = ym0 - c_prime * xm0 - b * mm0
        mse_y = float(np.dot(e_y, e_y) / (n - 3))
        se_cp = float(np.sqrt(mse_y * (smm0 / det0)))
        se_b = float(np.sqrt(mse_y * (sxx0 / det0)))
        p_cp = float(2.0 * sps.t.sf(abs(c_prime / se_cp), n - 3)) if se_cp > 0.0 else np.nan
        p_b = float(2.0 * sps.t.sf(abs(b / se_b), n - 3)) if se_b > 0.0 else np.nan
    else:
        p_a = p_b = p_cp = p_c = np.nan

    # Two-sided bootstrap p-value for indirect effect ab
    ab_boot = b_mat[:, 2]
    ab_boot = ab_boot[np.isfinite(ab_boot)]
    p_ab = (
        float(2.0 * min(np.mean(ab_boot <= 0.0), np.mean(ab_boot >= 0.0)))
        if len(ab_boot) > 20
        else np.nan
    )

    specs = [
        ("a_raw", 0, p_a, f"{m_col} per unit {x_col}"),
        ("b_raw", 1, p_b, f"{y_col} per unit {m_col} (controlling {x_col})"),
        ("indirect_ab_raw", 2, p_ab, f"a*b ({y_col} per unit {x_col} via {m_col})"),
        ("direct_c_prime_raw", 3, p_cp, f"{y_col} per unit {x_col} (controlling {m_col})"),
        ("total_c_raw", 4, p_c, f"{y_col} per unit {x_col} (unadjusted)"),
        ("a_std", 5, p_a, "standardized SD(M)/SD(X) == r(X, M)"),
        ("b_std", 6, p_b, "standardized SD(Y)/SD(M) controlling X"),
        ("indirect_ab_std", 7, p_ab, "standardized a_std*b_std (SD(Y)/SD(X) via M)"),
        ("direct_c_prime_std", 8, p_cp, "standardized direct effect controlling M"),
        ("total_c_std", 9, p_c, "standardized total effect == r(X, Y)"),
    ]

    rows: list[dict] = []
    summary: dict[str, tuple[float, float, float]] = {}
    for pname, col_idx, pval, note in specs:
        est = float(point[col_idx])
        lo, hi = pct_ci(b_mat[:, col_idx])
        summary[pname] = (est, lo, hi)
        rows.append(
            dict(
                analysis="mediation_between",
                x_var=x_col,
                m_or_control=m_col,
                y_var=y_col,
                parameter=pname,
                level="between",
                n_pitchers=n,
                n_pitches=np.nan,
                n_pitchers_ge2=np.nan,
                estimate=est,
                ci_lo=lo,
                ci_hi=hi,
                p_value=pval,
                units_or_note=note,
            )
        )

    summary["raw_id_err"] = (abs(c - (c_prime + ab)), np.nan, np.nan)
    summary["std_id_err"] = (abs(c_std - (c_prime_std + ab_std)), np.nan, np.nan)
    return rows, summary


def eval_bivar_and_partial_rows(
    ath_df: pd.DataFrame,
    pitch_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    ctrl_col: str,
) -> tuple[list[dict], dict]:
    """Compute bivariate r(x, y) and partial r(x, y | ctrl) at between and within levels."""
    rows: list[dict] = []
    out_map: dict[str, tuple[float, float, float]] = {}

    for label, ctrl in (("bivariate_r", None), ("partial_r", ctrl_col)):
        cols = [x_col, y_col] + ([ctrl] if ctrl else [])
        sub_a = ath_df.dropna(subset=cols)
        z_arr = sub_a[[ctrl]].to_numpy(dtype=float) if ctrl else None
        r_b, lo_b, hi_b, p_b = boot_r_ci(
            sub_a[x_col].to_numpy(dtype=float),
            sub_a[y_col].to_numpy(dtype=float),
            z_arr,
        )
        n_pitches = int(pitch_df.dropna(subset=cols).shape[0])
        if ctrl is None:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(pitch_df, x_col, y_col)
            ctrl_lbl = "none"
            note = f"bivariate r({x_col}, {y_col})"
        else:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r(pitch_df, x_col, y_col, ctrl)
            ctrl_lbl = ctrl
            note = f"partial r({x_col}, {y_col} | {ctrl})"

        out_map[f"{label}_between"] = (r_b, lo_b, hi_b)
        out_map[f"{label}_within"] = (r_w, lo_w, hi_w)

        rows.append(
            dict(
                analysis="partial_corr",
                x_var=x_col,
                m_or_control=ctrl_lbl,
                y_var=y_col,
                parameter=label,
                level="between",
                n_pitchers=len(sub_a),
                n_pitches=n_pitches,
                n_pitchers_ge2=np.nan,
                estimate=r_b,
                ci_lo=lo_b,
                ci_hi=hi_b,
                p_value=p_b,
                units_or_note=note,
            )
        )
        rows.append(
            dict(
                analysis="partial_corr",
                x_var=x_col,
                m_or_control=ctrl_lbl,
                y_var=y_col,
                parameter=label,
                level="within",
                n_pitchers=len(sub_a),
                n_pitches=n_pitches,
                n_pitchers_ge2=n_ge2,
                estimate=r_w,
                ci_lo=lo_w,
                ci_hi=hi_w,
                p_value=np.nan,
                units_or_note=note,
            )
        )
    return rows, out_map


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append((name, str(value), bool(ok)))

    # ---------------- Load base per-pitch, POI, and full-signal tables ----------------
    if not BASE_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing base per-pitch table: {BASE_PER_PITCH_PATH}")

    base_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "pkh_time",
        "fp_poi_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "sep_gain",
        "torso_pkh",
        "pkh_to_fp_ms",
        "torso_velo_z_peak",
        "pelvis_onset_time",
        "torso_onset_time",
        "pelvis_onset_pct_pkh_fp",
        "torso_onset_pct_pkh_fp",
        "onset_lag_ms",
    ]
    base = pd.read_csv(
        BASE_PER_PITCH_PATH,
        usecols=lambda c: c in base_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(base, base_cols, str(BASE_PER_PITCH_PATH))

    base["session_from_id"] = base["session_pitch"].astype(str).str.split("_").str[0]
    sess_match = bool((base["session"].astype(str) == base["session_from_id"]).all())
    add_check("session_from_id_matches_base", sess_match, sess_match)
    base["session"] = base["session_from_id"]
    base = base.drop(columns=["session_from_id"])

    poi_cols = [
        "session_pitch",
        "stride_length",
        "max_torso_rotational_velo",
        "torso_rotation_min",
        "glove_shoulder_horizontal_abduction_fp",
        "shoulder_external_rotation_fp",
        "torso_lateral_tilt_fp",
        "torso_anterior_tilt_fp",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    ang_cols = [
        "session_pitch",
        "time",
        "torso_angle_x",
        "torso_angle_y",
        "torso_angle_z",
        "glove_shoulder_angle_x",
        "shoulder_angle_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv",
        usecols=lambda c: c in ang_cols,
        dtype={"session_pitch": str},
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    vel_cols = [
        "session_pitch",
        "time",
        "torso_velo_z",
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

    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}
    base_pids = set(base["session_pitch"])
    poi_pids = set(poi["session_pitch"])

    add_check("n_pitches_base", len(base), len(base) == 411)
    add_check("poi_matches_base", len(poi_pids), poi_pids == base_pids)
    add_check("angles_matches_base", len(ang_grp), set(ang_grp.keys()) == base_pids)
    add_check("velos_matches_base", len(vel_grp), set(vel_grp.keys()) == base_pids)
    if poi_pids != base_pids or set(ang_grp.keys()) != base_pids or set(vel_grp.keys()) != base_pids:
        raise SystemExit("STOP: session_pitch mismatch across base per_pitch, poi_metrics, joint_angles, or joint_velos.")

    # ---------------- Per-pitch extraction ----------------
    rows: list[dict] = []
    max_base_time_diff = 0.0
    max_event_dt_ang = 0.0
    max_event_dt_vel = 0.0
    max_torso_pkh_diff = 0.0
    max_pkh_fp_ms_diff = 0.0
    total_interp_frames = 0
    n_pitches_interp = 0

    for rec in base.itertuples(index=False):
        pid = rec.session_pitch
        ga = ang_grp[pid]
        gv = vel_grp[pid]

        pkh = float(rec.pkh_time)
        fp = float(rec.fp_poi_time)
        br = float(rec.BR_time)
        if np.isnan([pkh, fp, br]).any() or not (pkh < fp < br):
            raise SystemExit(f"STOP: invalid event times for {pid}: pkh={pkh}, fp={fp}, br={br}")

        for tbl_name, g_tbl in (("joint_angles", ga), ("joint_velos", gv)):
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                val = float(g_tbl[col_name].iloc[0])
                if not np.isfinite(val):
                    raise SystemExit(f"STOP: NaN {col_name} in {tbl_name} for {pid}")
                max_base_time_diff = max(max_base_time_diff, abs(val - ref_val))

        max_pkh_fp_ms_diff = max(max_pkh_fp_ms_diff, abs(1000.0 * (fp - pkh) - float(rec.pkh_to_fp_ms)))

        # --- Full-signal angles at PKH, PKH->FP min, FP, and BR ---
        ta = ga["time"].to_numpy(dtype=float)
        i_pkh_a = near(ta, pkh)
        i_fp_a = near(ta, fp)
        i_br_a = near(ta, br)
        max_event_dt_ang = max(
            max_event_dt_ang,
            float(abs(ta[i_pkh_a] - pkh)),
            float(abs(ta[i_fp_a] - fp)),
            float(abs(ta[i_br_a] - br)),
        )
        if not (i_pkh_a < i_fp_a < i_br_a):
            raise SystemExit(f"STOP: invalid angle sample ordering for {pid}")

        tor_z = ga["torso_angle_z"].to_numpy(dtype=float)
        tor_z_seg = tor_z[i_pkh_a : i_fp_a + 1]
        if np.isnan(tor_z_seg).any():
            raise SystemExit(f"STOP: NaN torso_angle_z in PKH->FP for {pid}")

        torso_pkh_ang = float(tor_z[i_pkh_a])
        torso_min_pkh_fp = float(np.min(tor_z_seg))
        torso_fp = float(tor_z[i_fp_a])
        torso_br = float(tor_z[i_br_a])
        max_torso_pkh_diff = max(max_torso_pkh_diff, abs(torso_pkh_ang - float(rec.torso_pkh)))

        glove_sh_ha_fp = float(ga["glove_shoulder_angle_x"].iloc[i_fp_a])
        sh_er_fp = float(ga["shoulder_angle_z"].iloc[i_fp_a])
        torso_lat_fp = float(ga["torso_angle_y"].iloc[i_fp_a])
        torso_ant_fp = float(ga["torso_angle_x"].iloc[i_fp_a])
        if np.isnan([torso_br, glove_sh_ha_fp, sh_er_fp, torso_lat_fp, torso_ant_fp]).any():
            raise SystemExit(f"STOP: NaN FP/BR angle in joint_angles.csv for {pid}")

        # --- Full-signal torso_velo_z peak and timing relative to FP ---
        tv = gv["time"].to_numpy(dtype=float)
        tv_z_raw = gv["torso_velo_z"].to_numpy(dtype=float)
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

        tv_z, n_interp = interpolate_isolated_single_nans(tv_z_raw, i_pkh_v, i_br_v, pid, "torso_velo_z")
        if n_interp > 0:
            total_interp_frames += n_interp
            n_pitches_interp += 1

        seg_tv = tv_z[i_pkh_v : i_br_v + 1]
        i_pk_rel = int(np.argmax(seg_tv))
        i_pk = i_pkh_v + i_pk_rel
        t_torso_velo_peak = float(tv[i_pk])
        torso_velo_z_peak_fullsig = float(tv_z[i_pk])
        torso_peak_rel_fp_ms = 1000.0 * (t_torso_velo_peak - fp)

        rows.append(
            dict(
                session_pitch=pid,
                torso_min_pkh_fp=torso_min_pkh_fp,
                torso_fp=torso_fp,
                torso_br=torso_br,
                t_torso_velo_peak=t_torso_velo_peak,
                torso_velo_z_peak_fullsig=torso_velo_z_peak_fullsig,
                torso_peak_rel_fp_ms=torso_peak_rel_fp_ms,
                glove_shoulder_ha_fp=glove_sh_ha_fp,
                shoulder_er_fp=sh_er_fp,
                torso_lat_tilt_fp=torso_lat_fp,
                torso_ant_tilt_fp=torso_ant_fp,
            )
        )

    per_pitch = (
        base.merge(poi, on="session_pitch", how="inner", validate="one_to_one")
        .merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")
    )

    # ---------------- Validation & empirical sign checks ----------------
    add_check("event_time_base_vs_fullsig_s", f"{max_base_time_diff:.6f}", max_base_time_diff < 1e-6)
    add_check("event_align_angles_s", f"{max_event_dt_ang:.6f}", max_event_dt_ang < 1.0 / 360.0)
    add_check("event_align_velos_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < 1.0 / 360.0)
    add_check("torso_pkh_matches_base_deg", f"{max_torso_pkh_diff:.6f}", max_torso_pkh_diff < 1e-6)
    add_check("pkh_to_fp_ms_matches_base", f"{max_pkh_fp_ms_diff:.6f}", max_pkh_fp_ms_diff < 1e-6)
    add_check("isolated_nan_velo_interp", f"{total_interp_frames}f/{n_pitches_interp}p", True)

    # 1. Torso counter-rotation sign check (closed = negative, open toward home plate = positive)
    tor_sign_ok = True
    tor_hand_str = []
    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        m_min = float(sub["torso_min_pkh_fp"].median())
        m_pkh = float(sub["torso_pkh"].median())
        m_fp = float(sub["torso_fp"].median())
        m_br = float(sub["torso_br"].median())
        ok_h = (m_min < 0.0) and (m_min <= m_pkh) and (m_min < m_fp < m_br) and (m_br > 50.0)
        tor_sign_ok = tor_sign_ok and ok_h
        tor_hand_str.append(f"{hand}:min={m_min:+.1f}/pkh={m_pkh:+.1f}/fp={m_fp:+.1f}/br={m_br:+.1f}")
    r_tmin_poi = pearson_r(
        per_pitch["torso_min_pkh_fp"].to_numpy(dtype=float),
        per_pitch["torso_rotation_min"].to_numpy(dtype=float),
    )
    med_tmin_poi = float(np.median(np.abs(per_pitch["torso_min_pkh_fp"] - per_pitch["torso_rotation_min"])))
    pct_tmin_eq = float(100.0 * np.mean(np.abs(per_pitch["torso_min_pkh_fp"] - per_pitch["torso_rotation_min"]) < 0.1))
    add_check(
        "torso_z_sign_closed_neg",
        f"{' | '.join(tor_hand_str)} ; vs_POI_min r={r_tmin_poi:.5f} med|d|={med_tmin_poi:.3f}deg eq={pct_tmin_eq:.1f}%",
        tor_sign_ok and r_tmin_poi > 0.90,
    )

    # 3. Torso velo peak check vs POI max_torso_rotational_velo & base torso_velo_z_peak
    r_tvpk_poi = pearson_r(
        per_pitch["torso_velo_z_peak_fullsig"].to_numpy(dtype=float),
        per_pitch["max_torso_rotational_velo"].to_numpy(dtype=float),
    )
    med_tvpk_poi = float(np.median(np.abs(per_pitch["torso_velo_z_peak_fullsig"] - per_pitch["max_torso_rotational_velo"])))
    max_tvpk_poi = float(np.max(np.abs(per_pitch["torso_velo_z_peak_fullsig"] - per_pitch["max_torso_rotational_velo"])))
    max_tvpk_base = float(np.max(np.abs(per_pitch["torso_velo_z_peak_fullsig"] - per_pitch["torso_velo_z_peak"])))
    add_check(
        "torso_velo_peak_vs_poi",
        f"r={r_tvpk_poi:.6f}, med|d|={med_tvpk_poi:.4f}, max|d|={max_tvpk_poi:.3f}, max_vs_base={max_tvpk_base:.6f}",
        r_tvpk_poi > 0.999 and med_tvpk_poi < 0.1 and max_tvpk_base < 1e-6,
    )

    # 4a. Glove shoulder horizontal abduction sign check (full-signal glove_shoulder_angle_x vs POI & README)
    g_fs = per_pitch["glove_shoulder_ha_fp"].to_numpy(dtype=float)
    g_poi = per_pitch["glove_shoulder_horizontal_abduction_fp"].to_numpy(dtype=float)
    r_gha_poi = pearson_r(g_fs, g_poi)
    med_gha_pos = float(np.median(np.abs(g_fs - g_poi)))
    med_gha_neg = float(np.median(np.abs(-g_fs - g_poi)))
    r_gha_hand = {}
    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        r_gha_hand[hand] = pearson_r(
            sub["glove_shoulder_ha_fp"].to_numpy(dtype=float),
            sub["glove_shoulder_horizontal_abduction_fp"].to_numpy(dtype=float),
        )
    glove_ha_sign_label = (
        "+Horizontal Ab (matches POI & README)"
        if (r_gha_poi > 0.999 and med_gha_pos < 0.5)
        else (
            "-Horizontal Ab (opposite POI & README)"
            if (r_gha_poi < -0.999 and med_gha_neg < 0.5)
            else f"UNEXPECTED(r={r_gha_poi:.4f}, med+={med_gha_pos:.2f}, med-={med_gha_neg:.2f})"
        )
    )
    add_check(
        "glove_shoulder_angle_x_vs_poi",
        f"r={r_gha_poi:.6f} (R={r_gha_hand['R']:.5f}, L={r_gha_hand['L']:.5f}), "
        f"med|fs-poi|={med_gha_pos:.4f}, med|-fs-poi|={med_gha_neg:.4f}",
        abs(r_gha_poi) > 0.999
        and min(med_gha_pos, med_gha_neg) < 0.5
        and np.sign(r_gha_hand["R"]) == np.sign(r_gha_hand["L"]),
    )

    # 4b & 5. Remaining FP full-signal vs POI checks
    for fs_col, poi_col in (
        ("shoulder_er_fp", "shoulder_external_rotation_fp"),
        ("torso_lat_tilt_fp", "torso_lateral_tilt_fp"),
        ("torso_ant_tilt_fp", "torso_anterior_tilt_fp"),
    ):
        r_chk = pearson_r(per_pitch[fs_col].to_numpy(dtype=float), per_pitch[poi_col].to_numpy(dtype=float))
        max_d = float(np.nanmax(np.abs(per_pitch[fs_col] - per_pitch[poi_col])))
        add_check(f"{fs_col}_vs_{poi_col}", f"r={r_chk:.6f}, max|d|={max_d:.4f}", r_chk > 0.9999 and max_d < 0.5)

    # Missingness check across onset targets, core variables, and all 10 pre-stated candidates
    check_cols = list(dict.fromkeys(ONSET_TARGETS + ["sep_max", "sep_gain", SPEED_COL] + CANDIDATES))
    cand_nans = {c: int(per_pitch[c].isna().sum()) for c in check_cols}
    add_check("metric_nans", cand_nans, all(v == 0 for v in cand_nans.values()))

    # ---------------- Pitcher means ----------------
    num_cols = list(
        dict.fromkeys(
            [
                SPEED_COL,
                "sep_max",
                "sep_gain",
                "pelvis_onset_pct_pkh_fp",
                "torso_onset_pct_pkh_fp",
                "onset_lag_ms",
                "torso_fp",
                "torso_br",
            ]
            + CANDIDATES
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

    # ---------------- 1. Candidate correlations (between & within) ----------------
    corr_rows: list[dict] = []
    for cand in CANDIDATES:
        for target in ONSET_TARGETS:
            corr_rows.append(eval_corr_row(ath, per_pitch, "full", "candidate", target, cand))

    # ---------------- 2. Split-half (sorted sessions, default_rng(38)) ----------------
    full_onset = pd.DataFrame(
        [r for r in corr_rows if r["section"] == "candidate" and r["target"] == "torso_onset_pct_pkh_fp"]
    )
    full_onset["_abs_r"] = full_onset["r_between"].abs()
    top2_cands = (
        full_onset.sort_values(["_abs_r", "metric"], ascending=[False, True])["metric"].head(2).tolist()
    )

    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for rk, cand in enumerate(top2_cands, start=1):
            for target in ONSET_TARGETS:
                corr_rows.append(
                    eval_corr_row(sub_a, sub_p, half_name, "split_half_top2", target, cand, float(rk))
                )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 3. Mediation & partial correlation ----------------
    med_partial_rows: list[dict] = []
    med_summaries: dict[str, dict] = {}
    for x_col in ONSET_TARGETS:
        m_rows, m_sum = between_mediation(ath, x_col, "sep_max", SPEED_COL)
        med_partial_rows.extend(m_rows)
        med_summaries[x_col] = m_sum

    max_med_err = max(
        max(s["raw_id_err"][0], s["std_id_err"][0]) for s in med_summaries.values()
    )
    add_check("mediation_c_eq_cprime_plus_ab", f"max_err={max_med_err:.2e}", max_med_err < 1e-9)

    partial_summaries: dict[str, dict] = {}
    for x_col in ONSET_TARGETS:
        p_rows, p_sum = eval_bivar_and_partial_rows(
            ath, per_pitch, x_col, "max_torso_rotational_velo", "sep_max"
        )
        med_partial_rows.extend(p_rows)
        partial_summaries[x_col] = p_sum

    med_partial_df = pd.DataFrame(med_partial_rows)

    # ---------------- Save CSVs (3 files) ----------------
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")
    med_partial_df.to_csv(OUT_DIR / "mediation_and_partial.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    n_pass = sum(1 for _, _, ok in checks if ok)
    failed = [name for name, _, ok in checks if not ok]
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"interp_velo_nan={total_interp_frames}f/{n_pitches_interp}p"
    )
    print(
        f"SignVerify: torso_z closed=- ({' ; '.join(tor_hand_str)}) | "
        f"torso_min vs POI r={r_tmin_poi:.4f} med|d|={med_tmin_poi:.2f}deg | "
        f"glove_sh_x={glove_ha_sign_label} (r={r_gha_poi:.5f}) | "
        f"tvpk vs POI r={r_tvpk_poi:.5f}"
    )

    def mean_sd(col: str, fmt: str = ".1f") -> str:
        s = ath[col]
        sd_fmt = fmt.lstrip("+")
        return f"{s.mean():{fmt}}+/-{s.std():{sd_fmt}}"

    print(
        f"PitcherMean+/-SD: T_onset={mean_sd('torso_onset_pct_pkh_fp')}% "
        f"lag={mean_sd('onset_lag_ms', '+.1f')}ms | "
        f"pkh->fp={mean_sd('pkh_to_fp_ms')}ms stride={ath['stride_length'].mean():.3f}+/-{ath['stride_length'].std():.3f}BH | "
        f"tv_pk={mean_sd('max_torso_rotational_velo', '.0f')}dps t_pk_rel_fp={mean_sd('torso_peak_rel_fp_ms', '+.1f')}ms"
    )

    sub_r = per_pitch[per_pitch["p_throws"] == "R"]
    sub_l = per_pitch[per_pitch["p_throws"] == "L"]
    h_cols = [
        ("t_min", "torso_min_pkh_fp"),
        ("g_ha", "glove_shoulder_ha_fp"),
        ("sh_er", "shoulder_er_fp"),
        ("t_lat", "torso_lat_tilt_fp"),
        ("t_ant", "torso_ant_tilt_fp"),
        ("tpk_fp", "torso_peak_rel_fp_ms"),
    ]
    h_parts = [f"{lbl}={sub_r[c].median():+.1f}/{sub_l[c].median():+.1f}" for lbl, c in h_cols]
    print(f"HandCheck(R/L med): {' | '.join(h_parts)}")

    print("Candidates (10 pre-stated | T_onset% btw [CI] win [CI] | lag_ms btw [CI] win [CI]):")
    for cand in CANDIDATES:
        ro = corr_df[
            (corr_df["sample"] == "full")
            & (corr_df["target"] == "torso_onset_pct_pkh_fp")
            & (corr_df["metric"] == cand)
        ].iloc[0]
        rl = corr_df[
            (corr_df["sample"] == "full")
            & (corr_df["target"] == "onset_lag_ms")
            & (corr_df["metric"] == cand)
        ].iloc[0]
        print(
            f"  {cand:25s} | "
            f"Ton btw={fmt_ci(ro['r_between'], ro['r_between_lo'], ro['r_between_hi'])} "
            f"win={fmt_ci(ro['r_within'], ro['r_within_lo'], ro['r_within_hi'])} | "
            f"lag btw={fmt_ci(rl['r_between'], rl['r_between_lo'], rl['r_between_hi'])} "
            f"win={fmt_ci(rl['r_within'], rl['r_within_lo'], rl['r_within_hi'])}"
        )

    print(f"SplitHalf(seed={SPLIT_SEED}, top2 by |btw r| with torso_onset_pct_pkh_fp): {top2_cands}")
    for rk, cand in enumerate(top2_cands, start=1):
        for target, tag in (("torso_onset_pct_pkh_fp", "Ton"), ("onset_lag_ms", "lag")):
            sh = corr_df[
                (corr_df["section"] == "split_half_top2")
                & (corr_df["metric"] == cand)
                & (corr_df["target"] == target)
            ]
            h1 = sh[sh["sample"] == "half_1"].iloc[0]
            h2 = sh[sh["sample"] == "half_2"].iloc[0]
            print(
                f"  #{rk} {cand:25s} {tag} btw: "
                f"H1={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} | "
                f"H2={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])} || "
                f"win: H1={fmt_val(h1['r_within'])} H2={fmt_val(h2['r_within'])}"
            )

    for x_col, tag in (("torso_onset_pct_pkh_fp", "T_onset%"), ("onset_lag_ms", "lag_ms")):
        ms = med_summaries[x_col]
        ab_r, ab_lo, ab_hi = ms["indirect_ab_raw"]
        cp_r, cp_lo, cp_hi = ms["direct_c_prime_raw"]
        c_r, c_lo, c_hi = ms["total_c_raw"]
        a_s = ms["a_std"][0]
        b_s = ms["b_std"][0]
        abs_e, abs_lo, abs_hi = ms["indirect_ab_std"]
        cps_e, cps_lo, cps_hi = ms["direct_c_prime_std"]
        cs_e = ms["total_c_std"][0]
        print(
            f"Mediation({tag}->sep_max->spd, btw): "
            f"raw ab={fmt_val(ab_r, '+.4f')}[{fmt_val(ab_lo, '+.4f')},{fmt_val(ab_hi, '+.4f')}] "
            f"c'={fmt_val(cp_r, '+.4f')}[{fmt_val(cp_lo, '+.4f')},{fmt_val(cp_hi, '+.4f')}] "
            f"c={fmt_val(c_r, '+.4f')}[{fmt_val(c_lo, '+.4f')},{fmt_val(c_hi, '+.4f')}] | "
            f"std a={fmt_val(a_s)} b={fmt_val(b_s)} ab={fmt_ci(abs_e, abs_lo, abs_hi)} "
            f"c'={fmt_ci(cps_e, cps_lo, cps_hi)} c={fmt_val(cs_e)}"
        )

    for x_col, tag in (("torso_onset_pct_pkh_fp", "T_onset%"), ("onset_lag_ms", "lag_ms")):
        ps = partial_summaries[x_col]
        print(
            f"Partial({tag}, max_torso_rot_velo | sep_max): "
            f"btw bivar={fmt_ci(*ps['bivariate_r_between'])} partial={fmt_ci(*ps['partial_r_between'])} | "
            f"win bivar={fmt_ci(*ps['bivariate_r_within'])} partial={fmt_ci(*ps['partial_r_within'])}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
