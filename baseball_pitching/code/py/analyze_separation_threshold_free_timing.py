"""Evaluate threshold-free pelvis-to-torso timing definitions vs hip-shoulder separation.

Motivation:
  The prior torso "wait" metric (`A3_onset_lag_pct_pel_br`) defined segment rotation onset
  as the first crossing of 20% of each segment's own PKH->BR peak velocity. A slowly
  ramping pelvis crosses 20% of peak early, mechanically inflating the wait duration
  (fixed-window W1 pelvis acceleration vs A3 between-pitcher r = -0.83).

Pre-stated threshold-free / fixed-threshold timing definitions (all within PKH -> BR;
360 Hz nearest-sample alignment; left-handers already mirrored in full-signal tables;
sign convention verified for R and L: closed = negative, toward open/home = positive):
  - D1 (`d1_wait_angle_10_ms`): angle-based onset = first sample after each segment's
    PKH->BR minimum (counter-rotation) angle where `angle_z >= min_angle + 10 deg`;
    `wait_angle = 1000 * (torso_t10 - pelvis_t10)` (ms).
    Sensitivity (`d1_wait_angle_20_ms`): `+20 deg` from each segment's PKH->BR minimum.
  - D2 (`d2_wait_peak_ms`): peak-velocity timing difference in PKH->BR;
    `1000 * (torso_peak_time - pelvis_peak_time)` (ms; cross-checked vs `A2_peak_lag_ms`).
  - D3 (`d3_wait_abs200_ms`): absolute-velocity onset = first sample strictly after PKH
    in PKH->BR where `velo_z > 200 deg/s` (same fixed threshold for all pitchers);
    `1000 * (torso_abs200_time - pelvis_abs200_time)` (ms).

Reuses:
  - Loading / NaN handling (`interpolate_isolated_single_nans`), fixed-window helper
    (`window_indices`, `W1_DUR_S`), and stats helpers (`eval_corr_row`, pitcher bootstrap
    N=2000, seed=0) from `analyze_torso_wait_sources_fixed.py`.
  - Per-pitch base from `torso_wait_vs_early_landing_outputs/per_pitch.csv`.
  - Event times: `pkh_time`, `fp_poi_time` (never `fp_10_time`/`fp_100_time`), `BR_time`.
  - Recomputes W1 pelvis mean axial acceleration `w1_pelvis_acc_z_mean` over
    `[pelvis_onset_time, pelvis_onset_time + 50 ms]` exactly as in
    `analyze_torso_wait_sources_fixed.py`.

Analyses (between = pitcher means on paired valid pitches; within = pitcher-centred;
pitcher bootstrap N=2000, seed=0):
  - For each definition (D1 +10 deg, D1 +20 deg, D2 peak, D3 >200 deg/s):
    r with `sep_max`, old `A3_onset_lag_pct_pel_br`, `w1_pelvis_acc_z_mean`, and
    `pitch_speed_mph` (plus reference A3 rows against `sep_max`, W1 accel, pitch speed).
  - Split-half (sorted sessions shuffled with `np.random.default_rng(42)`) of each
    definition vs `sep_max`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/separation_threshold_free_timing_outputs/
    1. per_pitch.csv
    2. correlations_and_split_half.csv
    3. validation_and_summary.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_torso_wait_sources_fixed import (
    A1_COL,
    A3_COL,
    BOOT_SEED,
    DATA_DIR,
    MARKER_TOL_S,
    N_BOOT,
    SPEED_COL,
    W1_DUR_S,
    WAIT_PER_PITCH_PATH,
    eval_corr_row,
    fmt_ci,
    fmt_val,
    interpolate_isolated_single_nans,
    near,
    pearson_r,
    read_header,
    require_cols,
    window_indices,
)
from analyze_torso_wait_vs_early_landing import A2_COL

OUT_DIR = HERE / "separation_threshold_free_timing_outputs"
SPLIT_SEED = 42

D1_DELTA_PRIMARY_DEG = 10.0
D1_DELTA_SENS_DEG = 20.0
D3_VELO_THRESH_DPS = 200.0

W1_ACC_COL = "w1_pelvis_acc_z_mean"

# (metric_name, definition_group)
DEFINITION_SPECS: list[tuple[str, str]] = [
    ("d1_wait_angle_10_ms", "D1_angle_10deg"),
    ("d1_wait_angle_20_ms", "D1_angle_20deg_sens"),
    ("d2_wait_peak_ms", "D2_peak_velo"),
    ("d3_wait_abs200_ms", "D3_abs_200dps"),
]
DEFINITIONS: list[str] = [m for m, _ in DEFINITION_SPECS]
DEFINITION_GROUP: dict[str, str] = dict(DEFINITION_SPECS)

TARGETS: list[str] = [
    "sep_max",
    A3_COL,
    W1_ACC_COL,
    SPEED_COL,
]

METRIC_CONVENTIONS: dict[str, str] = {
    "d1_wait_angle_10_ms": (
        "D1 Angle-Based Wait (+10 deg from PKH->BR Min): Torso t10 minus Pelvis t10 "
        "(ms; + = torso reaches +10 deg after pelvis; angle_z open (+)/closed (-))"
    ),
    "d1_wait_angle_20_ms": (
        "D1 Sensitivity (+20 deg from PKH->BR Min): Torso t20 minus Pelvis t20 "
        "(ms; + = torso reaches +20 deg after pelvis; angle_z open (+)/closed (-))"
    ),
    "d2_wait_peak_ms": (
        "D2 Peak-Based Wait: Torso Velo Z Peak Time minus Pelvis Velo Z Peak Time in PKH->BR "
        "(ms; + = torso peaks after pelvis; velo_z toward home (+)/away (-))"
    ),
    "d3_wait_abs200_ms": (
        "D3 Fixed-Threshold Onset Wait (>200 deg/s): Torso t200 minus Pelvis t200 in PKH->BR "
        "(ms; + = torso crosses 200 deg/s after pelvis; velo_z toward home (+)/away (-))"
    ),
    A3_COL: (
        "(Torso Onset - Pelvis Onset) as % of Pelvis Onset->BR "
        "(%; + = longer torso wait; 20%-of-peak onset)"
    ),
    W1_ACC_COL: (
        "W1 [PelOn, +50ms] Mean d(pelvis_velo_z)/dt: "
        "Pelvis Axial Angular Acceleration Toward Home (+) (deg/s^2)"
    ),
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    SPEED_COL: "Pitch Speed (mph)",
}


def find_angle_onset(
    time_arr: np.ndarray,
    angle_arr: np.ndarray,
    i_pkh: int,
    i_br: int,
    delta_deg: float,
) -> tuple[float, float, float, bool]:
    """Return (onset_time, min_angle, min_time, min_at_pkh) over [i_pkh, i_br].

    Finds the segment's minimum (counter-rotation) angle in PKH->BR, then returns
    the first sample strictly after that minimum (up to BR) where
    `angle_arr >= min_angle + delta_deg`. Returns NaN onset if not reached by BR.
    """
    seg = angle_arr[i_pkh : i_br + 1]
    if len(seg) < 2 or not np.isfinite(seg).all():
        return (np.nan, np.nan, np.nan, False)
    i_min = i_pkh + int(np.argmin(seg))
    ang_min = float(angle_arr[i_min])
    t_min = float(time_arr[i_min])
    min_at_pkh = bool(i_min == i_pkh)
    if i_min >= i_br:
        return (np.nan, ang_min, t_min, min_at_pkh)
    thresh = ang_min + delta_deg
    after_seg = angle_arr[i_min + 1 : i_br + 1]
    hits = np.flatnonzero(after_seg >= thresh)
    if len(hits) == 0:
        return (np.nan, ang_min, t_min, min_at_pkh)
    onset_idx = i_min + 1 + int(hits[0])
    return (float(time_arr[onset_idx]), ang_min, t_min, min_at_pkh)


def find_abs_velo_onset(
    time_arr: np.ndarray,
    velo_arr: np.ndarray,
    i_pkh: int,
    i_br: int,
    thresh_dps: float,
) -> tuple[float, bool]:
    """Return (onset_time, already_above_at_pkh) over [i_pkh, i_br].

    Onset is the first sample strictly after PKH (within [i_pkh + 1, i_br]) where
    `velo_arr > thresh_dps` (same strictly-after-PKH rule as `find_rotation_onset`).
    Returns NaN onset if threshold is never exceeded by BR.
    """
    seg = velo_arr[i_pkh : i_br + 1]
    if len(seg) < 2 or not np.isfinite(seg).all():
        return (np.nan, False)
    already_above = bool(velo_arr[i_pkh] > thresh_dps)
    after_seg = velo_arr[i_pkh + 1 : i_br + 1]
    hits = np.flatnonzero(after_seg > thresh_dps)
    if len(hits) == 0:
        return (np.nan, already_above)
    onset_idx = i_pkh + 1 + int(hits[0])
    return (float(time_arr[onset_idx]), already_above)


def eval_paired_corr_row(
    pitch_df: pd.DataFrame,
    sample: str,
    section: str,
    target: str,
    metric: str,
) -> dict:
    """Evaluate between & within correlations on exact paired valid pitches for (metric, target)."""
    if metric == target:
        raise ValueError(f"metric and target must differ: {metric}")
    sub_p = pitch_df.dropna(subset=[metric, target])
    sub_a = sub_p.groupby("session", sort=True)[[metric, target]].mean()
    grp = DEFINITION_GROUP.get(metric, "reference_A3")
    conv = METRIC_CONVENTIONS.get(metric, "")
    if len(sub_a) < 3 or len(sub_p) < 3:
        return dict(
            sample=sample,
            section=section,
            definition_group=grp,
            target=target,
            metric=metric,
            metric_convention=conv,
            n_pitchers=len(sub_a),
            n_pitches=len(sub_p),
            n_pitchers_ge2=int((sub_p.groupby("session").size() >= 2).sum()),
            r_between=np.nan,
            r_between_lo=np.nan,
            r_between_hi=np.nan,
            p_between=np.nan,
            r_within=np.nan,
            r_within_lo=np.nan,
            r_within_hi=np.nan,
        )
    row = eval_corr_row(sub_a, sub_p, sample, section, target, metric)
    row.pop("selection_rank", None)
    row.pop("candidate_group", None)
    row["definition_group"] = grp
    row["metric_convention"] = conv
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    interp_counts: dict[str, tuple[int, int]] = {}  # col -> (frames, pitches)

    def add_check(category: str, name: str, value, ok: bool, note: str = "") -> None:
        checks.append(
            dict(
                record_type="check",
                category=category,
                name=name,
                value=str(value),
                ok=bool(ok),
                note=note,
            )
        )

    def interp_and_count(
        vals: np.ndarray,
        i_start: int,
        i_end: int,
        pid: str,
        col_name: str,
    ) -> np.ndarray:
        out, n_f = interpolate_isolated_single_nans(vals, i_start, i_end, pid, col_name)
        if n_f > 0:
            prev_f, prev_p = interp_counts.get(col_name, (0, 0))
            interp_counts[col_name] = (prev_f + n_f, prev_p + 1)
        return out

    add_check(
        "stats",
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 42,
    )

    # ---------------- 1. Load reused base per_pitch & POI (for sign verification) ----------------
    if not WAIT_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing reused per-pitch table: {WAIT_PER_PITCH_PATH}")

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
        "pelvis_onset_time",
        "torso_onset_time",
        "t_pelvis_velo_peak",
        "t_torso_velo_peak",
        "pelvis_velo_z_peak",
        "torso_velo_z_peak",
        A1_COL,
        A2_COL,
        A3_COL,
    ]
    base = pd.read_csv(
        WAIT_PER_PITCH_PATH,
        usecols=lambda c: c in base_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(base, base_cols, str(WAIT_PER_PITCH_PATH))

    base["session_from_id"] = base["session_pitch"].astype(str).str.split("_").str[0]
    sess_ok = bool((base["session"].astype(str) == base["session_from_id"]).all())
    add_check("base", "session_from_id_matches", sess_ok, sess_ok)
    base["session"] = base["session_from_id"]
    base = base.drop(columns=["session_from_id"]).sort_values("session_pitch").reset_index(drop=True)
    base_pids = set(base["session_pitch"])

    add_check("base", "n_pitches_base", len(base), len(base) == 411)
    n_pitchers_base = int(base["session"].nunique())
    hand_per_sess = base.groupby("session")["p_throws"].nunique()
    add_check(
        "base",
        "pitcher_single_handedness",
        int((hand_per_sess == 1).sum()),
        bool((hand_per_sess == 1).all()),
    )
    sess_hand = base.groupby("session")["p_throws"].first()
    n_r_sess = int((sess_hand == "R").sum())
    n_l_sess = int((sess_hand == "L").sum())
    add_check(
        "base",
        "n_pitchers_total_R_L",
        f"{n_pitchers_base} ({n_r_sess}R/{n_l_sess}L)",
        n_pitchers_base == 100 and n_l_sess == 22,
    )

    poi_path = DATA_DIR / "poi" / "poi_metrics.csv"
    poi_header = read_header(poi_path)
    poi_check_cols = [
        "session_pitch",
        "pelvis_rotation_fp",
        "torso_rotation_fp",
        "torso_rotation_min",
        "max_pelvis_rotational_velo",
        "max_torso_rotational_velo",
        "timing_peak_torso_to_peak_pelvis_rot_velo",
    ]
    poi_avail = [c for c in poi_check_cols if c in poi_header]
    poi = pd.read_csv(poi_path, usecols=poi_avail, dtype={"session_pitch": str})
    add_check("base", "poi_matches_base", len(poi), set(poi["session_pitch"]) == base_pids)

    # ---------------- 2. Load full-signal joint_angles.csv & joint_velos.csv (360 Hz) ----------------
    fs_dir = DATA_DIR / "full_sig"

    ang_path = fs_dir / "joint_angles.csv"
    ang_header = read_header(ang_path)
    req_ang_cols = [
        "session_pitch",
        "time",
        "pelvis_angle_z",
        "torso_angle_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    missing_ang = [c for c in req_ang_cols if c not in ang_header]
    if missing_ang:
        raise SystemExit(f"STOP: missing columns in joint_angles.csv: {missing_ang}")
    ang_df = pd.read_csv(ang_path, usecols=req_ang_cols, dtype={"session_pitch": str})
    ang_df = ang_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang_df.groupby("session_pitch", sort=False)}
    add_check("columns", "joint_angles_matches_base", len(ang_grp), set(ang_grp.keys()) == base_pids)
    if set(ang_grp.keys()) != base_pids:
        raise SystemExit("STOP: session_pitch mismatch between base per_pitch and joint_angles.csv")

    vel_path = fs_dir / "joint_velos.csv"
    vel_header = read_header(vel_path)
    req_vel_cols = [
        "session_pitch",
        "time",
        "pelvis_velo_z",
        "torso_velo_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    missing_vel = [c for c in req_vel_cols if c not in vel_header]
    if missing_vel:
        raise SystemExit(f"STOP: missing columns in joint_velos.csv: {missing_vel}")
    vel_df = pd.read_csv(vel_path, usecols=req_vel_cols, dtype={"session_pitch": str})
    vel_df = vel_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel_df.groupby("session_pitch", sort=False)}
    add_check("columns", "joint_velos_matches_base", len(vel_grp), set(vel_grp.keys()) == base_pids)
    if set(vel_grp.keys()) != base_pids:
        raise SystemExit("STOP: session_pitch mismatch between base per_pitch and joint_velos.csv")

    # ---------------- 3. Per-pitch extraction ----------------
    per_pitch_rows: list[dict] = []
    max_ang_time_diff = 0.0
    max_vel_time_diff = 0.0
    max_event_dt_ang = 0.0
    max_event_dt_vel = 0.0
    max_grid_ang_vel_diff = 0.0
    max_pel_step_deg = 0.0
    max_tor_step_deg = 0.0

    oob_w1 = 0
    n_w1_after_br = 0
    n_pel_min_at_pkh = 0
    n_tor_min_at_pkh = 0
    n_pel_min_after_pk = 0
    n_tor_min_after_pk = 0
    n_pel_above200_pkh = 0
    n_tor_above200_pkh = 0

    secant_pairs_w1: list[tuple[float, float]] = []
    pel_deriv_r_by_h: dict[str, list[float]] = {"R": [], "L": []}
    tor_deriv_r_by_h: dict[str, list[float]] = {"R": [], "L": []}

    for rec in base.itertuples(index=False):
        pid = rec.session_pitch
        hand = rec.p_throws
        pkh = float(rec.pkh_time)
        fp = float(rec.fp_poi_time)
        br = float(rec.BR_time)
        pel_on = float(rec.pelvis_onset_time)
        tor_on = float(rec.torso_onset_time)

        if np.isnan([pkh, fp, br, pel_on, tor_on]).any() or not (pkh < fp < br):
            raise SystemExit(f"STOP: invalid event/onset times for {pid}")
        if not (pkh < pel_on <= br and pkh < tor_on <= br):
            raise SystemExit(f"STOP: onset outside (PKH, BR] for {pid}: pel={pel_on}, tor={tor_on}")

        t_w1_s = pel_on
        t_w1_e = pel_on + W1_DUR_S
        if t_w1_e > br:
            n_w1_after_br += 1

        # --- joint_angles.csv (360 Hz): D1 (+10 deg and +20 deg sensitivity) ---
        ga = ang_grp[pid]
        for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
            max_ang_time_diff = max(max_ang_time_diff, abs(float(ga[col_name].iloc[0]) - ref_val))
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
            raise SystemExit(f"STOP: joint_angles index ordering failed for {pid}")

        pz = interp_and_count(ga["pelvis_angle_z"].to_numpy(dtype=float), i_pkh_a, i_br_a, pid, "pelvis_angle_z")
        tz = interp_and_count(ga["torso_angle_z"].to_numpy(dtype=float), i_pkh_a, i_br_a, pid, "torso_angle_z")

        pz_seg = pz[i_pkh_a : i_br_a + 1]
        tz_seg = tz[i_pkh_a : i_br_a + 1]
        ta_seg = ta[i_pkh_a : i_br_a + 1]
        max_pel_step_deg = max(max_pel_step_deg, float(np.max(np.abs(np.diff(pz_seg)))))
        max_tor_step_deg = max(max_tor_step_deg, float(np.max(np.abs(np.diff(tz_seg)))))

        pel_t10, pel_min_ang, pel_min_t, pel_min_pkh = find_angle_onset(
            ta, pz, i_pkh_a, i_br_a, D1_DELTA_PRIMARY_DEG
        )
        tor_t10, tor_min_ang, tor_min_t, tor_min_pkh = find_angle_onset(
            ta, tz, i_pkh_a, i_br_a, D1_DELTA_PRIMARY_DEG
        )
        pel_t20, _, _, _ = find_angle_onset(ta, pz, i_pkh_a, i_br_a, D1_DELTA_SENS_DEG)
        tor_t20, _, _, _ = find_angle_onset(ta, tz, i_pkh_a, i_br_a, D1_DELTA_SENS_DEG)

        if pel_min_pkh:
            n_pel_min_at_pkh += 1
        if tor_min_pkh:
            n_tor_min_at_pkh += 1

        d1_10_ms = 1000.0 * (tor_t10 - pel_t10) if (np.isfinite(tor_t10) and np.isfinite(pel_t10)) else np.nan
        d1_20_ms = 1000.0 * (tor_t20 - pel_t20) if (np.isfinite(tor_t20) and np.isfinite(pel_t20)) else np.nan

        # --- joint_velos.csv (360 Hz): D2 (peaks), D3 (>200 deg/s), W1 pelvis mean accel ---
        gv = vel_grp[pid]
        for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
            max_vel_time_diff = max(max_vel_time_diff, abs(float(gv[col_name].iloc[0]) - ref_val))
        tv = gv["time"].to_numpy(dtype=float)
        i_pkh_v = near(tv, pkh)
        i_br_v = near(tv, br)
        w1_v = window_indices(tv, t_w1_s, t_w1_e, MARKER_TOL_S)
        if w1_v is None:
            oob_w1 += 1
        max_event_dt_vel = max(
            max_event_dt_vel,
            float(abs(tv[i_pkh_v] - pkh)),
            float(abs(tv[i_br_v] - br)),
            float(max(abs(tv[w1_v[0]] - t_w1_s), abs(tv[w1_v[1]] - t_w1_e))) if w1_v else 0.0,
        )
        if not (i_pkh_v < i_br_v):
            raise SystemExit(f"STOP: joint_velos index ordering failed for {pid}")

        lo_v = min([i_pkh_v] + ([w1_v[0]] if w1_v else []))
        hi_v = max([i_br_v] + ([w1_v[1]] if w1_v else []))
        pv = interp_and_count(gv["pelvis_velo_z"].to_numpy(dtype=float), lo_v, hi_v, pid, "pelvis_velo_z")
        torv = interp_and_count(gv["torso_velo_z"].to_numpy(dtype=float), i_pkh_v, i_br_v, pid, "torso_velo_z")

        # W1 pelvis mean acceleration (recomputed exactly as in analyze_torso_wait_sources_fixed.py)
        pel_acc_seg = np.gradient(pv[lo_v : hi_v + 1], tv[lo_v : hi_v + 1])
        w1_acc_mean = np.nan
        if w1_v is not None:
            i_s, i_e = w1_v
            w1_acc_mean = float(np.mean(pel_acc_seg[i_s - lo_v : i_e - lo_v + 1]))
            secant_pairs_w1.append((w1_acc_mean, float((pv[i_e] - pv[i_s]) / (tv[i_e] - tv[i_s]))))

        # D2: peak-based timing (velo_z peaks in PKH -> BR)
        pv_seg = pv[i_pkh_v : i_br_v + 1]
        torv_seg = torv[i_pkh_v : i_br_v + 1]
        tv_seg = tv[i_pkh_v : i_br_v + 1]
        i_pel_pk = i_pkh_v + int(np.argmax(pv_seg))
        i_tor_pk = i_pkh_v + int(np.argmax(torv_seg))
        t_pel_pk = float(tv[i_pel_pk])
        t_tor_pk = float(tv[i_tor_pk])
        d2_peak_ms = 1000.0 * (t_tor_pk - t_pel_pk)

        if np.isfinite(pel_min_t) and pel_min_t >= t_pel_pk:
            n_pel_min_after_pk += 1
        if np.isfinite(tor_min_t) and tor_min_t >= t_tor_pk:
            n_tor_min_after_pk += 1

        # D3: absolute-velocity onset (>200 deg/s fixed threshold in PKH -> BR)
        pel_t200, pel_above_pkh = find_abs_velo_onset(tv, pv, i_pkh_v, i_br_v, D3_VELO_THRESH_DPS)
        tor_t200, tor_above_pkh = find_abs_velo_onset(tv, torv, i_pkh_v, i_br_v, D3_VELO_THRESH_DPS)
        if pel_above_pkh:
            n_pel_above200_pkh += 1
        if tor_above_pkh:
            n_tor_above200_pkh += 1
        d3_abs200_ms = 1000.0 * (tor_t200 - pel_t200) if (np.isfinite(tor_t200) and np.isfinite(pel_t200)) else np.nan

        # Sign-consistency check: d(angle_z)/dt vs velo_z over PKH -> BR
        if len(ta_seg) == len(tv_seg):
            max_grid_ang_vel_diff = max(max_grid_ang_vel_diff, float(np.max(np.abs(ta_seg - tv_seg))))
            dpz_dt = np.gradient(pz_seg, ta_seg)
            dtz_dt = np.gradient(tz_seg, ta_seg)
            pel_deriv_r_by_h[hand].append(pearson_r(dpz_dt, pv_seg))
            tor_deriv_r_by_h[hand].append(pearson_r(dtz_dt, torv_seg))

        per_pitch_rows.append(
            dict(
                session_pitch=pid,
                pelvis_angle_z_min=pel_min_ang,
                pelvis_min_time=pel_min_t,
                torso_angle_z_min=tor_min_ang,
                torso_min_time=tor_min_t,
                pelvis_t10_time=pel_t10,
                torso_t10_time=tor_t10,
                d1_wait_angle_10_ms=d1_10_ms,
                pelvis_t20_time=pel_t20,
                torso_t20_time=tor_t20,
                d1_wait_angle_20_ms=d1_20_ms,
                pelvis_peak_time_recomp=t_pel_pk,
                torso_peak_time_recomp=t_tor_pk,
                d2_wait_peak_ms=d2_peak_ms,
                pelvis_abs200_time=pel_t200,
                torso_abs200_time=tor_t200,
                d3_wait_abs200_ms=d3_abs200_ms,
                w1_pelvis_acc_z_mean=w1_acc_mean,
                # Temporary validation helpers (dropped before saving per_pitch.csv)
                pelvis_fp_chk=float(pz[i_fp_a]),
                torso_fp_chk=float(tz[i_fp_a]),
                torso_min_pkh_fp_chk=float(np.min(tz[i_pkh_a : i_fp_a + 1])),
                pelvis_br_chk=float(pz[i_br_a]),
                torso_br_chk=float(tz[i_br_a]),
                pelvis_pk_val_chk=float(pv[i_pel_pk]),
                torso_pk_val_chk=float(torv[i_tor_pk]),
            )
        )

    feat_df = pd.DataFrame(per_pitch_rows)
    per_pitch = base.merge(feat_df, on="session_pitch", how="inner", validate="one_to_one")

    # ---------------- 4. Alignment, sign, coverage, and cross-checks ----------------
    add_check("align", "event_time_base_vs_angles_s", f"{max_ang_time_diff:.6f}", max_ang_time_diff < 1e-6)
    add_check("align", "event_time_base_vs_velos_s", f"{max_vel_time_diff:.6f}", max_vel_time_diff < 1e-6)
    add_check("align", "event_align_angles_360hz_s", f"{max_event_dt_ang:.6f}", max_event_dt_ang < MARKER_TOL_S)
    add_check("align", "event_align_velos_360hz_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < MARKER_TOL_S)
    add_check(
        "align",
        "angle_vs_velo_time_grid_s",
        f"{max_grid_ang_vel_diff:.6f}",
        max_grid_ang_vel_diff < 1e-6 and len(pel_deriv_r_by_h["R"]) + len(pel_deriv_r_by_h["L"]) == len(per_pitch),
    )
    add_check(
        "window",
        "w1_window_bounds",
        f"oob_w1={oob_w1}, w1_end>BR={n_w1_after_br}",
        oob_w1 == 0 and n_w1_after_br == 0,
    )
    if len(secant_pairs_w1) >= 3:
        sp_w1 = np.asarray(secant_pairs_w1, dtype=float)
        r_acc_sec = pearson_r(sp_w1[:, 0], sp_w1[:, 1])
        add_check("sanity", "pelvis_acc_grad_vs_secant_w1", f"n={len(sp_w1)}, r={r_acc_sec:.5f}", r_acc_sec > 0.98)

    # Check continuous angle_z (no 360-deg wrap discontinuity)
    add_check(
        "sign",
        "angle_z_no_wrap_jump_deg",
        f"max_pel_step={max_pel_step_deg:.2f}, max_tor_step={max_tor_step_deg:.2f}",
        max_pel_step_deg < 30.0 and max_tor_step_deg < 30.0,
    )

    # Verify closed = negative -> open = positive for pelvis_angle_z & torso_angle_z (R and L)
    chk_poi = per_pitch.merge(poi, on="session_pitch", how="left", validate="one_to_one")
    sign_fp_summary: list[str] = []
    for seg_lbl, fs_col, poi_col in (
        ("pelvis_fp", "pelvis_fp_chk", "pelvis_rotation_fp"),
        ("torso_fp", "torso_fp_chk", "torso_rotation_fp"),
    ):
        if poi_col not in chk_poi.columns:
            add_check("sign", f"{seg_lbl}_vs_{poi_col}", "missing POI column", False)
            continue
        r_h = {}
        med_d_h = {}
        for hand in ("R", "L"):
            sh = chk_poi[chk_poi["p_throws"] == hand].dropna(subset=[fs_col, poi_col])
            r_h[hand] = pearson_r(sh[fs_col].to_numpy(dtype=float), sh[poi_col].to_numpy(dtype=float)) if len(sh) >= 3 else np.nan
            med_d_h[hand] = float(np.median(np.abs(sh[fs_col] - sh[poi_col]))) if len(sh) > 0 else np.nan
        ok_fp = (r_h["R"] > 0.999) and (r_h["L"] > 0.999) and (med_d_h["R"] < 0.5) and (med_d_h["L"] < 0.5)
        add_check(
            "sign",
            f"{seg_lbl}_vs_{poi_col}",
            f"R:r={r_h['R']:.5f}(med|d|={med_d_h['R']:.3f}), L:r={r_h['L']:.5f}(med|d|={med_d_h['L']:.3f})",
            ok_fp,
        )
        sign_fp_summary.append(f"{seg_lbl}(R/L={r_h['R']:.4f}/{r_h['L']:.4f})")

    r_tmin_poi = np.nan
    if "torso_rotation_min" in chk_poi.columns:
        st = chk_poi.dropna(subset=["torso_min_pkh_fp_chk", "torso_rotation_min"])
        r_tmin_poi = pearson_r(
            st["torso_min_pkh_fp_chk"].to_numpy(dtype=float),
            st["torso_rotation_min"].to_numpy(dtype=float),
        )
        med_r_tm = float(st.loc[st["p_throws"] == "R", "torso_min_pkh_fp_chk"].median())
        med_l_tm = float(st.loc[st["p_throws"] == "L", "torso_min_pkh_fp_chk"].median())
        add_check(
            "sign",
            "torso_angle_z_closed_neg_vs_poi",
            f"R_med={med_r_tm:+.1f}deg, L_med={med_l_tm:+.1f}deg, vs_POI_min r={r_tmin_poi:.5f}",
            med_r_tm < 0.0 and med_l_tm < 0.0 and r_tmin_poi > 0.90,
        )

    # Check closed (min) -> open (BR) direction & d(angle_z)/dt vs velo_z for R and L
    pel_med_min_r = float(per_pitch.loc[per_pitch["p_throws"] == "R", "pelvis_angle_z_min"].median())
    pel_med_min_l = float(per_pitch.loc[per_pitch["p_throws"] == "L", "pelvis_angle_z_min"].median())
    pel_med_br_r = float(per_pitch.loc[per_pitch["p_throws"] == "R", "pelvis_br_chk"].median())
    pel_med_br_l = float(per_pitch.loc[per_pitch["p_throws"] == "L", "pelvis_br_chk"].median())
    tor_med_min_r = float(per_pitch.loc[per_pitch["p_throws"] == "R", "torso_angle_z_min"].median())
    tor_med_min_l = float(per_pitch.loc[per_pitch["p_throws"] == "L", "torso_angle_z_min"].median())
    tor_med_br_r = float(per_pitch.loc[per_pitch["p_throws"] == "R", "torso_br_chk"].median())
    tor_med_br_l = float(per_pitch.loc[per_pitch["p_throws"] == "L", "torso_br_chk"].median())
    n_pel_open_inc = int((per_pitch["pelvis_br_chk"] - per_pitch["pelvis_angle_z_min"] > 20.0).sum())
    n_tor_open_inc = int((per_pitch["torso_br_chk"] - per_pitch["torso_angle_z_min"] > 20.0).sum())
    add_check(
        "sign",
        "pelvis_angle_z_closed_to_open",
        f"R:{pel_med_min_r:+.1f}->{pel_med_br_r:+.1f}deg, L:{pel_med_min_l:+.1f}->{pel_med_br_l:+.1f}deg, rise>20deg={n_pel_open_inc}/{len(per_pitch)}",
        pel_med_min_r < 0.0 and pel_med_min_l < 0.0 and pel_med_br_r > pel_med_min_r and pel_med_br_l > pel_med_min_l and n_pel_open_inc == len(per_pitch),
    )
    add_check(
        "sign",
        "torso_angle_z_closed_to_open",
        f"R:{tor_med_min_r:+.1f}->{tor_med_br_r:+.1f}deg, L:{tor_med_min_l:+.1f}->{tor_med_br_l:+.1f}deg, rise>20deg={n_tor_open_inc}/{len(per_pitch)}",
        tor_med_min_r < 0.0 and tor_med_min_l < 0.0 and tor_med_br_r > tor_med_min_r and tor_med_br_l > tor_med_min_l and n_tor_open_inc == len(per_pitch),
    )

    pel_dr_r = float(np.nanmedian(pel_deriv_r_by_h["R"])) if pel_deriv_r_by_h["R"] else np.nan
    pel_dr_l = float(np.nanmedian(pel_deriv_r_by_h["L"])) if pel_deriv_r_by_h["L"] else np.nan
    tor_dr_r = float(np.nanmedian(tor_deriv_r_by_h["R"])) if tor_deriv_r_by_h["R"] else np.nan
    tor_dr_l = float(np.nanmedian(tor_deriv_r_by_h["L"])) if tor_deriv_r_by_h["L"] else np.nan
    add_check(
        "sign",
        "d_angle_z_dt_vs_velo_z_pos",
        f"pel_med_r(R/L)={pel_dr_r:.4f}/{pel_dr_l:.4f}, tor_med_r(R/L)={tor_dr_r:.4f}/{tor_dr_l:.4f}",
        pel_dr_r > 0.90 and pel_dr_l > 0.90 and tor_dr_r > 0.90 and tor_dr_l > 0.90,
        "Positive correlation confirms +angle_z and +velo_z share the same closed->open direction",
    )

    # Cross-check D2 recomputed peaks vs base per_pitch (A2_peak_lag_ms) and POI peak velocities
    max_pel_pk_dt = float(np.max(np.abs(per_pitch["pelvis_peak_time_recomp"] - per_pitch["t_pelvis_velo_peak"])))
    max_tor_pk_dt = float(np.max(np.abs(per_pitch["torso_peak_time_recomp"] - per_pitch["t_torso_velo_peak"])))
    max_d2_a2_diff = float(np.max(np.abs(per_pitch["d2_wait_peak_ms"] - per_pitch[A2_COL])))
    add_check(
        "cross_check",
        "d2_matches_base_A2_peak_lag",
        f"max|d_pel_t|={max_pel_pk_dt:.2e}s, max|d_tor_t|={max_tor_pk_dt:.2e}s, max|d_D2-A2|={max_d2_a2_diff:.2e}ms",
        max_pel_pk_dt < 1e-6 and max_tor_pk_dt < 1e-6 and max_d2_a2_diff < 1e-6,
    )

    for seg_lbl, fs_col, poi_col in (
        ("pelvis_velo_pk", "pelvis_pk_val_chk", "max_pelvis_rotational_velo"),
        ("torso_velo_pk", "torso_pk_val_chk", "max_torso_rotational_velo"),
    ):
        if poi_col in chk_poi.columns:
            sv = chk_poi.dropna(subset=[fs_col, poi_col])
            r_v = pearson_r(sv[fs_col].to_numpy(dtype=float), sv[poi_col].to_numpy(dtype=float))
            med_dv = float(np.median(np.abs(sv[fs_col] - sv[poi_col])))
            add_check("cross_check", f"{seg_lbl}_vs_{poi_col}", f"r={r_v:.5f}, med|d|={med_dv:.3f}deg/s", r_v > 0.99)

    if "timing_peak_torso_to_peak_pelvis_rot_velo" in chk_poi.columns:
        st_pk = chk_poi.dropna(subset=["d2_wait_peak_ms", "timing_peak_torso_to_peak_pelvis_rot_velo"])
        poi_pk_ms = 1000.0 * st_pk["timing_peak_torso_to_peak_pelvis_rot_velo"].to_numpy(dtype=float)
        d2_ms = st_pk["d2_wait_peak_ms"].to_numpy(dtype=float)
        r_pk_poi = pearson_r(d2_ms, poi_pk_ms)
        med_dpk = float(np.median(np.abs(d2_ms - poi_pk_ms)))
        add_check(
            "cross_check",
            "d2_vs_poi_timing_peak_ms",
            f"r={r_pk_poi:.5f}, med|d|={med_dpk:.3f}ms",
            r_pk_poi > 0.95 and med_dpk < 5.0,
        )

    # Coverage & edge-case diagnostics for D1, D2, D3
    miss_counts = {col: int(per_pitch[col].isna().sum()) for col in DEFINITIONS + [W1_ACC_COL]}
    add_check(
        "coverage",
        "definition_missing_pitches",
        ", ".join(f"{k}={v}" for k, v in miss_counts.items()),
        all(v < len(per_pitch) // 5 for v in miss_counts.values()),
    )
    add_check(
        "diagnostics",
        "d1_min_angle_diagnostics",
        f"pel_min_at_pkh={n_pel_min_at_pkh}, tor_min_at_pkh={n_tor_min_at_pkh}, pel_min>=pk={n_pel_min_after_pk}, tor_min>=pk={n_tor_min_after_pk}",
        n_pel_min_after_pk == 0 and n_tor_min_after_pk == 0,
    )
    add_check(
        "diagnostics",
        "d3_already_above_200dps_at_pkh",
        f"pel={n_pel_above200_pkh}, tor={n_tor_above200_pkh}",
        n_pel_above200_pkh == 0 and n_tor_above200_pkh == 0,
    )

    interp_summary = (
        ", ".join(f"{k}:{f}f/{p}p" for k, (f, p) in sorted(interp_counts.items()))
        if interp_counts
        else "0f/0p"
    )
    add_check("nan_interp", "isolated_nan_interp_or_edge_fill", interp_summary, True)

    # ---------------- 5. Full-sample correlations & split-half (seed=42) ----------------
    corr_rows: list[dict] = []

    # Primary & sensitivity definitions vs all 4 targets
    for metric in DEFINITIONS:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(per_pitch, "full", "definition", target, metric))

    # Reference rows for old A3 vs sep_max, W1 pelvis mean acceleration, pitch speed
    for target in ("sep_max", W1_ACC_COL, SPEED_COL):
        corr_rows.append(eval_paired_corr_row(per_pitch, "full", "reference_A3", target, A3_COL))

    # Split-half (sorted sessions, np.random.default_rng(42)) of each definition vs sep_max
    sessions = np.array(sorted(per_pitch["session"].astype(str).unique()))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    for half_name, sess_arr in split_groups:
        sub_p_half = per_pitch[per_pitch["session"].isin(sess_arr)]
        for metric in DEFINITIONS:
            corr_rows.append(
                eval_paired_corr_row(sub_p_half, half_name, "split_half_sep_max", "sep_max", metric)
            )

    corr_cols_order = [
        "sample",
        "section",
        "definition_group",
        "target",
        "metric",
        "metric_convention",
        "n_pitchers",
        "n_pitches",
        "n_pitchers_ge2",
        "r_between",
        "r_between_lo",
        "r_between_hi",
        "p_between",
        "r_within",
        "r_within_lo",
        "r_within_hi",
    ]
    corr_df = pd.DataFrame(corr_rows, columns=corr_cols_order)

    # ---------------- 6. Build validation_and_summary.csv ----------------
    summary_rows: list[dict] = list(checks)
    for col in DEFINITIONS + [A3_COL, W1_ACC_COL]:
        sub_c = per_pitch.dropna(subset=[col])
        ath_c = sub_c.groupby("session", sort=True)[col].mean()
        q25, q50, q75 = np.percentile(sub_c[col].to_numpy(dtype=float), [25, 50, 75]) if len(sub_c) > 0 else (np.nan, np.nan, np.nan)
        r_med = float(sub_c.loc[sub_c["p_throws"] == "R", col].median()) if (sub_c["p_throws"] == "R").any() else np.nan
        l_med = float(sub_c.loc[sub_c["p_throws"] == "L", col].median()) if (sub_c["p_throws"] == "L").any() else np.nan
        summary_rows.append(
            dict(
                record_type="metric_summary",
                category=DEFINITION_GROUP.get(col, "reference"),
                name=col,
                value=(
                    f"n={len(sub_c)}p/{len(ath_c)}a | "
                    f"pitcher_mean={ath_c.mean():.2f}+/-{ath_c.std():.2f} | "
                    f"med={q50:.2f} [IQR {q25:.2f},{q75:.2f}] | "
                    f"R/L_med={r_med:+.2f}/{l_med:+.2f}"
                ),
                ok=len(sub_c) > 0,
                note=METRIC_CONVENTIONS[col],
            )
        )

    val_summary_df = pd.DataFrame(summary_rows)

    # ---------------- 7. Save outputs (3 CSVs) ----------------
    drop_helper_cols = [
        "pelvis_fp_chk",
        "torso_fp_chk",
        "torso_min_pkh_fp_chk",
        "pelvis_br_chk",
        "torso_br_chk",
        "pelvis_pk_val_chk",
        "torso_pk_val_chk",
    ]
    per_pitch_out = per_pitch.drop(columns=[c for c in drop_helper_cols if c in per_pitch.columns])
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")
    val_summary_df.to_csv(OUT_DIR / "validation_and_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    n_pass = sum(1 for c in checks if c["ok"])
    failed = [c["name"] for c in checks if not c["ok"]]
    miss_labels = (
        ("D1_10", "d1_wait_angle_10_ms"),
        ("D1_20", "d1_wait_angle_20_ms"),
        ("D2", "d2_wait_peak_ms"),
        ("D3", "d3_wait_abs200_ms"),
        ("W1", W1_ACC_COL),
    )
    miss_str = " ".join(f"{lbl}={miss_counts[col]}" for lbl, col in miss_labels)
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)}p/{n_pitchers_base}a ({n_r_sess}R/{n_l_sess}L) | "
        f"miss=[{miss_str}] | interp=[{interp_summary}]"
    )
    print(
        f"SignVerify: {', '.join(sign_fp_summary)} | "
        f"pel_min->BR R({pel_med_min_r:+.1f}->{pel_med_br_r:+.1f}) L({pel_med_min_l:+.1f}->{pel_med_br_l:+.1f}) | "
        f"tor_min->BR R({tor_med_min_r:+.1f}->{tor_med_br_r:+.1f}) L({tor_med_min_l:+.1f}->{tor_med_br_l:+.1f}) | "
        f"dAng/dt~vel med_r pel({pel_dr_r:.3f}/{pel_dr_l:.3f}) tor({tor_dr_r:.3f}/{tor_dr_l:.3f}) | "
        f"D2-A2 max|d|={max_d2_a2_diff:.2e}ms"
    )

    print("FullSample (n | sep_max btw [CI] / win | A3 btw/win | W1_acc btw/win | speed btw/win):")
    for metric in DEFINITIONS:
        r_sep = corr_df[(corr_df["section"] == "definition") & (corr_df["metric"] == metric) & (corr_df["target"] == "sep_max")].iloc[0]
        r_a3 = corr_df[(corr_df["section"] == "definition") & (corr_df["metric"] == metric) & (corr_df["target"] == A3_COL)].iloc[0]
        r_w1 = corr_df[(corr_df["section"] == "definition") & (corr_df["metric"] == metric) & (corr_df["target"] == W1_ACC_COL)].iloc[0]
        r_sp = corr_df[(corr_df["section"] == "definition") & (corr_df["metric"] == metric) & (corr_df["target"] == SPEED_COL)].iloc[0]
        print(
            f"  {metric:22s} | {int(r_sep['n_pitches']):3d}p/{int(r_sep['n_pitchers']):3d}a | "
            f"sep {fmt_ci(r_sep['r_between'], r_sep['r_between_lo'], r_sep['r_between_hi'])}/{fmt_val(r_sep['r_within'])} | "
            f"A3 {fmt_val(r_a3['r_between'])}/{fmt_val(r_a3['r_within'])} | "
            f"W1acc {fmt_val(r_w1['r_between'])}/{fmt_val(r_w1['r_within'])} | "
            f"spd {fmt_val(r_sp['r_between'])}/{fmt_val(r_sp['r_within'])}"
        )

    ref_sep = corr_df[(corr_df["section"] == "reference_A3") & (corr_df["target"] == "sep_max")].iloc[0]
    ref_w1 = corr_df[(corr_df["section"] == "reference_A3") & (corr_df["target"] == W1_ACC_COL)].iloc[0]
    ref_sp = corr_df[(corr_df["section"] == "reference_A3") & (corr_df["target"] == SPEED_COL)].iloc[0]
    print(
        f"  {'[ref] A3_old':22s} | {int(ref_sep['n_pitches']):3d}p/{int(ref_sep['n_pitchers']):3d}a | "
        f"sep {fmt_ci(ref_sep['r_between'], ref_sep['r_between_lo'], ref_sep['r_between_hi'])}/{fmt_val(ref_sep['r_within'])} | "
        f"A3  +1.000/ +1.000 | "
        f"W1acc {fmt_val(ref_w1['r_between'])}/{fmt_val(ref_w1['r_within'])} | "
        f"spd {fmt_val(ref_sp['r_between'])}/{fmt_val(ref_sp['r_within'])}"
    )

    print(f"SplitHalf(seed={SPLIT_SEED}, each definition vs sep_max):")
    for metric in DEFINITIONS:
        sh = corr_df[(corr_df["section"] == "split_half_sep_max") & (corr_df["metric"] == metric)]
        h1 = sh[sh["sample"] == "half_1"].iloc[0]
        h2 = sh[sh["sample"] == "half_2"].iloc[0]
        print(
            f"  {metric:22s} | "
            f"H1({int(h1['n_pitches'])}p/{int(h1['n_pitchers'])}a) btw={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} win={fmt_val(h1['r_within'])} | "
            f"H2({int(h2['n_pitches'])}p/{int(h2['n_pitchers'])}a) btw={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])} win={fmt_val(h2['r_within'])}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
