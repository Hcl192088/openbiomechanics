"""Analyze pre-FP biomechanical correlates of a longer torso wait (A3) using FIXED-LENGTH windows.

Motivation:
  In `analyze_torso_wait_sources.py`, window candidates were averaged/differenced over
  `[pelvis_onset_time, torso_onset_time]`, whose duration IS the outcome (`A3_onset_lag_pct_pel_br`),
  inducing window-length artifacts (e.g., `glove_sh_ha_chg` r=+0.92, `pelvis_acc_z_mean` r=-0.83).
  This script redoes the same 12 pre-stated candidates on two FIXED-LENGTH windows independent
  of `torso_onset_time`, expressing change quantities as RATES (change / window length) and
  means over each fixed window, plus `pelvis_velo_z` at `pelvis_onset_time + 50 ms`:
    - W1 = [pelvis_onset_time, pelvis_onset_time + 50 ms]  (50 ms; 18 frames @360Hz, 54 @1080Hz)
    - W2 = [fp_poi_time - 150 ms, fp_poi_time - 50 ms]     (100 ms; 36 frames @360Hz, 108 @1080Hz)

Reuses EXACTLY from `analyze_torso_wait_sources.py` & `analyze_torso_wait_vs_early_landing.py`:
  - Per-pitch base loading (`torso_wait_vs_early_landing_outputs/per_pitch.csv`), `metadata.csv`,
    `poi_metrics.csv`, and full-signal tables (`force_plate.csv` @1,080 Hz native time grid;
    `joint_velos.csv`, `joint_angles.csv`, `forces_moments.csv`, `energy_flow.csv` @360 Hz)
  - Sign validations: rear GRF vs POI (R/L), fixed rear hip moment STP signs by handedness
    (R=(-1, 1, -1), L=(-1, 1, 1), jsign=+1; validated without refitting), torso_angle_z &
    glove_shoulder_angle_x vs POI
  - NaN handling (`interpolate_isolated_single_nans`) and stats helpers (`eval_corr_row`,
    pitcher bootstrap N=2000, seed=0)

Outcomes & analyses:
  - Targets: `A3_onset_lag_pct_pel_br` and `sep_max` (between = pitcher means on paired valid
    pitches; within = pitcher-centred; pitcher bootstrap N=2000, seed=0).
  - Duration artifact check: `r(candidate, A1_onset_lag_ms)` where
    `A1_onset_lag_ms = 1000 * (torso_onset_time - pelvis_onset_time)`.
  - Split-half: sorted sessions shuffled with `np.random.default_rng(41)` for top 2 candidates
    by full-sample `|r_between|` with `A3_onset_lag_pct_pel_br`, per window (W1 and W2).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/torso_wait_sources_fixed_outputs/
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

from analyze_torso_onset_delay import pearson_r
from analyze_torso_wait_sources import (
    G_ACC,
    TOE_OFF_BW_FRAC,
    TOE_OFF_SENS_BW_FRAC,
    WAIT_PER_PITCH_PATH,
    read_header,
)
from analyze_torso_wait_vs_early_landing import (
    A1_COL,
    A3_COL,
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    eval_corr_row,
    fmt_ci,
    fmt_val,
    interpolate_isolated_single_nans,
    near,
    require_cols,
)

OUT_DIR = HERE / "torso_wait_sources_fixed_outputs"
SPLIT_SEED = 41

W1_DUR_S = 0.050
W2_START_REL_FP_S = -0.150
W2_END_REL_FP_S = -0.050
FP_TOL_S = 0.0015
MARKER_TOL_S = 1.0 / 360.0

# Fixed pelvis-aligned rear hip moment STP signs validated in `analyze_torso_wait_sources.py`
# (do NOT refit; validate directly against `energy_flow.csv` STP = seg_pwr - jsign * JFP).
FIXED_REAR_HIP_SIGNS: dict[str, np.ndarray] = {
    "R": np.array([-1.0, 1.0, -1.0], dtype=float),
    "L": np.array([-1.0, 1.0, 1.0], dtype=float),
}
FIXED_REAR_HIP_JSIGN: float = 1.0

TARGETS: list[str] = [
    A3_COL,
    "sep_max",
]

# (metric_name, window, candidate_group)
CANDIDATE_SPECS: list[tuple[str, str, str]] = [
    # W1 = [pelvis_onset, pelvis_onset + 50 ms] (12 candidates + pelvis_velo_z at pelvis_onset + 50 ms)
    ("w1_rear_grf_ap_bw", "W1", "1_rear_grf"),
    ("w1_rear_grf_ml_bw", "W1", "1_rear_grf"),
    ("w1_rear_grf_v_bw", "W1", "1_rear_grf"),
    ("w1_rear_toe_off_rel_pel_ms", "W1", "1_rear_grf"),
    ("w1_rear_hip_mom_x", "W1", "2_rear_hip_moment"),
    ("w1_rear_hip_mom_y", "W1", "2_rear_hip_moment"),
    ("w1_rear_hip_mom_z", "W1", "2_rear_hip_moment"),
    ("w1_pelvis_acc_z_mean", "W1", "3_pelvis_drive"),
    ("w1_pelvis_velo_z_mean", "W1", "3_pelvis_drive"),
    ("w1_pelvis_velo_z_at_pel50", "W1", "3_pelvis_drive"),
    ("w1_torso_min", "W1", "4_torso_counter_rot"),
    ("w1_torso_at_pelvis_onset", "W1", "4_torso_counter_rot"),
    ("w1_glove_sh_ha_rate", "W1", "5_glove_arm"),
    # W2 = [fp_poi_time - 150 ms, fp_poi_time - 50 ms] (12 candidates)
    ("w2_rear_grf_ap_bw", "W2", "1_rear_grf"),
    ("w2_rear_grf_ml_bw", "W2", "1_rear_grf"),
    ("w2_rear_grf_v_bw", "W2", "1_rear_grf"),
    ("w2_rear_toe_off_rel_fp_ms", "W2", "1_rear_grf"),
    ("w2_rear_hip_mom_x", "W2", "2_rear_hip_moment"),
    ("w2_rear_hip_mom_y", "W2", "2_rear_hip_moment"),
    ("w2_rear_hip_mom_z", "W2", "2_rear_hip_moment"),
    ("w2_pelvis_acc_z_mean", "W2", "3_pelvis_drive"),
    ("w2_pelvis_velo_z_mean", "W2", "3_pelvis_drive"),
    ("w2_torso_min", "W2", "4_torso_counter_rot"),
    ("w2_torso_at_start", "W2", "4_torso_counter_rot"),
    ("w2_glove_sh_ha_rate", "W2", "5_glove_arm"),
]
ALL_CANDIDATES: list[str] = [c for c, _, _ in CANDIDATE_SPECS]
CANDIDATE_WINDOW: dict[str, str] = {c: w for c, w, _ in CANDIDATE_SPECS}
CANDIDATE_GROUP: dict[str, str] = {c: g for c, _, g in CANDIDATE_SPECS}

METRIC_CONVENTIONS: dict[str, str] = {
    A1_COL: "Torso Onset minus Pelvis Onset Duration (ms; + = torso starts after pelvis; FP-free)",
    A3_COL: "(Torso Onset - Pelvis Onset) as % of Pelvis Onset->BR (%; + = longer torso wait; FP-free)",
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    # W1 = [pelvis_onset, pelvis_onset + 50 ms]
    "w1_rear_grf_ap_bw": (
        "W1 [PelOn, +50ms] Mean Rear Force X / BW: Push-Off Anterior Toward Home (+)/Posterior (-) (BW, 1080 Hz)"
    ),
    "w1_rear_grf_ml_bw": (
        "W1 [PelOn, +50ms] Mean Rear Force Y / BW: Lateral (+)/Medial (-) Push-Off (BW, 1080 Hz; checked vs POI)"
    ),
    "w1_rear_grf_v_bw": (
        "W1 [PelOn, +50ms] Mean Rear Force Z / BW: Superior/Vertical (+) (BW, 1080 Hz)"
    ),
    "w1_rear_toe_off_rel_pel_ms": (
        "W1 Rear-Foot Toe-Off (<5% BW after PKH->BR Peak rear_force_z) minus Pelvis Onset (ms; + = toe-off after pelvis onset)"
    ),
    "w1_rear_hip_mom_x": (
        "W1 [PelOn, +50ms] Mean Pelvis-Aligned Rear Hip Moment X (s_x * rear_hip_pelvis_moment_x) "
        "(Nm; + = anterior pelvic tilt dir, fixed STP signs)"
    ),
    "w1_rear_hip_mom_y": (
        "W1 [PelOn, +50ms] Mean Pelvis-Aligned Rear Hip Moment Y (s_y * rear_hip_pelvis_moment_y) "
        "(Nm; + = throwing-side hip hike dir, fixed STP signs)"
    ),
    "w1_rear_hip_mom_z": (
        "W1 [PelOn, +50ms] Mean Pelvis-Aligned Rear Hip Moment Z (s_z * rear_hip_pelvis_moment_z) "
        "(Nm; + = pelvis axial rotation torque toward home plate, fixed R/L STP signs)"
    ),
    "w1_pelvis_acc_z_mean": (
        "W1 [PelOn, +50ms] Mean d(pelvis_velo_z)/dt: Pelvis Axial Angular Acceleration Toward Home (+) (deg/s^2)"
    ),
    "w1_pelvis_velo_z_mean": (
        "W1 [PelOn, +50ms] Mean Pelvis Velo Z: Axial Rotation Velocity Toward (+)/Away (-) from Home Plate (deg/s)"
    ),
    "w1_pelvis_velo_z_at_pel50": (
        "W1 Pelvis Velo Z at Pelvis Onset + 50 ms: Axial Rotation Velocity Toward (+)/Away (-) from Home Plate (deg/s)"
    ),
    "w1_torso_min": (
        "W1 Min Torso Angle Z in [PKH, PelOn+50ms]: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "w1_torso_at_pelvis_onset": (
        "W1 Torso Angle Z at Pelvis Onset: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "w1_glove_sh_ha_rate": (
        "W1 [PelOn, +50ms] Rate of Glove Shoulder Angle X ((end - start) / dt): "
        "Horizontal Ab (+)/Adduction (-) Rate (deg/s; sign verified vs POI)"
    ),
    # W2 = [fp_poi_time - 150 ms, fp_poi_time - 50 ms]
    "w2_rear_grf_ap_bw": (
        "W2 [FP-150ms, FP-50ms] Mean Rear Force X / BW: Push-Off Anterior Toward Home (+)/Posterior (-) (BW, 1080 Hz)"
    ),
    "w2_rear_grf_ml_bw": (
        "W2 [FP-150ms, FP-50ms] Mean Rear Force Y / BW: Lateral (+)/Medial (-) Push-Off (BW, 1080 Hz; checked vs POI)"
    ),
    "w2_rear_grf_v_bw": (
        "W2 [FP-150ms, FP-50ms] Mean Rear Force Z / BW: Superior/Vertical (+) (BW, 1080 Hz)"
    ),
    "w2_rear_toe_off_rel_fp_ms": (
        "W2 Rear-Foot Toe-Off (<5% BW after PKH->BR Peak rear_force_z) minus FP (fp_poi_time) (ms; + = toe-off after FP)"
    ),
    "w2_rear_hip_mom_x": (
        "W2 [FP-150ms, FP-50ms] Mean Pelvis-Aligned Rear Hip Moment X (s_x * rear_hip_pelvis_moment_x) "
        "(Nm; + = anterior pelvic tilt dir, fixed STP signs)"
    ),
    "w2_rear_hip_mom_y": (
        "W2 [FP-150ms, FP-50ms] Mean Pelvis-Aligned Rear Hip Moment Y (s_y * rear_hip_pelvis_moment_y) "
        "(Nm; + = throwing-side hip hike dir, fixed STP signs)"
    ),
    "w2_rear_hip_mom_z": (
        "W2 [FP-150ms, FP-50ms] Mean Pelvis-Aligned Rear Hip Moment Z (s_z * rear_hip_pelvis_moment_z) "
        "(Nm; + = pelvis axial rotation torque toward home plate, fixed R/L STP signs)"
    ),
    "w2_pelvis_acc_z_mean": (
        "W2 [FP-150ms, FP-50ms] Mean d(pelvis_velo_z)/dt: Pelvis Axial Angular Acceleration Toward Home (+) (deg/s^2)"
    ),
    "w2_pelvis_velo_z_mean": (
        "W2 [FP-150ms, FP-50ms] Mean Pelvis Velo Z: Axial Rotation Velocity Toward (+)/Away (-) from Home Plate (deg/s)"
    ),
    "w2_torso_min": (
        "W2 Min Torso Angle Z in [PKH, FP-50ms]: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "w2_torso_at_start": (
        "W2 Torso Angle Z at FP - 150 ms: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "w2_glove_sh_ha_rate": (
        "W2 [FP-150ms, FP-50ms] Rate of Glove Shoulder Angle X ((end - start) / dt): "
        "Horizontal Ab (+)/Adduction (-) Rate (deg/s; sign verified vs POI)"
    ),
}


def validate_fixed_stp_signs(
    m_mat: np.ndarray,
    w_mat: np.ndarray,
    seg_pwr: np.ndarray,
    jfp: np.ndarray,
    s_arr: np.ndarray,
    jsign: float,
) -> tuple[float, float]:
    """Validate fixed per-axis signs s and jsign against Visual3D STP without refitting."""
    target = seg_pwr - jsign * jfp
    pred = (m_mat * w_mat * s_arr).sum(axis=1)
    r_val = pearson_r(target, pred)
    mae_val = float(np.mean(np.abs(target - pred)))
    return r_val, mae_val


def window_indices(
    t: np.ndarray,
    t_start: float,
    t_end: float,
    max_tol_s: float,
) -> tuple[int, int] | None:
    """Return nearest (i_start, i_end) on monotone time grid t if [t_start, t_end] is in bounds."""
    if len(t) < 2 or not (t_start < t_end):
        return None
    if t_start < float(t[0]) - max_tol_s or t_end > float(t[-1]) + max_tol_s:
        return None
    i_s = int(near(t, t_start))
    i_e = int(near(t, t_end))
    if i_e <= i_s or not (t[i_e] > t[i_s]):
        return None
    return i_s, i_e


def eval_paired_corr_row(
    pitch_df: pd.DataFrame,
    sample: str,
    section: str,
    target: str,
    metric: str,
    selection_rank: float = np.nan,
) -> dict:
    """Evaluate between & within correlations on exact paired valid pitches for (metric, target)."""
    sub_p = pitch_df.dropna(subset=[metric, target])
    sub_a = sub_p.groupby("session", sort=True)[[metric, target]].mean()
    win = CANDIDATE_WINDOW.get(metric, "other")
    grp = CANDIDATE_GROUP.get(metric, "other")
    conv = METRIC_CONVENTIONS.get(metric, "")
    if len(sub_a) < 3 or len(sub_p) < 3:
        return dict(
            sample=sample,
            section=section,
            window=win,
            selection_rank=selection_rank,
            target=target,
            metric=metric,
            candidate_group=grp,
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
    row = eval_corr_row(sub_a, sub_p, sample, section, target, metric, selection_rank)
    row["window"] = win
    row["candidate_group"] = grp
    row["metric_convention"] = conv
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    skipped_candidates: dict[str, str] = {}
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
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 41,
    )

    # ---------------- 1. Load reused base per_pitch, metadata, and POI (for sign checks) ----------------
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
        A1_COL,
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
    add_check("base", "pitcher_single_handedness", int((hand_per_sess == 1).sum()), bool((hand_per_sess == 1).all()))
    sess_hand = base.groupby("session")["p_throws"].first()
    n_r_sess = int((sess_hand == "R").sum())
    n_l_sess = int((sess_hand == "L").sum())
    add_check("base", "n_pitchers_total_R_L", f"{n_pitchers_base} ({n_r_sess}R/{n_l_sess}L)", n_pitchers_base == 100 and n_l_sess == 22)

    max_a1_diff = float(
        np.max(np.abs(base[A1_COL] - 1000.0 * (base["torso_onset_time"] - base["pelvis_onset_time"])))
    )
    add_check("base", "a1_matches_onset_duration_ms", f"{max_a1_diff:.6f}", max_a1_diff < 1e-6)

    meta_path = DATA_DIR / "metadata.csv"
    meta_cols = ["session_pitch", "session", "session_mass_kg"]
    meta = pd.read_csv(
        meta_path,
        usecols=lambda c: c in meta_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(meta, meta_cols, str(meta_path))
    add_check("base", "metadata_matches_base", len(meta), set(meta["session_pitch"]) == base_pids)
    if set(meta["session_pitch"]) != base_pids:
        raise SystemExit("STOP: session_pitch mismatch between base per_pitch and metadata.csv")
    base = base.merge(
        meta[["session_pitch", "session_mass_kg"]],
        on="session_pitch",
        how="inner",
        validate="one_to_one",
    )
    add_check("base", "mass_all_finite_pos", bool((base["session_mass_kg"] > 0).all()), bool((base["session_mass_kg"] > 0).all()))

    poi_path = DATA_DIR / "poi" / "poi_metrics.csv"
    poi_header = read_header(poi_path)
    poi_check_cols = [
        "session_pitch",
        "glove_shoulder_horizontal_abduction_fp",
        "rear_grf_x_max",
        "rear_grf_y_max",
        "rear_grf_z_max",
        "torso_rotation_min",
    ]
    poi_avail = [c for c in poi_check_cols if c in poi_header]
    poi = pd.read_csv(poi_path, usecols=poi_avail, dtype={"session_pitch": str})
    add_check("base", "poi_matches_base", len(poi), set(poi["session_pitch"]) == base_pids)

    # Fixed-window placement diagnostics (all independent of torso_onset_time)
    n_w1_after_fp = int((base["pelvis_onset_time"] + W1_DUR_S > base["fp_poi_time"]).sum())
    n_w1_after_br = int((base["pelvis_onset_time"] + W1_DUR_S > base["BR_time"]).sum())
    n_w2_before_pkh = int((base["fp_poi_time"] + W2_START_REL_FP_S < base["pkh_time"]).sum())
    n_neg_lag = int((base["torso_onset_time"] < base["pelvis_onset_time"]).sum())
    add_check(
        "window",
        "fixed_window_diagnostics",
        f"W1_end>FP={n_w1_after_fp}, W1_end>BR={n_w1_after_br}, W2_start<PKH={n_w2_before_pkh}, neg_lag={n_neg_lag}",
        n_w1_after_br == 0,
        "W1=[pel_on, pel_on+50ms], W2=[fp-150ms, fp-50ms]; independent of torso_onset_time",
    )

    # ---------------- 2. Header checks & selective loading of full-signal CSVs ----------------
    fs_dir = DATA_DIR / "full_sig"

    # 2a. force_plate.csv (1,080 Hz)
    fp_path = fs_dir / "force_plate.csv"
    fp_header = read_header(fp_path)
    req_fp_cols = ["session_pitch", "time", "rear_force_x", "rear_force_y", "rear_force_z"]
    missing_fp = [c for c in req_fp_cols if c not in fp_header]
    fp_grp: dict[str, pd.DataFrame] = {}
    fp_has_events = all(c in fp_header for c in ("pkh_time", "fp_poi_time", "BR_time"))
    if missing_fp:
        msg = f"missing columns in force_plate.csv: {missing_fp}"
        print(f"SKIP Group 1 (rear GRF): {msg}")
        add_check("columns", "force_plate_cols", msg, False)
        for c in (
            "w1_rear_grf_ap_bw",
            "w1_rear_grf_ml_bw",
            "w1_rear_grf_v_bw",
            "w1_rear_toe_off_rel_pel_ms",
            "w2_rear_grf_ap_bw",
            "w2_rear_grf_ml_bw",
            "w2_rear_grf_v_bw",
            "w2_rear_toe_off_rel_fp_ms",
        ):
            skipped_candidates[c] = msg
    else:
        fp_use = req_fp_cols + (["pkh_time", "fp_poi_time", "BR_time"] if fp_has_events else [])
        fp_df = pd.read_csv(fp_path, usecols=fp_use, dtype={"session_pitch": str})
        fp_df = fp_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
        fp_grp = {k: g for k, g in fp_df.groupby("session_pitch", sort=False)}
        extra_fp = set(fp_grp.keys()) - base_pids
        add_check(
            "columns",
            "force_plate_coverage",
            f"{len(fp_grp)}/{len(base_pids)} pitches (missing={len(base_pids - set(fp_grp.keys()))}, extra={len(extra_fp)})",
            len(extra_fp) == 0 and len(fp_grp) > 0,
        )

    # 2b. joint_velos.csv (360 Hz)
    vel_path = fs_dir / "joint_velos.csv"
    vel_header = read_header(vel_path)
    req_vel_cols = ["session_pitch", "time", "pelvis_velo_z", "pkh_time", "fp_poi_time", "BR_time"]
    missing_vel = [c for c in req_vel_cols if c not in vel_header]
    vel_has_xyz = all(f"pelvis_velo_{a}" in vel_header for a in "xyz")
    vel_grp: dict[str, pd.DataFrame] = {}
    vel_df: pd.DataFrame | None = None
    if missing_vel:
        msg = f"missing columns in joint_velos.csv: {missing_vel}"
        print(f"SKIP Group 3 (pelvis drive): {msg}")
        add_check("columns", "joint_velos_cols", msg, False)
        for c in (
            "w1_pelvis_acc_z_mean",
            "w1_pelvis_velo_z_mean",
            "w1_pelvis_velo_z_at_pel50",
            "w2_pelvis_acc_z_mean",
            "w2_pelvis_velo_z_mean",
        ):
            skipped_candidates[c] = msg
    else:
        vel_use = list(
            dict.fromkeys(
                req_vel_cols + ([f"pelvis_velo_{a}" for a in "xyz"] if vel_has_xyz else [])
            )
        )
        vel_df = pd.read_csv(vel_path, usecols=vel_use, dtype={"session_pitch": str})
        vel_df = vel_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
        vel_grp = {k: g for k, g in vel_df.groupby("session_pitch", sort=False)}
        add_check("columns", "joint_velos_matches_base", len(vel_grp), set(vel_grp.keys()) == base_pids)
        if set(vel_grp.keys()) != base_pids:
            raise SystemExit("STOP: session_pitch mismatch between base per_pitch and joint_velos.csv")

    # 2c. joint_angles.csv (360 Hz)
    ang_path = fs_dir / "joint_angles.csv"
    ang_header = read_header(ang_path)
    ang_base_cols = ["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time"]
    missing_ang_base = [c for c in ang_base_cols if c not in ang_header]
    has_torso_z = ("torso_angle_z" in ang_header) and not missing_ang_base
    has_glove_x = ("glove_shoulder_angle_x" in ang_header) and not missing_ang_base
    if not has_torso_z:
        msg = f"missing torso_angle_z or key cols in joint_angles.csv (missing_base={missing_ang_base})"
        print(f"SKIP Group 4 (torso counter-rot): {msg}")
        add_check("columns", "joint_angles_torso_z", msg, False)
        for c in ("w1_torso_min", "w1_torso_at_pelvis_onset", "w2_torso_min", "w2_torso_at_start"):
            skipped_candidates[c] = msg
    if not has_glove_x:
        msg = f"missing glove_shoulder_angle_x or key cols in joint_angles.csv (missing_base={missing_ang_base})"
        print(f"SKIP Group 5 (glove arm): {msg}")
        add_check("columns", "joint_angles_glove_x", msg, False)
        for c in ("w1_glove_sh_ha_rate", "w2_glove_sh_ha_rate"):
            skipped_candidates[c] = msg

    ang_grp: dict[str, pd.DataFrame] = {}
    if has_torso_z or has_glove_x:
        ang_use = list(ang_base_cols)
        if has_torso_z:
            ang_use.append("torso_angle_z")
        if has_glove_x:
            ang_use.append("glove_shoulder_angle_x")
        ang_df = pd.read_csv(ang_path, usecols=ang_use, dtype={"session_pitch": str})
        ang_df = ang_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
        ang_grp = {k: g for k, g in ang_df.groupby("session_pitch", sort=False)}
        add_check("columns", "joint_angles_matches_base", len(ang_grp), set(ang_grp.keys()) == base_pids)
        if set(ang_grp.keys()) != base_pids:
            raise SystemExit("STOP: session_pitch mismatch between base per_pitch and joint_angles.csv")

    # 2d. forces_moments.csv + energy_flow.csv (360 Hz; validate FIXED R/L signs without refitting)
    fm_path = fs_dir / "forces_moments.csv"
    ef_path = fs_dir / "energy_flow.csv"
    fm_header = read_header(fm_path)
    ef_header = read_header(ef_path)
    req_mom_cols = [
        "rear_hip_pelvis_moment_x",
        "rear_hip_pelvis_moment_y",
        "rear_hip_pelvis_moment_z",
    ]
    req_ef_cols = [
        "session_pitch",
        "time",
        "pelvis_rearhip_seg_pwr",
        "rear_hip_energy_transfer_jfp",
    ]
    missing_fm = [c for c in ["session_pitch", "time"] + req_mom_cols if c not in fm_header]
    missing_ef = [c for c in req_ef_cols if c not in ef_header]

    fm_grp: dict[str, pd.DataFrame] = {}
    fm_has_events = all(c in fm_header for c in ("pkh_time", "fp_poi_time", "BR_time"))
    rear_hip_stp_r: dict[str, float] = {}
    mom_enabled = False
    mom_cands = (
        "w1_rear_hip_mom_x",
        "w1_rear_hip_mom_y",
        "w1_rear_hip_mom_z",
        "w2_rear_hip_mom_x",
        "w2_rear_hip_mom_y",
        "w2_rear_hip_mom_z",
    )

    if missing_fm:
        avail_rh = [c for c in fm_header if "rear_hip" in c.lower() and "moment" in c.lower()]
        msg = f"missing columns in forces_moments.csv: {missing_fm} (found rear_hip*moment: {avail_rh})"
        print(f"SKIP Group 2 (rear hip moments): {msg}")
        add_check("columns", "forces_moments_rear_hip_cols", msg, False)
        for c in mom_cands:
            skipped_candidates[c] = msg
    elif missing_ef or not vel_has_xyz or vel_df is None:
        msg = f"cannot validate handedness signs (missing energy_flow={missing_ef}, vel_xyz={vel_has_xyz})"
        print(f"SKIP Group 2 (rear hip moments): {msg}")
        add_check("columns", "rear_hip_stp_sign_inputs", msg, False)
        for c in mom_cands:
            skipped_candidates[c] = msg
    else:
        fm_use = ["session_pitch", "time"] + req_mom_cols + (
            ["pkh_time", "fp_poi_time", "BR_time"] if fm_has_events else []
        )
        fm_df = pd.read_csv(fm_path, usecols=fm_use, dtype={"session_pitch": str})
        fm_df = fm_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
        ef_df = pd.read_csv(ef_path, usecols=req_ef_cols, dtype={"session_pitch": str})
        ef_df = ef_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)

        # Validate FIXED per-handedness signs against official Visual3D STP (no refitting)
        stp_m = (
            ef_df.merge(
                fm_df[["session_pitch", "time"] + req_mom_cols],
                on=["session_pitch", "time"],
                validate="one_to_one",
            )
            .merge(
                vel_df[["session_pitch", "time", "pelvis_velo_x", "pelvis_velo_y", "pelvis_velo_z"]],
                on=["session_pitch", "time"],
                validate="one_to_one",
            )
            .merge(
                base[["session_pitch", "p_throws", "pkh_time", "BR_time"]],
                on="session_pitch",
                validate="many_to_one",
            )
        )
        add_check("moments", "stp_merge_lossless", f"{len(stp_m)}/{len(ef_df)}", len(stp_m) == len(ef_df))
        stp_w = stp_m[(stp_m["time"] >= stp_m["pkh_time"]) & (stp_m["time"] <= stp_m["BR_time"])].dropna(
            subset=req_mom_cols
            + ["pelvis_velo_x", "pelvis_velo_y", "pelvis_velo_z", "pelvis_rearhip_seg_pwr", "rear_hip_energy_transfer_jfp"]
        )
        stp_ok = len(stp_w) > 0
        if stp_ok:
            m_all = stp_w[req_mom_cols].to_numpy(dtype=float)
            w_all = np.radians(stp_w[["pelvis_velo_x", "pelvis_velo_y", "pelvis_velo_z"]].to_numpy(dtype=float))
            sp_all = stp_w["pelvis_rearhip_seg_pwr"].to_numpy(dtype=float)
            jfp_all = stp_w["rear_hip_energy_transfer_jfp"].to_numpy(dtype=float)
            for hand in ("R", "L"):
                hm = (stp_w["p_throws"] == hand).to_numpy()
                if hm.sum() < 50:
                    stp_ok = False
                    break
                s_arr = FIXED_REAR_HIP_SIGNS[hand]
                r_val, mae_val = validate_fixed_stp_signs(
                    m_all[hm], w_all[hm], sp_all[hm], jfp_all[hm], s_arr, FIXED_REAR_HIP_JSIGN
                )
                rear_hip_stp_r[hand] = r_val
                add_check(
                    "moments",
                    f"rear_hip_stp_sign_fixed_{hand}",
                    f"s={tuple(int(x) for x in s_arr)}, jsign={int(FIXED_REAR_HIP_JSIGN)}, r={r_val:.5f}, mae={mae_val:.3f}W",
                    r_val >= 0.95,
                    "Fixed pelvis-aligned sign vector s from analyze_torso_wait_sources.py validated without refitting",
                )
                if r_val < 0.95:
                    stp_ok = False
        if not stp_ok:
            msg = f"fixed STP sign validation failed (r={rear_hip_stp_r})"
            print(f"SKIP Group 2 (rear hip moments): {msg}")
            for c in mom_cands:
                skipped_candidates[c] = msg
        else:
            fm_grp = {k: g for k, g in fm_df.groupby("session_pitch", sort=False)}
            mom_enabled = True

    # ---------------- 3. Per-pitch extraction ----------------
    per_pitch_rows: list[dict] = []
    max_event_dt_fp = 0.0
    max_event_dt_vel = 0.0
    max_event_dt_ang = 0.0
    max_event_dt_mom = 0.0
    max_fp_time_diff = 0.0
    max_vel_time_diff = 0.0
    max_ang_time_diff = 0.0
    max_mom_time_diff = 0.0
    n_fp_monotone_ok = 0
    n_fp_total = 0
    n_toe_off_valid = 0
    n_toe_off_pre_fp = 0
    n_toe_off_missing_by_br = 0
    n_mom_pre_fp_pitches = 0
    n_mom_all_nan_pitches = 0
    oob_counts: dict[str, int] = {
        "fp_w1": 0,
        "fp_w2": 0,
        "mom_w1": 0,
        "mom_w2": 0,
        "vel_w1": 0,
        "vel_w2": 0,
        "ang_w1": 0,
        "ang_w2": 0,
    }
    secant_pairs_w1: list[tuple[float, float]] = []
    secant_pairs_w2: list[tuple[float, float]] = []

    for rec in base.itertuples(index=False):
        pid = rec.session_pitch
        hand = rec.p_throws
        pkh = float(rec.pkh_time)
        fp = float(rec.fp_poi_time)
        br = float(rec.BR_time)
        pel_on = float(rec.pelvis_onset_time)
        tor_on = float(rec.torso_onset_time)
        mass_kg = float(rec.session_mass_kg)
        bw = mass_kg * G_ACC

        if np.isnan([pkh, fp, br, pel_on, tor_on, bw]).any() or not (pkh < fp < br):
            raise SystemExit(f"STOP: invalid event/onset/mass values for {pid}")
        if not (pkh < pel_on <= br and pkh < tor_on <= br):
            raise SystemExit(f"STOP: onset outside (PKH, BR] for {pid}: pel={pel_on}, tor={tor_on}")

        t_w1_s = pel_on
        t_w1_e = pel_on + W1_DUR_S
        t_w2_s = fp + W2_START_REL_FP_S
        t_w2_e = fp + W2_END_REL_FP_S

        row: dict = {
            "session_pitch": pid,
            "w1_end_after_fp": bool(t_w1_e > fp),
            "w2_start_before_pkh": bool(t_w2_s < pkh),
            "has_force_plate": False,
            "has_rear_hip_moment_pre_fp": False,
            "t_rear_toe_off": np.nan,
            "t_rear_toe_off_10bw": np.nan,
            "rear_fx_max_fs": np.nan,
            "rear_fy_max_fs": np.nan,
            "rear_fy_neg_max_fs": np.nan,
            "rear_fz_max_fs": np.nan,
            "torso_min_pkh_fp_chk": np.nan,
            "glove_sh_ha_fp_chk": np.nan,
        }
        for cand in ALL_CANDIDATES:
            row[cand] = np.nan

        # --- Group 1: Rear-foot GRF (1,080 Hz native time grid) ---
        if pid in fp_grp:
            gf = fp_grp[pid]
            n_fp_total += 1
            row["has_force_plate"] = True
            if fp_has_events:
                for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                    max_fp_time_diff = max(max_fp_time_diff, abs(float(gf[col_name].iloc[0]) - ref_val))
            tf = gf["time"].to_numpy(dtype=float)
            if len(tf) >= 2 and bool(np.all(np.diff(tf) > 0.0)):
                n_fp_monotone_ok += 1
            i_pkh_f = int(near(tf, pkh))
            i_fp_f = int(near(tf, fp))
            i_br_f = int(near(tf, br))
            w1_f = window_indices(tf, t_w1_s, t_w1_e, FP_TOL_S)
            w2_f = window_indices(tf, t_w2_s, t_w2_e, FP_TOL_S)
            if w1_f is None:
                oob_counts["fp_w1"] += 1
            if w2_f is None:
                oob_counts["fp_w2"] += 1
            max_event_dt_fp = max(
                max_event_dt_fp,
                float(abs(tf[i_pkh_f] - pkh)),
                float(abs(tf[i_fp_f] - fp)),
                float(abs(tf[i_br_f] - br)),
                float(max(abs(tf[w1_f[0]] - t_w1_s), abs(tf[w1_f[1]] - t_w1_e))) if w1_f else 0.0,
                float(max(abs(tf[w2_f[0]] - t_w2_s), abs(tf[w2_f[1]] - t_w2_e))) if w2_f else 0.0,
            )

            lo_f = min([i_pkh_f] + ([w1_f[0]] if w1_f else []) + ([w2_f[0]] if w2_f else []))
            hi_f = max([i_br_f] + ([w1_f[1]] if w1_f else []) + ([w2_f[1]] if w2_f else []))
            rx = interp_and_count(gf["rear_force_x"].to_numpy(dtype=float), lo_f, hi_f, pid, "rear_force_x")
            ry = interp_and_count(gf["rear_force_y"].to_numpy(dtype=float), lo_f, hi_f, pid, "rear_force_y")
            rz = interp_and_count(gf["rear_force_z"].to_numpy(dtype=float), lo_f, hi_f, pid, "rear_force_z")

            if w1_f is not None:
                i_s, i_e = w1_f
                row["w1_rear_grf_ap_bw"] = float(np.mean(rx[i_s : i_e + 1]) / bw)
                row["w1_rear_grf_ml_bw"] = float(np.mean(ry[i_s : i_e + 1]) / bw)
                row["w1_rear_grf_v_bw"] = float(np.mean(rz[i_s : i_e + 1]) / bw)
            if w2_f is not None:
                i_s, i_e = w2_f
                row["w2_rear_grf_ap_bw"] = float(np.mean(rx[i_s : i_e + 1]) / bw)
                row["w2_rear_grf_ml_bw"] = float(np.mean(ry[i_s : i_e + 1]) / bw)
                row["w2_rear_grf_v_bw"] = float(np.mean(rz[i_s : i_e + 1]) / bw)

            # Rear-foot toe-off: first frame after PKH->BR peak of rear_force_z dropping below 5% BW
            rz_seg = rz[i_pkh_f : i_br_f + 1]
            i_pk_rz = i_pkh_f + int(np.argmax(rz_seg))
            if rz[i_pk_rz] >= 0.20 * bw:
                post_pk = rz[i_pk_rz : i_br_f + 1]
                hits_5 = np.flatnonzero(post_pk < TOE_OFF_BW_FRAC * bw)
                if len(hits_5) > 0:
                    t_to5 = float(tf[i_pk_rz + int(hits_5[0])])
                    row["t_rear_toe_off"] = t_to5
                    row["w1_rear_toe_off_rel_pel_ms"] = 1000.0 * (t_to5 - pel_on)
                    row["w2_rear_toe_off_rel_fp_ms"] = 1000.0 * (t_to5 - fp)
                    n_toe_off_valid += 1
                    if t_to5 <= fp:
                        n_toe_off_pre_fp += 1
                else:
                    n_toe_off_missing_by_br += 1
                hits_10 = np.flatnonzero(post_pk < TOE_OFF_SENS_BW_FRAC * bw)
                if len(hits_10) > 0:
                    row["t_rear_toe_off_10bw"] = float(tf[i_pk_rz + int(hits_10[0])])
            else:
                n_toe_off_missing_by_br += 1

            # Empirical peak sign checks vs POI rear_grf_{x,y,z}_max (full pitch)
            row["rear_fx_max_fs"] = float(np.nanmax(rx))
            row["rear_fy_max_fs"] = float(np.nanmax(ry))
            row["rear_fy_neg_max_fs"] = float(np.nanmax(-ry))
            row["rear_fz_max_fs"] = float(np.nanmax(rz))

        # --- Group 2: Rear hip joint moments (360 Hz, pelvis frame, validated fixed R/L signs) ---
        if mom_enabled and pid in fm_grp:
            gm = fm_grp[pid]
            if fm_has_events:
                for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                    val = float(gm[col_name].iloc[0])
                    if np.isfinite(val):
                        max_mom_time_diff = max(max_mom_time_diff, abs(val - ref_val))
            tm = gm["time"].to_numpy(dtype=float)
            i_pkh_m = int(near(tm, pkh))
            i_fp_m = int(near(tm, fp))
            i_br_m = int(near(tm, br))
            w1_m = window_indices(tm, t_w1_s, t_w1_e, MARKER_TOL_S)
            w2_m = window_indices(tm, t_w2_s, t_w2_e, MARKER_TOL_S)
            if w1_m is None:
                oob_counts["mom_w1"] += 1
            if w2_m is None:
                oob_counts["mom_w2"] += 1
            max_event_dt_mom = max(
                max_event_dt_mom,
                float(abs(tm[i_pkh_m] - pkh)),
                float(max(abs(tm[w1_m[0]] - t_w1_s), abs(tm[w1_m[1]] - t_w1_e))) if w1_m else 0.0,
                float(max(abs(tm[w2_m[0]] - t_w2_s), abs(tm[w2_m[1]] - t_w2_e))) if w2_m else 0.0,
            )

            raw_m_arrs = [gm[c].to_numpy(dtype=float) for c in req_mom_cols]
            any_finite_pkh_br = any(np.isfinite(a[i_pkh_m : i_br_m + 1]).any() for a in raw_m_arrs)
            if not any_finite_pkh_br:
                n_mom_all_nan_pitches += 1
            else:
                has_pre_fp = all(np.isfinite(a[i_pkh_m : i_fp_m + 1]).any() for a in raw_m_arrs)
                row["has_rear_hip_moment_pre_fp"] = has_pre_fp
                if has_pre_fp:
                    n_mom_pre_fp_pitches += 1
                s_hand = FIXED_REAR_HIP_SIGNS[hand]
                for prefix, wb in (("w1", w1_m), ("w2", w2_m)):
                    if wb is None:
                        continue
                    i_s, i_e = wb
                    for ax_idx, (src_col, ax_name) in enumerate(zip(req_mom_cols, ("x", "y", "z"))):
                        arr = raw_m_arrs[ax_idx]
                        if np.isfinite(arr[i_s : i_e + 1]).any():
                            arr_clean = interp_and_count(arr, i_s, i_e, pid, src_col)
                            row[f"{prefix}_rear_hip_mom_{ax_name}"] = float(
                                s_hand[ax_idx] * np.mean(arr_clean[i_s : i_e + 1])
                            )

        # --- Group 3: Pelvis angular acceleration & velocity (360 Hz) ---
        if pid in vel_grp:
            gv = vel_grp[pid]
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                max_vel_time_diff = max(max_vel_time_diff, abs(float(gv[col_name].iloc[0]) - ref_val))
            tv = gv["time"].to_numpy(dtype=float)
            i_pkh_v = int(near(tv, pkh))
            i_br_v = int(near(tv, br))
            w1_v = window_indices(tv, t_w1_s, t_w1_e, MARKER_TOL_S)
            w2_v = window_indices(tv, t_w2_s, t_w2_e, MARKER_TOL_S)
            if w1_v is None:
                oob_counts["vel_w1"] += 1
            if w2_v is None:
                oob_counts["vel_w2"] += 1
            max_event_dt_vel = max(
                max_event_dt_vel,
                float(abs(tv[i_pkh_v] - pkh)),
                float(abs(tv[i_br_v] - br)),
                float(max(abs(tv[w1_v[0]] - t_w1_s), abs(tv[w1_v[1]] - t_w1_e))) if w1_v else 0.0,
                float(max(abs(tv[w2_v[0]] - t_w2_s), abs(tv[w2_v[1]] - t_w2_e))) if w2_v else 0.0,
            )
            if not (i_pkh_v < i_br_v):
                raise SystemExit(f"STOP: joint_velos index ordering failed for {pid}")

            lo_v = min([i_pkh_v] + ([w1_v[0]] if w1_v else []) + ([w2_v[0]] if w2_v else []))
            hi_v = max([i_br_v] + ([w1_v[1]] if w1_v else []) + ([w2_v[1]] if w2_v else []))
            pv = interp_and_count(gv["pelvis_velo_z"].to_numpy(dtype=float), lo_v, hi_v, pid, "pelvis_velo_z")
            pel_acc_seg = np.gradient(pv[lo_v : hi_v + 1], tv[lo_v : hi_v + 1])

            if w1_v is not None:
                i_s, i_e = w1_v
                acc_w1 = float(np.mean(pel_acc_seg[i_s - lo_v : i_e - lo_v + 1]))
                row["w1_pelvis_acc_z_mean"] = acc_w1
                row["w1_pelvis_velo_z_mean"] = float(np.mean(pv[i_s : i_e + 1]))
                row["w1_pelvis_velo_z_at_pel50"] = float(pv[i_e])
                secant_pairs_w1.append((acc_w1, float((pv[i_e] - pv[i_s]) / (tv[i_e] - tv[i_s]))))

            if w2_v is not None:
                i_s, i_e = w2_v
                acc_w2 = float(np.mean(pel_acc_seg[i_s - lo_v : i_e - lo_v + 1]))
                row["w2_pelvis_acc_z_mean"] = acc_w2
                row["w2_pelvis_velo_z_mean"] = float(np.mean(pv[i_s : i_e + 1]))
                secant_pairs_w2.append((acc_w2, float((pv[i_e] - pv[i_s]) / (tv[i_e] - tv[i_s]))))

        # --- Groups 4 & 5: Torso counter-rotation & glove arm (360 Hz) ---
        if pid in ang_grp:
            ga = ang_grp[pid]
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                max_ang_time_diff = max(max_ang_time_diff, abs(float(ga[col_name].iloc[0]) - ref_val))
            ta = ga["time"].to_numpy(dtype=float)
            i_pkh_a = int(near(ta, pkh))
            i_fp_a = int(near(ta, fp))
            i_pel_a = int(near(ta, pel_on))
            i_br_a = int(near(ta, br))
            w1_a = window_indices(ta, t_w1_s, t_w1_e, MARKER_TOL_S)
            w2_a = window_indices(ta, t_w2_s, t_w2_e, MARKER_TOL_S)
            if w1_a is None:
                oob_counts["ang_w1"] += 1
            if w2_a is None:
                oob_counts["ang_w2"] += 1
            max_event_dt_ang = max(
                max_event_dt_ang,
                float(abs(ta[i_pkh_a] - pkh)),
                float(abs(ta[i_fp_a] - fp)),
                float(abs(ta[i_pel_a] - pel_on)),
                float(abs(ta[i_br_a] - br)),
                float(max(abs(ta[w1_a[0]] - t_w1_s), abs(ta[w1_a[1]] - t_w1_e))) if w1_a else 0.0,
                float(max(abs(ta[w2_a[0]] - t_w2_s), abs(ta[w2_a[1]] - t_w2_e))) if w2_a else 0.0,
            )
            if not (i_pkh_a < i_fp_a < i_br_a and i_pkh_a <= i_pel_a <= i_br_a):
                raise SystemExit(f"STOP: joint_angles index ordering failed for {pid}")

            lo_a = min([i_pkh_a] + ([w1_a[0]] if w1_a else []) + ([w2_a[0]] if w2_a else []))
            hi_a = max([i_br_a] + ([w1_a[1]] if w1_a else []) + ([w2_a[1]] if w2_a else []))

            if has_torso_z:
                tz = interp_and_count(ga["torso_angle_z"].to_numpy(dtype=float), lo_a, hi_a, pid, "torso_angle_z")
                row["torso_min_pkh_fp_chk"] = float(np.min(tz[i_pkh_a : i_fp_a + 1]))
                row["w1_torso_at_pelvis_onset"] = float(tz[i_pel_a])
                if w1_a is not None and w1_a[1] >= i_pkh_a:
                    row["w1_torso_min"] = float(np.min(tz[i_pkh_a : w1_a[1] + 1]))
                if w2_a is not None:
                    row["w2_torso_at_start"] = float(tz[w2_a[0]])
                    if w2_a[1] >= i_pkh_a:
                        row["w2_torso_min"] = float(np.min(tz[i_pkh_a : w2_a[1] + 1]))

            if has_glove_x:
                gx = interp_and_count(
                    ga["glove_shoulder_angle_x"].to_numpy(dtype=float),
                    lo_a,
                    hi_a,
                    pid,
                    "glove_shoulder_angle_x",
                )
                row["glove_sh_ha_fp_chk"] = float(gx[i_fp_a])
                if w1_a is not None:
                    i_s, i_e = w1_a
                    row["w1_glove_sh_ha_rate"] = float((gx[i_e] - gx[i_s]) / (ta[i_e] - ta[i_s]))
                if w2_a is not None:
                    i_s, i_e = w2_a
                    row["w2_glove_sh_ha_rate"] = float((gx[i_e] - gx[i_s]) / (ta[i_e] - ta[i_s]))

        per_pitch_rows.append(row)

    feat_df = pd.DataFrame(per_pitch_rows)
    per_pitch = base.merge(feat_df, on="session_pitch", how="inner", validate="one_to_one")

    oob_total = sum(oob_counts.values())
    add_check(
        "window",
        "fixed_window_out_of_bounds",
        ", ".join(f"{k}={v}" for k, v in oob_counts.items()),
        oob_total == 0,
    )

    if mom_enabled:
        add_check(
            "moments",
            "rear_hip_pre_fp_coverage",
            f"pre_fp={n_mom_pre_fp_pitches}/411, all_nan={n_mom_all_nan_pitches}",
            n_mom_pre_fp_pitches >= 10,
        )
        if n_mom_pre_fp_pitches < 10:
            msg = f"rear hip moments not exported pre-FP (pre_fp={n_mom_pre_fp_pitches})"
            print(f"SKIP Group 2 (rear hip moments): {msg}")
            for c in mom_cands:
                skipped_candidates[c] = msg

    # ---------------- 4. Empirical alignment & sign checks ----------------
    r_to_sens_pel = np.nan
    r_to_sens_fp = np.nan
    med_to_diff_ms = np.nan
    if n_fp_total > 0:
        add_check("align", "force_plate_monotone_time", f"{n_fp_monotone_ok}/{n_fp_total}", n_fp_monotone_ok == n_fp_total)
        add_check("align", "event_align_fp_1080hz_s", f"{max_event_dt_fp:.6f}", max_event_dt_fp < FP_TOL_S)
        if fp_has_events:
            add_check("align", "event_time_base_vs_fp_s", f"{max_fp_time_diff:.6f}", max_fp_time_diff < 1e-6)
        add_check(
            "toe_off",
            "rear_toe_off_5bw_coverage",
            f"valid={n_toe_off_valid}/{n_fp_total}, preFP={n_toe_off_pre_fp}, missing_by_br={n_toe_off_missing_by_br}",
            n_toe_off_valid > 0,
        )
        sub_to = per_pitch.dropna(subset=["t_rear_toe_off", "t_rear_toe_off_10bw"])
        if len(sub_to) >= 3:
            r_to_sens_pel = pearson_r(
                (sub_to["t_rear_toe_off"] - sub_to["pelvis_onset_time"]).to_numpy(dtype=float),
                (sub_to["t_rear_toe_off_10bw"] - sub_to["pelvis_onset_time"]).to_numpy(dtype=float),
            )
            r_to_sens_fp = pearson_r(
                (sub_to["t_rear_toe_off"] - sub_to["fp_poi_time"]).to_numpy(dtype=float),
                (sub_to["t_rear_toe_off_10bw"] - sub_to["fp_poi_time"]).to_numpy(dtype=float),
            )
            med_to_diff_ms = float(np.median(1000.0 * (sub_to["t_rear_toe_off"] - sub_to["t_rear_toe_off_10bw"])))
        add_check(
            "toe_off",
            "toe_off_5bw_vs_10bw_sens",
            f"n={len(sub_to)}, r_pel={r_to_sens_pel:.4f}, r_fp={r_to_sens_fp:.4f}, med(5%-10%)={med_to_diff_ms:+.1f}ms",
            np.isfinite(r_to_sens_pel) and np.isfinite(r_to_sens_fp) and r_to_sens_pel > 0.90 and r_to_sens_fp > 0.90,
        )

    if vel_grp:
        add_check("align", "event_time_base_vs_velos_s", f"{max_vel_time_diff:.6f}", max_vel_time_diff < 1e-6)
        add_check("align", "event_align_velos_360hz_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < MARKER_TOL_S)
        for tag, pairs in (("w1", secant_pairs_w1), ("w2", secant_pairs_w2)):
            if len(pairs) >= 3:
                sp_a = np.asarray(pairs, dtype=float)
                r_acc_sec = pearson_r(sp_a[:, 0], sp_a[:, 1])
                add_check("sanity", f"pelvis_acc_grad_vs_secant_{tag}", f"n={len(sp_a)}, r={r_acc_sec:.5f}", r_acc_sec > 0.98)

    if ang_grp:
        add_check("align", "event_time_base_vs_angles_s", f"{max_ang_time_diff:.6f}", max_ang_time_diff < 1e-6)
        add_check("align", "event_align_angles_360hz_s", f"{max_event_dt_ang:.6f}", max_event_dt_ang < MARKER_TOL_S)

    if mom_enabled:
        add_check("align", "event_align_moments_360hz_s", f"{max_event_dt_mom:.6f}", max_event_dt_mom < MARKER_TOL_S)
        if fm_has_events:
            add_check("align", "event_time_base_vs_moments_s", f"{max_mom_time_diff:.6f}", max_mom_time_diff < 1e-6)

    # Empirical POI sign verifications (R and L separately)
    chk_poi = per_pitch.merge(poi, on="session_pitch", how="left", validate="one_to_one")
    grf_sign_summary: list[str] = []
    if n_fp_total > 0:
        for ax, fs_col, poi_col in (
            ("x", "rear_fx_max_fs", "rear_grf_x_max"),
            ("y", "rear_fy_max_fs", "rear_grf_y_max"),
            ("z", "rear_fz_max_fs", "rear_grf_z_max"),
        ):
            if poi_col not in chk_poi.columns:
                continue
            r_by_h = {}
            med_d_by_h = {}
            for hand in ("R", "L"):
                sh = chk_poi[chk_poi["p_throws"] == hand].dropna(subset=[fs_col, poi_col])
                r_by_h[hand] = pearson_r(sh[fs_col].to_numpy(dtype=float), sh[poi_col].to_numpy(dtype=float)) if len(sh) >= 3 else np.nan
                med_d_by_h[hand] = float(np.median(np.abs(sh[fs_col] - sh[poi_col]))) if len(sh) > 0 else np.nan
            ok_ax = (r_by_h["R"] > 0.99) and (r_by_h["L"] > 0.99) and (med_d_by_h["R"] < 5.0) and (med_d_by_h["L"] < 5.0)
            extra_y = ""
            if ax == "y":
                sh_l = chk_poi[chk_poi["p_throws"] == "L"].dropna(subset=["rear_fy_neg_max_fs", poi_col])
                r_l_neg = pearson_r(sh_l["rear_fy_neg_max_fs"].to_numpy(dtype=float), sh_l[poi_col].to_numpy(dtype=float)) if len(sh_l) >= 3 else np.nan
                extra_y = f", L_neg_r={r_l_neg:.4f}"
            add_check(
                "sign",
                f"rear_force_{ax}_vs_{poi_col}",
                f"R:r={r_by_h['R']:.5f}(med|d|={med_d_by_h['R']:.2f}N), L:r={r_by_h['L']:.5f}(med|d|={med_d_by_h['L']:.2f}N){extra_y}",
                ok_ax,
            )
            grf_sign_summary.append(f"{ax}({r_by_h['R']:.4f}/{r_by_h['L']:.4f})")

    r_tmin_poi = np.nan
    if has_torso_z and "torso_rotation_min" in chk_poi.columns:
        st = chk_poi.dropna(subset=["torso_min_pkh_fp_chk", "torso_rotation_min"])
        r_tmin_poi = pearson_r(
            st["torso_min_pkh_fp_chk"].to_numpy(dtype=float),
            st["torso_rotation_min"].to_numpy(dtype=float),
        )
        med_r_tm = float(st.loc[st["p_throws"] == "R", "torso_min_pkh_fp_chk"].median())
        med_l_tm = float(st.loc[st["p_throws"] == "L", "torso_min_pkh_fp_chk"].median())
        add_check(
            "sign",
            "torso_angle_z_closed_neg",
            f"R_med={med_r_tm:+.1f}deg, L_med={med_l_tm:+.1f}deg, vs_POI_min r={r_tmin_poi:.5f}",
            med_r_tm < 0.0 and med_l_tm < 0.0 and r_tmin_poi > 0.90,
        )

    r_gha_poi = np.nan
    glove_ha_label = "NA"
    if has_glove_x and "glove_shoulder_horizontal_abduction_fp" in chk_poi.columns:
        sg = chk_poi.dropna(subset=["glove_sh_ha_fp_chk", "glove_shoulder_horizontal_abduction_fp"])
        g_fs = sg["glove_sh_ha_fp_chk"].to_numpy(dtype=float)
        g_poi = sg["glove_shoulder_horizontal_abduction_fp"].to_numpy(dtype=float)
        r_gha_poi = pearson_r(g_fs, g_poi)
        med_pos = float(np.median(np.abs(g_fs - g_poi)))
        med_neg = float(np.median(np.abs(-g_fs - g_poi)))
        r_g_h = {
            h: pearson_r(
                sg.loc[sg["p_throws"] == h, "glove_sh_ha_fp_chk"].to_numpy(dtype=float),
                sg.loc[sg["p_throws"] == h, "glove_shoulder_horizontal_abduction_fp"].to_numpy(dtype=float),
            )
            for h in ("R", "L")
        }
        glove_ha_label = (
            "+HorizAb(matches_POI)"
            if (r_gha_poi > 0.999 and med_pos < 0.5)
            else (
                "-HorizAb(opposite_POI)"
                if (r_gha_poi < -0.999 and med_neg < 0.5)
                else f"UNEXPECTED(r={r_gha_poi:.4f})"
            )
        )
        add_check(
            "sign",
            "glove_shoulder_angle_x_vs_poi",
            f"{glove_ha_label}, r={r_gha_poi:.6f} (R={r_g_h['R']:.5f}, L={r_g_h['L']:.5f}), med|d|={med_pos:.4f}",
            abs(r_gha_poi) > 0.999 and min(med_pos, med_neg) < 0.5 and np.sign(r_g_h["R"]) == np.sign(r_g_h["L"]),
        )

    interp_summary = (
        ", ".join(f"{k}:{f}f/{p}p" for k, (f, p) in sorted(interp_counts.items()))
        if interp_counts
        else "0f/0p"
    )
    add_check("nan_interp", "isolated_nan_interp_or_edge_fill", interp_summary, True)

    # ---------------- 5. Active candidates, correlations, duration check, and split-half ----------------
    active_candidates = [c for c in ALL_CANDIDATES if c not in skipped_candidates]

    corr_rows: list[dict] = []
    for cand in active_candidates:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(per_pitch, "full", "candidate", target, cand))
        # Window-length artifact check: r(candidate, pelvis_onset -> torso_onset duration = A1_onset_lag_ms)
        corr_rows.append(eval_paired_corr_row(per_pitch, "full", "duration_check", A1_COL, cand))

    # Split-half (sorted sessions, seed=41) for top 2 by full-sample |r_between| with A3 per window
    sessions = np.array(sorted(per_pitch["session"].astype(str).unique()))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    top2_by_win: dict[str, list[str]] = {}
    for win in ("W1", "W2"):
        win_a3 = pd.DataFrame(
            [
                r
                for r in corr_rows
                if r["section"] == "candidate"
                and r["window"] == win
                and r["target"] == A3_COL
            ]
        )
        win_a3_valid = win_a3.dropna(subset=["r_between"]).copy()
        win_a3_valid["_abs_r"] = win_a3_valid["r_between"].abs()
        top2 = (
            win_a3_valid.sort_values(["_abs_r", "metric"], ascending=[False, True])["metric"]
            .head(2)
            .tolist()
        )
        top2_by_win[win] = top2
        for half_name, sess_arr in split_groups:
            sub_p_half = per_pitch[per_pitch["session"].isin(sess_arr)]
            for rk, cand in enumerate(top2, start=1):
                for target in TARGETS:
                    corr_rows.append(
                        eval_paired_corr_row(
                            sub_p_half,
                            half_name,
                            "split_half_top2",
                            target,
                            cand,
                            float(rk),
                        )
                    )

    corr_cols_order = [
        "sample",
        "section",
        "window",
        "selection_rank",
        "target",
        "metric",
        "candidate_group",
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
    for cand in ALL_CANDIDATES:
        if cand in skipped_candidates:
            summary_rows.append(
                dict(
                    record_type="candidate_summary",
                    category=f"{CANDIDATE_WINDOW[cand]}_{CANDIDATE_GROUP[cand]}",
                    name=cand,
                    value="SKIPPED",
                    ok=False,
                    note=skipped_candidates[cand],
                )
            )
            continue
        sub_c = per_pitch.dropna(subset=[cand])
        ath_c = sub_c.groupby("session", sort=True)[cand].mean()
        r_med = float(sub_c.loc[sub_c["p_throws"] == "R", cand].median()) if (sub_c["p_throws"] == "R").any() else np.nan
        l_med = float(sub_c.loc[sub_c["p_throws"] == "L", cand].median()) if (sub_c["p_throws"] == "L").any() else np.nan
        summary_rows.append(
            dict(
                record_type="candidate_summary",
                category=f"{CANDIDATE_WINDOW[cand]}_{CANDIDATE_GROUP[cand]}",
                name=cand,
                value=(
                    f"n={len(sub_c)}p/{len(ath_c)}a | "
                    f"pitcher_mean={ath_c.mean():.3f}+/-{ath_c.std():.3f} | "
                    f"R/L_med={r_med:+.3f}/{l_med:+.3f}"
                ),
                ok=len(sub_c) > 0,
                note=METRIC_CONVENTIONS[cand],
            )
        )

    val_summary_df = pd.DataFrame(summary_rows)

    # ---------------- 7. Save outputs (3 CSVs) ----------------
    drop_helper_cols = [
        "rear_fx_max_fs",
        "rear_fy_max_fs",
        "rear_fy_neg_max_fs",
        "rear_fz_max_fs",
        "torso_min_pkh_fp_chk",
        "glove_sh_ha_fp_chk",
    ]
    per_pitch_out = per_pitch.drop(columns=[c for c in drop_helper_cols if c in per_pitch.columns])
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")
    val_summary_df.to_csv(OUT_DIR / "validation_and_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    n_pass = sum(1 for c in checks if c["ok"])
    failed = [c["name"] for c in checks if not c["ok"]]
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)}p/{n_pitchers_base}a ({n_r_sess}R/{n_l_sess}L) | "
        f"FP={n_fp_total}p MOM_preFP={n_mom_pre_fp_pitches}p | "
        f"W1>FP={n_w1_after_fp} W1>BR={n_w1_after_br} W2<PKH={n_w2_before_pkh} oob={oob_total} | "
        f"interp=[{interp_summary}]"
    )
    stp_str = (
        f"R:{rear_hip_stp_r['R']:.4f}{tuple(int(x) for x in FIXED_REAR_HIP_SIGNS['R'])} "
        f"L:{rear_hip_stp_r['L']:.4f}{tuple(int(x) for x in FIXED_REAR_HIP_SIGNS['L'])}"
        if mom_enabled
        else "SKIPPED"
    )
    print(
        f"SignVerify(fixed): rear_GRF vs POI r(R/L)=[{', '.join(grf_sign_summary)}] | "
        f"rear_hip_STP=[{stp_str}] | "
        f"torso_min vs POI r={fmt_val(r_tmin_poi, '.4f')} | "
        f"glove_sh_x={glove_ha_label}(r={fmt_val(r_gha_poi, '.5f')})"
    )
    if n_fp_total > 0 and n_toe_off_valid > 0:
        med_pel = float(per_pitch["w1_rear_toe_off_rel_pel_ms"].median())
        med_fp = float(per_pitch["w2_rear_toe_off_rel_fp_ms"].median())
        print(
            f"ToeOff(5%BW): valid={n_toe_off_valid}/{n_fp_total} (preFP={n_toe_off_pre_fp}, no_drop={n_toe_off_missing_by_br}) | "
            f"rel_pel med={med_pel:+.1f}ms rel_fp med={med_fp:+.1f}ms | "
            f"vs_10%BW r(pel/fp)={fmt_val(r_to_sens_pel, '.4f')}/{fmt_val(r_to_sens_fp, '.4f')}"
        )

    for win, win_desc in (
        ("W1", "[pelvis_onset, pelvis_onset+50ms]"),
        ("W2", "[fp_poi_time-150ms, fp_poi_time-50ms]"),
    ):
        print(f"{win} {win_desc} (n | A3 btw/win | sep btw/win | dur(A1) btw/win):")
        win_cands = [c for c, w, _ in CANDIDATE_SPECS if w == win]
        for cand in win_cands:
            if cand in skipped_candidates:
                print(f"  {cand:28s} | SKIPPED ({skipped_candidates[cand]})")
                continue
            ra = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == A3_COL) & (corr_df["metric"] == cand)].iloc[0]
            rs = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == "sep_max") & (corr_df["metric"] == cand)].iloc[0]
            rd = corr_df[(corr_df["section"] == "duration_check") & (corr_df["target"] == A1_COL) & (corr_df["metric"] == cand)].iloc[0]
            print(
                f"  {cand:28s} | {int(ra['n_pitches']):3d}p/{int(ra['n_pitchers']):3d}a | "
                f"A3 {fmt_ci(ra['r_between'], ra['r_between_lo'], ra['r_between_hi'])} / {fmt_val(ra['r_within'])} | "
                f"sep {fmt_ci(rs['r_between'], rs['r_between_lo'], rs['r_between_hi'])} / {fmt_val(rs['r_within'])} | "
                f"dur {fmt_val(rd['r_between'])}/{fmt_val(rd['r_within'])}"
            )

    print(f"SplitHalf(seed={SPLIT_SEED}, top2 by |btw r| with A3 per window): W1={top2_by_win['W1']} W2={top2_by_win['W2']}")
    for win in ("W1", "W2"):
        for rk, cand in enumerate(top2_by_win[win], start=1):
            for target, tag in ((A3_COL, "A3 "), ("sep_max", "sep")):
                sh = corr_df[
                    (corr_df["section"] == "split_half_top2")
                    & (corr_df["window"] == win)
                    & (corr_df["metric"] == cand)
                    & (corr_df["target"] == target)
                ]
                h1 = sh[sh["sample"] == "half_1"].iloc[0]
                h2 = sh[sh["sample"] == "half_2"].iloc[0]
                print(
                    f"  {win}#{rk} {cand:28s} {tag} | "
                    f"H1({int(h1['n_pitches'])}p/{int(h1['n_pitchers'])}a) btw={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} win={fmt_val(h1['r_within'])} | "
                    f"H2({int(h2['n_pitches'])}p/{int(h2['n_pitchers'])}a) btw={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])} win={fmt_val(h2['r_within'])}"
                )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
