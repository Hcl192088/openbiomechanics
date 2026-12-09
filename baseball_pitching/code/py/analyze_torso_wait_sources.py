"""Analyze pre-FP biomechanical correlates of a longer torso wait (A3).

Context (`結論/細節/肩髖分離大小的來源.md`):
  Pitchers whose torso waits longer after pelvis rotation onset (`A3_onset_lag_pct_pel_br`,
  FP-free % of pelvis_onset -> BR) reach larger max hip-shoulder separation (`sep_max`,
  between-pitcher r = +0.35). Question: what pre-FP mechanics go with a longer torso wait?

Reuses:
  - `torso_wait_vs_early_landing_outputs/per_pitch.csv` (`A3_onset_lag_pct_pel_br`,
    `pelvis_onset_time`, `torso_onset_time`, `sep_max`, `session`, `pitch_speed_mph`,
    `pkh_time`, `fp_poi_time`, `BR_time`, `p_throws`)
  - Statistical & NaN-handling helpers from `analyze_torso_wait_vs_early_landing.py`
  - `metadata.csv` (`session_mass_kg`), `poi_metrics.csv` (empirical sign checks only)
  - Full-signal tables (`force_plate.csv` at 1,080 Hz; `forces_moments.csv`, `energy_flow.csv`,
    `joint_velos.csv`, `joint_angles.csv` at 360 Hz). Force-plate data are sliced on their
    native 1,080 Hz time array (never joined to 360 Hz marker tables on `time`).
  - Column names verified against `baseball_pitching/README.md` and CSV headers
    (`baseball_pitching/data_structure.md` is not present in this workspace); any missing
    pre-stated column is reported and skipped without substitution.

Pre-stated candidates ONLY (12 metrics in 5 groups; window = [pelvis_onset_time, torso_onset_time]
unless stated; pitches with torso_onset_time < pelvis_onset_time set to NaN for window metrics):
  1. Rear-foot ground reaction (`force_plate.csv`, 1,080 Hz, n~403; normalized by BW = mass * 9.81):
     - `rear_grf_ap_bw`             : mean `rear_force_x / BW` over window (+ = push-off toward home)
     - `rear_grf_ml_bw`             : mean `rear_force_y / BW` over window (+ = lateral)
     - `rear_grf_v_bw`              : mean `rear_force_z / BW` over window (+ = superior / vertical)
     - `rear_toe_off_rel_torso_ms`  : 1000 * (t_rear_toe_off - torso_onset_time), where
       `t_rear_toe_off` is first sample after PKH->BR peak of `rear_force_z` (up to BR) with
       `rear_force_z < 0.05 * BW` (+ = toe-off after torso onset)
  2. Rear hip joint moments (`forces_moments.csv`, 360 Hz, proximal pelvis frame per README, if
     exported pre-FP; pelvis-aligned signs validated per handedness vs `energy_flow.csv` STP):
     - `rear_hip_mom_x` : mean `s_x * rear_hip_pelvis_moment_x` over window (Nm; + = anterior tilt dir)
     - `rear_hip_mom_y` : mean `s_y * rear_hip_pelvis_moment_y` over window (Nm; + = throwing-side hike dir)
     - `rear_hip_mom_z` : mean `s_z * rear_hip_pelvis_moment_z` over window (Nm; + = axial rot toward home)
  3. Pelvis angular acceleration & speed (`joint_velos.csv`, 360 Hz):
     - `pelvis_acc_z_mean`            : mean d(`pelvis_velo_z`)/dt over window (deg/s^2)
     - `pelvis_velo_z_at_torso_onset` : `pelvis_velo_z` at `torso_onset_time` (deg/s; + toward home)
  4. Torso counter-rotation (`joint_angles.csv`, 360 Hz; + toward home / - closed):
     - `torso_min_before_torso_onset` : min(`torso_angle_z`) in `[pkh_time, torso_onset_time]` (deg)
     - `torso_at_pelvis_onset`        : `torso_angle_z` at `pelvis_onset_time` (deg)
  5. Glove arm (`joint_angles.csv`, 360 Hz; sign checked vs POI `glove_shoulder_horizontal_abduction_fp`):
     - `glove_sh_ha_chg` : `glove_shoulder_angle_x(torso_onset) - glove_shoulder_angle_x(pelvis_onset)` (deg)

Analyses (between = pitcher means on paired valid pitches; within = pitcher-centred;
pitcher bootstrap N=2000, seed=0):
  - Bivariate r with `A3_onset_lag_pct_pel_br` and `sep_max` (reporting exact n pitches per candidate).
  - Split-half (sorted sessions shuffled with `np.random.default_rng(40)`) for top 2 candidates
    by full-sample `|r_between|` with `A3_onset_lag_pct_pel_br`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/torso_wait_sources_outputs/
    1. per_pitch.csv
    2. correlations_and_split_half.csv
    3. validation_and_summary.csv
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_torso_onset_delay import pearson_r
from analyze_torso_wait_vs_early_landing import (
    A1_COL,
    A3_COL,
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    OUT_DIR as WAIT_OUT_DIR,
    SPEED_COL,
    eval_corr_row,
    fmt_ci,
    fmt_val,
    interpolate_isolated_single_nans,
    near,
    require_cols,
)

WAIT_PER_PITCH_PATH = WAIT_OUT_DIR / "per_pitch.csv"
OUT_DIR = HERE / "torso_wait_sources_outputs"
SPLIT_SEED = 40
G_ACC = 9.81
TOE_OFF_BW_FRAC = 0.05
TOE_OFF_SENS_BW_FRAC = 0.10

TARGETS: list[str] = [
    A3_COL,
    "sep_max",
]

CANDIDATE_SPECS: list[tuple[str, str]] = [
    ("rear_grf_ap_bw", "1_rear_grf"),
    ("rear_grf_ml_bw", "1_rear_grf"),
    ("rear_grf_v_bw", "1_rear_grf"),
    ("rear_toe_off_rel_torso_ms", "1_rear_grf"),
    ("rear_hip_mom_x", "2_rear_hip_moment"),
    ("rear_hip_mom_y", "2_rear_hip_moment"),
    ("rear_hip_mom_z", "2_rear_hip_moment"),
    ("pelvis_acc_z_mean", "3_pelvis_drive"),
    ("pelvis_velo_z_at_torso_onset", "3_pelvis_drive"),
    ("torso_min_before_torso_onset", "4_torso_counter_rot"),
    ("torso_at_pelvis_onset", "4_torso_counter_rot"),
    ("glove_sh_ha_chg", "5_glove_arm"),
]
ALL_CANDIDATES: list[str] = [c for c, _ in CANDIDATE_SPECS]
CANDIDATE_GROUP: dict[str, str] = dict(CANDIDATE_SPECS)

METRIC_CONVENTIONS: dict[str, str] = {
    A3_COL: "(Torso Onset - Pelvis Onset) as % of Pelvis Onset->BR (%; + = longer torso wait; FP-free)",
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    "rear_grf_ap_bw": (
        "Mean Rear Force X / BW over Pelvis->Torso Onset: Push-Off Anterior Toward Home (+)/Posterior (-) (BW, 1080 Hz)"
    ),
    "rear_grf_ml_bw": (
        "Mean Rear Force Y / BW over Pelvis->Torso Onset: Lateral (+)/Medial (-) Push-Off (BW, 1080 Hz; checked vs POI)"
    ),
    "rear_grf_v_bw": (
        "Mean Rear Force Z / BW over Pelvis->Torso Onset: Superior/Vertical (+) (BW, 1080 Hz)"
    ),
    "rear_toe_off_rel_torso_ms": (
        "Rear-Foot Toe-Off (<5% BW after PKH->BR Peak rear_force_z) minus Torso Onset (ms; + = toe-off after torso onset)"
    ),
    "rear_hip_mom_x": (
        "Mean Pelvis-Aligned Rear Hip Moment X (s_x * rear_hip_pelvis_moment_x) over Pelvis->Torso Onset "
        "(Nm; + = anterior pelvic tilt direction, validated vs STP)"
    ),
    "rear_hip_mom_y": (
        "Mean Pelvis-Aligned Rear Hip Moment Y (s_y * rear_hip_pelvis_moment_y) over Pelvis->Torso Onset "
        "(Nm; + = throwing-side hip hike direction, validated vs STP)"
    ),
    "rear_hip_mom_z": (
        "Mean Pelvis-Aligned Rear Hip Moment Z (s_z * rear_hip_pelvis_moment_z) over Pelvis->Torso Onset "
        "(Nm; + = pelvis axial rotation torque toward home plate, R/L aligned vs STP)"
    ),
    "pelvis_acc_z_mean": (
        "Mean d(pelvis_velo_z)/dt over Pelvis->Torso Onset: Pelvis Axial Angular Acceleration Toward Home (+) (deg/s^2)"
    ),
    "pelvis_velo_z_at_torso_onset": (
        "Pelvis Velo Z at Torso Onset: Axial Rotation Velocity Toward (+)/Away (-) from Home Plate (deg/s)"
    ),
    "torso_min_before_torso_onset": (
        "Min Torso Angle Z in PKH->Torso Onset: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "torso_at_pelvis_onset": (
        "Torso Angle Z at Pelvis Onset: Axial Rotation Toward (+)/Away (-) from Home Plate (deg; closed = -)"
    ),
    "glove_sh_ha_chg": (
        "Change in Glove Shoulder Angle X (Torso Onset minus Pelvis Onset): "
        "More Horizontal Ab (+)/Adduction (-) (deg; sign verified vs POI)"
    ),
}


def read_header(path: Path) -> list[str]:
    if not path.exists():
        return []
    return pd.read_csv(path, nrows=0).columns.tolist()


def fit_stp_signs(
    m_mat: np.ndarray,
    w_mat: np.ndarray,
    seg_pwr: np.ndarray,
    jfp: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Fit per-axis signs s in {-1,+1}^3 and jsign in {-1,+1} maximizing STP reconstruction."""
    best: tuple[np.ndarray, float, float, float] | None = None
    for jsign in (1.0, -1.0):
        target = seg_pwr - jsign * jfp
        best_j: tuple[np.ndarray, float, float, float] | None = None
        for s_tup in product((1.0, -1.0), repeat=3):
            s_arr = np.asarray(s_tup, dtype=float)
            pred = (m_mat * w_mat * s_arr).sum(axis=1)
            mae = float(np.mean(np.abs(target - pred)))
            if best_j is None or mae < best_j[2]:
                r_val = pearson_r(target, pred)
                best_j = (s_arr, r_val, mae, jsign)
        if best is None or (best_j is not None and best_j[1] > best[1]):
            best = best_j
    assert best is not None
    return best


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
    if len(sub_a) < 3 or len(sub_p) < 3:
        return dict(
            sample=sample,
            section=section,
            selection_rank=selection_rank,
            target=target,
            metric=metric,
            candidate_group=CANDIDATE_GROUP.get(metric, "other"),
            metric_convention=METRIC_CONVENTIONS.get(metric, ""),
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
    row["candidate_group"] = CANDIDATE_GROUP.get(metric, "other")
    row["metric_convention"] = METRIC_CONVENTIONS.get(metric, "")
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

    # Window ordering diagnostics (log exact counts; never silently flip or truncate)
    neg_lag_mask = base["torso_onset_time"] < base["pelvis_onset_time"]
    zero_lag_mask = base["torso_onset_time"] == base["pelvis_onset_time"]
    tor_after_fp_mask = base["torso_onset_time"] > base["fp_poi_time"]
    pel_after_fp_mask = base["pelvis_onset_time"] > base["fp_poi_time"]
    n_neg_lag = int(neg_lag_mask.sum())
    n_zero_lag = int(zero_lag_mask.sum())
    n_tor_after_fp = int(tor_after_fp_mask.sum())
    n_pel_after_fp = int(pel_after_fp_mask.sum())
    max_tor_after_fp_ms = (
        float(1000.0 * (base.loc[tor_after_fp_mask, "torso_onset_time"] - base.loc[tor_after_fp_mask, "fp_poi_time"]).max())
        if n_tor_after_fp > 0
        else 0.0
    )
    add_check(
        "window",
        "onset_window_diagnostics",
        f"neg_lag={n_neg_lag}, zero_lag={n_zero_lag}, tor>FP={n_tor_after_fp} (max={max_tor_after_fp_ms:.1f}ms), pel>FP={n_pel_after_fp}",
        True,
        "Window metrics set to NaN when torso_onset_time < pelvis_onset_time",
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
        for c in ("rear_grf_ap_bw", "rear_grf_ml_bw", "rear_grf_v_bw", "rear_toe_off_rel_torso_ms"):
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
        for c in ("pelvis_acc_z_mean", "pelvis_velo_z_at_torso_onset"):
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
        for c in ("torso_min_before_torso_onset", "torso_at_pelvis_onset"):
            skipped_candidates[c] = msg
    if not has_glove_x:
        msg = f"missing glove_shoulder_angle_x or key cols in joint_angles.csv (missing_base={missing_ang_base})"
        print(f"SKIP Group 5 (glove arm): {msg}")
        add_check("columns", "joint_angles_glove_x", msg, False)
        skipped_candidates["glove_sh_ha_chg"] = msg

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

    # 2d. forces_moments.csv + energy_flow.csv (360 Hz; rear hip moments in pelvis frame)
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
    rear_hip_signs: dict[str, np.ndarray] = {}
    rear_hip_stp_r: dict[str, float] = {}
    rear_hip_jsign: dict[str, int] = {}
    mom_enabled = False

    if missing_fm:
        avail_rh = [c for c in fm_header if "rear_hip" in c.lower() and "moment" in c.lower()]
        msg = f"missing columns in forces_moments.csv: {missing_fm} (found rear_hip*moment: {avail_rh})"
        print(f"SKIP Group 2 (rear hip moments): {msg}")
        add_check("columns", "forces_moments_rear_hip_cols", msg, False)
        for c in ("rear_hip_mom_x", "rear_hip_mom_y", "rear_hip_mom_z"):
            skipped_candidates[c] = msg
    elif missing_ef or not vel_has_xyz or vel_df is None:
        msg = f"cannot validate handedness signs (missing energy_flow={missing_ef}, vel_xyz={vel_has_xyz})"
        print(f"SKIP Group 2 (rear hip moments): {msg}")
        add_check("columns", "rear_hip_stp_sign_inputs", msg, False)
        for c in ("rear_hip_mom_x", "rear_hip_mom_y", "rear_hip_mom_z"):
            skipped_candidates[c] = msg
    else:
        fm_use = ["session_pitch", "time"] + req_mom_cols + (
            ["pkh_time", "fp_poi_time", "BR_time"] if fm_has_events else []
        )
        fm_df = pd.read_csv(fm_path, usecols=fm_use, dtype={"session_pitch": str})
        fm_df = fm_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)
        ef_df = pd.read_csv(ef_path, usecols=req_ef_cols, dtype={"session_pitch": str})
        ef_df = ef_df.sort_values(["session_pitch", "time"]).reset_index(drop=True)

        # Validate per-handedness signs against official Visual3D STP (pelvis_rearhip_seg_pwr - jsign*JFP)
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
                s_arr, r_val, mae_val, js = fit_stp_signs(m_all[hm], w_all[hm], sp_all[hm], jfp_all[hm])
                rear_hip_signs[hand] = s_arr
                rear_hip_stp_r[hand] = r_val
                rear_hip_jsign[hand] = int(js)
                add_check(
                    "moments",
                    f"rear_hip_stp_sign_{hand}",
                    f"s={tuple(int(x) for x in s_arr)}, jsign={int(js)}, r={r_val:.5f}, mae={mae_val:.3f}W",
                    r_val >= 0.95,
                    "Pelvis-aligned sign vector s such that sum(s * M * omega) == seg_pwr - jsign*JFP",
                )
                if r_val < 0.95:
                    stp_ok = False
        if not stp_ok:
            msg = f"STP sign validation failed (r={rear_hip_stp_r})"
            print(f"SKIP Group 2 (rear hip moments): {msg}")
            for c in ("rear_hip_mom_x", "rear_hip_mom_y", "rear_hip_mom_z"):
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
    secant_pairs: list[tuple[float, float]] = []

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

        valid_wait_win = tor_on >= pel_on
        row: dict = {
            "session_pitch": pid,
            "torso_before_pelvis": bool(tor_on < pel_on),
            "torso_after_fp": bool(tor_on > fp),
            "has_force_plate": False,
            "has_rear_hip_moment_pre_fp": False,
            "rear_grf_ap_bw": np.nan,
            "rear_grf_ml_bw": np.nan,
            "rear_grf_v_bw": np.nan,
            "t_rear_toe_off": np.nan,
            "t_rear_toe_off_10bw": np.nan,
            "rear_toe_off_rel_torso_ms": np.nan,
            "rear_fx_max_fs": np.nan,
            "rear_fy_max_fs": np.nan,
            "rear_fy_neg_max_fs": np.nan,
            "rear_fz_max_fs": np.nan,
            "rear_hip_mom_x": np.nan,
            "rear_hip_mom_y": np.nan,
            "rear_hip_mom_z": np.nan,
            "pelvis_acc_z_mean": np.nan,
            "pelvis_velo_z_at_torso_onset": np.nan,
            "torso_min_before_torso_onset": np.nan,
            "torso_at_pelvis_onset": np.nan,
            "glove_sh_ha_chg": np.nan,
            "glove_sh_ha_fp_chk": np.nan,
        }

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
            i_pkh_f = near(tf, pkh)
            i_fp_f = near(tf, fp)
            i_pel_f = near(tf, pel_on)
            i_tor_f = near(tf, tor_on)
            i_br_f = near(tf, br)
            max_event_dt_fp = max(
                max_event_dt_fp,
                float(abs(tf[i_pkh_f] - pkh)),
                float(abs(tf[i_fp_f] - fp)),
                float(abs(tf[i_pel_f] - pel_on)),
                float(abs(tf[i_tor_f] - tor_on)),
                float(abs(tf[i_br_f] - br)),
            )
            if not (i_pkh_f <= min(i_pel_f, i_tor_f) and max(i_pel_f, i_tor_f) <= i_br_f):
                raise SystemExit(f"STOP: force_plate index ordering failed for {pid}")

            rx = interp_and_count(gf["rear_force_x"].to_numpy(dtype=float), i_pkh_f, i_br_f, pid, "rear_force_x")
            ry = interp_and_count(gf["rear_force_y"].to_numpy(dtype=float), i_pkh_f, i_br_f, pid, "rear_force_y")
            rz = interp_and_count(gf["rear_force_z"].to_numpy(dtype=float), i_pkh_f, i_br_f, pid, "rear_force_z")

            if valid_wait_win and i_tor_f >= i_pel_f:
                row["rear_grf_ap_bw"] = float(np.mean(rx[i_pel_f : i_tor_f + 1]) / bw)
                row["rear_grf_ml_bw"] = float(np.mean(ry[i_pel_f : i_tor_f + 1]) / bw)
                row["rear_grf_v_bw"] = float(np.mean(rz[i_pel_f : i_tor_f + 1]) / bw)

            # Rear-foot toe-off: first frame after PKH->BR peak of rear_force_z dropping below 5% BW
            rz_seg = rz[i_pkh_f : i_br_f + 1]
            i_pk_rz = i_pkh_f + int(np.argmax(rz_seg))
            if rz[i_pk_rz] >= 0.20 * bw:
                post_pk = rz[i_pk_rz : i_br_f + 1]
                hits_5 = np.flatnonzero(post_pk < TOE_OFF_BW_FRAC * bw)
                if len(hits_5) > 0:
                    t_to5 = float(tf[i_pk_rz + int(hits_5[0])])
                    row["t_rear_toe_off"] = t_to5
                    row["rear_toe_off_rel_torso_ms"] = 1000.0 * (t_to5 - tor_on)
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

        # --- Group 2: Rear hip joint moments (360 Hz, pelvis frame, validated R/L signs) ---
        if mom_enabled and pid in fm_grp:
            gm = fm_grp[pid]
            if fm_has_events:
                for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                    val = float(gm[col_name].iloc[0])
                    if np.isfinite(val):
                        max_mom_time_diff = max(max_mom_time_diff, abs(val - ref_val))
            tm = gm["time"].to_numpy(dtype=float)
            i_pkh_m = near(tm, pkh)
            i_fp_m = near(tm, fp)
            i_pel_m = near(tm, pel_on)
            i_tor_m = near(tm, tor_on)
            i_br_m = near(tm, br)
            max_event_dt_mom = max(
                max_event_dt_mom,
                float(abs(tm[i_pkh_m] - pkh)),
                float(abs(tm[i_pel_m] - pel_on)),
                float(abs(tm[i_tor_m] - tor_on)),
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
                if valid_wait_win and i_tor_m >= i_pel_m:
                    s_hand = rear_hip_signs[hand]
                    for ax_idx, (src_col, out_col) in enumerate(
                        zip(req_mom_cols, ("rear_hip_mom_x", "rear_hip_mom_y", "rear_hip_mom_z"))
                    ):
                        arr = raw_m_arrs[ax_idx]
                        if np.isfinite(arr[i_pel_m : i_tor_m + 1]).any():
                            arr_clean = interp_and_count(arr, i_pel_m, i_tor_m, pid, src_col)
                            row[out_col] = float(s_hand[ax_idx] * np.mean(arr_clean[i_pel_m : i_tor_m + 1]))

        # --- Group 3: Pelvis angular acceleration & velocity at torso onset (360 Hz) ---
        if pid in vel_grp:
            gv = vel_grp[pid]
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                max_vel_time_diff = max(max_vel_time_diff, abs(float(gv[col_name].iloc[0]) - ref_val))
            tv = gv["time"].to_numpy(dtype=float)
            i_pkh_v = near(tv, pkh)
            i_pel_v = near(tv, pel_on)
            i_tor_v = near(tv, tor_on)
            i_br_v = near(tv, br)
            max_event_dt_vel = max(
                max_event_dt_vel,
                float(abs(tv[i_pkh_v] - pkh)),
                float(abs(tv[i_pel_v] - pel_on)),
                float(abs(tv[i_tor_v] - tor_on)),
                float(abs(tv[i_br_v] - br)),
            )
            if not (i_pkh_v < i_br_v and i_pkh_v <= min(i_pel_v, i_tor_v) and max(i_pel_v, i_tor_v) <= i_br_v):
                raise SystemExit(f"STOP: joint_velos index ordering failed for {pid}")

            pv = interp_and_count(gv["pelvis_velo_z"].to_numpy(dtype=float), i_pkh_v, i_br_v, pid, "pelvis_velo_z")
            row["pelvis_velo_z_at_torso_onset"] = float(pv[i_tor_v])

            pel_acc_seg = np.gradient(pv[i_pkh_v : i_br_v + 1], tv[i_pkh_v : i_br_v + 1])
            if valid_wait_win and i_tor_v >= i_pel_v:
                rel_pel = i_pel_v - i_pkh_v
                rel_tor = i_tor_v - i_pkh_v
                acc_mean = float(np.mean(pel_acc_seg[rel_pel : rel_tor + 1]))
                row["pelvis_acc_z_mean"] = acc_mean
                if i_tor_v > i_pel_v and tv[i_tor_v] > tv[i_pel_v]:
                    secant_acc = float((pv[i_tor_v] - pv[i_pel_v]) / (tv[i_tor_v] - tv[i_pel_v]))
                    secant_pairs.append((acc_mean, secant_acc))

        # --- Groups 4 & 5: Torso counter-rotation & glove arm (360 Hz) ---
        if pid in ang_grp:
            ga = ang_grp[pid]
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                max_ang_time_diff = max(max_ang_time_diff, abs(float(ga[col_name].iloc[0]) - ref_val))
            ta = ga["time"].to_numpy(dtype=float)
            i_pkh_a = near(ta, pkh)
            i_fp_a = near(ta, fp)
            i_pel_a = near(ta, pel_on)
            i_tor_a = near(ta, tor_on)
            i_br_a = near(ta, br)
            max_event_dt_ang = max(
                max_event_dt_ang,
                float(abs(ta[i_pkh_a] - pkh)),
                float(abs(ta[i_fp_a] - fp)),
                float(abs(ta[i_pel_a] - pel_on)),
                float(abs(ta[i_tor_a] - tor_on)),
                float(abs(ta[i_br_a] - br)),
            )
            if not (i_pkh_a < i_br_a and i_pkh_a <= min(i_pel_a, i_tor_a) and max(i_pel_a, i_tor_a) <= i_br_a):
                raise SystemExit(f"STOP: joint_angles index ordering failed for {pid}")

            if has_torso_z:
                tz = interp_and_count(ga["torso_angle_z"].to_numpy(dtype=float), i_pkh_a, i_br_a, pid, "torso_angle_z")
                row["torso_min_before_torso_onset"] = float(np.min(tz[i_pkh_a : i_tor_a + 1]))
                row["torso_at_pelvis_onset"] = float(tz[i_pel_a])

            if has_glove_x:
                gx = interp_and_count(
                    ga["glove_shoulder_angle_x"].to_numpy(dtype=float),
                    i_pkh_a,
                    i_br_a,
                    pid,
                    "glove_shoulder_angle_x",
                )
                row["glove_sh_ha_fp_chk"] = float(gx[i_fp_a])
                if valid_wait_win and i_tor_a >= i_pel_a:
                    row["glove_sh_ha_chg"] = float(gx[i_tor_a] - gx[i_pel_a])

        per_pitch_rows.append(row)

    feat_df = pd.DataFrame(per_pitch_rows)
    per_pitch = base.merge(feat_df, on="session_pitch", how="inner", validate="one_to_one")

    # Check whether rear hip moments were actually exported pre-FP; skip if unavailable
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
            for c in ("rear_hip_mom_x", "rear_hip_mom_y", "rear_hip_mom_z"):
                skipped_candidates[c] = msg

    # ---------------- 4. Empirical alignment & sign checks ----------------
    if n_fp_total > 0:
        add_check("align", "force_plate_monotone_time", f"{n_fp_monotone_ok}/{n_fp_total}", n_fp_monotone_ok == n_fp_total)
        add_check("align", "event_align_fp_1080hz_s", f"{max_event_dt_fp:.6f}", max_event_dt_fp < 0.0015)
        if fp_has_events:
            add_check("align", "event_time_base_vs_fp_s", f"{max_fp_time_diff:.6f}", max_fp_time_diff < 1e-6)
        add_check(
            "toe_off",
            "rear_toe_off_5bw_coverage",
            f"valid={n_toe_off_valid}/{n_fp_total}, preFP={n_toe_off_pre_fp}, missing_by_br={n_toe_off_missing_by_br}",
            n_toe_off_valid > 0,
        )
        sub_to = per_pitch.dropna(subset=["t_rear_toe_off", "t_rear_toe_off_10bw"])
        r_to_sens = (
            pearson_r(
                (sub_to["t_rear_toe_off"] - sub_to["torso_onset_time"]).to_numpy(dtype=float),
                (sub_to["t_rear_toe_off_10bw"] - sub_to["torso_onset_time"]).to_numpy(dtype=float),
            )
            if len(sub_to) >= 3
            else np.nan
        )
        med_to_diff_ms = (
            float(np.median(1000.0 * (sub_to["t_rear_toe_off"] - sub_to["t_rear_toe_off_10bw"])))
            if len(sub_to) > 0
            else np.nan
        )
        add_check(
            "toe_off",
            "toe_off_5bw_vs_10bw_sens",
            f"n={len(sub_to)}, r={r_to_sens:.4f}, med(5%-10%)={med_to_diff_ms:+.1f}ms",
            np.isfinite(r_to_sens) and r_to_sens > 0.90,
        )
    else:
        r_to_sens = np.nan
        med_to_diff_ms = np.nan

    if vel_grp:
        add_check("align", "event_time_base_vs_velos_s", f"{max_vel_time_diff:.6f}", max_vel_time_diff < 1e-6)
        add_check("align", "event_align_velos_360hz_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < 1.0 / 360.0)
        if len(secant_pairs) >= 3:
            sp_a = np.asarray(secant_pairs, dtype=float)
            r_acc_sec = pearson_r(sp_a[:, 0], sp_a[:, 1])
            add_check("sanity", "pelvis_acc_grad_vs_secant", f"n={len(sp_a)}, r={r_acc_sec:.5f}", r_acc_sec > 0.98)

    if ang_grp:
        add_check("align", "event_time_base_vs_angles_s", f"{max_ang_time_diff:.6f}", max_ang_time_diff < 1e-6)
        add_check("align", "event_align_angles_360hz_s", f"{max_event_dt_ang:.6f}", max_event_dt_ang < 1.0 / 360.0)

    if mom_enabled:
        add_check("align", "event_align_moments_360hz_s", f"{max_event_dt_mom:.6f}", max_event_dt_mom < 1.0 / 360.0)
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
        st = chk_poi.dropna(subset=["torso_min_before_torso_onset", "torso_rotation_min"])
        r_tmin_poi = pearson_r(
            st["torso_min_before_torso_onset"].to_numpy(dtype=float),
            st["torso_rotation_min"].to_numpy(dtype=float),
        )
        med_r_tm = float(st.loc[st["p_throws"] == "R", "torso_min_before_torso_onset"].median())
        med_l_tm = float(st.loc[st["p_throws"] == "L", "torso_min_before_torso_onset"].median())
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

    # ---------------- 5. Active candidates, correlations, and split-half ----------------
    active_candidates = [c for c in ALL_CANDIDATES if c not in skipped_candidates]

    corr_rows: list[dict] = []
    for cand in active_candidates:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(per_pitch, "full", "candidate", target, cand))

    # Top 2 by full-sample |r_between| with A3_onset_lag_pct_pel_br
    full_a3 = pd.DataFrame(
        [r for r in corr_rows if r["section"] == "candidate" and r["target"] == A3_COL]
    )
    full_a3_valid = full_a3.dropna(subset=["r_between"]).copy()
    full_a3_valid["_abs_r"] = full_a3_valid["r_between"].abs()
    top2_cands = (
        full_a3_valid.sort_values(["_abs_r", "metric"], ascending=[False, True])["metric"].head(2).tolist()
    )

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
        for rk, cand in enumerate(top2_cands, start=1):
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

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 6. Build validation_and_summary.csv ----------------
    summary_rows: list[dict] = list(checks)
    for cand in ALL_CANDIDATES:
        if cand in skipped_candidates:
            summary_rows.append(
                dict(
                    record_type="candidate_summary",
                    category=CANDIDATE_GROUP[cand],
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
                category=CANDIDATE_GROUP[cand],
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
        f"neg_lag={n_neg_lag} zero_lag={n_zero_lag} tor>FP={n_tor_after_fp}(max={max_tor_after_fp_ms:.1f}ms) | "
        f"interp=[{interp_summary}]"
    )
    stp_str = (
        f"R:{rear_hip_stp_r['R']:.4f}{tuple(int(x) for x in rear_hip_signs['R'])} "
        f"L:{rear_hip_stp_r['L']:.4f}{tuple(int(x) for x in rear_hip_signs['L'])}"
        if mom_enabled
        else "SKIPPED"
    )
    print(
        f"SignVerify: rear_GRF vs POI r(R/L)=[{', '.join(grf_sign_summary)}] | "
        f"rear_hip_STP=[{stp_str}] | "
        f"torso_min vs POI r={fmt_val(r_tmin_poi, '.4f')} | "
        f"glove_sh_x={glove_ha_label}(r={fmt_val(r_gha_poi, '.5f')})"
    )
    if n_fp_total > 0 and n_toe_off_valid > 0:
        med_to = float(per_pitch["rear_toe_off_rel_torso_ms"].median())
        q25_to, q75_to = np.nanpercentile(per_pitch["rear_toe_off_rel_torso_ms"].to_numpy(dtype=float), [25, 75])
        print(
            f"ToeOff(5%BW): valid={n_toe_off_valid}/{n_fp_total} (preFP={n_toe_off_pre_fp}, no_drop={n_toe_off_missing_by_br}) | "
            f"rel_torso med={med_to:+.1f}ms (IQR {q25_to:+.1f}..{q75_to:+.1f}) | "
            f"vs_10%BW r={fmt_val(r_to_sens, '.4f')} med_d={fmt_val(med_to_diff_ms, '+.1f')}ms"
        )
    elif n_fp_total > 0:
        print(f"ToeOff(5%BW): valid=0/{n_fp_total} (no_drop={n_toe_off_missing_by_br})")

    sub_r = per_pitch[per_pitch["p_throws"] == "R"]
    sub_l = per_pitch[per_pitch["p_throws"] == "L"]
    h_parts = []
    for cand in active_candidates:
        rm = float(sub_r[cand].median()) if sub_r[cand].notna().any() else np.nan
        lm = float(sub_l[cand].median()) if sub_l[cand].notna().any() else np.nan
        h_parts.append(f"{cand}={rm:+.2f}/{lm:+.2f}")
    print(f"HandMed(R/L): {' | '.join(h_parts[:6])}")
    if len(h_parts) > 6:
        print(f"HandMed(R/L): {' | '.join(h_parts[6:])}")

    print("Candidates (pre-stated | n_p/n_a | A3 btw [CI] win [CI] | sep_max btw [CI] win [CI]):")
    for cand in ALL_CANDIDATES:
        if cand in skipped_candidates:
            print(f"  {cand:29s} | SKIPPED ({skipped_candidates[cand]})")
            continue
        ra = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == A3_COL) & (corr_df["metric"] == cand)].iloc[0]
        rs = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == "sep_max") & (corr_df["metric"] == cand)].iloc[0]
        print(
            f"  {cand:29s} | n={int(ra['n_pitches']):3d}p/{int(ra['n_pitchers']):3d}a | "
            f"A3 btw={fmt_ci(ra['r_between'], ra['r_between_lo'], ra['r_between_hi'])} "
            f"win={fmt_ci(ra['r_within'], ra['r_within_lo'], ra['r_within_hi'])} | "
            f"sep btw={fmt_ci(rs['r_between'], rs['r_between_lo'], rs['r_between_hi'])} "
            f"win={fmt_ci(rs['r_within'], rs['r_within_lo'], rs['r_within_hi'])}"
        )

    print(f"SplitHalf(seed={SPLIT_SEED}, top2 by |btw r| with A3): {top2_cands}")
    for rk, cand in enumerate(top2_cands, start=1):
        for target, tag in ((A3_COL, "A3 "), ("sep_max", "sep")):
            sh = corr_df[
                (corr_df["section"] == "split_half_top2")
                & (corr_df["metric"] == cand)
                & (corr_df["target"] == target)
            ]
            h1 = sh[sh["sample"] == "half_1"].iloc[0]
            h2 = sh[sh["sample"] == "half_2"].iloc[0]
            print(
                f"  #{rk} {cand:29s} {tag} | "
                f"H1(n={int(h1['n_pitches'])}p/{int(h1['n_pitchers'])}a) btw={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} win={fmt_val(h1['r_within'])} | "
                f"H2(n={int(h2['n_pitches'])}p/{int(h2['n_pitchers'])}a) btw={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])} win={fmt_val(h2['r_within'])}"
            )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
