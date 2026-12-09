"""Investigate MER->BR duration, wrist speed (MER/BR/gain), pitch speed, and BR release geometry.

Open question (結論/理論整理.md 目前還不懂的 #4):
  Split-half confirmed that shorter MER->BR duration goes with faster release wrist
  speed (`analyze_pitching_batch_al.py` q96, frozen from `analyze_pitching_batch_ak.py`
  q94), while the confirmatory shoulder-chain test (`analyze_pitching_batch_ae.py`)
  found that wrist-speed gain from MER+1 frame to BR did not relate to pitch speed.
  This script tests whether the gap reflects starting wrist speed at MER, 1D (+x) vs
  3D wrist speed definitions, or BR release geometry.

Exact definitions reused from earlier scripts:
  - Source 1 (primary; `analyze_pitching_batch_ak.py` q94 -> `batch_al.py` q96 ->
    `batch_am.py` q104, using `central()` from `analyze_pitching_batch_ai.py` and
    `event_frames()` from `analyze_pitching_batch_ah.py`):
      * `mer_br_ms = 1000.0 * (BR_time - MER_time)` (ms; `mer_br_s` in q94/q96/q104).
      * Nearest native 360 Hz frames `i_mer = near(time, MER_time)` and
        `i_br = near(time, BR_time)` in `landmarks.csv`.
      * Home-plate-directed (+x) central-difference wrist velocity at frame `i`:
        `(wrist_jc_x[i+1] - wrist_jc_x[i-1]) / (time[i+1] - time[i-1])` (m/s),
        giving `mer_wrist_vx_m_s`, `br_wrist_vx_m_s`, and
        `wrist_vx_gain_m_s = br_wrist_vx_m_s - mer_wrist_vx_m_s`.
  - Companion 1 (3D central-difference speed magnitude at MER & BR):
      * `v_3d(i) = (wrist_jc_rh[i+1] - wrist_jc_rh[i-1]) / (time[i+1] - time[i-1])`
        giving `mer_wrist_speed3d_m_s = ||v_3d(i_mer)||`,
        `br_wrist_speed3d_m_s = ||v_3d(i_br)||`, and
        `wrist_speed3d_gain_m_s = br_wrist_speed3d_m_s - mer_wrist_speed3d_m_s`.
  - Companion 2 (exact `analyze_pitching_batch_ae.py` `confirm` 2-point 3D definition):
      * `ae_mer1_wrist_speed3d_m_s = ||wrist_jc[i_mer+2] - wrist_jc[i_mer+1]|| / (t[i_mer+2] - t[i_mer+1])`
      * `ae_br_wrist_speed3d_m_s = ||wrist_jc[i_br] - wrist_jc[i_br-1]|| / (t[i_br] - t[i_br-1])`
      * `ae_wrist_speed3d_gain_m_s = ae_br_wrist_speed3d_m_s - ae_mer1_wrist_speed3d_m_s`.
  - Release geometry at BR (`i_br`, landmarks mirrored to canonical RH via
    `M = diag(1, -1, 1)` per AGENTS.md):
      * `elbow_angle_x_br`: `elbow_angle_x` from `joint_angles.csv` at `BR_time`
        (Flexion (+)/Extension (-), deg).
      * `wrist_to_shoulder_dist_br_m`: `||wrist_jc_rh(BR) - shoulder_jc_rh(BR)||` (m).
      * `forearm_angle_to_lab_vertical_br_deg`:
        `arccos(clip(unit(wrist_jc_rh(BR) - elbow_jc_rh(BR)) . [0, 0, 1], -1, 1))` (deg).

Analyses (pitcher / pitcher-cluster bootstrap N = 2000, seed = 0; split-half seed = 24):
  1. Between (pitcher means) & within: `pitch_speed_mph` vs wrist speed at MER, at BR,
     and gain, plus partial r(`br_wrist_speed`, `pitch_speed_mph` | `mer_wrist_speed`).
  2. Between & within: `mer_br_ms` vs wrist speed at MER, gain, BR wrist speed,
     gain | MER, and each BR release geometry variable.
  3. Split-half (`sorted(sessions)`, `np.random.default_rng(24)`) for any within-pitcher
     link with `|r| > 0.15`.

Outputs (4 CSVs) in:
  baseball_pitching/code/py/mer_br_wrist_speed_outputs/
    1. checks.csv
    2. per_pitch_mer_br_wrist_speed.csv
    3. correlations_full.csv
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

from analyze_mer_geometry import (
    ANGLE_MATCH_MAD_TOL,
    ANGLE_MATCH_R_THRESHOLD,
    BOOT_SEED,
    DATA_DIR,
    LAB_UP,
    MER_COL,
    N_BOOT,
    PEAK_MATCH_R_THRESHOLD,
    SNAP_MAX_TOL_MS,
    SPEED_COL,
    match_stats,
    mirror_point_rh,
    near,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_partial_r,
    safe_within_pitcher_r,
    unit_vec,
)

OUT_DIR = HERE / "mer_br_wrist_speed_outputs"
SPLIT_SEED = 24
SPLIT_ABS_R_THRESHOLD = 0.15
STRICT_SNAP_TOL_MS = 0.15

LANDMARK_POINTS: list[str] = [
    "shoulder_jc",
    "elbow_jc",
    "wrist_jc",
    "glove_shoulder_jc",
]

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    "mer_br_ms": "MER-to-BR Duration (BR_time - MER_time, ms)",
    "mer_wrist_vx_m_s": (
        "Wrist Center Velocity X at MER "
        "(Central Diff, Toward Home (+)/Away (-), m/s)"
    ),
    "br_wrist_vx_m_s": (
        "Wrist Center Velocity X at BR "
        "(Central Diff, Toward Home (+)/Away (-), m/s)"
    ),
    "wrist_vx_gain_m_s": (
        "Wrist Center Velocity X Gain MER->BR "
        "(BR - MER, Central Diff, Toward Home (+), m/s)"
    ),
    "mer_wrist_speed3d_m_s": "Wrist Center 3D Speed at MER (Central Diff Magnitude, m/s)",
    "br_wrist_speed3d_m_s": "Wrist Center 3D Speed at BR (Central Diff Magnitude, m/s)",
    "wrist_speed3d_gain_m_s": (
        "Wrist Center 3D Speed Gain MER->BR (BR - MER, Central Diff Magnitude, m/s)"
    ),
    "ae_mer1_wrist_speed3d_m_s": (
        "Wrist Center 3D Speed at MER+1..MER+2 (Batch AE 2-Point Diff, m/s)"
    ),
    "ae_br_wrist_speed3d_m_s": (
        "Wrist Center 3D Speed at BR-1..BR (Batch AE 2-Point Diff, m/s)"
    ),
    "ae_wrist_speed3d_gain_m_s": (
        "Wrist Center 3D Speed Gain MER+1->BR (Batch AE 2-Point Diff, m/s)"
    ),
    "elbow_angle_x_br": "Elbow Angle X at BR (Flexion (+)/Extension (-), deg)",
    "wrist_to_shoulder_dist_br_m": "Wrist-to-Shoulder 3D Distance in Lab at BR (m)",
    "forearm_angle_to_lab_vertical_br_deg": (
        "Forearm Angle to Lab Vertical (+Z) at BR (0=Vertical Up, 90=Horizontal, deg)"
    ),
    "forearm_sagittal_tilt_br_deg": (
        "Forearm Sagittal Tilt from Lab +Z at BR "
        "(Forward Toward Home (+)/Backward (-), deg)"
    ),
}


def central_vel_3d_rh(
    pts_raw: np.ndarray, t: np.ndarray, idx: int, throws: str
) -> np.ndarray:
    """3D central-difference velocity at frame `idx` in canonical RH lab coordinates (m/s)."""
    if not (0 < idx < len(t) - 1):
        return np.full(3, np.nan, dtype=float)
    dt = float(t[idx + 1] - t[idx - 1])
    if not np.isfinite(dt) or dt <= 0.0:
        return np.full(3, np.nan, dtype=float)
    p_prev = mirror_point_rh(pts_raw[idx - 1], throws)
    p_next = mirror_point_rh(pts_raw[idx + 1], throws)
    return (p_next - p_prev) / dt


def two_point_speed_3d_rh(
    pts_raw: np.ndarray, t: np.ndarray, i0: int, i1: int, throws: str
) -> float:
    """3D 2-point speed magnitude between frames `i0` and `i1` in canonical RH space (m/s)."""
    if not (0 <= i0 < i1 < len(t)):
        return np.nan
    dt = float(t[i1] - t[i0])
    if not np.isfinite(dt) or dt <= 0.0:
        return np.nan
    p0 = mirror_point_rh(pts_raw[i0], throws)
    p1 = mirror_point_rh(pts_raw[i1], throws)
    return float(np.linalg.norm(p1 - p0) / dt)


def eval_corr_pair(
    df_sub: pd.DataFrame,
    ath_sub: pd.DataFrame,
    xcol: str,
    ycol: str,
    zcol: str | None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Compute between-pitcher and within-pitcher r (or partial r) with 2000-boot seed-0 CI."""
    req = [xcol, ycol] + ([zcol] if zcol is not None else [])
    b_cc = ath_sub.dropna(subset=req)
    p_cc = df_sub.dropna(subset=req + ["session"])

    x_b = b_cc[xcol].to_numpy(dtype=float)
    y_b = b_cc[ycol].to_numpy(dtype=float)
    z_b = b_cc[zcol].to_numpy(dtype=float) if zcol is not None else None
    r_b, lo_b, hi_b, pv_b = safe_boot_r_ci(x_b, y_b, z_b)

    if zcol is None:
        r_w, lo_w, hi_w, n_ge2_w, _ = safe_within_pitcher_r(df_sub, xcol, ycol)
    else:
        r_w, lo_w, hi_w, n_ge2_w = safe_within_pitcher_partial_r(df_sub, xcol, ycol, zcol)

    btw = dict(
        level="between",
        n_pitchers=int(len(b_cc)),
        n_pitches=int(len(p_cc)),
        n_pitchers_ge2=np.nan,
        r=r_b,
        ci_lo=lo_b,
        ci_hi=hi_b,
        p_value=pv_b,
    )
    wth = dict(
        level="within",
        n_pitchers=int(p_cc["session"].nunique()),
        n_pitches=int(len(p_cc)),
        n_pitchers_ge2=int(n_ge2_w),
        r=r_w,
        ci_lo=lo_w,
        ci_hi=hi_w,
        p_value=np.nan,
    )
    return btw, wth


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
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}, SPLIT_ABS_R={SPLIT_ABS_R_THRESHOLD}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 24,
    )

    # ---------------- 1. Load POI metrics ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        MER_COL,
        "elbow_flexion_fp",
        "elbow_flexion_mer",
        "arm_slot",
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    hand_valid = bool(poi["p_throws"].isin(["R", "L"]).all())
    hand_unique = bool((poi.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_valid_and_unique_per_session", hand_valid and hand_unique, hand_valid and hand_unique)

    if not (poi_dup == 0 and sess_match and fp_range_ok and hand_valid and hand_unique):
        stop_with_checks("STOP: POI integrity or handedness check failed.")

    poi_pids = set(poi["session_pitch"])

    # ---------------- 2. Load joint_angles.csv & validate elbow_angle_x ----------------
    ang_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "elbow_angle_x",
        "shoulder_angle_z",
    ]
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang["session_pitch"] = ang["session_pitch"].astype(str)
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}
    add_bool_check(
        "joint_angles_session_pitch_matches_poi",
        f"{len(ang_grp)} vs {len(poi_pids)}",
        set(ang_grp.keys()) == poi_pids,
    )
    if set(ang_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and joint_angles.csv.")

    ang_fp_mismatch = 0
    ang_order_bad = 0
    ang_br_snaps_ms: list[float] = []
    ang_rows: list[dict[str, object]] = []

    for row in poi[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp[sp]
        t = g["time"].to_numpy(dtype=float)

        fp_t = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_t = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_t = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            ang_fp_mismatch += 1
        if not (np.isfinite(fp_t) and np.isfinite(mer_t) and np.isfinite(br_t) and fp_t < mer_t < br_t):
            ang_order_bad += 1

        i_fp = near(t, fp_t) if np.isfinite(fp_t) else -1
        i_mer = near(t, mer_t) if np.isfinite(mer_t) else -1
        i_br = near(t, br_t) if np.isfinite(br_t) else -1
        if i_br >= 0:
            ang_br_snaps_ms.append(abs(float(t[i_br]) - br_t) * 1000.0)

        ang_rows.append(
            dict(
                session_pitch=sp,
                MER_time=mer_t,
                BR_time=br_t,
                t_ang_mer=float(t[i_mer]) if i_mer >= 0 else np.nan,
                t_ang_br=float(t[i_br]) if i_br >= 0 else np.nan,
                elbow_angle_x_fp_sig=float(g["elbow_angle_x"].iat[i_fp]) if i_fp >= 0 else np.nan,
                elbow_angle_x_mer_sig=float(g["elbow_angle_x"].iat[i_mer]) if i_mer >= 0 else np.nan,
                elbow_angle_x_br=float(g["elbow_angle_x"].iat[i_br]) if i_br >= 0 else np.nan,
                shoulder_angle_z_mer_sig=float(g["shoulder_angle_z"].iat[i_mer]) if i_mer >= 0 else np.nan,
            )
        )

    df = poi.merge(pd.DataFrame(ang_rows), on="session_pitch", how="left", validate="one_to_one")
    add_bool_check("fp_poi_time_matches_joint_angles", ang_fp_mismatch == 0, ang_fp_mismatch == 0)
    add_bool_check("event_order_fp_lt_mer_lt_br_joint_angles", ang_order_bad == 0, ang_order_bad == 0)
    max_ang_br_snap = float(np.max(ang_br_snaps_ms)) if ang_br_snaps_ms else np.nan
    add_bool_check(
        "joint_angles_br_snap_max_ms",
        f"{max_ang_br_snap:.4f}",
        np.isfinite(max_ang_br_snap) and max_ang_br_snap < SNAP_MAX_TOL_MS,
    )

    # Validate elbow_angle_x (Flexion (+)/Extension (-)) at FP & MER and shoulder_angle_z at MER
    r_efp, mad_efp, n_efp = match_stats(df["elbow_angle_x_fp_sig"], df["elbow_flexion_fp"])
    r_efp_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "elbow_angle_x_fp_sig"],
        df.loc[df["p_throws"] == "R", "elbow_flexion_fp"],
    )
    r_efp_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "elbow_angle_x_fp_sig"],
        df.loc[df["p_throws"] == "L", "elbow_flexion_fp"],
    )
    efp_ok = bool(
        np.isfinite(r_efp)
        and r_efp > ANGLE_MATCH_R_THRESHOLD
        and np.isfinite(r_efp_r)
        and r_efp_r > ANGLE_MATCH_R_THRESHOLD
        and np.isfinite(r_efp_l)
        and r_efp_l > ANGLE_MATCH_R_THRESHOLD
        and np.isfinite(mad_efp)
        and mad_efp < ANGLE_MATCH_MAD_TOL
    )
    add_bool_check(
        "validate_elbow_angle_x_fp_vs_poi",
        f"r={r_efp:.6f} (R={r_efp_r:.6f}, L={r_efp_l:.6f}), med|d|={mad_efp:.4f} deg (n={n_efp})",
        efp_ok,
    )

    r_emer, mad_emer, n_emer = match_stats(df["elbow_angle_x_mer_sig"], df["elbow_flexion_mer"])
    r_emer_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "elbow_angle_x_mer_sig"],
        df.loc[df["p_throws"] == "R", "elbow_flexion_mer"],
    )
    r_emer_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "elbow_angle_x_mer_sig"],
        df.loc[df["p_throws"] == "L", "elbow_flexion_mer"],
    )
    emer_ok = bool(
        np.isfinite(r_emer)
        and r_emer > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_emer_r)
        and r_emer_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_emer_l)
        and r_emer_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "validate_elbow_angle_x_mer_vs_poi",
        f"r={r_emer:.6f} (R={r_emer_r:.6f}, L={r_emer_l:.6f}), med|d|={mad_emer:.4f} deg (n={n_emer})",
        emer_ok,
    )

    r_shz, mad_shz, n_shz = match_stats(df["shoulder_angle_z_mer_sig"], df[MER_COL])
    shz_ok = bool(np.isfinite(r_shz) and r_shz > PEAK_MATCH_R_THRESHOLD)
    add_bool_check(
        "validate_shoulder_angle_z_mer_vs_poi",
        f"r={r_shz:.6f}, med|d|={mad_shz:.4f} deg (n={n_shz})",
        shz_ok,
    )

    if not (ang_fp_mismatch == 0 and ang_order_bad == 0 and efp_ok and emer_ok and shz_ok):
        stop_with_checks("STOP: joint_angles event or angle validation failed.")

    # ---------------- 3. Load landmarks.csv & compute wrist speed + BR geometry ----------------
    lm_coord_cols = [f"{p}_{ax}" for p in LANDMARK_POINTS for ax in "xyz"]
    lm_cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"] + lm_coord_cols
    lm = pd.read_csv(DATA_DIR / "full_sig" / "landmarks.csv", usecols=lambda c: c in lm_cols)
    require_cols(lm, lm_cols, "landmarks.csv")
    lm["session_pitch"] = lm["session_pitch"].astype(str)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}
    add_bool_check(
        "landmarks_session_pitch_matches_poi",
        f"{len(lm_grp)} vs {len(poi_pids)}",
        set(lm_grp.keys()) == poi_pids,
    )
    if set(lm_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and landmarks.csv.")

    lm_fp_mismatch = 0
    lm_mer_mismatch = 0
    lm_br_mismatch = 0
    lm_time_nonmono = 0
    lm_mer_grid_mismatch = 0
    lm_br_grid_mismatch = 0
    raw_hand_br_mismatch = 0
    mirrored_hand_br_mismatch = 0
    n_non_interior_central = 0
    n_ae_window_short = 0
    n_tri_ineq_bad = 0
    lm_mer_snaps_ms: list[float] = []
    lm_br_snaps_ms: list[float] = []
    grid_vs_event_diff_ms: list[float] = []
    lm_rows: list[dict[str, object]] = []

    for row in df[
        ["session_pitch", "p_throws", "fp_poi_time", "MER_time", "BR_time", "t_ang_mer", "t_ang_br"]
    ].itertuples(index=False):
        sp = row.session_pitch
        throws = str(row.p_throws)
        fp_ref = float(row.fp_poi_time)
        mer_ref = float(row.MER_time)
        br_ref = float(row.BR_time)
        t_ang_mer = float(row.t_ang_mer)
        t_ang_br = float(row.t_ang_br)

        g = lm_grp[sp]
        t_lm = g["time"].to_numpy(dtype=float)
        if not (len(t_lm) >= 5 and np.all(np.diff(t_lm) > 0.0)):
            lm_time_nonmono += 1

        fp_lm = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_lm = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_lm = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if abs(fp_ref - fp_lm) > 1e-4:
            lm_fp_mismatch += 1
        if abs(mer_ref - mer_lm) > 1e-4:
            lm_mer_mismatch += 1
        if abs(br_ref - br_lm) > 1e-4:
            lm_br_mismatch += 1

        i_mer = near(t_lm, mer_lm)
        i_br = near(t_lm, br_lm)
        mer_snap_ms = abs(float(t_lm[i_mer]) - mer_lm) * 1000.0
        br_snap_ms = abs(float(t_lm[i_br]) - br_lm) * 1000.0
        lm_mer_snaps_ms.append(mer_snap_ms)
        lm_br_snaps_ms.append(br_snap_ms)

        if abs(float(t_lm[i_mer]) - t_ang_mer) > 1e-4:
            lm_mer_grid_mismatch += 1
        if abs(float(t_lm[i_br]) - t_ang_br) > 1e-4:
            lm_br_grid_mismatch += 1

        mer_br_ms = (br_lm - mer_lm) * 1000.0
        mer_br_grid_ms = (float(t_lm[i_br]) - float(t_lm[i_mer])) * 1000.0
        grid_vs_event_diff_ms.append(abs(mer_br_ms - mer_br_grid_ms))

        sh_raw = g[["shoulder_jc_x", "shoulder_jc_y", "shoulder_jc_z"]].to_numpy(dtype=float)
        el_raw = g[["elbow_jc_x", "elbow_jc_y", "elbow_jc_z"]].to_numpy(dtype=float)
        wr_raw = g[["wrist_jc_x", "wrist_jc_y", "wrist_jc_z"]].to_numpy(dtype=float)
        gsh_raw = g[
            ["glove_shoulder_jc_x", "glove_shoulder_jc_y", "glove_shoulder_jc_z"]
        ].to_numpy(dtype=float)

        # Verify raw unmirrored vs canonical RH mirrored handedness at BR
        dy_raw = float(sh_raw[i_br, 1] - gsh_raw[i_br, 1])
        expected_raw_sign = -1.0 if throws == "R" else 1.0
        if not np.isfinite(dy_raw) or np.sign(dy_raw) != expected_raw_sign:
            raw_hand_br_mismatch += 1
        sh_rh_br = mirror_point_rh(sh_raw[i_br], throws)
        gsh_rh_br = mirror_point_rh(gsh_raw[i_br], throws)
        if not (sh_rh_br[1] < gsh_rh_br[1]):
            mirrored_hand_br_mismatch += 1

        # Wrist velocities (central difference at MER and BR)
        if not (0 < i_mer < i_br < len(t_lm) - 1):
            n_non_interior_central += 1
        v_mer = central_vel_3d_rh(wr_raw, t_lm, i_mer, throws)
        v_br = central_vel_3d_rh(wr_raw, t_lm, i_br, throws)

        mer_vx = float(v_mer[0])
        br_vx = float(v_br[0])
        vx_gain = br_vx - mer_vx
        br_vz = float(v_br[2])

        mer_s3d = float(np.linalg.norm(v_mer)) if np.all(np.isfinite(v_mer)) else np.nan
        br_s3d = float(np.linalg.norm(v_br)) if np.all(np.isfinite(v_br)) else np.nan
        s3d_gain = br_s3d - mer_s3d

        # Exact batch_ae companion: 2-point 3D speed from MER+1..MER+2 to BR-1..BR
        if i_mer + 2 < i_br - 1:
            ae_mer1 = two_point_speed_3d_rh(wr_raw, t_lm, i_mer + 1, i_mer + 2, throws)
            ae_br = two_point_speed_3d_rh(wr_raw, t_lm, i_br - 1, i_br, throws)
            ae_gain = ae_br - ae_mer1
        else:
            n_ae_window_short += 1
            ae_mer1 = np.nan
            ae_br = np.nan
            ae_gain = np.nan

        # BR release geometry in canonical RH lab coordinates
        el_rh_br = mirror_point_rh(el_raw[i_br], throws)
        wr_rh_br = mirror_point_rh(wr_raw[i_br], throws)

        ws_dist = float(np.linalg.norm(wr_rh_br - sh_rh_br))
        hum_len = float(np.linalg.norm(el_rh_br - sh_rh_br))
        fa_hat, fa_len = unit_vec(wr_rh_br - el_rh_br)
        if not (
            np.isfinite(ws_dist)
            and np.isfinite(hum_len)
            and np.isfinite(fa_len)
            and 0.25 < ws_dist <= hum_len + fa_len + 1e-9
        ):
            n_tri_ineq_bad += 1

        if np.all(np.isfinite(fa_hat)):
            fa_vert_deg = float(
                np.degrees(np.arccos(np.clip(float(np.dot(fa_hat, LAB_UP)), -1.0, 1.0)))
            )
            fa_sag_deg = float(np.degrees(np.arctan2(float(fa_hat[0]), float(fa_hat[2]))))
        else:
            fa_vert_deg = np.nan
            fa_sag_deg = np.nan

        lm_rows.append(
            dict(
                session_pitch=sp,
                lm_mer_snap_ms=mer_snap_ms,
                lm_br_snap_ms=br_snap_ms,
                mer_br_ms=mer_br_ms,
                mer_br_grid_ms=mer_br_grid_ms,
                mer_wrist_vx_m_s=mer_vx,
                br_wrist_vx_m_s=br_vx,
                wrist_vx_gain_m_s=vx_gain,
                br_wrist_vz_m_s=br_vz,
                mer_wrist_speed3d_m_s=mer_s3d,
                br_wrist_speed3d_m_s=br_s3d,
                wrist_speed3d_gain_m_s=s3d_gain,
                ae_mer1_wrist_speed3d_m_s=ae_mer1,
                ae_br_wrist_speed3d_m_s=ae_br,
                ae_wrist_speed3d_gain_m_s=ae_gain,
                wrist_to_shoulder_dist_br_m=ws_dist,
                humerus_len_br_m=hum_len,
                forearm_len_br_m=fa_len,
                forearm_angle_to_lab_vertical_br_deg=fa_vert_deg,
                forearm_sagittal_tilt_br_deg=fa_sag_deg,
            )
        )

    df = df.merge(pd.DataFrame(lm_rows), on="session_pitch", how="left", validate="one_to_one")

    # ---------------- 4. Landmark & Geometry Validation Checks ----------------
    max_lm_mer_snap = float(np.max(lm_mer_snaps_ms)) if lm_mer_snaps_ms else np.nan
    max_lm_br_snap = float(np.max(lm_br_snaps_ms)) if lm_br_snaps_ms else np.nan
    max_grid_event_diff = float(np.max(grid_vs_event_diff_ms)) if grid_vs_event_diff_ms else np.nan

    add_bool_check("fp_poi_time_matches_landmarks", lm_fp_mismatch == 0, lm_fp_mismatch == 0)
    add_bool_check("mer_time_matches_landmarks", lm_mer_mismatch == 0, lm_mer_mismatch == 0)
    add_bool_check("br_time_matches_landmarks", lm_br_mismatch == 0, lm_br_mismatch == 0)
    add_bool_check("landmarks_time_strictly_increasing", lm_time_nonmono == 0, lm_time_nonmono == 0)
    add_bool_check(
        "landmarks_and_joint_angles_same_mer_and_br_samples",
        f"mer_bad={lm_mer_grid_mismatch}, br_bad={lm_br_grid_mismatch}",
        lm_mer_grid_mismatch == 0 and lm_br_grid_mismatch == 0,
    )
    add_bool_check(
        "landmarks_mer_br_snap_max_ms",
        f"mer={max_lm_mer_snap:.4f}, br={max_lm_br_snap:.4f} (strict<{STRICT_SNAP_TOL_MS})",
        np.isfinite(max_lm_mer_snap)
        and np.isfinite(max_lm_br_snap)
        and max_lm_mer_snap < SNAP_MAX_TOL_MS
        and max_lm_br_snap < SNAP_MAX_TOL_MS,
    )
    add_check(
        "mer_br_event_vs_grid_max_diff_ms",
        f"{max_grid_event_diff:.4f}",
        "PASS" if np.isfinite(max_grid_event_diff) and max_grid_event_diff < 0.30 else "INFO",
    )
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
    add_bool_check(
        "central_diff_frames_strictly_interior",
        f"bad={n_non_interior_central}",
        n_non_interior_central == 0,
    )
    add_bool_check(
        "batch_ae_mer1_window_valid_all_pitches",
        f"short={n_ae_window_short}",
        n_ae_window_short == 0,
    )
    add_bool_check(
        "br_wrist_to_shoulder_triangle_inequality",
        f"bad={n_tri_ineq_bad}",
        n_tri_ineq_bad == 0,
    )

    r_fa_slot, _, n_fa_slot = match_stats(
        df["forearm_angle_to_lab_vertical_br_deg"], df["arm_slot"]
    )
    add_check(
        "info_forearm_angle_to_lab_vertical_vs_poi_arm_slot",
        f"r={r_fa_slot:+.4f} (n={n_fa_slot})",
        "INFO",
    )

    hard_fail = (
        lm_fp_mismatch > 0
        or lm_mer_mismatch > 0
        or lm_br_mismatch > 0
        or lm_time_nonmono > 0
        or lm_mer_grid_mismatch > 0
        or lm_br_grid_mismatch > 0
        or raw_hand_br_mismatch > 0
        or mirrored_hand_br_mismatch > 0
        or n_non_interior_central > 0
        or n_tri_ineq_bad > 0
    )
    if hard_fail:
        stop_with_checks("STOP: landmark alignment, handedness mirroring, or geometry check failed.")

    # ---------------- 5. Build pitcher means ----------------
    agg_cols = [
        SPEED_COL,
        "mer_br_ms",
        "mer_br_grid_ms",
        "mer_wrist_vx_m_s",
        "br_wrist_vx_m_s",
        "wrist_vx_gain_m_s",
        "br_wrist_vz_m_s",
        "mer_wrist_speed3d_m_s",
        "br_wrist_speed3d_m_s",
        "wrist_speed3d_gain_m_s",
        "ae_mer1_wrist_speed3d_m_s",
        "ae_br_wrist_speed3d_m_s",
        "ae_wrist_speed3d_gain_m_s",
        "elbow_angle_x_br",
        "wrist_to_shoulder_dist_br_m",
        "forearm_angle_to_lab_vertical_br_deg",
        "forearm_sagittal_tilt_br_deg",
        "arm_slot",
    ]
    ath = df.groupby("session", sort=True)[agg_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = int(len(ath))
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_bool_check(
        "sample_counts",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L)",
        len(df) == 411 and n_pitchers == 100,
    )

    # ---------------- 6. Items 1 & 2: Full-Sample Between & Within Correlations ----------------
    # Tuple format: (section, metric_family, is_primary, pair_key, xcol, ycol, zcol)
    corr_specs: list[tuple[str, str, bool, str, str, str, str | None]] = [
        # Item 1 (primary: exact batch_ak/al/am home-plate +x central diff)
        ("item1_speed", "vx_home_ak_am", True, "speed_vs_mer_wrist_vx", "mer_wrist_vx_m_s", SPEED_COL, None),
        ("item1_speed", "vx_home_ak_am", True, "speed_vs_br_wrist_vx", "br_wrist_vx_m_s", SPEED_COL, None),
        ("item1_speed", "vx_home_ak_am", True, "speed_vs_wrist_vx_gain", "wrist_vx_gain_m_s", SPEED_COL, None),
        (
            "item1_speed",
            "vx_home_ak_am",
            True,
            "speed_vs_br_wrist_vx_given_mer",
            "br_wrist_vx_m_s",
            SPEED_COL,
            "mer_wrist_vx_m_s",
        ),
        # Item 1 (companion: 3D central-difference speed magnitude)
        ("item1_speed", "speed3d_central", False, "speed_vs_mer_wrist_speed3d", "mer_wrist_speed3d_m_s", SPEED_COL, None),
        ("item1_speed", "speed3d_central", False, "speed_vs_br_wrist_speed3d", "br_wrist_speed3d_m_s", SPEED_COL, None),
        ("item1_speed", "speed3d_central", False, "speed_vs_wrist_speed3d_gain", "wrist_speed3d_gain_m_s", SPEED_COL, None),
        (
            "item1_speed",
            "speed3d_central",
            False,
            "speed_vs_br_wrist_speed3d_given_mer",
            "br_wrist_speed3d_m_s",
            SPEED_COL,
            "mer_wrist_speed3d_m_s",
        ),
        # Item 1 (companion: exact batch_ae MER+1..MER+2 -> BR-1..BR 3D speed)
        ("item1_speed", "speed3d_ae_mer1", False, "speed_vs_ae_mer1_wrist_speed3d", "ae_mer1_wrist_speed3d_m_s", SPEED_COL, None),
        ("item1_speed", "speed3d_ae_mer1", False, "speed_vs_ae_br_wrist_speed3d", "ae_br_wrist_speed3d_m_s", SPEED_COL, None),
        ("item1_speed", "speed3d_ae_mer1", False, "speed_vs_ae_wrist_speed3d_gain", "ae_wrist_speed3d_gain_m_s", SPEED_COL, None),
        (
            "item1_speed",
            "speed3d_ae_mer1",
            False,
            "speed_vs_ae_br_wrist_speed3d_given_mer1",
            "ae_br_wrist_speed3d_m_s",
            SPEED_COL,
            "ae_mer1_wrist_speed3d_m_s",
        ),
        # Item 1 (companion: duration & BR geometry vs pitch speed)
        ("item1_speed_geom", "timing_geom", False, "speed_vs_mer_br_ms", "mer_br_ms", SPEED_COL, None),
        ("item1_speed_geom", "timing_geom", False, "speed_vs_elbow_angle_x_br", "elbow_angle_x_br", SPEED_COL, None),
        ("item1_speed_geom", "timing_geom", False, "speed_vs_wrist_to_shoulder_dist_br", "wrist_to_shoulder_dist_br_m", SPEED_COL, None),
        ("item1_speed_geom", "timing_geom", False, "speed_vs_forearm_angle_vert_br", "forearm_angle_to_lab_vertical_br_deg", SPEED_COL, None),
        # Item 2 (primary: MER->BR duration vs wrist vx at MER, gain, BR, gain|MER, and 3 BR geometry vars)
        ("item2_duration", "vx_home_ak_am", True, "mer_br_vs_mer_wrist_vx", "mer_br_ms", "mer_wrist_vx_m_s", None),
        ("item2_duration", "vx_home_ak_am", True, "mer_br_vs_wrist_vx_gain", "mer_br_ms", "wrist_vx_gain_m_s", None),
        ("item2_duration", "vx_home_ak_am", True, "mer_br_vs_br_wrist_vx", "mer_br_ms", "br_wrist_vx_m_s", None),
        (
            "item2_duration",
            "vx_home_ak_am",
            True,
            "mer_br_vs_wrist_vx_gain_given_mer",
            "mer_br_ms",
            "wrist_vx_gain_m_s",
            "mer_wrist_vx_m_s",
        ),
        ("item2_duration", "br_geometry", True, "mer_br_vs_elbow_angle_x_br", "mer_br_ms", "elbow_angle_x_br", None),
        ("item2_duration", "br_geometry", True, "mer_br_vs_wrist_to_shoulder_dist_br", "mer_br_ms", "wrist_to_shoulder_dist_br_m", None),
        ("item2_duration", "br_geometry", True, "mer_br_vs_forearm_angle_vert_br", "mer_br_ms", "forearm_angle_to_lab_vertical_br_deg", None),
        # Item 2 (companion: 3D central diff, batch_ae MER+1, and sagittal forearm tilt)
        ("item2_duration", "speed3d_central", False, "mer_br_vs_mer_wrist_speed3d", "mer_br_ms", "mer_wrist_speed3d_m_s", None),
        ("item2_duration", "speed3d_central", False, "mer_br_vs_wrist_speed3d_gain", "mer_br_ms", "wrist_speed3d_gain_m_s", None),
        ("item2_duration", "speed3d_central", False, "mer_br_vs_br_wrist_speed3d", "mer_br_ms", "br_wrist_speed3d_m_s", None),
        (
            "item2_duration",
            "speed3d_central",
            False,
            "mer_br_vs_wrist_speed3d_gain_given_mer",
            "mer_br_ms",
            "wrist_speed3d_gain_m_s",
            "mer_wrist_speed3d_m_s",
        ),
        ("item2_duration", "speed3d_ae_mer1", False, "mer_br_vs_ae_mer1_wrist_speed3d", "mer_br_ms", "ae_mer1_wrist_speed3d_m_s", None),
        ("item2_duration", "speed3d_ae_mer1", False, "mer_br_vs_ae_wrist_speed3d_gain", "mer_br_ms", "ae_wrist_speed3d_gain_m_s", None),
        ("item2_duration", "speed3d_ae_mer1", False, "mer_br_vs_ae_br_wrist_speed3d", "mer_br_ms", "ae_br_wrist_speed3d_m_s", None),
        ("item2_duration", "br_geometry_diag", False, "mer_br_vs_forearm_sagittal_tilt_br", "mer_br_ms", "forearm_sagittal_tilt_br_deg", None),
    ]

    corr_rows: list[dict[str, object]] = []
    for section, family, is_primary, key, xcol, ycol, zcol in corr_specs:
        btw, wth = eval_corr_pair(df, ath, xcol, ycol, zcol)
        meta = dict(
            section=section,
            metric_family=family,
            is_primary=is_primary,
            stat_type="partial_r" if zcol is not None else "pearson_r",
            pair_key=key,
            x_col=xcol,
            y_col=ycol,
            control_col=zcol if zcol is not None else "",
            x_label=METRIC_LABELS.get(xcol, xcol),
            y_label=METRIC_LABELS.get(ycol, ycol),
            control_label=METRIC_LABELS.get(zcol, zcol) if zcol is not None else "",
        )
        corr_rows.append({**meta, **btw})
        corr_rows.append({**meta, **wth})

    corr_df = pd.DataFrame(corr_rows)

    # Cross-check replication against batch_ak q94 (-0.385) and batch_am q104 (-0.694)
    q94_r = float(
        corr_df.loc[
            (corr_df["pair_key"] == "mer_br_vs_br_wrist_vx") & (corr_df["level"] == "within"),
            "r",
        ].iloc[0]
    )
    q104_r = float(
        corr_df.loc[
            (corr_df["pair_key"] == "mer_br_vs_wrist_vx_gain_given_mer")
            & (corr_df["level"] == "within"),
            "r",
        ].iloc[0]
    )
    add_bool_check(
        "replicate_batch_ak_q94_within_mer_br_vs_br_wrist_vx",
        f"r={q94_r:+.4f} (expected ~ -0.385)",
        np.isfinite(q94_r) and abs(q94_r - (-0.385)) < 0.005,
    )
    add_bool_check(
        "replicate_batch_am_q104_within_mer_br_vs_vx_gain_given_mer",
        f"r={q104_r:+.4f} (expected ~ -0.694)",
        np.isfinite(q104_r) and abs(q104_r - (-0.694)) < 0.005,
    )

    # ---------------- 7. Item 3: Split-Half (seed=24) for within |r| > 0.15 ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    h1_sessions = sessions[:half_n]
    h2_sessions = sessions[half_n:]
    df_h1 = df[df["session"].isin(h1_sessions)]
    df_h2 = df[df["session"].isin(h2_sessions)]

    add_bool_check(
        "split_half_sizes_seed24",
        f"H1={len(h1_sessions)} ({len(df_h1)}p), H2={len(h2_sessions)} ({len(df_h2)}p)",
        len(h1_sessions) == 50 and len(h2_sessions) == 50,
    )

    within_triggered = corr_df[
        (corr_df["level"] == "within")
        & corr_df["r"].notna()
        & (corr_df["r"].abs() > SPLIT_ABS_R_THRESHOLD)
    ]

    split_cols = [
        "section",
        "metric_family",
        "is_primary",
        "stat_type",
        "pair_key",
        "x_col",
        "y_col",
        "control_col",
        "split_seed",
        "full_r",
        "full_ci_lo",
        "full_ci_hi",
        "h1_n_pitches",
        "h1_n_pitchers_ge2",
        "h1_r",
        "h1_ci_lo",
        "h1_ci_hi",
        "h2_n_pitches",
        "h2_n_pitchers_ge2",
        "h2_r",
        "h2_ci_lo",
        "h2_ci_hi",
        "same_sign_both_halves",
        "both_halves_ci_excl_zero",
    ]
    split_rows: list[dict[str, object]] = []
    for row in within_triggered.itertuples(index=False):
        xcol = str(row.x_col)
        ycol = str(row.y_col)
        zcol = str(row.control_col) if str(row.control_col) != "" else None
        req = [xcol, ycol] + ([zcol] if zcol is not None else [])

        if zcol is None:
            r1, lo1, hi1, n1_ge2, _ = safe_within_pitcher_r(df_h1, xcol, ycol)
            r2, lo2, hi2, n2_ge2, _ = safe_within_pitcher_r(df_h2, xcol, ycol)
        else:
            r1, lo1, hi1, n1_ge2 = safe_within_pitcher_partial_r(df_h1, xcol, ycol, zcol)
            r2, lo2, hi2, n2_ge2 = safe_within_pitcher_partial_r(df_h2, xcol, ycol, zcol)

        n1_p = int(len(df_h1.dropna(subset=req + ["session"])))
        n2_p = int(len(df_h2.dropna(subset=req + ["session"])))
        r_full = float(row.r)
        same_sign = bool(
            np.isfinite(r1)
            and np.isfinite(r2)
            and np.sign(r1) == np.sign(r2) == np.sign(r_full)
        )
        both_ci_excl = bool(
            np.isfinite(lo1)
            and np.isfinite(hi1)
            and np.isfinite(lo2)
            and np.isfinite(hi2)
            and ((lo1 > 0.0 and lo2 > 0.0) or (hi1 < 0.0 and hi2 < 0.0))
        )
        split_rows.append(
            dict(
                section=row.section,
                metric_family=row.metric_family,
                is_primary=bool(row.is_primary),
                stat_type=row.stat_type,
                pair_key=row.pair_key,
                x_col=xcol,
                y_col=ycol,
                control_col=zcol if zcol is not None else "",
                split_seed=SPLIT_SEED,
                full_r=r_full,
                full_ci_lo=float(row.ci_lo),
                full_ci_hi=float(row.ci_hi),
                h1_n_pitches=n1_p,
                h1_n_pitchers_ge2=int(n1_ge2),
                h1_r=r1,
                h1_ci_lo=lo1,
                h1_ci_hi=hi1,
                h2_n_pitches=n2_p,
                h2_n_pitchers_ge2=int(n2_ge2),
                h2_r=r2,
                h2_ci_lo=lo2,
                h2_ci_hi=hi2,
                same_sign_both_halves=same_sign,
                both_halves_ci_excl_zero=both_ci_excl,
            )
        )

    split_df = pd.DataFrame(split_rows, columns=split_cols)

    # ---------------- 8. Save 4 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "lm_mer_snap_ms",
        "lm_br_snap_ms",
        "mer_br_ms",
        "mer_br_grid_ms",
        "mer_wrist_vx_m_s",
        "br_wrist_vx_m_s",
        "wrist_vx_gain_m_s",
        "br_wrist_vz_m_s",
        "mer_wrist_speed3d_m_s",
        "br_wrist_speed3d_m_s",
        "wrist_speed3d_gain_m_s",
        "ae_mer1_wrist_speed3d_m_s",
        "ae_br_wrist_speed3d_m_s",
        "ae_wrist_speed3d_gain_m_s",
        "elbow_angle_x_br",
        "wrist_to_shoulder_dist_br_m",
        "humerus_len_br_m",
        "forearm_len_br_m",
        "forearm_angle_to_lab_vertical_br_deg",
        "forearm_sagittal_tilt_br_deg",
        "arm_slot",
    ]
    checks_df = pd.DataFrame(checks)
    df[per_pitch_cols].to_csv(
        OUT_DIR / "per_pitch_mer_br_wrist_speed.csv", index=False, encoding="utf-8-sig"
    )
    corr_df.to_csv(OUT_DIR / "correlations_full.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_within.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 9. Compact stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"q94_wth={q94_r:+.3f}, q104_wth={q104_r:+.3f}"
    )
    print(
        f"Pitcher means: mer_br={ath['mer_br_ms'].mean():.1f}ms (SD {ath['mer_br_ms'].std(ddof=1):.1f}) | "
        f"vx MER={ath['mer_wrist_vx_m_s'].mean():.2f}, BR={ath['br_wrist_vx_m_s'].mean():.2f}, "
        f"gain={ath['wrist_vx_gain_m_s'].mean():+.2f} m/s | "
        f"3D MER={ath['mer_wrist_speed3d_m_s'].mean():.2f}, BR={ath['br_wrist_speed3d_m_s'].mean():.2f}, "
        f"gain={ath['wrist_speed3d_gain_m_s'].mean():+.2f} m/s"
    )
    print(
        f"BR geometry (pitcher means): elbow_x={ath['elbow_angle_x_br'].mean():.1f} deg, "
        f"wrist_shoulder_dist={ath['wrist_to_shoulder_dist_br_m'].mean():.3f} m, "
        f"forearm_to_vert={ath['forearm_angle_to_lab_vertical_br_deg'].mean():.1f} deg"
    )

    def _fmt(key: str, level: str) -> str:
        sub = corr_df[(corr_df["pair_key"] == key) & (corr_df["level"] == level)].iloc[0]
        return f"{sub['r']:+.3f} [{sub['ci_lo']:+.3f},{sub['ci_hi']:+.3f}]"

    print("Item 1 (pitch_speed_mph vs wrist speed; boot 2000 seed 0):")
    for key in [
        "speed_vs_mer_wrist_vx",
        "speed_vs_br_wrist_vx",
        "speed_vs_wrist_vx_gain",
        "speed_vs_br_wrist_vx_given_mer",
        "speed_vs_mer_wrist_speed3d",
        "speed_vs_br_wrist_speed3d",
        "speed_vs_wrist_speed3d_gain",
        "speed_vs_br_wrist_speed3d_given_mer",
        "speed_vs_ae_wrist_speed3d_gain",
        "speed_vs_mer_br_ms",
        "speed_vs_elbow_angle_x_br",
        "speed_vs_wrist_to_shoulder_dist_br",
        "speed_vs_forearm_angle_vert_br",
    ]:
        print(f"  {key:38s} | BTW {_fmt(key, 'between')} | WTH {_fmt(key, 'within')}")

    print("Item 2 (mer_br_ms vs wrist speed & BR release geometry):")
    for key in [
        "mer_br_vs_mer_wrist_vx",
        "mer_br_vs_wrist_vx_gain",
        "mer_br_vs_br_wrist_vx",
        "mer_br_vs_wrist_vx_gain_given_mer",
        "mer_br_vs_mer_wrist_speed3d",
        "mer_br_vs_wrist_speed3d_gain",
        "mer_br_vs_br_wrist_speed3d",
        "mer_br_vs_elbow_angle_x_br",
        "mer_br_vs_wrist_to_shoulder_dist_br",
        "mer_br_vs_forearm_angle_vert_br",
    ]:
        print(f"  {key:38s} | BTW {_fmt(key, 'between')} | WTH {_fmt(key, 'within')}")

    print(f"Item 3 (within split-half seed={SPLIT_SEED}, |r|>{SPLIT_ABS_R_THRESHOLD:.2f}, n={len(split_df)}):")
    for r in split_df.itertuples(index=False):
        print(
            f"  {r.pair_key:38s} | FULL {r.full_r:+.3f} | "
            f"H1 {r.h1_r:+.3f} [{r.h1_ci_lo:+.3f},{r.h1_ci_hi:+.3f}] | "
            f"H2 {r.h2_r:+.3f} [{r.h2_ci_lo:+.3f},{r.h2_ci_hi:+.3f}] | "
            f"bothCI={r.both_halves_ci_excl_zero}"
        )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
