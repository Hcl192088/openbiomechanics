"""Decompose peak hip-shoulder separation into pelvis vs torso rotation and test pre-stated sources.

Question:
  Where does peak hip-shoulder separation (`torso_pelvis_angle_z`, max in [pkh_time, BR_time];
  peaks ~17 ms before `fp_poi_time`) come from?

Definitions (reusing helpers and conventions from `analyze_separation_closing_sources.py`
and `analyze_separation_timing.py`):
  - Event times: PKH = `pkh_time`, FP = `fp_poi_time` (never `fp_10_time`/`fp_100_time`),
    BR = `BR_time`; 360 Hz nearest-sample alignment.
  - Peak separation: `t_maxsep = argmax(torso_pelvis_angle_z)` in `[pkh_time, BR_time]`.
  - Angle decomposition at `t_maxsep`:
      sep_max ~= pelvis_at_maxsep - torso_at_maxsep
      decomp_resid_maxsep = sep_max - (pelvis_at_maxsep - torso_at_maxsep)
    where `pelvis_angle_z` and `torso_angle_z` are axial rotation toward (+)/away (-) from
    home plate (left-handers already mirrored in full-signal joint angles/velos).
  - Variance shares (between pitchers on pitcher means; within pitchers on pitcher-centred
    pitches; pitcher-cluster bootstrap N=2000, seed=0):
      pelvis_share =  cov(sep, pelvis) / var(sep)   (more open pelvis)
      torso_share  = -cov(sep, torso)  / var(sep)   (more closed torso)
      resid_share  =  cov(sep, resid)  / var(sep)   (3D Euler residual; sum == 1.0)
  - Pre-stated candidates (7):
      1. pelvis_velo_z_fp_m20f : pelvis_velo_z at FP - 20 frames (360 Hz, deg/s)
      2. stride_angle          : POI stride_angle (+ = cross-body stride, deg)
      3. shoulder_ha_fp        : shoulder_angle_x at FP (Horizontal Ab (+)/Adduction (-), deg)
      4. glove_shoulder_abd_fp : glove_shoulder_angle_y at FP (deg; empirically checked vs POI
                                 glove_shoulder_abduction_fp and README convention)
      5. glove_arm_height_fp   : glove_wrist_jc_z - glove_shoulder_jc_z at FP from landmarks.csv
                                 (m; lab +z is upward for all pitches; landmarks not mirrored)
      6. torso_lat_tilt_fp     : torso_angle_y at FP (Glove Side (+)/Throwing Side (-), deg)
      7. session_height_m      : metadata body height (m; constant within pitcher)
  - Split-half: sorted sessions shuffled with `np.random.default_rng(35)` for the top 2
    candidates per part (by full-sample |r_between|).

Outputs (4 CSVs) in:
  baseball_pitching/code/py/separation_sources_outputs/
    1. per_pitch.csv
    2. variance_decomposition.csv
    3. correlations.csv
    4. split_half.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_separation_closing_sources import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_r_ci,
    near,
    pearson_r,
    require_cols,
    within_pitcher_r,
)
from analyze_separation_timing import within_pitcher_partial_r

OUT_DIR = HERE / "separation_sources_outputs"
SPLIT_SEED = 35
EARLY_FRAMES = 20

CANDIDATE_SPECS: list[tuple[str, str]] = [
    ("pelvis_velo_z_fp_m20f", "pelvis_candidate"),
    ("stride_angle", "pelvis_candidate"),
    ("shoulder_ha_fp", "torso_candidate"),
    ("glove_shoulder_abd_fp", "torso_candidate"),
    ("glove_arm_height_fp", "torso_candidate"),
    ("torso_lat_tilt_fp", "torso_candidate"),
    ("session_height_m", "anthropometry"),
]
CANDIDATES: list[str] = [c for c, _ in CANDIDATE_SPECS]
CANDIDATE_GROUP: dict[str, str] = dict(CANDIDATE_SPECS)

METRIC_CONVENTIONS: dict[str, str] = {
    "sep_max": "Torso-Pelvis Angle Z: Hip-Shoulder Separation (+)/Closing (-) at t_maxsep (deg)",
    "pelvis_at_maxsep": "Pelvis Angle Z: Axial Rotation Toward (+)/Away (-) from Home Plate at t_maxsep (deg)",
    "torso_at_maxsep": "Torso Angle Z: Axial Rotation Toward (+)/Away (-) from Home Plate at t_maxsep (deg)",
    "pelvis_minus_torso_maxsep": "Pelvis Angle Z minus Torso Angle Z at t_maxsep (deg)",
    "decomp_resid_maxsep": "3D Angle Residual: sep_max - (pelvis_angle_z - torso_angle_z) at t_maxsep (deg)",
    "sep_fp": "Torso-Pelvis Angle Z: Hip-Shoulder Separation (+)/Closing (-) at FP (deg)",
    "pelvis_velo_z_fp_m20f": "Pelvis Velo Z at FP-20f: Axial Rotation Toward (+)/Away (-) from Home Plate (deg/s)",
    "stride_angle": "POI Stride Angle: Cross-Body (+)/Open (-) Stride (deg)",
    "shoulder_ha_fp": "Shoulder Angle X at FP: Horizontal Ab (+)/Adduction (-) (deg)",
    "glove_shoulder_abd_fp": "Glove Shoulder Angle Y at FP (deg; empirical sign checked vs POI glove_shoulder_abduction_fp)",
    "glove_arm_height_fp": "Glove Wrist Z minus Glove Shoulder Z at FP: Higher (+)/Lower (-) (m, lab +z up)",
    "torso_lat_tilt_fp": "Torso Angle Y at FP: Glove Side (+)/Throwing Side (-) Lateral Flexion (deg)",
    "session_height_m": "Body Height (m)",
    SPEED_COL: "Pitch Speed (mph)",
}


def pct_ci(vals: np.ndarray) -> tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if len(v) <= 20:
        return (np.nan, np.nan)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_val(x: float, fmt: str = "+.3f") -> str:
    return f"{x:{fmt}}" if np.isfinite(x) else "  nan"


def fmt_ci(r: float, lo: float, hi: float) -> str:
    return f"{fmt_val(r)} [{fmt_val(lo)},{fmt_val(hi)}]"


def between_variance_decomp(
    ath_df: pd.DataFrame, target_col: str, subset_label: str
) -> dict:
    """Between-pitcher variance decomposition of separation = pelvis - torso + resid."""
    d = ath_df.dropna(subset=[target_col, "pelvis_at_maxsep", "torso_at_maxsep"])
    c = d[target_col].to_numpy(dtype=float)
    p = d["pelvis_at_maxsep"].to_numpy(dtype=float)
    t = d["torso_at_maxsep"].to_numpy(dtype=float)
    diff = p - t
    res = c - diff
    n = len(c)

    def shares(idx: np.ndarray) -> tuple[float, float, float]:
        ci, pi, ti, ri = c[idx], p[idx], t[idx], res[idx]
        vc = float(np.var(ci, ddof=1))
        if vc <= 0.0 or not np.isfinite(vc):
            return (np.nan, np.nan, np.nan)
        p_sh = float(np.cov(ci, pi, ddof=1)[0, 1] / vc)
        t_sh = float(-np.cov(ci, ti, ddof=1)[0, 1] / vc)
        r_sh = float(np.cov(ci, ri, ddof=1)[0, 1] / vc)
        return (p_sh, t_sh, r_sh)

    p_sh, t_sh, r_sh = shares(np.arange(n))
    rng = np.random.default_rng(BOOT_SEED)
    b_vals = np.array([shares(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)
    p_lo, p_hi = pct_ci(b_vals[:, 0])
    t_lo, t_hi = pct_ci(b_vals[:, 1])
    r_lo, r_hi = pct_ci(b_vals[:, 2])

    vc = float(np.var(c, ddof=1))
    vp = float(np.var(p, ddof=1))
    vt = float(np.var(t, ddof=1))
    cov_pt = float(np.cov(p, t, ddof=1)[0, 1])

    return dict(
        level="between",
        subset=subset_label,
        target=target_col,
        n_pitchers=n,
        n_pitches=np.nan,
        n_pitchers_ge2=np.nan,
        mean_target=float(c.mean()),
        sd_target=float(np.std(c, ddof=1)),
        mean_pelvis=float(p.mean()),
        sd_pelvis=float(np.std(p, ddof=1)),
        mean_torso=float(t.mean()),
        sd_torso=float(np.std(t, ddof=1)),
        var_target=vc,
        var_pelvis=vp,
        var_torso=vt,
        cov_pelvis_torso=cov_pt,
        r_pelvis_torso=pearson_r(p, t),
        r_target_pelvis_minus_torso=pearson_r(c, diff),
        med_abs_resid_deg=float(np.median(np.abs(res))),
        max_abs_resid_deg=float(np.max(np.abs(res))),
        pelvis_share=p_sh,
        pelvis_share_lo=p_lo,
        pelvis_share_hi=p_hi,
        torso_share=t_sh,
        torso_share_lo=t_lo,
        torso_share_hi=t_hi,
        residual_share=r_sh,
        residual_share_lo=r_lo,
        residual_share_hi=r_hi,
        share_sum_check=p_sh + t_sh + r_sh,
        var_pelvis_over_var_target=vp / vc if vc > 0.0 else np.nan,
        var_torso_over_var_target=vt / vc if vc > 0.0 else np.nan,
        neg2_cov_pt_over_var_target=(-2.0 * cov_pt / vc) if vc > 0.0 else np.nan,
    )


def within_variance_decomp(
    pitch_df: pd.DataFrame, target_col: str, subset_label: str
) -> dict:
    """Within-pitcher (pitcher-centred) variance decomposition with pitcher-cluster bootstrap."""
    d = pitch_df.dropna(subset=[target_col, "pelvis_at_maxsep", "torso_at_maxsep"]).copy()
    d["_diff"] = d["pelvis_at_maxsep"] - d["torso_at_maxsep"]
    d["_resid"] = d[target_col] - d["_diff"]

    d["_cc"] = d[target_col] - d.groupby("session")[target_col].transform("mean")
    d["_pc"] = d["pelvis_at_maxsep"] - d.groupby("session")["pelvis_at_maxsep"].transform("mean")
    d["_tc"] = d["torso_at_maxsep"] - d.groupby("session")["torso_at_maxsep"].transform("mean")
    d["_dc"] = d["_diff"] - d.groupby("session")["_diff"].transform("mean")
    d["_rc"] = d["_resid"] - d.groupby("session")["_resid"].transform("mean")

    ss_cc, ss_pp, ss_tt, ss_cp, ss_ct, ss_cr, ss_pt = [], [], [], [], [], [], []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        cg = g["_cc"].to_numpy(dtype=float)
        pg = g["_pc"].to_numpy(dtype=float)
        tg = g["_tc"].to_numpy(dtype=float)
        rg = g["_rc"].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        ss_cc.append(float(np.dot(cg, cg)))
        ss_pp.append(float(np.dot(pg, pg)))
        ss_tt.append(float(np.dot(tg, tg)))
        ss_cp.append(float(np.dot(cg, pg)))
        ss_ct.append(float(np.dot(cg, tg)))
        ss_cr.append(float(np.dot(cg, rg)))
        ss_pt.append(float(np.dot(pg, tg)))

    ss_cc_a = np.asarray(ss_cc, dtype=float)
    ss_pp_a = np.asarray(ss_pp, dtype=float)
    ss_tt_a = np.asarray(ss_tt, dtype=float)
    ss_cp_a = np.asarray(ss_cp, dtype=float)
    ss_ct_a = np.asarray(ss_ct, dtype=float)
    ss_cr_a = np.asarray(ss_cr, dtype=float)
    ss_pt_a = np.asarray(ss_pt, dtype=float)
    n_sess = len(ss_cc_a)

    def shares(idx: np.ndarray) -> tuple[float, float, float]:
        scc = float(ss_cc_a[idx].sum())
        if scc <= 0.0 or not np.isfinite(scc):
            return (np.nan, np.nan, np.nan)
        p_sh = float(ss_cp_a[idx].sum() / scc)
        t_sh = float(-ss_ct_a[idx].sum() / scc)
        r_sh = float(ss_cr_a[idx].sum() / scc)
        return (p_sh, t_sh, r_sh)

    p_sh, t_sh, r_sh = shares(np.arange(n_sess))
    rng = np.random.default_rng(BOOT_SEED)
    b_vals = np.array([shares(rng.integers(0, n_sess, n_sess)) for _ in range(N_BOOT)], dtype=float)
    p_lo, p_hi = pct_ci(b_vals[:, 0])
    t_lo, t_hi = pct_ci(b_vals[:, 1])
    r_lo, r_hi = pct_ci(b_vals[:, 2])

    df_w = len(d) - n_sess
    vc = float(ss_cc_a.sum() / df_w) if df_w > 0 else np.nan
    vp = float(ss_pp_a.sum() / df_w) if df_w > 0 else np.nan
    vt = float(ss_tt_a.sum() / df_w) if df_w > 0 else np.nan
    cov_pt = float(ss_pt_a.sum() / df_w) if df_w > 0 else np.nan
    denom_pt = float(np.sqrt(ss_pp_a.sum() * ss_tt_a.sum()))
    r_pt = float(ss_pt_a.sum() / denom_pt) if denom_pt > 0.0 else np.nan

    return dict(
        level="within",
        subset=subset_label,
        target=target_col,
        n_pitchers=n_sess,
        n_pitches=len(d),
        n_pitchers_ge2=n_ge2,
        mean_target=0.0,
        sd_target=float(np.sqrt(vc)) if np.isfinite(vc) and vc >= 0.0 else np.nan,
        mean_pelvis=0.0,
        sd_pelvis=float(np.sqrt(vp)) if np.isfinite(vp) and vp >= 0.0 else np.nan,
        mean_torso=0.0,
        sd_torso=float(np.sqrt(vt)) if np.isfinite(vt) and vt >= 0.0 else np.nan,
        var_target=vc,
        var_pelvis=vp,
        var_torso=vt,
        cov_pelvis_torso=cov_pt,
        r_pelvis_torso=r_pt,
        r_target_pelvis_minus_torso=pearson_r(
            d["_cc"].to_numpy(dtype=float), d["_dc"].to_numpy(dtype=float)
        ),
        med_abs_resid_deg=float(np.median(np.abs(d["_rc"].to_numpy(dtype=float)))),
        max_abs_resid_deg=float(np.max(np.abs(d["_rc"].to_numpy(dtype=float)))),
        pelvis_share=p_sh,
        pelvis_share_lo=p_lo,
        pelvis_share_hi=p_hi,
        torso_share=t_sh,
        torso_share_lo=t_lo,
        torso_share_hi=t_hi,
        residual_share=r_sh,
        residual_share_lo=r_lo,
        residual_share_hi=r_hi,
        share_sum_check=p_sh + t_sh + r_sh,
        var_pelvis_over_var_target=vp / vc if (np.isfinite(vc) and vc > 0.0) else np.nan,
        var_torso_over_var_target=vt / vc if (np.isfinite(vc) and vc > 0.0) else np.nan,
        neg2_cov_pt_over_var_target=(-2.0 * cov_pt / vc) if (np.isfinite(vc) and vc > 0.0) else np.nan,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append((name, str(value), bool(ok)))

    # ---------------- Load data ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "max_rotation_hip_shoulder_separation",
        "rotation_hip_shoulder_separation_fp",
        "pelvis_rotation_fp",
        "torso_rotation_fp",
        "stride_angle",
        "shoulder_horizontal_abduction_fp",
        "glove_shoulder_abduction_fp",
        "torso_lateral_tilt_fp",
        "fp_poi_time",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    meta_cols = ["session_pitch", "session_height_m"]
    meta = pd.read_csv(
        DATA_DIR / "metadata.csv",
        usecols=lambda c: c in meta_cols,
        dtype={"session_pitch": str},
    )
    require_cols(meta, meta_cols, "metadata.csv")

    ang_cols = [
        "session_pitch",
        "time",
        "torso_pelvis_angle_z",
        "pelvis_angle_z",
        "torso_angle_z",
        "torso_angle_y",
        "shoulder_angle_x",
        "glove_shoulder_angle_y",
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

    vel_cols = ["session_pitch", "time", "pelvis_velo_z"]
    vel = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_velos.csv",
        usecols=lambda c: c in vel_cols,
        dtype={"session_pitch": str},
    )
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    lm_cols = ["session_pitch", "time", "glove_wrist_jc_z", "glove_shoulder_jc_z"]
    lm = pd.read_csv(
        DATA_DIR / "full_sig" / "landmarks.csv",
        usecols=lambda c: c in lm_cols,
        dtype={"session_pitch": str},
    )
    require_cols(lm, lm_cols, "landmarks.csv")
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_from_id_matches_poi", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    poi_pids = set(poi["session_pitch"])
    add_check("n_pitches_poi", len(poi), len(poi) == 411)
    add_check("angles_matches_poi", len(ang_grp), set(ang_grp.keys()) == poi_pids)
    add_check("velos_matches_poi", len(vel_grp), set(vel_grp.keys()) == poi_pids)
    add_check("landmarks_matches_poi", len(lm_grp), set(lm_grp.keys()) == poi_pids)
    if (
        set(ang_grp.keys()) != poi_pids
        or set(vel_grp.keys()) != poi_pids
        or set(lm_grp.keys()) != poi_pids
    ):
        raise SystemExit("STOP: session_pitch mismatch across POI, angles, velos, or landmarks.")

    # ---------------- Per-pitch extraction ----------------
    rows = []
    max_fp_dt_ang = 0.0
    max_fp_dt_vel = 0.0
    max_fp_dt_lm = 0.0
    n_m20_idx_mismatch = 0
    m20_dts_ms = []

    for pid in poi["session_pitch"]:
        ga = ang_grp[pid]
        gv = vel_grp[pid]
        gl = lm_grp[pid]

        t = ga["time"].to_numpy(dtype=float)
        sep = ga["torso_pelvis_angle_z"].to_numpy(dtype=float)
        pel = ga["pelvis_angle_z"].to_numpy(dtype=float)
        tor = ga["torso_angle_z"].to_numpy(dtype=float)
        tor_y = ga["torso_angle_y"].to_numpy(dtype=float)
        sh_x = ga["shoulder_angle_x"].to_numpy(dtype=float)
        gsh_y = ga["glove_shoulder_angle_y"].to_numpy(dtype=float)

        pkh = float(ga["pkh_time"].iloc[0])
        fp = float(ga["fp_poi_time"].iloc[0])
        br = float(ga["BR_time"].iloc[0])
        if np.isnan([pkh, fp, br]).any():
            raise SystemExit(f"STOP: NaN event time in joint_angles for {pid}")

        s0 = near(t, pkh)
        i_fp = near(t, fp)
        e = near(t, br)
        if e < s0:
            raise SystemExit(f"STOP: BR_time precedes pkh_time for {pid}")
        max_fp_dt_ang = max(max_fp_dt_ang, float(abs(t[i_fp] - fp)))

        seg = np.arange(s0, e + 1)
        if np.isnan(sep[seg]).any() or np.isnan(pel[seg]).any() or np.isnan(tor[seg]).any():
            raise SystemExit(f"STOP: NaN separation/pelvis/torso angle in PKH->BR for {pid}")

        j = int(seg[np.argmax(sep[seg])])
        t_maxsep = float(t[j])
        lag_ms = 1000.0 * (t_maxsep - fp)

        sep_max = float(sep[j])
        pelvis_maxsep = float(pel[j])
        torso_maxsep = float(tor[j])
        pelvis_minus_torso = pelvis_maxsep - torso_maxsep
        decomp_resid = sep_max - pelvis_minus_torso

        # Pelvis velocity at FP - 20 frames (360 Hz)
        tv = gv["time"].to_numpy(dtype=float)
        pv = gv["pelvis_velo_z"].to_numpy(dtype=float)
        i_fp_v = near(tv, fp)
        max_fp_dt_vel = max(max_fp_dt_vel, float(abs(tv[i_fp_v] - fp)))
        i_m20 = i_fp_v - EARLY_FRAMES
        if i_m20 >= 0:
            pelvis_velo_m20f = float(pv[i_m20])
            m20_dts_ms.append(1000.0 * (tv[i_fp_v] - tv[i_m20]))
            if near(tv, fp - EARLY_FRAMES / 360.0) != i_m20:
                n_m20_idx_mismatch += 1
        else:
            pelvis_velo_m20f = np.nan

        # Glove arm height at FP from landmarks (lab +z is up for all pitches; not mirrored)
        tl = gl["time"].to_numpy(dtype=float)
        i_fp_l = near(tl, fp)
        max_fp_dt_lm = max(max_fp_dt_lm, float(abs(tl[i_fp_l] - fp)))
        gw_z = float(gl["glove_wrist_jc_z"].iloc[i_fp_l])
        gs_z = float(gl["glove_shoulder_jc_z"].iloc[i_fp_l])
        glove_arm_height_fp = gw_z - gs_z

        rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh,
                fp_poi_time_ang=fp,
                BR_time=br,
                t_maxsep=t_maxsep,
                lag_ms=lag_ms,
                sep_max=sep_max,
                pelvis_at_maxsep=pelvis_maxsep,
                torso_at_maxsep=torso_maxsep,
                pelvis_minus_torso_maxsep=pelvis_minus_torso,
                decomp_resid_maxsep=decomp_resid,
                sep_fp=float(sep[i_fp]),
                pelvis_fp=float(pel[i_fp]),
                torso_fp=float(tor[i_fp]),
                pelvis_velo_z_fp_m20f=pelvis_velo_m20f,
                shoulder_ha_fp=float(sh_x[i_fp]),
                glove_shoulder_abd_fp=float(gsh_y[i_fp]),
                glove_arm_height_fp=glove_arm_height_fp,
                torso_lat_tilt_fp=float(tor_y[i_fp]),
            )
        )

    per_pitch = (
        poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
        .merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")
    )

    # ---------------- Validation & sign checks ----------------
    fp_diff = float(np.nanmax(np.abs(per_pitch["fp_poi_time"] - per_pitch["fp_poi_time_ang"])))
    add_check("fp_poi_time_poi_vs_angles", f"{fp_diff:.6f}s", fp_diff < 1e-6)
    add_check("fp_align_angles_s", f"{max_fp_dt_ang:.6f}", max_fp_dt_ang < 1.0 / 360.0)
    add_check("fp_align_velos_s", f"{max_fp_dt_vel:.6f}", max_fp_dt_vel < 1.0 / 360.0)
    add_check("fp_align_landmarks_s", f"{max_fp_dt_lm:.6f}", max_fp_dt_lm < 1.0 / 360.0)

    # Check FP-20f sampling
    n_m20_nan = int(per_pitch["pelvis_velo_z_fp_m20f"].isna().sum())
    m20_min = float(np.min(m20_dts_ms)) if m20_dts_ms else np.nan
    m20_max = float(np.max(m20_dts_ms)) if m20_dts_ms else np.nan
    add_check(
        "pelvis_velo_fp_m20f_window",
        f"nan={n_m20_nan}, dt=[{m20_min:.2f},{m20_max:.2f}]ms, idx_mis={n_m20_idx_mismatch}",
        n_m20_nan == 0 and m20_min >= 54.0 and m20_max <= 57.0 and n_m20_idx_mismatch == 0,
    )

    # Check sep_max vs POI max_rotation_hip_shoulder_separation
    r_sep_poi = pearson_r(
        per_pitch["sep_max"].to_numpy(dtype=float),
        per_pitch["max_rotation_hip_shoulder_separation"].to_numpy(dtype=float),
    )
    med_sep_poi = float(
        np.median(np.abs(per_pitch["sep_max"] - per_pitch["max_rotation_hip_shoulder_separation"]))
    )
    add_check(
        "sep_max_vs_poi",
        f"r={r_sep_poi:.6f}, med|d|={med_sep_poi:.4f}deg",
        r_sep_poi > 0.999 and med_sep_poi < 0.1,
    )

    # Check all 4 sign combinations for sep_max vs pelvis_angle_z and torso_angle_z
    sep_a = per_pitch["sep_max"].to_numpy(dtype=float)
    pel_a = per_pitch["pelvis_at_maxsep"].to_numpy(dtype=float)
    tor_a = per_pitch["torso_at_maxsep"].to_numpy(dtype=float)
    sign_combos = {
        "+pelvis-torso": pel_a - tor_a,
        "-pelvis+torso": -pel_a + tor_a,
        "+pelvis+torso": pel_a + tor_a,
        "-pelvis-torso": -pel_a - tor_a,
    }
    best_sign = min(sign_combos, key=lambda k: float(np.median(np.abs(sep_a - sign_combos[k]))))
    r_decomp_pitch = pearson_r(sep_a, pel_a - tor_a)
    med_decomp_pitch = float(np.median(np.abs(sep_a - (pel_a - tor_a))))
    max_decomp_pitch = float(np.max(np.abs(sep_a - (pel_a - tor_a))))
    add_check(
        "decomp_sign_and_exactness_pitch",
        f"best={best_sign}, r={r_decomp_pitch:.6f}, med|d|={med_decomp_pitch:.3f}deg, max|d|={max_decomp_pitch:.3f}deg",
        best_sign == "+pelvis-torso" and r_decomp_pitch > 0.95 and med_decomp_pitch < 3.0,
    )

    # Validate FP full-signal candidates against POI columns (including glove_shoulder_angle_y sign!)
    poi_map_checks = [
        ("pelvis_fp", "pelvis_rotation_fp"),
        ("torso_fp", "torso_rotation_fp"),
        ("sep_fp", "rotation_hip_shoulder_separation_fp"),
        ("shoulder_ha_fp", "shoulder_horizontal_abduction_fp"),
        ("torso_lat_tilt_fp", "torso_lateral_tilt_fp"),
    ]
    for fs_col, poi_col in poi_map_checks:
        r_chk = pearson_r(per_pitch[fs_col].to_numpy(dtype=float), per_pitch[poi_col].to_numpy(dtype=float))
        max_d = float(np.nanmax(np.abs(per_pitch[fs_col] - per_pitch[poi_col])))
        add_check(f"{fs_col}_vs_{poi_col}", f"r={r_chk:.6f}, max|d|={max_d:.4f}", r_chk > 0.9999 and max_d < 0.5)

    g_fs = per_pitch["glove_shoulder_abd_fp"].to_numpy(dtype=float)
    g_poi = per_pitch["glove_shoulder_abduction_fp"].to_numpy(dtype=float)
    r_glove_poi = pearson_r(g_fs, g_poi)
    med_g_pos = float(np.median(np.abs(g_fs - g_poi)))
    med_g_neg = float(np.median(np.abs(-g_fs - g_poi)))
    glove_sign_label = (
        "+Abduction (matches POI; README Add(+)/Abd(-) inverted)"
        if (r_glove_poi > 0.999 and med_g_pos < 0.5)
        else (
            "-Abduction (matches README; opposite POI)"
            if (r_glove_poi < -0.999 and med_g_neg < 0.5)
            else f"UNEXPECTED(r={r_glove_poi:.4f}, med+={med_g_pos:.2f}, med-={med_g_neg:.2f})"
        )
    )
    add_check(
        "glove_shoulder_angle_y_vs_poi",
        f"r={r_glove_poi:.6f}, med|fs-poi|={med_g_pos:.4f}, med|-fs-poi|={med_g_neg:.4f}",
        abs(r_glove_poi) > 0.999 and min(med_g_pos, med_g_neg) < 0.5,
    )

    # Handedness checks (R vs L) for angle decomposition, velocity, and landmarks
    r_decomp_hand: dict[str, float] = {}
    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        rh = pearson_r(
            sub["sep_max"].to_numpy(dtype=float),
            sub["pelvis_minus_torso_maxsep"].to_numpy(dtype=float),
        )
        r_decomp_hand[hand] = rh
        med_pv = float(sub["pelvis_velo_z_fp_m20f"].median())
        med_gh = float(sub["glove_arm_height_fp"].median())
        r_gh_ga = pearson_r(
            sub["glove_arm_height_fp"].to_numpy(dtype=float),
            sub["glove_shoulder_abd_fp"].to_numpy(dtype=float),
        )
        add_check(
            f"handedness_{hand}_checks",
            f"n={len(sub)}, r_decomp={rh:.5f}, med_pv_m20f={med_pv:.1f}, med_gh={med_gh:+.3f}m, r(gh,gabd)={r_gh_ga:+.3f}",
            rh > 0.95 and med_pv > 0.0 and np.isfinite(med_gh),
        )

    # Candidate missingness & height within-pitcher constancy
    cand_nans = {c: int(per_pitch[c].isna().sum()) for c in CANDIDATES}
    add_check("candidate_nans", cand_nans, all(v == 0 for v in cand_nans.values()))
    ht_within_sd = float(
        (per_pitch["session_height_m"] - per_pitch.groupby("session")["session_height_m"].transform("mean")).std()
    )
    add_check("height_constant_within_pitcher", f"within_sd={ht_within_sd:.6f}", ht_within_sd < 1e-9)

    # ---------------- Pitcher means ----------------
    num_cols = [
        SPEED_COL,
        "lag_ms",
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
        "pelvis_minus_torso_maxsep",
        "decomp_resid_maxsep",
        "sep_fp",
        "pelvis_fp",
        "torso_fp",
    ] + CANDIDATES
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- 1. Variance decomposition (between & within) ----------------
    vd_rows = []
    for subset_label, sub_a, sub_p in [
        ("all", ath, per_pitch),
        ("R", ath[ath["p_throws"] == "R"], per_pitch[per_pitch["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], per_pitch[per_pitch["p_throws"] == "L"]),
    ]:
        for target_col in ("sep_max", "pelvis_minus_torso_maxsep"):
            vd_rows.append(between_variance_decomp(sub_a, target_col, subset_label))
            vd_rows.append(within_variance_decomp(sub_p, target_col, subset_label))
    vd_df = pd.DataFrame(vd_rows)

    # ---------------- 1b & 2. Speed links & candidate correlations ----------------
    corr_rows = []

    def add_corr(
        section: str,
        target: str,
        metric: str,
        control: str | None = None,
    ) -> dict:
        cols = [metric, target] + ([control] if control else [])
        sub_a = ath.dropna(subset=cols)
        z_arr = sub_a[[control]].to_numpy(dtype=float) if control else None
        r_b, lo_b, hi_b, p_b = boot_r_ci(
            sub_a[metric].to_numpy(dtype=float),
            sub_a[target].to_numpy(dtype=float),
            z_arr,
        )
        if control is None:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(per_pitch, metric, target)
            atype = "bivariate"
            ctrl_lbl = "none"
        else:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r(per_pitch, metric, target, control)
            atype = "partial"
            ctrl_lbl = control

        row = dict(
            section=section,
            target=target,
            analysis_type=atype,
            metric=metric,
            controls=ctrl_lbl,
            candidate_group=CANDIDATE_GROUP.get(metric, "decomp"),
            metric_convention=METRIC_CONVENTIONS.get(metric, ""),
            n_pitchers=len(sub_a),
            n_pitches=int(per_pitch.dropna(subset=cols).shape[0]),
            r_between=r_b,
            ci_lo=lo_b,
            ci_hi=hi_b,
            p_value=p_b,
            r_within=r_w,
            r_within_lo=lo_w,
            r_within_hi=hi_w,
            n_pitchers_ge2=n_ge2,
        )
        corr_rows.append(row)
        return row

    # Part 1: which part carries the link to pitch_speed_mph
    for m in [
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
        "pelvis_minus_torso_maxsep",
        "decomp_resid_maxsep",
        "sep_fp",
    ]:
        add_corr("speed_decomp", SPEED_COL, m, None)
    add_corr("speed_decomp", SPEED_COL, "pelvis_at_maxsep", "torso_at_maxsep")
    add_corr("speed_decomp", SPEED_COL, "torso_at_maxsep", "pelvis_at_maxsep")

    # Part 2: pre-stated candidates vs pelvis part, torso part, torso|pelvis, sep_max, speed
    for cand in CANDIDATES:
        add_corr("candidate", "pelvis_at_maxsep", cand, None)
        add_corr("candidate", "torso_at_maxsep", cand, None)
        add_corr("candidate", "torso_at_maxsep", cand, "pelvis_at_maxsep")
        add_corr("candidate", "sep_max", cand, None)
        add_corr("candidate", SPEED_COL, cand, None)

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 3. Split-half (sorted sessions, default_rng(35)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    def top_k_candidates(target: str, ctrl: str, k: int = 2) -> list[str]:
        sub = corr_df[
            (corr_df["section"] == "candidate")
            & (corr_df["target"] == target)
            & (corr_df["controls"] == ctrl)
        ].copy()
        sub["_abs_r"] = sub["r_between"].abs()
        sub = sub.sort_values("_abs_r", ascending=False)
        return sub["metric"].head(k).tolist()

    top2_pelvis = top_k_candidates("pelvis_at_maxsep", "none", k=2)
    top2_torso = top_k_candidates("torso_at_maxsep", "none", k=2)
    top2_torso_ctrl = top_k_candidates("torso_at_maxsep", "pelvis_at_maxsep", k=2)

    split_specs: list[tuple[str, int, str, str, str | None]] = []
    for rk, m in enumerate(top2_pelvis, start=1):
        split_specs.append(("pelvis_top2", rk, "pelvis_at_maxsep", m, None))
    for rk, m in enumerate(top2_torso, start=1):
        split_specs.append(("torso_top2", rk, "torso_at_maxsep", m, None))
    for rk, m in enumerate(top2_torso_ctrl, start=1):
        split_specs.append(("torso_given_pelvis_top2", rk, "torso_at_maxsep", m, "pelvis_at_maxsep"))
    for rk, (m, ctrl) in enumerate(
        [
            ("sep_max", None),
            ("pelvis_at_maxsep", None),
            ("torso_at_maxsep", None),
            ("pelvis_at_maxsep", "torso_at_maxsep"),
            ("torso_at_maxsep", "pelvis_at_maxsep"),
        ],
        start=1,
    ):
        split_specs.append(("speed_decomp", rk, SPEED_COL, m, ctrl))

    split_rows = []
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for role, rk, target, m, ctrl in split_specs:
            cols = [m, target] + ([ctrl] if ctrl else [])
            s_a = sub_a.dropna(subset=cols)
            z_a = s_a[[ctrl]].to_numpy(dtype=float) if ctrl else None
            r_b, lo_b, hi_b, p_b = boot_r_ci(
                s_a[m].to_numpy(dtype=float),
                s_a[target].to_numpy(dtype=float),
                z_a,
            )
            split_rows.append(
                dict(
                    selection_role=role,
                    rank_in_part=rk,
                    level="between",
                    half=half_name,
                    target=target,
                    metric=m,
                    controls=ctrl if ctrl else "none",
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=p_b,
                )
            )

            if ctrl is None:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(sub_p, m, target)
            else:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r(sub_p, m, target, ctrl)
            split_rows.append(
                dict(
                    selection_role=role,
                    rank_in_part=rk,
                    level="within",
                    half=half_name,
                    target=target,
                    metric=m,
                    controls=ctrl if ctrl else "none",
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=n_ge2,
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                )
            )
    split_df = pd.DataFrame(split_rows)

    # ---------------- Save CSVs (4 files) ----------------
    drop_val_cols = [
        "fp_poi_time_ang",
        "shoulder_horizontal_abduction_fp",
        "glove_shoulder_abduction_fp",
        "torso_lateral_tilt_fp",
    ]
    per_pitch_out = per_pitch.drop(columns=drop_val_cols)
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    vd_df.to_csv(OUT_DIR / "variance_decomposition.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    n_pass = sum(1 for _, _, ok in checks if ok)
    failed = [name for name, _, ok in checks if not ok]
    med_lag = float(per_pitch["lag_ms"].median())
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | lag_med={med_lag:+.1f}ms"
    )
    vd_btw_all = vd_df[(vd_df["level"] == "between") & (vd_df["subset"] == "all") & (vd_df["target"] == "sep_max")].iloc[0]
    vd_win_all = vd_df[(vd_df["level"] == "within") & (vd_df["subset"] == "all") & (vd_df["target"] == "sep_max")].iloc[0]
    print(
        f"Decomp(sep_max ~= +pelvis-torso): pitch r={r_decomp_pitch:.5f} (R={r_decomp_hand['R']:.5f}, L={r_decomp_hand['L']:.5f}) "
        f"med|d|={med_decomp_pitch:.3f}deg max|d|={max_decomp_pitch:.3f}deg | "
        f"btw r={vd_btw_all['r_target_pelvis_minus_torso']:.5f} med|d|={vd_btw_all['med_abs_resid_deg']:.3f}deg"
    )
    print(f"SignCheck(glove_shoulder_angle_y vs POI): {glove_sign_label}")

    for lbl, row in [("Between(all)", vd_btw_all), ("Within(all) ", vd_win_all)]:
        print(
            f"VarShare {lbl}: pelvis={fmt_ci(row['pelvis_share'], row['pelvis_share_lo'], row['pelvis_share_hi'])} "
            f"torso={fmt_ci(row['torso_share'], row['torso_share_lo'], row['torso_share_hi'])} "
            f"resid={fmt_ci(row['residual_share'], row['residual_share_lo'], row['residual_share_hi'])} | "
            f"r(P,T)={row['r_pelvis_torso']:+.3f} SD(sep/P/T)={row['sd_target']:.1f}/{row['sd_pelvis']:.1f}/{row['sd_torso']:.1f}"
        )

    for m, ctrl in [
        ("sep_max", "none"),
        ("pelvis_at_maxsep", "none"),
        ("torso_at_maxsep", "none"),
        ("pelvis_at_maxsep", "torso_at_maxsep"),
        ("torso_at_maxsep", "pelvis_at_maxsep"),
    ]:
        r = corr_df[
            (corr_df["section"] == "speed_decomp")
            & (corr_df["metric"] == m)
            & (corr_df["controls"] == ctrl)
        ].iloc[0]
        tag = m if ctrl == "none" else f"{m}|{ctrl}"
        print(
            f"Speed vs {tag:34s}: btw={fmt_ci(r['r_between'], r['ci_lo'], r['ci_hi'])} | "
            f"win={fmt_ci(r['r_within'], r['r_within_lo'], r['r_within_hi'])}"
        )

    print("Candidates (btw [CI] / win [CI]):")
    for cand in CANDIDATES:
        rp = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == "pelvis_at_maxsep") & (corr_df["metric"] == cand)].iloc[0]
        rt = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == "torso_at_maxsep") & (corr_df["controls"] == "none") & (corr_df["metric"] == cand)].iloc[0]
        rtp = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == "torso_at_maxsep") & (corr_df["controls"] == "pelvis_at_maxsep") & (corr_df["metric"] == cand)].iloc[0]
        rs = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == "sep_max") & (corr_df["metric"] == cand)].iloc[0]
        rv = corr_df[(corr_df["section"] == "candidate") & (corr_df["target"] == SPEED_COL) & (corr_df["metric"] == cand)].iloc[0]
        print(
            f"  {cand:22s} | P btw={fmt_val(rp['r_between'])} win={fmt_val(rp['r_within'])} | "
            f"T btw={fmt_val(rt['r_between'])} win={fmt_val(rt['r_within'])} | "
            f"T|P btw={fmt_val(rtp['r_between'])} win={fmt_val(rtp['r_within'])} | "
            f"sep={fmt_val(rs['r_between'])} spd={fmt_val(rv['r_between'])}"
        )

    print(
        f"SplitHalf(seed={SPLIT_SEED}): top2_pelvis={top2_pelvis} | "
        f"top2_torso={top2_torso} | top2_torso|pelvis={top2_torso_ctrl}"
    )
    for role in ("pelvis_top2", "torso_top2", "torso_given_pelvis_top2"):
        sub_r = split_df[split_df["selection_role"] == role]
        for rk in (1, 2):
            for lvl in ("between", "within"):
                h1 = sub_r[(sub_r["rank_in_part"] == rk) & (sub_r["level"] == lvl) & (sub_r["half"] == "half_1")].iloc[0]
                h2 = sub_r[(sub_r["rank_in_part"] == rk) & (sub_r["level"] == lvl) & (sub_r["half"] == "half_2")].iloc[0]
                print(
                    f"  {role:23s}#{rk} ({lvl:7s}) {h1['metric']:22s}: "
                    f"H1={fmt_ci(h1['r'], h1['ci_lo'], h1['ci_hi'])} | "
                    f"H2={fmt_ci(h2['r'], h2['ci_lo'], h2['ci_hi'])}"
                )

    print(f"Outputs saved to: {OUT_DIR} (4 CSVs)")


if __name__ == "__main__":
    main()
