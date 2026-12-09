"""Test how peak hip-shoulder separation is built from PKH to t_maxsep.

Question:
  Hand-posture candidates at FP and peak horizontal abduction failed to explain peak
  hip-shoulder separation (`結論/細節/肩髖分離大小的來源.md`). How is `sep_max` built
  during `PKH -> t_maxsep`?

Definitions (reusing `separation_sources_outputs/per_pitch.csv` and statistical helpers
from `analyze_separation_sources.py`):
  - Event times: PKH = `pkh_time`, FP = `fp_poi_time` (never `fp_10_time`/`fp_100_time`),
    BR = `BR_time`, peak separation = `t_maxsep`; 360 Hz nearest-sample alignment.
    Left-handers are already mirrored to right-handed convention in full-signal joint
    angles and velocities (`baseball_pitching/README.md`, `AGENTS.md`).
  - Part A (Separation build-up, PKH -> t_maxsep):
      sep_pkh     = torso_pelvis_angle_z(PKH)
      sep_gain    = sep_max - sep_pkh
      pelvis_gain = pelvis_angle_z(t_maxsep) - pelvis_angle_z(PKH)
      torso_gain  = torso_angle_z(t_maxsep) - torso_angle_z(PKH)
      gain_resid  = sep_gain - (pelvis_gain - torso_gain)
    Variance shares (cov method; between = pitcher means, within = pitcher-centred,
    pitcher-cluster bootstrap N=2000, seed=0):
      pelvis_share =  cov(sep_gain, pelvis_gain) / var(sep_gain)
      torso_share  = -cov(sep_gain, torso_gain)  / var(sep_gain)
      resid_share  =  cov(sep_gain, gain_resid)  / var(sep_gain)   (sum == 1.0)
  - Part B (Rotation onset timing from joint_velos.csv):
      pelvis_onset_time = first sample strictly after PKH (within PKH->BR) where
                          pelvis_velo_z > 0.20 * max(pelvis_velo_z[PKH..BR])
      torso_onset_time  = first sample strictly after PKH (within PKH->BR) where
                          torso_velo_z  > 0.20 * max(torso_velo_z[PKH..BR])
      onset_lag_ms            = 1000 * (torso_onset_time - pelvis_onset_time)
      pelvis_onset_pct_pkh_fp = 100 * (pelvis_onset_time - pkh_time) / (fp_poi_time - pkh_time)
      torso_onset_pct_pkh_fp  = 100 * (torso_onset_time  - pkh_time) / (fp_poi_time - pkh_time)
      onset_lag_pct_pkh_fp    = 100 * (torso_onset_time - pelvis_onset_time) / (fp_poi_time - pkh_time)
  - Part C (Pre-stated hip candidates at t_maxsep and change PKH -> t_maxsep; no extra search):
      1. rear_hip_angle_z : External (+)/Internal (-) Rotation (deg)
      2. lead_hip_angle_z : External (+)/Internal (-) Rotation (deg)
      3. lead_hip_angle_y : Ab (+)/Adduction (-) (deg)
      4. rear_hip_angle_x : Extension (+)/Flexion (-) (deg)
  - Split-half: sorted sessions shuffled with `np.random.default_rng(37)` for the top 2
    B/C candidates ranked by full-sample |between r| with `sep_max`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/separation_buildup_outputs/
    1. per_pitch.csv
    2. variance_decomposition.csv
    3. correlations_and_split_half.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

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
    within_pitcher_r,
)

BASE_PER_PITCH_PATH = HERE / "separation_sources_outputs" / "per_pitch.csv"
OUT_DIR = HERE / "separation_buildup_outputs"
SPLIT_SEED = 37
ONSET_FRAC = 0.20

# Pre-stated hip angle columns (name_prefix, joint_angles_col, convention)
HIP_SPECS: list[tuple[str, str, str]] = [
    ("rear_hip_rot", "rear_hip_angle_z", "Rear Hip Angle Z (External (+)/Internal (-) Rotation, deg)"),
    ("lead_hip_rot", "lead_hip_angle_z", "Lead Hip Angle Z (External (+)/Internal (-) Rotation, deg)"),
    ("lead_hip_abd", "lead_hip_angle_y", "Lead Hip Angle Y (Ab (+)/Adduction (-), deg)"),
    ("rear_hip_ext", "rear_hip_angle_x", "Rear Hip Angle X (Extension (+)/Flexion (-), deg)"),
]

PART_A_METRICS: list[str] = [
    "sep_pkh",
    "sep_gain",
    "pelvis_gain",
    "torso_gain",
]

# Pre-stated B and C candidates (no searching beyond these 12)
CANDIDATE_SPECS: list[tuple[str, str]] = [
    ("pelvis_onset_pct_pkh_fp", "partB_timing"),
    ("torso_onset_pct_pkh_fp", "partB_timing"),
    ("onset_lag_ms", "partB_timing"),
    ("onset_lag_pct_pkh_fp", "partB_timing"),
    ("rear_hip_rot_maxsep", "partC_hip_at_maxsep"),
    ("rear_hip_rot_chg", "partC_hip_change"),
    ("lead_hip_rot_maxsep", "partC_hip_at_maxsep"),
    ("lead_hip_rot_chg", "partC_hip_change"),
    ("lead_hip_abd_maxsep", "partC_hip_at_maxsep"),
    ("lead_hip_abd_chg", "partC_hip_change"),
    ("rear_hip_ext_maxsep", "partC_hip_at_maxsep"),
    ("rear_hip_ext_chg", "partC_hip_change"),
]
CANDIDATES: list[str] = [c for c, _ in CANDIDATE_SPECS]
CANDIDATE_GROUP: dict[str, str] = dict(CANDIDATE_SPECS)

METRIC_CONVENTIONS: dict[str, str] = {
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    "sep_pkh": "Torso-Pelvis Angle Z at PKH: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    "sep_gain": "Separation Gain PKH->t_maxsep: sep_max - sep_pkh (deg; + = separation built)",
    "pelvis_gain": "Pelvis Angle Z Gain PKH->t_maxsep: Axial Rotation Toward (+)/Away (-) from Home Plate (deg)",
    "torso_gain": "Torso Angle Z Gain PKH->t_maxsep: Axial Rotation Toward (+)/Away (-) from Home Plate (deg)",
    "pelvis_minus_torso_gain": "Pelvis Gain minus Torso Gain PKH->t_maxsep (deg)",
    "gain_resid": "3D Angle Gain Residual: sep_gain - (pelvis_gain - torso_gain) (deg)",
    "pelvis_onset_pct_pkh_fp": (
        "Pelvis Velo Z Onset (>20% PKH->BR Peak; Toward (+) Home Plate) as % of PKH->FP (0%=PKH, 100%=FP)"
    ),
    "torso_onset_pct_pkh_fp": (
        "Torso Velo Z Onset (>20% PKH->BR Peak; Toward (+) Home Plate) as % of PKH->FP (0%=PKH, 100%=FP)"
    ),
    "onset_lag_ms": "Rotation Onset Lag (Torso - Pelvis, ms; + = torso starts after pelvis)",
    "onset_lag_pct_pkh_fp": "Rotation Onset Lag (Torso - Pelvis) as % of PKH->FP (+ = torso starts after pelvis)",
    "rear_hip_rot_maxsep": "Rear Hip Angle Z at t_maxsep: External (+)/Internal (-) Rotation (deg)",
    "rear_hip_rot_chg": "Rear Hip Angle Z Change PKH->t_maxsep: More External (+)/More Internal (-) Rotation (deg)",
    "lead_hip_rot_maxsep": "Lead Hip Angle Z at t_maxsep: External (+)/Internal (-) Rotation (deg)",
    "lead_hip_rot_chg": "Lead Hip Angle Z Change PKH->t_maxsep: More External (+)/More Internal (-) Rotation (deg)",
    "lead_hip_abd_maxsep": "Lead Hip Angle Y at t_maxsep: Ab (+)/Adduction (-) (deg)",
    "lead_hip_abd_chg": "Lead Hip Angle Y Change PKH->t_maxsep: More Abduction (+)/More Adduction (-) (deg)",
    "rear_hip_ext_maxsep": "Rear Hip Angle X at t_maxsep: Extension (+)/Flexion (-) (deg)",
    "rear_hip_ext_chg": "Rear Hip Angle X Change PKH->t_maxsep: More Extension (+)/More Flexion (-) (deg)",
    SPEED_COL: "Pitch Speed (mph)",
}


def find_rotation_onset(
    time_arr: np.ndarray,
    velo_arr: np.ndarray,
    i_pkh: int,
    i_br: int,
    frac: float = ONSET_FRAC,
) -> tuple[float, float, bool]:
    """Return (onset_time, peak_velo, already_above_at_pkh) over PKH->BR.

    Onset is the first sample strictly after PKH (within [i_pkh+1, i_br]) where
    `velo_arr > frac * peak_velo`, with `peak_velo = max(velo_arr[i_pkh : i_br + 1])`.
    """
    seg = velo_arr[i_pkh : i_br + 1]
    peak = float(np.max(seg))
    if not np.isfinite(peak) or peak <= 0.0:
        return (np.nan, peak, False)
    thresh = frac * peak
    already_above = bool(velo_arr[i_pkh] > thresh)
    after_seg = velo_arr[i_pkh + 1 : i_br + 1]
    hits = np.flatnonzero(after_seg > thresh)
    if len(hits) == 0:
        return (np.nan, peak, already_above)
    onset_idx = i_pkh + 1 + int(hits[0])
    return (float(time_arr[onset_idx]), peak, already_above)


def between_two_part_decomp(
    ath_df: pd.DataFrame,
    decomp_family: str,
    target_col: str,
    comp1_col: str,
    comp2_col: str,
    sign2: float,
    subset_label: str,
) -> dict:
    """Between-pitcher covariance decomposition of target = comp1 + sign2 * comp2 + resid."""
    d = ath_df.dropna(subset=[target_col, comp1_col, comp2_col])
    y = d[target_col].to_numpy(dtype=float)
    c1 = d[comp1_col].to_numpy(dtype=float)
    c2 = d[comp2_col].to_numpy(dtype=float)
    exact = c1 + sign2 * c2
    res = y - exact
    n = len(y)

    def shares(idx: np.ndarray) -> tuple[float, float, float]:
        yi, c1i, c2i, ri = y[idx], c1[idx], c2[idx], res[idx]
        vy = float(np.var(yi, ddof=1))
        if vy <= 0.0 or not np.isfinite(vy):
            return (np.nan, np.nan, np.nan)
        s1 = float(np.cov(yi, c1i, ddof=1)[0, 1] / vy)
        s2 = float(sign2 * np.cov(yi, c2i, ddof=1)[0, 1] / vy)
        sr = float(np.cov(yi, ri, ddof=1)[0, 1] / vy)
        return (s1, s2, sr)

    s1, s2, sr = shares(np.arange(n))
    rng = np.random.default_rng(BOOT_SEED)
    b_vals = np.array([shares(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)
    s1_lo, s1_hi = pct_ci(b_vals[:, 0])
    s2_lo, s2_hi = pct_ci(b_vals[:, 1])
    sr_lo, sr_hi = pct_ci(b_vals[:, 2])

    vy = float(np.var(y, ddof=1))
    v1 = float(np.var(c1, ddof=1))
    v2 = float(np.var(c2, ddof=1))
    cov12 = float(np.cov(c1, c2, ddof=1)[0, 1])

    return dict(
        decomp_family=decomp_family,
        level="between",
        subset=subset_label,
        target=target_col,
        comp1_name=comp1_col,
        comp2_name=comp2_col,
        sign2=sign2,
        n_pitchers=n,
        n_pitches=np.nan,
        n_pitchers_ge2=np.nan,
        mean_target=float(y.mean()),
        sd_target=float(np.std(y, ddof=1)),
        mean_comp1=float(c1.mean()),
        sd_comp1=float(np.std(c1, ddof=1)),
        mean_comp2=float(c2.mean()),
        sd_comp2=float(np.std(c2, ddof=1)),
        var_target=vy,
        var_comp1=v1,
        var_comp2=v2,
        cov_comp1_comp2=cov12,
        r_comp1_comp2=pearson_r(c1, c2),
        r_target_exact_combo=pearson_r(y, exact),
        med_abs_resid_deg=float(np.median(np.abs(res))),
        max_abs_resid_deg=float(np.max(np.abs(res))),
        comp1_share=s1,
        comp1_share_lo=s1_lo,
        comp1_share_hi=s1_hi,
        comp2_share=s2,
        comp2_share_lo=s2_lo,
        comp2_share_hi=s2_hi,
        residual_share=sr,
        residual_share_lo=sr_lo,
        residual_share_hi=sr_hi,
        share_sum_check=s1 + s2 + sr,
    )


def within_two_part_decomp(
    pitch_df: pd.DataFrame,
    decomp_family: str,
    target_col: str,
    comp1_col: str,
    comp2_col: str,
    sign2: float,
    subset_label: str,
) -> dict:
    """Within-pitcher (pitcher-centred) covariance decomposition with pitcher-cluster bootstrap."""
    d = pitch_df.dropna(subset=[target_col, comp1_col, comp2_col]).copy()
    d["_exact"] = d[comp1_col] + sign2 * d[comp2_col]
    d["_resid"] = d[target_col] - d["_exact"]

    d["_yc"] = d[target_col] - d.groupby("session")[target_col].transform("mean")
    d["_c1c"] = d[comp1_col] - d.groupby("session")[comp1_col].transform("mean")
    d["_c2c"] = d[comp2_col] - d.groupby("session")[comp2_col].transform("mean")
    d["_ec"] = d["_exact"] - d.groupby("session")["_exact"].transform("mean")
    d["_rc"] = d["_resid"] - d.groupby("session")["_resid"].transform("mean")

    ss_yy, ss_11, ss_22, ss_y1, ss_y2, ss_yr, ss_12 = [], [], [], [], [], [], []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        yg = g["_yc"].to_numpy(dtype=float)
        g1 = g["_c1c"].to_numpy(dtype=float)
        g2 = g["_c2c"].to_numpy(dtype=float)
        rg = g["_rc"].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        ss_yy.append(float(np.dot(yg, yg)))
        ss_11.append(float(np.dot(g1, g1)))
        ss_22.append(float(np.dot(g2, g2)))
        ss_y1.append(float(np.dot(yg, g1)))
        ss_y2.append(float(np.dot(yg, g2)))
        ss_yr.append(float(np.dot(yg, rg)))
        ss_12.append(float(np.dot(g1, g2)))

    ss_yy_a = np.asarray(ss_yy, dtype=float)
    ss_11_a = np.asarray(ss_11, dtype=float)
    ss_22_a = np.asarray(ss_22, dtype=float)
    ss_y1_a = np.asarray(ss_y1, dtype=float)
    ss_y2_a = np.asarray(ss_y2, dtype=float)
    ss_yr_a = np.asarray(ss_yr, dtype=float)
    ss_12_a = np.asarray(ss_12, dtype=float)
    n_sess = len(ss_yy_a)

    def shares(idx: np.ndarray) -> tuple[float, float, float]:
        syy = float(ss_yy_a[idx].sum())
        if syy <= 0.0 or not np.isfinite(syy):
            return (np.nan, np.nan, np.nan)
        s1 = float(ss_y1_a[idx].sum() / syy)
        s2 = float(sign2 * ss_y2_a[idx].sum() / syy)
        sr = float(ss_yr_a[idx].sum() / syy)
        return (s1, s2, sr)

    s1, s2, sr = shares(np.arange(n_sess))
    rng = np.random.default_rng(BOOT_SEED)
    b_vals = np.array([shares(rng.integers(0, n_sess, n_sess)) for _ in range(N_BOOT)], dtype=float)
    s1_lo, s1_hi = pct_ci(b_vals[:, 0])
    s2_lo, s2_hi = pct_ci(b_vals[:, 1])
    sr_lo, sr_hi = pct_ci(b_vals[:, 2])

    df_w = len(d) - n_sess
    vy = float(ss_yy_a.sum() / df_w) if df_w > 0 else np.nan
    v1 = float(ss_11_a.sum() / df_w) if df_w > 0 else np.nan
    v2 = float(ss_22_a.sum() / df_w) if df_w > 0 else np.nan
    cov12 = float(ss_12_a.sum() / df_w) if df_w > 0 else np.nan
    denom12 = float(np.sqrt(ss_11_a.sum() * ss_22_a.sum()))
    r12 = float(ss_12_a.sum() / denom12) if denom12 > 0.0 else np.nan

    return dict(
        decomp_family=decomp_family,
        level="within",
        subset=subset_label,
        target=target_col,
        comp1_name=comp1_col,
        comp2_name=comp2_col,
        sign2=sign2,
        n_pitchers=n_sess,
        n_pitches=len(d),
        n_pitchers_ge2=n_ge2,
        mean_target=0.0,
        sd_target=float(np.sqrt(vy)) if np.isfinite(vy) and vy >= 0.0 else np.nan,
        mean_comp1=0.0,
        sd_comp1=float(np.sqrt(v1)) if np.isfinite(v1) and v1 >= 0.0 else np.nan,
        mean_comp2=0.0,
        sd_comp2=float(np.sqrt(v2)) if np.isfinite(v2) and v2 >= 0.0 else np.nan,
        var_target=vy,
        var_comp1=v1,
        var_comp2=v2,
        cov_comp1_comp2=cov12,
        r_comp1_comp2=r12,
        r_target_exact_combo=pearson_r(
            d["_yc"].to_numpy(dtype=float), d["_ec"].to_numpy(dtype=float)
        ),
        med_abs_resid_deg=float(np.median(np.abs(d["_rc"].to_numpy(dtype=float)))),
        max_abs_resid_deg=float(np.max(np.abs(d["_rc"].to_numpy(dtype=float)))),
        comp1_share=s1,
        comp1_share_lo=s1_lo,
        comp1_share_hi=s1_hi,
        comp2_share=s2,
        comp2_share_lo=s2_lo,
        comp2_share_hi=s2_hi,
        residual_share=sr,
        residual_share_lo=sr_lo,
        residual_share_hi=sr_hi,
        share_sum_check=s1 + s2 + sr,
    )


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
        candidate_group=CANDIDATE_GROUP.get(metric, "partA_buildup"),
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append((name, str(value), bool(ok)))

    # ---------------- Load base per-pitch & full-signal tables ----------------
    if not BASE_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing base per-pitch table: {BASE_PER_PITCH_PATH}")

    base_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "session_height_m",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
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

    ang_cols = [
        "session_pitch",
        "time",
        "torso_pelvis_angle_z",
        "pelvis_angle_z",
        "torso_angle_z",
        "rear_hip_angle_x",
        "rear_hip_angle_z",
        "lead_hip_angle_y",
        "lead_hip_angle_z",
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
        "pelvis_velo_z",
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

    add_check("n_pitches_base", len(base), len(base) == 411)
    add_check("angles_matches_base", len(ang_grp), set(ang_grp.keys()) == base_pids)
    add_check("velos_matches_base", len(vel_grp), set(vel_grp.keys()) == base_pids)
    if set(ang_grp.keys()) != base_pids or set(vel_grp.keys()) != base_pids:
        raise SystemExit("STOP: session_pitch mismatch across base per_pitch, joint_angles, or joint_velos.")

    # ---------------- Per-pitch extraction ----------------
    rows = []
    max_event_dt_ang = 0.0
    max_event_dt_vel = 0.0
    max_base_time_diff = 0.0
    max_base_val_diff = 0.0
    n_pel_gt20_at_pkh = 0
    n_tor_gt20_at_pkh = 0

    for rec in base.itertuples(index=False):
        pid = rec.session_pitch
        ga = ang_grp[pid]
        gv = vel_grp[pid]

        pkh = float(rec.pkh_time)
        fp = float(rec.fp_poi_time)
        br = float(rec.BR_time)
        t_maxsep = float(rec.t_maxsep)
        if np.isnan([pkh, fp, br, t_maxsep]).any():
            raise SystemExit(f"STOP: NaN event time in base per_pitch for {pid}")
        if not (pkh < fp and (pkh - 1.0 / 360.0) <= t_maxsep <= (br + 1.0 / 360.0)):
            raise SystemExit(f"STOP: invalid event ordering for {pid}: pkh={pkh}, fp={fp}, t_maxsep={t_maxsep}, br={br}")

        # Cross-check event times against full-signal tables
        for tbl_name, g_tbl in (("joint_angles", ga), ("joint_velos", gv)):
            for col_name, ref_val in (("pkh_time", pkh), ("fp_poi_time", fp), ("BR_time", br)):
                val = float(g_tbl[col_name].iloc[0])
                if not np.isfinite(val):
                    raise SystemExit(f"STOP: NaN {col_name} in {tbl_name} for {pid}")
                max_base_time_diff = max(max_base_time_diff, abs(val - ref_val))

        # --- Part A & Part C from joint_angles.csv ---
        ta = ga["time"].to_numpy(dtype=float)
        i_pkh_a = near(ta, pkh)
        i_max_a = near(ta, t_maxsep)
        max_event_dt_ang = max(
            max_event_dt_ang,
            float(abs(ta[i_pkh_a] - pkh)),
            float(abs(ta[i_max_a] - t_maxsep)),
        )
        if i_max_a < i_pkh_a:
            raise SystemExit(f"STOP: t_maxsep sample precedes PKH sample for {pid}")

        sep_arr = ga["torso_pelvis_angle_z"].to_numpy(dtype=float)
        pel_arr = ga["pelvis_angle_z"].to_numpy(dtype=float)
        tor_arr = ga["torso_angle_z"].to_numpy(dtype=float)

        sep_pkh = float(sep_arr[i_pkh_a])
        pel_pkh = float(pel_arr[i_pkh_a])
        tor_pkh = float(tor_arr[i_pkh_a])

        sep_max_ang = float(sep_arr[i_max_a])
        pel_max_ang = float(pel_arr[i_max_a])
        tor_max_ang = float(tor_arr[i_max_a])

        if np.isnan([sep_pkh, pel_pkh, tor_pkh, sep_max_ang, pel_max_ang, tor_max_ang]).any():
            raise SystemExit(f"STOP: NaN separation/pelvis/torso angle at PKH or t_maxsep for {pid}")

        max_base_val_diff = max(
            max_base_val_diff,
            abs(sep_max_ang - float(rec.sep_max)),
            abs(pel_max_ang - float(rec.pelvis_at_maxsep)),
            abs(tor_max_ang - float(rec.torso_at_maxsep)),
        )

        sep_gain = float(rec.sep_max) - sep_pkh
        pelvis_gain = pel_max_ang - pel_pkh
        torso_gain = tor_max_ang - tor_pkh
        pelvis_minus_torso_gain = pelvis_gain - torso_gain
        gain_resid = sep_gain - pelvis_minus_torso_gain

        hip_vals: dict[str, float] = {}
        for prefix, col, _ in HIP_SPECS:
            arr = ga[col].to_numpy(dtype=float)
            v_pkh = float(arr[i_pkh_a])
            v_max = float(arr[i_max_a])
            if np.isnan([v_pkh, v_max]).any():
                raise SystemExit(f"STOP: NaN {col} at PKH or t_maxsep for {pid}")
            hip_vals[f"{prefix}_pkh"] = v_pkh
            hip_vals[f"{prefix}_maxsep"] = v_max
            hip_vals[f"{prefix}_chg"] = v_max - v_pkh

        # --- Part B from joint_velos.csv ---
        tv = gv["time"].to_numpy(dtype=float)
        pv = gv["pelvis_velo_z"].to_numpy(dtype=float)
        tv_z = gv["torso_velo_z"].to_numpy(dtype=float)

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

        seg_v = slice(i_pkh_v, i_br_v + 1)
        if np.isnan(pv[seg_v]).any() or np.isnan(tv_z[seg_v]).any():
            n_nan = int(np.isnan(pv[seg_v]).sum() + np.isnan(tv_z[seg_v]).sum())
            if n_nan > 2:
                raise SystemExit(f"STOP: NaN pelvis_velo_z or torso_velo_z in PKH->BR for {pid} ({n_nan})")
            # Supervisor 2026-12-09: 1371_2 has a single NaN frame; interpolate isolated gaps (<=1 frame per signal) and log it.
            print(f"Note: linear-interpolated {n_nan} isolated NaN velocity frame(s) in {pid}")
            for arr in (pv, tv_z):
                bad = np.isnan(arr)
                if bad.any():
                    arr[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), arr[~bad])

        pel_onset_t, pel_peak_v, pel_above_pkh = find_rotation_onset(tv, pv, i_pkh_v, i_br_v, ONSET_FRAC)
        tor_onset_t, tor_peak_v, tor_above_pkh = find_rotation_onset(tv, tv_z, i_pkh_v, i_br_v, ONSET_FRAC)
        if pel_above_pkh:
            n_pel_gt20_at_pkh += 1
        if tor_above_pkh:
            n_tor_gt20_at_pkh += 1

        pkh_to_fp_s = fp - pkh
        pkh_to_fp_ms = 1000.0 * pkh_to_fp_s
        pel_from_pkh_ms = 1000.0 * (pel_onset_t - pkh) if np.isfinite(pel_onset_t) else np.nan
        tor_from_pkh_ms = 1000.0 * (tor_onset_t - pkh) if np.isfinite(tor_onset_t) else np.nan
        onset_lag_ms = (
            1000.0 * (tor_onset_t - pel_onset_t)
            if (np.isfinite(tor_onset_t) and np.isfinite(pel_onset_t))
            else np.nan
        )
        pel_onset_pct = 100.0 * (pel_onset_t - pkh) / pkh_to_fp_s if np.isfinite(pel_onset_t) else np.nan
        tor_onset_pct = 100.0 * (tor_onset_t - pkh) / pkh_to_fp_s if np.isfinite(tor_onset_t) else np.nan
        onset_lag_pct = (
            100.0 * (tor_onset_t - pel_onset_t) / pkh_to_fp_s
            if (np.isfinite(tor_onset_t) and np.isfinite(pel_onset_t))
            else np.nan
        )

        row = dict(
            session_pitch=pid,
            sep_pkh=sep_pkh,
            pelvis_pkh=pel_pkh,
            torso_pkh=tor_pkh,
            sep_gain=sep_gain,
            pelvis_gain=pelvis_gain,
            torso_gain=torso_gain,
            pelvis_minus_torso_gain=pelvis_minus_torso_gain,
            gain_resid=gain_resid,
            pkh_to_fp_ms=pkh_to_fp_ms,
            pelvis_velo_z_peak=pel_peak_v,
            torso_velo_z_peak=tor_peak_v,
            pelvis_onset_time=pel_onset_t,
            torso_onset_time=tor_onset_t,
            pelvis_onset_from_pkh_ms=pel_from_pkh_ms,
            torso_onset_from_pkh_ms=tor_from_pkh_ms,
            pelvis_onset_pct_pkh_fp=pel_onset_pct,
            torso_onset_pct_pkh_fp=tor_onset_pct,
            onset_lag_ms=onset_lag_ms,
            onset_lag_pct_pkh_fp=onset_lag_pct,
        )
        row.update(hip_vals)
        rows.append(row)

    per_pitch = base.merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")

    # ---------------- Validation & sign checks ----------------
    add_check("event_time_base_vs_fullsig_s", f"{max_base_time_diff:.6f}", max_base_time_diff < 1e-6)
    add_check("event_align_angles_s", f"{max_event_dt_ang:.6f}", max_event_dt_ang < 1.0 / 360.0)
    add_check("event_align_velos_s", f"{max_event_dt_vel:.6f}", max_event_dt_vel < 1.0 / 360.0)
    add_check("base_maxsep_angle_match", f"{max_base_val_diff:.6f}deg", max_base_val_diff < 1e-6)

    # Verify sep_gain = pelvis_gain - torso_gain across all 4 sign combinations
    g_sep = per_pitch["sep_gain"].to_numpy(dtype=float)
    g_pel = per_pitch["pelvis_gain"].to_numpy(dtype=float)
    g_tor = per_pitch["torso_gain"].to_numpy(dtype=float)
    sign_combos = {
        "+pelvis-torso": g_pel - g_tor,
        "-pelvis+torso": -g_pel + g_tor,
        "+pelvis+torso": g_pel + g_tor,
        "-pelvis-torso": -g_pel - g_tor,
    }
    best_sign = min(sign_combos, key=lambda k: float(np.median(np.abs(g_sep - sign_combos[k]))))
    r_gain_pitch = pearson_r(g_sep, g_pel - g_tor)
    med_gain_resid = float(np.median(np.abs(per_pitch["gain_resid"])))
    max_gain_resid = float(np.max(np.abs(per_pitch["gain_resid"])))
    add_check(
        "gain_decomp_sign_and_exactness",
        f"best={best_sign}, r={r_gain_pitch:.6f}, med|d|={med_gain_resid:.3f}deg, max|d|={max_gain_resid:.3f}deg",
        best_sign == "+pelvis-torso" and r_gain_pitch > 0.95 and med_gain_resid < 3.0,
    )

    # Handedness checks (R vs L) for gain decomposition & velocity peaks
    r_gain_hand: dict[str, float] = {}
    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        rh = pearson_r(
            sub["sep_gain"].to_numpy(dtype=float),
            sub["pelvis_minus_torso_gain"].to_numpy(dtype=float),
        )
        r_gain_hand[hand] = rh
        min_ppk = float(sub["pelvis_velo_z_peak"].min())
        min_tpk = float(sub["torso_velo_z_peak"].min())
        add_check(
            f"handedness_{hand}_gain_and_velo",
            f"n={len(sub)}, r_gain={rh:.5f}, min_pk(P/T)={min_ppk:.1f}/{min_tpk:.1f}",
            rh > 0.95 and min_ppk > 0.0 and min_tpk > 0.0,
        )

    # Missingness check for Part A, B, and C metrics
    all_check_cols = PART_A_METRICS + CANDIDATES
    cand_nans = {c: int(per_pitch[c].isna().sum()) for c in all_check_cols}
    add_check("metric_nans", cand_nans, all(v == 0 for v in cand_nans.values()))

    # Verify exact timing identity: torso_onset_pct - pelvis_onset_pct == onset_lag_pct
    pct_diff = float(
        np.nanmax(
            np.abs(
                (per_pitch["torso_onset_pct_pkh_fp"] - per_pitch["pelvis_onset_pct_pkh_fp"])
                - per_pitch["onset_lag_pct_pkh_fp"]
            )
        )
    )
    add_check("onset_pct_identity", f"{pct_diff:.2e}", pct_diff < 1e-9)

    # ---------------- Pitcher means ----------------
    num_cols = [
        SPEED_COL,
        "session_height_m",
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
        "sep_pkh",
        "pelvis_pkh",
        "torso_pkh",
        "sep_gain",
        "pelvis_gain",
        "torso_gain",
        "pelvis_minus_torso_gain",
        "gain_resid",
        "pkh_to_fp_ms",
        "pelvis_velo_z_peak",
        "torso_velo_z_peak",
        "pelvis_onset_from_pkh_ms",
        "torso_onset_from_pkh_ms",
    ] + CANDIDATES
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- 1. Variance decompositions (between & within) ----------------
    vd_rows = []
    for subset_label, sub_a, sub_p in [
        ("all", ath, per_pitch),
        ("R", ath[ath["p_throws"] == "R"], per_pitch[per_pitch["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], per_pitch[per_pitch["p_throws"] == "L"]),
    ]:
        # Primary: sep_gain = pelvis_gain - torso_gain + gain_resid
        for target_col in ("sep_gain", "pelvis_minus_torso_gain"):
            vd_rows.append(
                between_two_part_decomp(
                    sub_a, "gain_pelvis_vs_torso", target_col, "pelvis_gain", "torso_gain", -1.0, subset_label
                )
            )
            vd_rows.append(
                within_two_part_decomp(
                    sub_p, "gain_pelvis_vs_torso", target_col, "pelvis_gain", "torso_gain", -1.0, subset_label
                )
            )
        # Complement: sep_max = sep_pkh + sep_gain (exact, 0 residual)
        vd_rows.append(
            between_two_part_decomp(
                sub_a, "sep_max_pkh_vs_gain", "sep_max", "sep_pkh", "sep_gain", +1.0, subset_label
            )
        )
        vd_rows.append(
            within_two_part_decomp(
                sub_p, "sep_max_pkh_vs_gain", "sep_max", "sep_pkh", "sep_gain", +1.0, subset_label
            )
        )
    vd_df = pd.DataFrame(vd_rows)
    max_share_err = float(np.nanmax(np.abs(vd_df["share_sum_check"] - 1.0)))
    add_check("variance_share_sum_eq_1", f"max_err={max_share_err:.2e}", max_share_err < 1e-9)

    # ---------------- 2. Correlations (Part A, Part B, Part C) ----------------
    corr_rows = []

    # Part A: sep_max and pitch_speed_mph vs sep_pkh, sep_gain, pelvis_gain, torso_gain
    for metric in PART_A_METRICS:
        corr_rows.append(eval_corr_row(ath, per_pitch, "full", "partA_buildup", "sep_max", metric))
        corr_rows.append(eval_corr_row(ath, per_pitch, "full", "partA_buildup", SPEED_COL, metric))

    # Part B & Part C: each pre-stated candidate vs sep_max and pitch_speed_mph
    for cand in CANDIDATES:
        corr_rows.append(eval_corr_row(ath, per_pitch, "full", "candidate_BC", "sep_max", cand))
        corr_rows.append(eval_corr_row(ath, per_pitch, "full", "candidate_BC", SPEED_COL, cand))

    # ---------------- 3. Split-half (sorted sessions, default_rng(37)) ----------------
    full_bc_sep = pd.DataFrame(
        [r for r in corr_rows if r["section"] == "candidate_BC" and r["target"] == "sep_max"]
    )
    full_bc_sep["_abs_r"] = full_bc_sep["r_between"].abs()
    top2_cands = full_bc_sep.sort_values("_abs_r", ascending=False)["metric"].head(2).tolist()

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
            corr_rows.append(
                eval_corr_row(sub_a, sub_p, half_name, "split_half_top2", "sep_max", cand, float(rk))
            )
            corr_rows.append(
                eval_corr_row(sub_a, sub_p, half_name, "split_half_top2", SPEED_COL, cand, float(rk))
            )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- Save CSVs (3 files) ----------------
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    vd_df.to_csv(OUT_DIR / "variance_decomposition.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    n_pass = sum(1 for _, _, ok in checks if ok)
    failed = [name for name, _, ok in checks if not ok]
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"gt20_at_pkh(P/T)={n_pel_gt20_at_pkh}/{n_tor_gt20_at_pkh}"
    )
    print(
        f"GainVerify(sep_gain ~= +pelvis_gain-torso_gain): best={best_sign}, "
        f"r={r_gain_pitch:.5f} (R={r_gain_hand['R']:.5f}, L={r_gain_hand['L']:.5f}) "
        f"med|d|={med_gain_resid:.3f}deg max|d|={max_gain_resid:.3f}deg"
    )
    print(
        f"PartA Mean+/-SD (pitchers): sep_pkh={ath['sep_pkh'].mean():+.1f}+/-{ath['sep_pkh'].std():.1f} "
        f"sep_max={ath['sep_max'].mean():+.1f}+/-{ath['sep_max'].std():.1f} "
        f"sep_gain={ath['sep_gain'].mean():+.1f}+/-{ath['sep_gain'].std():.1f} | "
        f"pelvis_gain={ath['pelvis_gain'].mean():+.1f}+/-{ath['pelvis_gain'].std():.1f} "
        f"torso_gain={ath['torso_gain'].mean():+.1f}+/-{ath['torso_gain'].std():.1f} deg"
    )

    for m in PART_A_METRICS:
        rs = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == "sep_max") & (corr_df["metric"] == m)].iloc[0]
        rv = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == SPEED_COL) & (corr_df["metric"] == m)].iloc[0]
        print(
            f"PartA {m:12s} | sep_max btw={fmt_ci(rs['r_between'], rs['r_between_lo'], rs['r_between_hi'])} "
            f"win={fmt_ci(rs['r_within'], rs['r_within_lo'], rs['r_within_hi'])} | "
            f"spd btw={fmt_val(rv['r_between'])} win={fmt_val(rv['r_within'])}"
        )

    for fam, target, lbl_tag in [
        ("sep_max_pkh_vs_gain", "sep_max", "VarShare sep_max (pkh/gain)"),
        ("gain_pelvis_vs_torso", "sep_gain", "VarShare sep_gain (pelvis/torso)"),
    ]:
        for lvl in ("between", "within"):
            row = vd_df[
                (vd_df["decomp_family"] == fam)
                & (vd_df["target"] == target)
                & (vd_df["level"] == lvl)
                & (vd_df["subset"] == "all")
            ].iloc[0]
            print(
                f"{lbl_tag} {lvl:7s}(all): "
                f"{row['comp1_name']}={fmt_ci(row['comp1_share'], row['comp1_share_lo'], row['comp1_share_hi'])} "
                f"{row['comp2_name']}={fmt_ci(row['comp2_share'], row['comp2_share_lo'], row['comp2_share_hi'])} "
                f"resid={fmt_val(row['residual_share'])} | r12={row['r_comp1_comp2']:+.3f}"
            )
    vd_g_r = vd_df[
        (vd_df["decomp_family"] == "gain_pelvis_vs_torso")
        & (vd_df["target"] == "sep_gain")
        & (vd_df["level"] == "between")
        & (vd_df["subset"] == "R")
    ].iloc[0]
    vd_g_l = vd_df[
        (vd_df["decomp_family"] == "gain_pelvis_vs_torso")
        & (vd_df["target"] == "sep_gain")
        & (vd_df["level"] == "between")
        & (vd_df["subset"] == "L")
    ].iloc[0]
    print(
        f"VarShare sep_gain between(R/L): "
        f"R pelvis={fmt_val(vd_g_r['comp1_share'])} torso={fmt_val(vd_g_r['comp2_share'])} | "
        f"L pelvis={fmt_val(vd_g_l['comp1_share'])} torso={fmt_val(vd_g_l['comp2_share'])}"
    )

    def med_iqr(s: pd.Series, fmt: str = ".1f") -> str:
        q25, q50, q75 = np.nanpercentile(s.to_numpy(dtype=float), [25, 50, 75])
        return f"{q50:{fmt}} [{q25:{fmt}},{q75:{fmt}}]"

    print(
        f"PartB Timing(pitch med [IQR]): pkh->fp={med_iqr(per_pitch['pkh_to_fp_ms'])}ms | "
        f"P_onset={med_iqr(per_pitch['pelvis_onset_pct_pkh_fp'])}% "
        f"T_onset={med_iqr(per_pitch['torso_onset_pct_pkh_fp'])}% | "
        f"lag={med_iqr(per_pitch['onset_lag_ms'], '+.1f')}ms ({med_iqr(per_pitch['onset_lag_pct_pkh_fp'], '+.1f')}%)"
    )

    sub_r = per_pitch[per_pitch["p_throws"] == "R"]
    sub_l = per_pitch[per_pitch["p_throws"] == "L"]
    hand_parts = []
    for prefix, _, _ in HIP_SPECS:
        mr = float(sub_r[f"{prefix}_maxsep"].median())
        ml = float(sub_l[f"{prefix}_maxsep"].median())
        cr = float(sub_r[f"{prefix}_chg"].median())
        cl = float(sub_l[f"{prefix}_chg"].median())
        hand_parts.append(f"{prefix}={mr:+.1f}/{ml:+.1f}({cr:+.1f}/{cl:+.1f})")
    print(
        f"HandCheck(R/L med maxsep(chg)): {' | '.join(hand_parts)} | "
        f"lag={sub_r['onset_lag_ms'].median():+.1f}/{sub_l['onset_lag_ms'].median():+.1f}ms"
    )

    print("Candidates B/C (sep_max btw [CI] / win [CI] | spd btw / win):")
    for cand in CANDIDATES:
        rs = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == "sep_max") & (corr_df["metric"] == cand)].iloc[0]
        rv = corr_df[(corr_df["sample"] == "full") & (corr_df["target"] == SPEED_COL) & (corr_df["metric"] == cand)].iloc[0]
        print(
            f"  {cand:23s} | sep btw={fmt_ci(rs['r_between'], rs['r_between_lo'], rs['r_between_hi'])} "
            f"win={fmt_ci(rs['r_within'], rs['r_within_lo'], rs['r_within_hi'])} | "
            f"spd btw={fmt_ci(rv['r_between'], rv['r_between_lo'], rv['r_between_hi'])} "
            f"win={fmt_val(rv['r_within'])}"
        )

    print(f"SplitHalf(seed={SPLIT_SEED}, top2 by |btw r| with sep_max): {top2_cands}")
    sh_sep = corr_df[(corr_df["section"] == "split_half_top2") & (corr_df["target"] == "sep_max")]
    for rk, cand in enumerate(top2_cands, start=1):
        h1 = sh_sep[(sh_sep["selection_rank"] == rk) & (sh_sep["sample"] == "half_1")].iloc[0]
        h2 = sh_sep[(sh_sep["selection_rank"] == rk) & (sh_sep["sample"] == "half_2")].iloc[0]
        print(
            f"  #{rk} {cand:23s} btw: H1={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} | "
            f"H2={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])}"
        )
        print(
            f"  #{rk} {cand:23s} win: H1={fmt_ci(h1['r_within'], h1['r_within_lo'], h1['r_within_hi'])} | "
            f"H2={fmt_ci(h2['r_within'], h2['r_within_lo'], h2['r_within_hi'])}"
        )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
