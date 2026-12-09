"""Decompose hip-shoulder separation closing speed and its pitch-speed link.

Reuses the exact closing-speed definition from `analyze_external_hss_claims.py`
(Item 3, `[pkh_time, BR_time]` window):
  - sep = torso_pelvis_angle_z (Hip-Shoulder Separation (+)/Closing (-))
  - t_max = time of argmax(sep) in [pkh_time, BR_time] (nearest 360 Hz samples)
  - avg_close = (sep(t_max) - sep(BR_time)) / (BR_time - t_max)  [deg/s]
  - FP = fp_poi_time (used for validation only; fp_10_time/fp_100_time never used)

Over the same per-pitch window [t_max, BR_time] (inclusive nearest samples in
joint_velos.csv):
  - mean_torso_velo_z  = mean(torso_velo_z)   [deg/s, + toward home plate]
  - mean_pelvis_velo_z = mean(pelvis_velo_z)  [deg/s, + toward home plate]
  - avg_close ~= mean_torso_velo_z - mean_pelvis_velo_z

Analyses (pitcher means; session = prefix of session_pitch before '_';
bootstrap CI = 2000 pitcher resamples, seed 0):
  1. Between-pitcher variance decomposition of avg_close (and torso - pelvis):
       torso_share  =  cov(closing, torso) / var(closing)
       pelvis_share = -cov(closing, pelvis) / var(closing)
       resid_share  =  cov(closing, closing - (torso - pelvis)) / var(closing)
  2. Pitch-speed links (pitch_speed_mph vs avg_close, mean_torso_velo_z,
     mean_pelvis_velo_z, torso - pelvis, POI peaks).
  3. Partial r of avg_close with pitch_speed_mph controlling
     max_torso_rotational_velo (POI), plus body-size and mean-torso controls.
  4. Within-pitcher (pitcher-centred) r with cluster bootstrap CI, and
     split-half by pitcher (sorted sessions, rng=default_rng(4) shuffle).

Outputs (<=5 CSVs) in:
  baseball_pitching/code/py/separation_closing_sources_outputs/
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
OUT_DIR = HERE / "separation_closing_sources_outputs"

N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 4
SPEED_COL = "pitch_speed_mph"
BODY_COLS = ["session_mass_kg", "session_height_m"]


def require_cols(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"STOP: missing columns in {name}: {missing}")


def near(t: np.ndarray, val: float) -> int:
    return int(np.argmin(np.abs(t - val)))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)))
    return float(np.dot(a0, b0) / denom) if denom > 0.0 else np.nan


def resid(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    if z.ndim == 1:
        z = z[:, None]
    x_mat = np.column_stack([np.ones(len(y)), z])
    beta = np.linalg.lstsq(x_mat, y, rcond=None)[0]
    return y - x_mat @ beta


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    return pearson_r(resid(x, z), resid(y, z))


def r_pvalue(r: float, dfree: int) -> float:
    if dfree <= 0 or not np.isfinite(r):
        return np.nan
    if abs(r) >= 1.0:
        return 0.0
    t_stat = r * np.sqrt(dfree / (1.0 - r * r))
    return float(2.0 * sps.t.sf(abs(t_stat), dfree))


def boot_ci(fn, n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) <= 20:
        return (np.nan, np.nan)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def boot_r_ci(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> tuple[float, float, float, float]:
    n = len(x)
    if z is None:
        r = pearson_r(x, y)
        lo, hi = boot_ci(lambda i: pearson_r(x[i], y[i]), n)
        p = r_pvalue(r, n - 2)
    else:
        z2 = z[:, None] if z.ndim == 1 else z
        r = partial_r(x, y, z2)
        lo, hi = boot_ci(lambda i: partial_r(x[i], y[i], z2[i]), n)
        p = r_pvalue(r, n - 2 - z2.shape[1])
    return r, lo, hi, p


def within_pitcher_r(df: pd.DataFrame, xcol: str, ycol: str) -> tuple[float, float, float, int]:
    d = df.dropna(subset=[xcol, ycol]).copy()
    xc = d[xcol] - d.groupby("session")[xcol].transform("mean")
    yc = d[ycol] - d.groupby("session")[ycol].transform("mean")
    r = pearson_r(xc.to_numpy(dtype=float), yc.to_numpy(dtype=float))

    # Pitcher-cluster bootstrap (exact via per-pitcher zero-mean sums of squares/products)
    d = d.assign(_xc=xc, _yc=yc)
    sxx, syy, sxy = [], [], []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        xv = g["_xc"].to_numpy(dtype=float)
        yv = g["_yc"].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        sxx.append(float(np.dot(xv, xv)))
        syy.append(float(np.dot(yv, yv)))
        sxy.append(float(np.dot(xv, yv)))
    sxx_a = np.asarray(sxx, dtype=float)
    syy_a = np.asarray(syy, dtype=float)
    sxy_a = np.asarray(sxy, dtype=float)

    def cluster_r(idx: np.ndarray) -> float:
        denom = float(np.sqrt(sxx_a[idx].sum() * syy_a[idx].sum()))
        return float(sxy_a[idx].sum() / denom) if denom > 0.0 else np.nan

    lo, hi = boot_ci(cluster_r, len(sxx_a))
    return r, lo, hi, n_ge2


def variance_decomp(ath: pd.DataFrame, target_col: str, subset_label: str) -> dict:
    c = ath[target_col].to_numpy(dtype=float)
    t = ath["mean_torso_velo_z"].to_numpy(dtype=float)
    p = ath["mean_pelvis_velo_z"].to_numpy(dtype=float)
    d = t - p
    res = c - d

    def shares(idx: np.ndarray) -> tuple[float, float, float]:
        ci, ti, pi, ri = c[idx], t[idx], p[idx], res[idx]
        vc = float(np.var(ci, ddof=1))
        if vc <= 0.0 or not np.isfinite(vc):
            return (np.nan, np.nan, np.nan)
        t_sh = float(np.cov(ci, ti, ddof=1)[0, 1] / vc)
        p_sh = float(-np.cov(ci, pi, ddof=1)[0, 1] / vc)
        r_sh = float(np.cov(ci, ri, ddof=1)[0, 1] / vc)
        return (t_sh, p_sh, r_sh)

    all_idx = np.arange(len(c))
    t_sh, p_sh, r_sh = shares(all_idx)
    rng = np.random.default_rng(BOOT_SEED)
    b_vals = np.array([shares(rng.integers(0, len(c), len(c))) for _ in range(N_BOOT)], dtype=float)

    def pct_ci(col: np.ndarray) -> tuple[float, float]:
        v = col[np.isfinite(col)]
        if len(v) <= 20:
            return (np.nan, np.nan)
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    t_lo, t_hi = pct_ci(b_vals[:, 0])
    p_lo, p_hi = pct_ci(b_vals[:, 1])
    r_lo, r_hi = pct_ci(b_vals[:, 2])

    vc = float(np.var(c, ddof=1))
    vt = float(np.var(t, ddof=1))
    vp = float(np.var(p, ddof=1))
    cov_tp = float(np.cov(t, p, ddof=1)[0, 1])

    return dict(
        subset=subset_label,
        target=target_col,
        n_pitchers=len(c),
        mean_target=float(c.mean()),
        sd_target=float(np.std(c, ddof=1)),
        mean_torso=float(t.mean()),
        sd_torso=float(np.std(t, ddof=1)),
        mean_pelvis=float(p.mean()),
        sd_pelvis=float(np.std(p, ddof=1)),
        var_target=vc,
        var_torso=vt,
        var_pelvis=vp,
        cov_torso_pelvis=cov_tp,
        r_torso_pelvis=pearson_r(t, p),
        r_target_torso_minus_pelvis=pearson_r(c, d),
        torso_share=t_sh,
        torso_share_lo=t_lo,
        torso_share_hi=t_hi,
        pelvis_share=p_sh,
        pelvis_share_lo=p_lo,
        pelvis_share_hi=p_hi,
        residual_share=r_sh,
        residual_share_lo=r_lo,
        residual_share_hi=r_hi,
        share_sum_check=t_sh + p_sh + r_sh,
        var_torso_over_var_target=vt / vc if vc > 0.0 else np.nan,
        var_pelvis_over_var_target=vp / vc if vc > 0.0 else np.nan,
        neg2_cov_tp_over_var_target=(-2.0 * cov_tp / vc) if vc > 0.0 else np.nan,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    # ---------------- Load data ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "max_torso_rotational_velo",
        "max_pelvis_rotational_velo",
        "max_rotation_hip_shoulder_separation",
        "rotation_hip_shoulder_separation_fp",
        "fp_poi_time",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")

    meta_cols = ["session_pitch"] + BODY_COLS
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")

    ang_cols = ["session_pitch", "time", "torso_pelvis_angle_z", "pkh_time", "fp_poi_time", "BR_time"]
    ang = pd.read_csv(DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols)
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    vel_cols = [
        "session_pitch",
        "time",
        "torso_velo_z",
        "pelvis_velo_z",
        "torso_pelvis_velo_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    vel = pd.read_csv(DATA_DIR / "full_sig" / "joint_velos.csv", usecols=lambda c: c in vel_cols)
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_from_session_pitch_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    poi_pids = set(poi["session_pitch"])
    add_check("n_pitches_poi", len(poi), len(poi) == 411)
    add_check("n_pitches_joint_angles_matches_poi", len(ang_grp), set(ang_grp.keys()) == poi_pids)
    add_check("n_pitches_joint_velos_matches_poi", len(vel_grp), set(vel_grp.keys()) == poi_pids)
    if set(ang_grp.keys()) != poi_pids or set(vel_grp.keys()) != poi_pids:
        raise SystemExit("STOP: session_pitch mismatch between POI, joint_angles, and joint_velos.")

    # ---------------- Per-pitch extraction ----------------
    rows = []
    n_nan_vel_win = 0
    max_time_align_err = 0.0
    max_fp_dt = 0.0

    for pid in poi["session_pitch"]:
        ga = ang_grp[pid]
        gv = vel_grp[pid]

        t = ga["time"].to_numpy(dtype=float)
        sep = ga["torso_pelvis_angle_z"].to_numpy(dtype=float)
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
        max_fp_dt = max(max_fp_dt, float(abs(t[i_fp] - fp)))

        seg = np.arange(s0, e + 1)
        j = int(seg[np.argmax(sep[seg])])
        t_max = float(t[j])
        t_br = float(t[e])
        dt = t_br - t_max
        avg_close = float((sep[j] - sep[e]) / dt) if dt > 0.0 else np.nan

        tv = gv["time"].to_numpy(dtype=float)
        torso_v = gv["torso_velo_z"].to_numpy(dtype=float)
        pelvis_v = gv["pelvis_velo_z"].to_numpy(dtype=float)
        tp_v = gv["torso_pelvis_velo_z"].to_numpy(dtype=float)

        pk_v = near(tv, pkh)
        jv = near(tv, t_max)
        ev = near(tv, t_br)
        max_time_align_err = max(max_time_align_err, float(abs(tv[jv] - t_max)), float(abs(tv[ev] - t_br)))

        w_torso = torso_v[jv : ev + 1]
        w_pelvis = pelvis_v[jv : ev + 1]
        w_tp = tp_v[jv : ev + 1]
        if np.isnan(w_torso).any() or np.isnan(w_pelvis).any() or np.isnan(w_tp).any():
            n_nan_vel_win += 1

        mean_torso = float(np.mean(w_torso))
        mean_pelvis = float(np.mean(w_pelvis))
        torso_minus_pelvis = mean_torso - mean_pelvis
        closing_residual = avg_close - torso_minus_pelvis
        mean_neg_tp = float(-np.mean(w_tp))

        rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh,
                fp_poi_time_ang=fp,
                BR_time=br,
                t_max=t_max,
                t_br=t_br,
                dt_max_br=dt,
                t_max_minus_fp_ms=1000.0 * (t_max - fp),
                n_samples_window=int(ev - jv + 1),
                sep_fp=float(sep[i_fp]),
                sep_max=float(sep[j]),
                sep_br=float(sep[e]),
                avg_close=avg_close,
                mean_torso_velo_z=mean_torso,
                mean_pelvis_velo_z=mean_pelvis,
                torso_minus_pelvis=torso_minus_pelvis,
                closing_residual=closing_residual,
                mean_neg_tp_velo_z=mean_neg_tp,
                peak_torso_velo_z_win=float(np.nanmax(torso_v[pk_v : ev + 1])),
                peak_pelvis_velo_z_win=float(np.nanmax(pelvis_v[pk_v : ev + 1])),
            )
        )

    per_pitch = (
        poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
        .merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")
    )

    # ---------------- Validation checks ----------------
    fp_poi_diff = float(np.nanmax(np.abs(per_pitch["fp_poi_time"] - per_pitch["fp_poi_time_ang"])))
    add_check("fp_poi_time_poi_vs_angles_max_abs_diff_s", f"{fp_poi_diff:.6f}", fp_poi_diff < 1e-6)
    add_check("fp_poi_time_max_dist_to_sample_s", f"{max_fp_dt:.6f}", max_fp_dt < 1.0 / 360.0)
    add_check("angles_vs_velos_time_align_max_diff_s", f"{max_time_align_err:.6f}", max_time_align_err < 1e-6)

    sep_fp_err = float(np.nanmax(np.abs(per_pitch["sep_fp"] - per_pitch["rotation_hip_shoulder_separation_fp"])))
    add_check("sep_fp_vs_poi_max_abs_diff_deg", f"{sep_fp_err:.4f}", sep_fp_err < 0.5)

    r_sep_max = pearson_r(
        per_pitch["sep_max"].to_numpy(dtype=float),
        per_pitch["max_rotation_hip_shoulder_separation"].to_numpy(dtype=float),
    )
    med_sep_diff = float(np.median(np.abs(per_pitch["sep_max"] - per_pitch["max_rotation_hip_shoulder_separation"])))
    add_check(
        "sep_max_pkh_br_vs_poi_r_and_med_abs_diff",
        f"r={r_sep_max:.6f}, med|diff|={med_sep_diff:.4f}",
        r_sep_max > 0.999 and med_sep_diff < 0.1,
    )
    add_check("pitches_with_dt_le_0", int((per_pitch["dt_max_br"] <= 0).sum()), int((per_pitch["dt_max_br"] <= 0).sum()) == 0)
    add_check("pitches_with_nan_velos_in_window", n_nan_vel_win, n_nan_vel_win == 0)

    # Handedness sign and magnitude checks (RHP vs LHP)
    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        rt = pearson_r(sub["peak_torso_velo_z_win"].to_numpy(), sub["max_torso_rotational_velo"].to_numpy())
        rp = pearson_r(sub["peak_pelvis_velo_z_win"].to_numpy(), sub["max_pelvis_rotational_velo"].to_numpy())
        rc = pearson_r(sub["avg_close"].to_numpy(), sub["torso_minus_pelvis"].to_numpy())
        med_t = float(sub["mean_torso_velo_z"].median())
        med_p = float(sub["mean_pelvis_velo_z"].median())
        add_check(
            f"handedness_{hand}_peak_velo_vs_poi_and_sign",
            f"n={len(sub)}, r_torso_pk={rt:.4f}, r_pelvis_pk={rp:.4f}, r_close_diff={rc:.4f}, medT={med_t:.1f}, medP={med_p:.1f}",
            rt > 0.99 and rp > 0.99 and rc > 0.85 and med_t > 0.0 and med_p > 0.0,
        )

    # ---------------- Pitcher means ----------------
    num_cols = [
        SPEED_COL,
        "max_torso_rotational_velo",
        "max_pelvis_rotational_velo",
        "max_rotation_hip_shoulder_separation",
        "rotation_hip_shoulder_separation_fp",
        "avg_close",
        "mean_torso_velo_z",
        "mean_pelvis_velo_z",
        "torso_minus_pelvis",
        "closing_residual",
        "mean_neg_tp_velo_z",
        "dt_max_br",
        "t_max_minus_fp_ms",
    ] + BODY_COLS
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- 1. Variance decomposition ----------------
    vd_rows = []
    for subset_label, sub_df in [("all", ath), ("R", ath[ath["p_throws"] == "R"]), ("L", ath[ath["p_throws"] == "L"])]:
        vd_rows.append(variance_decomp(sub_df, "avg_close", subset_label))
        vd_rows.append(variance_decomp(sub_df, "torso_minus_pelvis", subset_label))
    vd_df = pd.DataFrame(vd_rows)

    # ---------------- 2 & 3 & 4(within). Speed correlations ----------------
    corr_rows = []
    speed_metrics = [
        "avg_close",
        "mean_torso_velo_z",
        "mean_pelvis_velo_z",
        "torso_minus_pelvis",
        "mean_neg_tp_velo_z",
        "closing_residual",
        "max_torso_rotational_velo",
        "max_pelvis_rotational_velo",
    ]
    for m in speed_metrics:
        sub_a = ath.dropna(subset=[m, SPEED_COL])
        r, lo, hi, p = boot_r_ci(sub_a[m].to_numpy(dtype=float), sub_a[SPEED_COL].to_numpy(dtype=float))
        rw, rw_lo, rw_hi, n_ge2 = within_pitcher_r(per_pitch, m, SPEED_COL)
        corr_rows.append(
            dict(
                analysis_type="bivariate",
                metric=m,
                controls="none",
                n_pitchers=len(sub_a),
                n_pitches=int(per_pitch.dropna(subset=[m, SPEED_COL]).shape[0]),
                r_between=r,
                ci_lo=lo,
                ci_hi=hi,
                p_value=p,
                r_within=rw,
                r_within_lo=rw_lo,
                r_within_hi=rw_hi,
                n_pitchers_ge2=n_ge2,
            )
        )

    # Replicate check against analyze_external_hss_claims.py (r = 0.4352)
    r_close_rep = corr_rows[0]["r_between"]
    add_check(
        "replicate_avg_close_r_between_vs_0.4352",
        f"{r_close_rep:.4f}",
        abs(r_close_rep - 0.4352) < 0.005,
    )

    partial_specs = [
        ("avg_close", ["max_torso_rotational_velo"]),
        ("avg_close", ["max_torso_rotational_velo"] + BODY_COLS),
        ("avg_close", ["mean_torso_velo_z"]),
        ("avg_close", ["max_torso_rotational_velo", "mean_torso_velo_z"]),
        ("mean_torso_velo_z", ["mean_pelvis_velo_z"]),
        ("mean_pelvis_velo_z", ["mean_torso_velo_z"]),
        ("mean_pelvis_velo_z", ["max_torso_rotational_velo"]),
        ("mean_torso_velo_z", ["max_torso_rotational_velo"]),
        ("torso_minus_pelvis", ["max_torso_rotational_velo"]),
    ]
    for m, ctrls in partial_specs:
        sub_a = ath.dropna(subset=[m, SPEED_COL] + ctrls)
        r, lo, hi, p = boot_r_ci(
            sub_a[m].to_numpy(dtype=float),
            sub_a[SPEED_COL].to_numpy(dtype=float),
            sub_a[ctrls].to_numpy(dtype=float),
        )
        corr_rows.append(
            dict(
                analysis_type="partial",
                metric=m,
                controls="+".join(ctrls),
                n_pitchers=len(sub_a),
                n_pitches=int(per_pitch.dropna(subset=[m, SPEED_COL] + ctrls).shape[0]),
                r_between=r,
                ci_lo=lo,
                ci_hi=hi,
                p_value=p,
                r_within=np.nan,
                r_within_lo=np.nan,
                r_within_hi=np.nan,
                n_pitchers_ge2=np.nan,
            )
        )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 4. Split-half by pitcher ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    split_rows = []
    split_specs = [
        ("avg_close", []),
        ("mean_torso_velo_z", []),
        ("mean_pelvis_velo_z", []),
        ("torso_minus_pelvis", []),
        ("max_torso_rotational_velo", []),
        ("avg_close", ["max_torso_rotational_velo"]),
    ]
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        for m, ctrls in split_specs:
            cols = [m, SPEED_COL] + ctrls
            s = sub_a.dropna(subset=cols)
            z = s[ctrls].to_numpy(dtype=float) if ctrls else None
            r, lo, hi, p = boot_r_ci(s[m].to_numpy(dtype=float), s[SPEED_COL].to_numpy(dtype=float), z)
            split_rows.append(
                dict(
                    half=half_name,
                    metric=m,
                    controls="+".join(ctrls) if ctrls else "none",
                    n_pitchers=len(s),
                    r=r,
                    ci_lo=lo,
                    ci_hi=hi,
                    p_value=p,
                )
            )
    split_df = pd.DataFrame(split_rows)

    # ---------------- Save CSVs (5 files) ----------------
    per_pitch_out = per_pitch.drop(columns=["fp_poi_time_ang"])
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    vd_df.to_csv(OUT_DIR / "variance_decomposition.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "speed_correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- Concise stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(f"Checks: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS (failed: {failed})")
    print(f"Data: {len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r} R / {n_l} L)")

    vd_main = vd_df[(vd_df["subset"] == "all") & (vd_df["target"] == "avg_close")].iloc[0]
    vd_diff = vd_df[(vd_df["subset"] == "all") & (vd_df["target"] == "torso_minus_pelvis")].iloc[0]
    print(
        f"VarDecomp(avg_close): torso={vd_main['torso_share']:.3f} [{vd_main['torso_share_lo']:.3f},{vd_main['torso_share_hi']:.3f}] "
        f"pelvis={vd_main['pelvis_share']:.3f} [{vd_main['pelvis_share_lo']:.3f},{vd_main['pelvis_share_hi']:.3f}] "
        f"resid={vd_main['residual_share']:.3f} [{vd_main['residual_share_lo']:.3f},{vd_main['residual_share_hi']:.3f}] "
        f"| r(close,T-P)={vd_main['r_target_torso_minus_pelvis']:.3f} r(T,P)={vd_main['r_torso_pelvis']:.3f}"
    )
    print(
        f"VarDecomp(T-P exact): torso={vd_diff['torso_share']:.3f} [{vd_diff['torso_share_lo']:.3f},{vd_diff['torso_share_hi']:.3f}] "
        f"pelvis={vd_diff['pelvis_share']:.3f} [{vd_diff['pelvis_share_lo']:.3f},{vd_diff['pelvis_share_hi']:.3f}]"
    )

    for m in ["avg_close", "mean_torso_velo_z", "mean_pelvis_velo_z", "torso_minus_pelvis", "max_torso_rotational_velo"]:
        row = corr_df[(corr_df["analysis_type"] == "bivariate") & (corr_df["metric"] == m)].iloc[0]
        print(
            f"Speed vs {m:25s}: r={row['r_between']:+.3f} [{row['ci_lo']:+.3f},{row['ci_hi']:+.3f}] "
            f"| within={row['r_within']:+.3f} [{row['r_within_lo']:+.3f},{row['r_within_hi']:+.3f}]"
        )

    for m, ctrl in [
        ("avg_close", "max_torso_rotational_velo"),
        ("avg_close", "max_torso_rotational_velo+session_mass_kg+session_height_m"),
        ("avg_close", "mean_torso_velo_z"),
    ]:
        row = corr_df[(corr_df["analysis_type"] == "partial") & (corr_df["metric"] == m) & (corr_df["controls"] == ctrl)].iloc[0]
        print(f"Partial {m} | {ctrl}: r={row['r_between']:+.3f} [{row['ci_lo']:+.3f},{row['ci_hi']:+.3f}] (p={row['p_value']:.4g})")

    for m, ctrl in [("avg_close", "none"), ("mean_torso_velo_z", "none"), ("mean_pelvis_velo_z", "none"), ("avg_close", "max_torso_rotational_velo")]:
        h1 = split_df[(split_df["half"] == "half_1") & (split_df["metric"] == m) & (split_df["controls"] == ctrl)].iloc[0]
        h2 = split_df[(split_df["half"] == "half_2") & (split_df["metric"] == m) & (split_df["controls"] == ctrl)].iloc[0]
        lbl = m if ctrl == "none" else f"{m}|{ctrl}"
        print(
            f"SplitHalf {lbl:35s}: H1(n={int(h1['n_pitchers'])})={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] "
            f"| H2(n={int(h2['n_pitchers'])})={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
        )
    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
