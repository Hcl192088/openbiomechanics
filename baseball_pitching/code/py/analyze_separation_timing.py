"""Analyze timing of peak hip-shoulder separation relative to foot plant.

Reuses loading conventions, statistical helpers, and the exact closing-speed
definition from `analyze_separation_closing_sources.py` over [pkh_time, BR_time]:
  - sep = torso_pelvis_angle_z (Hip-Shoulder Separation (+)/Closing (-))
  - FP = fp_poi_time (never fp_10_time / fp_100_time)
  - t_maxsep = time of argmax(sep) in [pkh_time, BR_time] (nearest 360 Hz samples)
  - lag_ms = 1000 * (t_maxsep - fp_poi_time)  [ms; negative = before FP]
  - sep_fp = sep at fp_poi_time; sep_max = sep at t_maxsep
  - lost_before_fp = sep_max - sep_fp  [deg]
  - opening_rate = (sep(t_maxsep) - sep(t_open)) / (t_maxsep - t_open)  [deg/s],
    where t_open is the nearest sample to (t_maxsep - 0.050 s) (50 ms before t_maxsep)
  - avg_close = (sep(t_maxsep) - sep(BR_time)) / (BR_time - t_maxsep)  [deg/s]

Analyses (session = prefix of session_pitch before '_'; pitcher bootstrap
N=2000, seed=0; split-half = sorted sessions shuffled with default_rng(7)):
  1. Per-pitch timing, separation, lost-before-FP, opening rate, and avg_close.
  2. Distribution of lag_ms (median, IQR, % before/at/after FP), overall & by p_throws.
  3. pitch_speed_mph vs lag_ms, lost_before_fp, opening_rate:
     - between pitchers (pitcher means) + partial r controlling sep_max
     - within pitcher (pitcher-centred, cluster bootstrap CI)
     - split-half (between and within) reporting r + 95% CI per half.
  4. avg_close vs lag_ms (between pitchers with bootstrap CI, plus partial|sep_max & within).

Outputs (5 CSVs) in:
  baseball_pitching/code/py/separation_timing_outputs/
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
    boot_ci,
    boot_r_ci,
    near,
    partial_r,
    pearson_r,
    require_cols,
    within_pitcher_r,
)

OUT_DIR = HERE / "separation_timing_outputs"
SPLIT_SEED = 7
OPEN_WINDOW_S = 0.050
LAG_ZERO_TOL_MS = 1e-6


def within_pitcher_partial_r(
    df: pd.DataFrame, xcol: str, ycol: str, zcol: str
) -> tuple[float, float, float, int]:
    """Within-pitcher (pitcher-centred) partial r(x, y | z) with pitcher-cluster bootstrap CI."""
    d = df.dropna(subset=[xcol, ycol, zcol]).copy()
    if d.empty:
        return (np.nan, np.nan, np.nan, 0)

    xc = d[xcol] - d.groupby("session")[xcol].transform("mean")
    yc = d[ycol] - d.groupby("session")[ycol].transform("mean")
    zc = d[zcol] - d.groupby("session")[zcol].transform("mean")
    r = partial_r(
        xc.to_numpy(dtype=float),
        yc.to_numpy(dtype=float),
        zc.to_numpy(dtype=float),
    )

    d = d.assign(_xc=xc, _yc=yc, _zc=zc)
    grams = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        v = g[["_xc", "_yc", "_zc"]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        grams.append(v.T @ v)
    if not grams:
        return (r, np.nan, np.nan, n_ge2)
    grams_a = np.asarray(grams, dtype=float)

    def cluster_pr(idx: np.ndarray) -> float:
        s = grams_a[idx].sum(axis=0)
        szz = float(s[2, 2])
        if szz <= 0.0 or not np.isfinite(szz):
            return np.nan
        sxx_z = float(s[0, 0] - (s[0, 2] * s[0, 2]) / szz)
        syy_z = float(s[1, 1] - (s[1, 2] * s[1, 2]) / szz)
        if sxx_z <= 0.0 or syy_z <= 0.0:
            return np.nan
        sxy_z = float(s[0, 1] - (s[0, 2] * s[1, 2]) / szz)
        return float(sxy_z / np.sqrt(sxx_z * syy_z))

    lo, hi = boot_ci(cluster_pr, len(grams_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, n_ge2


def summarize_lag_distribution(df: pd.DataFrame, level: str, handedness: str) -> dict:
    """Summarize lag_ms distribution (and supporting timing metrics) for a subset."""
    lag = df["lag_ms"].to_numpy(dtype=float)
    lag = lag[np.isfinite(lag)]
    n = len(lag)
    if n == 0:
        return dict(level=level, handedness=handedness, n=0)

    q25, med, q75 = np.percentile(lag, [25.0, 50.0, 75.0])
    n_before = int(np.sum(lag < -LAG_ZERO_TOL_MS))
    n_at = int(np.sum(np.abs(lag) <= LAG_ZERO_TOL_MS))
    n_after = int(np.sum(lag > LAG_ZERO_TOL_MS))

    def med_iqr(col: str) -> tuple[float, float]:
        vals = df[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return (np.nan, np.nan)
        a, b, c = np.percentile(vals, [25.0, 50.0, 75.0])
        return float(b), float(c - a)

    lost_med, lost_iqr = med_iqr("lost_before_fp")
    open_med, open_iqr = med_iqr("opening_rate")
    sep_max_med, sep_max_iqr = med_iqr("sep_max")
    sep_fp_med, sep_fp_iqr = med_iqr("sep_fp")
    close_med, close_iqr = med_iqr("avg_close")

    return dict(
        level=level,
        handedness=handedness,
        n=n,
        lag_mean_ms=float(np.mean(lag)),
        lag_sd_ms=float(np.std(lag, ddof=1)) if n > 1 else np.nan,
        lag_median_ms=float(med),
        lag_q25_ms=float(q25),
        lag_q75_ms=float(q75),
        lag_iqr_ms=float(q75 - q25),
        lag_min_ms=float(np.min(lag)),
        lag_max_ms=float(np.max(lag)),
        n_before_fp=n_before,
        pct_before_fp=float(100.0 * n_before / n),
        n_at_fp=n_at,
        pct_at_fp=float(100.0 * n_at / n),
        n_after_fp=n_after,
        pct_after_fp=float(100.0 * n_after / n),
        pct_at_or_before_fp=float(100.0 * (n_before + n_at) / n),
        lost_before_fp_median_deg=lost_med,
        lost_before_fp_iqr_deg=lost_iqr,
        opening_rate_median_dps=open_med,
        opening_rate_iqr_dps=open_iqr,
        sep_max_median_deg=sep_max_med,
        sep_max_iqr_deg=sep_max_iqr,
        sep_fp_median_deg=sep_fp_med,
        sep_fp_iqr_deg=sep_fp_iqr,
        avg_close_median_dps=close_med,
        avg_close_iqr_dps=close_iqr,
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
        "max_rotation_hip_shoulder_separation",
        "rotation_hip_shoulder_separation_fp",
        "fp_poi_time",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")

    ang_cols = [
        "session_pitch",
        "time",
        "torso_pelvis_angle_z",
        "pkh_time",
        "fp_poi_time",
        "BR_time",
    ]
    ang = pd.read_csv(DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols)
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_from_session_pitch_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    poi_pids = set(poi["session_pitch"])
    add_check("n_pitches_poi", len(poi), len(poi) == 411)
    add_check("n_pitches_joint_angles_matches_poi", len(ang_grp), set(ang_grp.keys()) == poi_pids)
    if set(ang_grp.keys()) != poi_pids:
        raise SystemExit("STOP: session_pitch mismatch between POI and joint_angles.")

    # ---------------- 1. Per-pitch extraction (PKH -> BR) ----------------
    rows = []
    max_fp_dt = 0.0
    n_fp_outside_pkh_br = 0
    n_open_before_pkh = 0
    n_fp_br_max_at_fp = 0
    opening_rate_step_means = []

    for pid in poi["session_pitch"]:
        ga = ang_grp[pid]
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
        if not (s0 <= i_fp <= e):
            n_fp_outside_pkh_br += 1
        max_fp_dt = max(max_fp_dt, float(abs(t[i_fp] - fp)))

        seg = np.arange(s0, e + 1)
        if np.isnan(sep[seg]).any():
            raise SystemExit(f"STOP: NaN torso_pelvis_angle_z in PKH->BR window for {pid}")

        j = int(seg[np.argmax(sep[seg])])
        t_maxsep = float(t[j])
        t_br = float(t[e])
        lag_ms = 1000.0 * (t_maxsep - fp)

        if j < i_fp:
            peak_cat = "before_fp"
        elif j == i_fp:
            peak_cat = "at_fp"
        else:
            peak_cat = "after_fp"

        seg_fp_br = np.arange(i_fp, e + 1)
        if len(seg_fp_br) > 0 and int(seg_fp_br[np.argmax(sep[seg_fp_br])]) == i_fp:
            n_fp_br_max_at_fp += 1

        sep_fp = float(sep[i_fp])
        sep_max = float(sep[j])
        sep_br = float(sep[e])
        lost_before_fp = sep_max - sep_fp

        dt_max_br = t_br - t_maxsep
        avg_close = float((sep_max - sep_br) / dt_max_br) if dt_max_br > 0.0 else np.nan

        i_open = near(t, t_maxsep - OPEN_WINDOW_S)
        if float(t[i_open]) < pkh - 1e-6:
            n_open_before_pkh += 1
        open_dt = t_maxsep - float(t[i_open])
        if j > i_open and open_dt > 0.0 and not np.isnan(sep[i_open]):
            opening_rate = float((sep[j] - sep[i_open]) / open_dt)
            step_dt = np.diff(t[i_open : j + 1])
            step_dsep = np.diff(sep[i_open : j + 1])
            step_mean = (
                float(np.mean(step_dsep / step_dt))
                if np.all(step_dt > 0.0) and not np.isnan(step_dsep).any()
                else np.nan
            )
        else:
            opening_rate = np.nan
            step_mean = np.nan
        opening_rate_step_means.append(step_mean)

        rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh,
                fp_poi_time_ang=fp,
                BR_time=br,
                t_maxsep=t_maxsep,
                lag_ms=lag_ms,
                peak_timing_cat=peak_cat,
                sep_fp=sep_fp,
                sep_max=sep_max,
                sep_br=sep_br,
                lost_before_fp=lost_before_fp,
                open_dt_ms=1000.0 * open_dt,
                opening_rate=opening_rate,
                dt_max_br=dt_max_br,
                avg_close=avg_close,
            )
        )

    per_pitch = poi.merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")
    step_means_arr = np.asarray(opening_rate_step_means, dtype=float)

    # ---------------- Sanity checks ----------------
    fp_poi_diff = float(np.nanmax(np.abs(per_pitch["fp_poi_time"] - per_pitch["fp_poi_time_ang"])))
    add_check("fp_poi_time_poi_vs_angles_max_abs_diff_s", f"{fp_poi_diff:.6f}", fp_poi_diff < 1e-6)
    add_check("fp_poi_time_max_dist_to_sample_s", f"{max_fp_dt:.6f}", max_fp_dt < 1.0 / 360.0)
    add_check("event_order_fp_outside_pkh_br", n_fp_outside_pkh_br, n_fp_outside_pkh_br == 0)

    r_sep_max = pearson_r(
        per_pitch["sep_max"].to_numpy(dtype=float),
        per_pitch["max_rotation_hip_shoulder_separation"].to_numpy(dtype=float),
    )
    med_sep_max_diff = float(
        np.median(np.abs(per_pitch["sep_max"] - per_pitch["max_rotation_hip_shoulder_separation"]))
    )
    max_sep_max_diff = float(
        np.max(np.abs(per_pitch["sep_max"] - per_pitch["max_rotation_hip_shoulder_separation"]))
    )
    add_check(
        "sep_max_vs_poi_max_rotation_hss",
        f"r={r_sep_max:.6f}, med|diff|={med_sep_max_diff:.4f}deg, max|diff|={max_sep_max_diff:.4f}deg",
        r_sep_max > 0.999 and med_sep_max_diff < 0.1,
    )

    r_sep_fp = pearson_r(
        per_pitch["sep_fp"].to_numpy(dtype=float),
        per_pitch["rotation_hip_shoulder_separation_fp"].to_numpy(dtype=float),
    )
    max_sep_fp_diff = float(
        np.max(np.abs(per_pitch["sep_fp"] - per_pitch["rotation_hip_shoulder_separation_fp"]))
    )
    add_check(
        "sep_fp_vs_poi_rotation_hss_fp",
        f"r={r_sep_fp:.6f}, max|diff|={max_sep_fp_diff:.4f}deg",
        r_sep_fp > 0.9999 and max_sep_fp_diff < 0.5,
    )

    n_dt_le0 = int((per_pitch["dt_max_br"] <= 0.0).sum())
    add_check("pitches_with_dt_max_br_le_0", n_dt_le0, n_dt_le0 == 0)

    n_nan_open = int(per_pitch["opening_rate"].isna().sum())
    open_dt_min = float(per_pitch["open_dt_ms"].min())
    open_dt_max = float(per_pitch["open_dt_ms"].max())
    add_check(
        "opening_rate_nan_and_window_ms",
        f"nan={n_nan_open}, dt_range=[{open_dt_min:.2f},{open_dt_max:.2f}]ms, before_pkh={n_open_before_pkh}",
        n_nan_open == 0 and open_dt_min >= 45.0 and open_dt_max <= 55.0,
    )

    valid_step = np.isfinite(step_means_arr) & np.isfinite(per_pitch["opening_rate"].to_numpy(dtype=float))
    r_open_methods = pearson_r(
        per_pitch["opening_rate"].to_numpy(dtype=float)[valid_step],
        step_means_arr[valid_step],
    )
    add_check("opening_rate_secant_vs_step_diff_r", f"{r_open_methods:.6f}", r_open_methods > 0.999)

    for hand in ("R", "L"):
        sub = per_pitch[per_pitch["p_throws"] == hand]
        med_max = float(sub["sep_max"].median())
        med_fp = float(sub["sep_fp"].median())
        med_cl = float(sub["avg_close"].median())
        add_check(
            f"handedness_{hand}_sep_and_close_sign",
            f"n={len(sub)}, med_max={med_max:.1f}deg, med_fp={med_fp:.1f}deg, med_close={med_cl:.1f}deg/s",
            med_max > 0.0 and med_fp > 0.0 and med_cl > 0.0,
        )

    add_check("fp_br_window_max_at_fp_count", f"{n_fp_br_max_at_fp}/{len(per_pitch)}", True)

    # ---------------- Pitcher means ----------------
    num_cols = [
        SPEED_COL,
        "lag_ms",
        "sep_fp",
        "sep_max",
        "sep_br",
        "lost_before_fp",
        "opening_rate",
        "dt_max_br",
        "avg_close",
        "max_rotation_hip_shoulder_separation",
        "rotation_hip_shoulder_separation_fp",
    ]
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- 2. Distribution of lag_ms by handedness ----------------
    dist_rows = []
    for level_name, df_src in [("pitch", per_pitch), ("pitcher_mean", ath)]:
        dist_rows.append(summarize_lag_distribution(df_src, level_name, "all"))
        for hand in ("R", "L"):
            dist_rows.append(
                summarize_lag_distribution(df_src[df_src["p_throws"] == hand], level_name, hand)
            )
    dist_df = pd.DataFrame(dist_rows)

    # ---------------- 3 & 4. Between, partial, and within correlations ----------------
    corr_rows = []

    def add_corr_row(
        target: str,
        metric: str,
        control: str | None,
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
            target=target,
            analysis_type=atype,
            metric=metric,
            controls=ctrl_lbl,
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

    # Item 3: pitch_speed_mph vs timing / opening metrics (+ separation context)
    for m in ["lag_ms", "lost_before_fp", "opening_rate", "sep_max", "sep_fp", "avg_close"]:
        row = add_corr_row(SPEED_COL, m, None)
        if m == "avg_close":
            add_check(
                "replicate_avg_close_r_between_vs_0.4352",
                f"{row['r_between']:.4f}",
                abs(row["r_between"] - 0.4352) < 0.005,
            )

    for m in ["lag_ms", "lost_before_fp", "opening_rate"]:
        add_corr_row(SPEED_COL, m, "sep_max")

    # Item 4: avg_close vs lag_ms (+ lost_before_fp, opening_rate, partial|sep_max)
    for m in ["lag_ms", "lost_before_fp", "opening_rate"]:
        add_corr_row("avg_close", m, None)
    add_corr_row("avg_close", "lag_ms", "sep_max")

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 3. Split-half (sorted sessions, default_rng(7)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    split_specs = [
        (SPEED_COL, "lag_ms", None),
        (SPEED_COL, "lost_before_fp", None),
        (SPEED_COL, "opening_rate", None),
        (SPEED_COL, "lag_ms", "sep_max"),
        (SPEED_COL, "lost_before_fp", "sep_max"),
        (SPEED_COL, "opening_rate", "sep_max"),
        ("avg_close", "lag_ms", None),
    ]

    split_rows = []
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for target, m, ctrl in split_specs:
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

    # ---------------- Save CSVs (5 files) ----------------
    per_pitch_out = per_pitch.drop(columns=["fp_poi_time_ang"])
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    dist_df.to_csv(OUT_DIR / "lag_distribution.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- Concise stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS (failed={failed}) | "
        f"sep_max vs POI r={r_sep_max:.6f} med|d|={med_sep_max_diff:.4f}deg | "
        f"sep_fp vs POI r={r_sep_fp:.6f} max|d|={max_sep_fp_diff:.4f}deg"
    )
    print(
        f"Data: {len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r} R / {n_l} L) | "
        f"FP->BR max at FP: {n_fp_br_max_at_fp}/{len(per_pitch)}"
    )

    for lvl, hand in [("pitch", "all"), ("pitch", "R"), ("pitch", "L"), ("pitcher_mean", "all")]:
        drow = dist_df[(dist_df["level"] == lvl) & (dist_df["handedness"] == hand)].iloc[0]
        print(
            f"Lag({lvl:12s} {hand:3s}, n={int(drow['n']):3d}): "
            f"med={drow['lag_median_ms']:+.1f}ms IQR=[{drow['lag_q25_ms']:+.1f},{drow['lag_q75_ms']:+.1f}] ({drow['lag_iqr_ms']:.1f}ms) | "
            f"<FP={drow['pct_before_fp']:.1f}% =FP={drow['pct_at_fp']:.1f}% >FP={drow['pct_after_fp']:.1f}% | "
            f"lost_med={drow['lost_before_fp_median_deg']:.2f}deg open_med={drow['opening_rate_median_dps']:.1f}deg/s"
        )

    for m in ["lag_ms", "lost_before_fp", "opening_rate"]:
        b = corr_df[(corr_df["target"] == SPEED_COL) & (corr_df["analysis_type"] == "bivariate") & (corr_df["metric"] == m)].iloc[0]
        p = corr_df[(corr_df["target"] == SPEED_COL) & (corr_df["analysis_type"] == "partial") & (corr_df["metric"] == m)].iloc[0]
        print(
            f"Speed vs {m:14s}: btw={b['r_between']:+.3f} [{b['ci_lo']:+.3f},{b['ci_hi']:+.3f}] | "
            f"part|sep_max={p['r_between']:+.3f} [{p['ci_lo']:+.3f},{p['ci_hi']:+.3f}] | "
            f"within={b['r_within']:+.3f} [{b['r_within_lo']:+.3f},{b['r_within_hi']:+.3f}]"
        )

    for lvl in ("within", "between"):
        for m in ["lag_ms", "lost_before_fp", "opening_rate"]:
            h1 = split_df[(split_df["level"] == lvl) & (split_df["half"] == "half_1") & (split_df["target"] == SPEED_COL) & (split_df["metric"] == m) & (split_df["controls"] == "none")].iloc[0]
            h2 = split_df[(split_df["level"] == lvl) & (split_df["half"] == "half_2") & (split_df["target"] == SPEED_COL) & (split_df["metric"] == m) & (split_df["controls"] == "none")].iloc[0]
            print(
                f"SplitHalf({lvl:7s}) {m:14s}: "
                f"H1={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] | "
                f"H2={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
            )

    c_b = corr_df[(corr_df["target"] == "avg_close") & (corr_df["analysis_type"] == "bivariate") & (corr_df["metric"] == "lag_ms")].iloc[0]
    c_p = corr_df[(corr_df["target"] == "avg_close") & (corr_df["analysis_type"] == "partial") & (corr_df["metric"] == "lag_ms")].iloc[0]
    print(
        f"Close vs lag_ms        : btw={c_b['r_between']:+.3f} [{c_b['ci_lo']:+.3f},{c_b['ci_hi']:+.3f}] (p={c_b['p_value']:.4g}) | "
        f"part|sep_max={c_p['r_between']:+.3f} [{c_p['ci_lo']:+.3f},{c_p['ci_hi']:+.3f}] | "
        f"within={c_b['r_within']:+.3f} [{c_b['r_within_lo']:+.3f},{c_b['r_within_hi']:+.3f}]"
    )
    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
