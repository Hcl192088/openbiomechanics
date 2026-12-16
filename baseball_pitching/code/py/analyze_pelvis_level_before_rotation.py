"""Claim (2026-12-16): "The pelvis has to be level before it can start rotating."

Operationalisation (lab +z up, all pitches; times in ms relative to FP = fp_poi_time):
  Pelvis level  : hip-line tilt from landmarks, tilt_lm = asin((rear_hip_z - lead_hip_z) / |rear_hip - lead_hip|),
                  + = throwing-side (rear) hip higher.  z is not affected by left-hander mirroring, so the same
                  formula holds for both hands.  pelvis_angle_y (joint angle, + = throwing-side hip up per
                  落地骨盆側傾與球速) is reported as a cross-check.
  Rotation onset: pelvis_velo_z inside PKH -> BR (scalar rotation speed only, see AGENTS.md):
                  on0 = last upward crossing of 0 deg/s before the peak; on10 / on30 = last upward crossing of
                  10% / 30% of the peak.  closed = time of min pelvis_angle_z in PKH -> FP (same as
                  analyze_mtp_pelvis_onset_and_closed_pelvis.py).
  Level time    : level = first time tilt_lm reaches 0 from below after PKH (inside PKH -> BR);
                  near5 = first time tilt_lm reaches -5 deg (lenient "nearly level").  If already at/above the
                  threshold at PKH, the time is PKH and the pitch is flagged (*_at_pkh).

Questions
  Q1  What is the hip-line tilt at each onset definition?  Share of pitches with |tilt| <= 5 deg.
  Q2  Does "level" come before onset?  Gap = onset - level time (positive = level first).
  Q3  Do the two times move together?  Pitcher-level r and within-pitcher r (pitch minus pitcher mean),
      pitcher bootstrap 95% CI (2,000, seed 0).
  Q4  Is tilt at onset related to speed?  Pitcher-level and within-pitcher slope (mph per SD), session
      bootstrap CI.
  Q5  Follow-up "maybe a fixed value, just not level" (pitcher-specific value): within-pitcher SD of tilt at the
      real onset vs tilt at a pseudo onset (pitcher's mean onset offset from FP, or from PKH).  A tilt gate
      predicts ratio < 1.
  Q6  Same, common value: scan c = -18..+4 deg; t_c = first time tilt reaches c after PKH.  A gate predicts
      onset after t_c in ~all pitches and within-pitcher SD(onset - t_c) < SD(onset - FP) and < SD(onset - PKH).
      Best c per onset (min ratio vs FP, n >= MIN_N crossings) gets a pitcher bootstrap CI (optimistic:
      selected).  precede_all counts pitches already >= c at PKH as having reached c first.

Outputs: pelvis_level_rotation_outputs/{per_pitch.csv, q1_tilt_at_onset.csv, q2_q3_timing.csv, q4_speed.csv,
         q5_pitcher_specific_value.csv, q6_threshold_scan.csv, q6_best_threshold.csv, trajectory.csv,
         sign_check.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "pelvis_level_rotation_outputs"
NB = 2000
ONSETS = ["closed", "on0", "on10", "on30"]
GRID = np.arange(-650, 151, 5)  # ms relative to FP, for the trajectory figure
CS = np.arange(-18.0, 5.0, 1.0)  # candidate common tilt thresholds (deg) for Q6
MIN_N = 150  # Q6: minimum pitches with an observed crossing after PKH (pitchers with >= 2 pitches)


def cross_up(t, w, thr, ip):
    below = np.flatnonzero(w[:ip] < thr)
    if len(below) == 0:
        return np.nan
    k = below[-1]
    return t[k] + (thr - w[k]) / (w[k + 1] - w[k]) * (t[k + 1] - t[k])


def first_cross_up(t, y, thr):
    """First time y reaches thr from below after the window start.  Returns (time, already_at_start)."""
    if y[0] >= thr:
        return t[0], True
    idx = np.flatnonzero((y[:-1] < thr) & (y[1:] >= thr))
    if len(idx) == 0:
        return np.nan, False
    k = idx[0]
    return t[k] + (thr - y[k]) / (y[k + 1] - y[k]) * (t[k + 1] - t[k]), False


def load():
    ev = ["pkh_time", "fp_poi_time", "MER_time", "BR_time"]
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=["session_pitch", "time", *ev, "pelvis_angle_y", "pelvis_angle_z"])
    V = pd.read_csv(DATA / "full_sig/joint_velos.csv", usecols=["session_pitch", "time", "pelvis_velo_z"])
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", *[f"{s}_hip_{a}" for s in ("rear", "lead") for a in "xyz"]])
    d = J.merge(V, on=["session_pitch", "time"], validate="one_to_one").merge(
        L, on=["session_pitch", "time"], validate="one_to_one")
    dv = d[[f"rear_hip_{a}" for a in "xyz"]].to_numpy() - d[[f"lead_hip_{a}" for a in "xyz"]].to_numpy()
    d["tilt_lm"] = np.degrees(np.arcsin(dv[:, 2] / np.linalg.norm(dv, axis=1)))
    P = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "session", "p_throws", "pitch_speed_mph"])
    return d, P, ev


def per_pitch(d, ev):
    rows, sign_rows, grid_rows, curves = [], [], [], {}
    for sp, g in d.groupby("session_pitch"):
        pkh, fp, mer, br = g[ev].iloc[0]
        if np.isnan([pkh, fp, mer, br]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        t = g.time.to_numpy()
        w = g.pelvis_velo_z.to_numpy()
        tl = g.tilt_lm.to_numpy()
        ay = g.pelvis_angle_y.to_numpy()
        ip = int(np.argmax(w))
        pre = t <= fp
        on = {"closed": t[pre][np.argmin(g.pelvis_angle_z.to_numpy()[pre])],
              "on0": cross_up(t, w, 0.0, ip), "on10": cross_up(t, w, 0.1 * w[ip], ip),
              "on30": cross_up(t, w, 0.3 * w[ip], ip)}
        lvl, lvl0 = first_cross_up(t, tl, 0.0)
        nl5, nl50 = first_cross_up(t, tl, -5.0)
        r = {"session_pitch": sp, "level": lvl, "level_at_pkh": lvl0, "near5": nl5, "near5_at_pkh": nl50,
             "peak": t[ip], "mer": mer, **on}
        tg = fp + GRID / 1e3
        ok = (tg >= t[0]) & (tg <= t[-1])
        grid_rows.append(np.r_[np.where(ok, np.interp(tg, t, tl), np.nan),
                               np.where(ok, np.interp(tg, t, w / w[ip]), np.nan)])
        for k, tk in [("pkh", pkh), ("fp", fp), ("peak", t[ip]), *on.items()]:
            r[f"tilt_{k}"] = np.interp(tk, t, tl) if np.isfinite(tk) else np.nan
            r[f"ay_{k}"] = np.interp(tk, t, ay) if np.isfinite(tk) else np.nan
        r["tilt_min_pkh_peak"] = np.min(np.abs(tl[: ip + 1]))
        for k in ["level", "near5", "peak", "mer", *ONSETS]:
            r[k] = 1e3 * (r[k] - fp)
        r["pkh"] = 1e3 * (pkh - fp)
        for c in CS:  # first time tilt reaches c after PKH; NaN if already there at PKH or never
            tc, at0 = first_cross_up(t, tl, c)
            r[f"tc_{c:+.0f}"] = np.nan if (at0 or np.isnan(tc)) else 1e3 * (tc - fp)
            r[f"tc0_{c:+.0f}"] = at0
        curves[sp] = (1e3 * (t - fp), tl)
        rows.append(r)
        sign_rows.append({"session_pitch": sp, "r_tilt_ay": np.corrcoef(tl, ay)[0, 1]})
    G = pd.DataFrame(np.array(grid_rows), columns=[f"tilt_{m}" for m in GRID] + [f"wnorm_{m}" for m in GRID])
    G.insert(0, "session_pitch", [r["session_pitch"] for r in rows])
    return pd.DataFrame(rows), pd.DataFrame(sign_rows), G, curves


def within_ss(x, g):
    """Per-pitcher sum of squared deviations from the pitcher mean."""
    return ((x - x.groupby(g).transform("mean")) ** 2).groupby(g).sum()


def sd_ratio(ss_a, ss_b, rng, nb=NB):
    """sqrt(sum ss_a / sum ss_b) on the same pitch rows (df cancel), pitcher bootstrap 95% CI."""
    a, b = np.asarray(ss_a), np.asarray(ss_b)
    est = np.sqrt(a.sum() / b.sum())
    vals = [np.sqrt(a[p].sum() / b[p].sum()) for p in (rng.integers(0, len(a), len(a)) for _ in range(nb))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, lo, hi


def keep_multi(B):
    return B[B.groupby("session").session.transform("size") >= 2]


def q5_pitcher_value(A, curves, rng):
    """Pitcher-specific threshold: is tilt at the real onset more consistent within a pitcher than tilt at a
    pseudo onset placed at the pitcher's mean onset offset from FP (or from PKH)?  Ratio < 1 = gate-like."""
    rows = []
    for k in ONSETS:
        B = keep_multi(A[["session_pitch", "session", "pkh", k, f"tilt_{k}"]].dropna()).copy()
        off_fp = B.groupby("session")[k].transform("mean")
        off_pkh = (B[k] - B.pkh).groupby(B.session).transform("mean")
        B["ps_fp"] = [np.interp(o, *curves[s], left=np.nan, right=np.nan)
                      for s, o in zip(B.session_pitch, off_fp)]
        B["ps_pkh"] = [np.interp(p + o, *curves[s], left=np.nan, right=np.nan)
                       for s, p, o in zip(B.session_pitch, B.pkh, off_pkh)]
        B = keep_multi(B.dropna())
        ss = {c: within_ss(B[c], B.session) for c in (f"tilt_{k}", "ps_fp", "ps_pkh")}
        dfw = len(B) - B.session.nunique()
        pm = B.groupby("session")[f"tilt_{k}"].mean()
        for ref in ("ps_fp", "ps_pkh"):
            est, lo, hi = sd_ratio(ss[f"tilt_{k}"], ss[ref], rng)
            rows.append(dict(onset=k, ref=ref, n=len(B), pitchers=B.session.nunique(),
                             sd_within_actual=np.sqrt(ss[f"tilt_{k}"].sum() / dfw),
                             sd_within_ref=np.sqrt(ss[ref].sum() / dfw), sd_ratio=est, lo=lo, hi=hi,
                             sd_between_pitcher_means=pm.std(), pitcher_mean_q1=pm.quantile(.25),
                             pitcher_mean_q3=pm.quantile(.75)))
    return pd.DataFrame(rows)


def q6_threshold_scan(A, rng):
    """Common threshold c: is onset locked to the time tilt first reaches c more tightly than to FP or PKH?
    sdr_fp = within-pitcher SD(onset - t_c) / SD(onset - FP); < 1 and precede ~ 100% = gate-like."""
    rows = []
    for k in ONSETS:
        for c in CS:
            col = f"tc_{c:+.0f}"
            on = A[k].notna()
            # precede_all: share of pitches with an onset that reached c before it, counting "already >= c at
            # PKH" as reached; the SD ratios use only pitches with an observed crossing after PKH.
            pre_all = (A.loc[on, f"tc0_{c:+.0f}"].astype(bool) | (A.loc[on, col] <= A.loc[on, k])).mean()
            B = keep_multi(A[["session", k, "pkh", col]].dropna())
            if len(B) < MIN_N:
                continue
            gap = B[k] - B[col]
            ss_gap, ss_fp, ss_pkh = (within_ss(x, B.session) for x in (gap, B[k], B[k] - B.pkh))
            dx = B[col] - B.groupby("session")[col].transform("mean")
            dy = B[k] - B.groupby("session")[k].transform("mean")
            rows.append(dict(onset=k, c=c, n=len(B), pitchers=B.session.nunique(), precede_all=pre_all,
                             precede=(gap >= 0).mean(),
                             gap_med=gap.median(), sd_onset_fp_ms=np.sqrt(ss_fp.sum() / (len(B) - B.session.nunique())),
                             sdr_fp=np.sqrt(ss_gap.sum() / ss_fp.sum()), sdr_pkh=np.sqrt(ss_gap.sum() / ss_pkh.sum()),
                             r_within=np.corrcoef(dx, dy)[0, 1]))
    S = pd.DataFrame(rows)
    best = []
    for k, s in S.groupby("onset", sort=False):
        z = s.loc[s.sdr_fp.idxmin()]
        col = f"tc_{z.c:+.0f}"
        B = keep_multi(A[["session", k, "pkh", col]].dropna())
        gap = B[k] - B[col]
        _, lo, hi = sd_ratio(within_ss(gap, B.session), within_ss(B[k], B.session), rng)
        best.append({**z.to_dict(), "sdr_fp_lo": lo, "sdr_fp_hi": hi})
    return S, pd.DataFrame(best)


def boot_ci(stat, groups, rng, nb=NB):
    u = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in u}
    vals = []
    for _ in range(nb):
        pick = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        vals.append(stat(pick))
    return np.nanpercentile(vals, [2.5, 97.5])


def r_two_level(A, x, y, rng):
    """Pitcher-level r (pitcher means) and within-pitcher r (deviations), pitcher bootstrap."""
    A = A[["session", x, y]].dropna()
    M = A.groupby("session")[[x, y]].mean()
    D = A[[x, y]] - A.groupby("session")[[x, y]].transform("mean")
    out = {}
    m_g = M.index.to_numpy()
    out["r_between"] = np.corrcoef(M[x], M[y])[0, 1]
    out["r_between_ci"] = boot_ci(lambda p: np.corrcoef(M[x].to_numpy()[p], M[y].to_numpy()[p])[0, 1], m_g, rng)
    g = A.session.to_numpy()
    out["r_within"] = np.corrcoef(D[x], D[y])[0, 1]
    out["r_within_ci"] = boot_ci(lambda p: np.corrcoef(D[x].to_numpy()[p], D[y].to_numpy()[p])[0, 1], g, rng)
    return out, len(A), len(M)


def slope_two_level(A, x, rng):
    A = A[["session", x, "pitch_speed_mph"]].dropna()
    M = A.groupby("session")[[x, "pitch_speed_mph"]].mean()
    D = A[[x, "pitch_speed_mph"]] - A.groupby("session")[[x, "pitch_speed_mph"]].transform("mean")

    def b(X, Y):
        return np.polyfit(X / X.std(), Y, 1)[0]

    res = {}
    res["b_between"] = b(M[x].to_numpy(), M.pitch_speed_mph.to_numpy())
    res["b_between_ci"] = boot_ci(lambda p: b(M[x].to_numpy()[p], M.pitch_speed_mph.to_numpy()[p]),
                                  M.index.to_numpy(), rng)
    res["b_within"] = b(D[x].to_numpy(), D.pitch_speed_mph.to_numpy())
    res["b_within_ci"] = boot_ci(lambda p: b(D[x].to_numpy()[p], D.pitch_speed_mph.to_numpy()[p]),
                                 A.session.to_numpy(), rng)
    return res, len(A), len(M)


def make_figure(traj, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, c1 = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    x = traj.ms_from_fp.to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True, facecolor="#fcfcfb")
    panels = [("tilt", 1.0, "Hip-line tilt (deg)\n+ throwing-side hip up / − glove-side up",
               "Hip-line tilt (median, IQR band)"),
              ("wnorm", 100.0, "Pelvis rotation speed\n(% of own peak, pelvis_velo_z)",
               "Pelvis rotation speed (median, IQR band)")]
    events = [("on0", "speed > 0"), ("on10", "10% peak"), ("fp", "FP"), ("mer", "MER")]
    t_ev = {k: (0.0 if k == "fp" else A[k].median()) for k, _ in events}
    for ax, (p, sc, ylab, title) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        ax.fill_between(x, sc * traj[f"{p}_q1"], sc * traj[f"{p}_q3"], color=c1, alpha=0.18, lw=0)
        ax.plot(x, sc * traj[f"{p}_med"], color=c1, lw=2)
        ax.axhline(0, color=muted, lw=1)
        if p == "tilt":
            ax.axhspan(-5, 5, color=muted, alpha=0.08, lw=0)
            ax.text(x[0] + 5, 0.8, "level (0°); shaded ±5°", ha="left", va="bottom", fontsize=8, color=muted)
        for k, lab in events:
            ax.axvline(t_ev[k], color=muted, lw=1, ls=(0, (3, 3)))
        ax.set_ylabel(ylab, fontsize=9, color=ink)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.grid(axis="y", color=grid, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=8)
    ymax = axes[0].get_ylim()[1]
    for k, lab in events:
        axes[0].text(t_ev[k] + 6, ymax, f"{lab}\n{t_ev[k]:+.0f} ms", fontsize=7.5, color=muted, va="top")
    axes[1].set_xlabel("Time from foot plant (ms, FP = fp_poi_time); dashed = median event times", fontsize=9, color=ink)
    axes[1].set_xlim(x[0], x[-1])
    fig.tight_layout()
    path = HERE.parents[1] / "imgs" / "pelvis_level_vs_rotation_onset.png"
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    d, P, ev = load()
    A, S, G, curves = per_pitch(d, ev)
    A = A.merge(P, on="session_pitch", validate="one_to_one")
    A.to_csv(OUT / "per_pitch.csv", index=False)
    S.to_csv(OUT / "sign_check.csv", index=False)
    traj = pd.DataFrame({"ms_from_fp": GRID})
    for p in ("tilt", "wnorm"):
        X = G[[f"{p}_{m}" for m in GRID]].to_numpy()
        n_ok = np.isfinite(X).sum(0)
        traj[f"{p}_n"] = n_ok
        for q, nm in [(25, "q1"), (50, "med"), (75, "q3")]:
            traj[f"{p}_{nm}"] = np.where(n_ok >= 200, np.nanpercentile(X, q, axis=0), np.nan)
    traj.to_csv(OUT / "trajectory.csv", index=False)
    print("figure", make_figure(traj, A).name)
    print(f"pitches {len(A)}, sessions {A.session.nunique()}; tilt_lm vs pelvis_angle_y per-pitch r "
          f"median {S.r_tilt_ay.median():+.2f} (min {S.r_tilt_ay.min():+.2f})")

    # Q1 tilt at events
    q1 = []
    for k in ["pkh", *ONSETS, "fp", "peak"]:
        v = A[f"tilt_{k}"].dropna()
        q1.append(dict(event=k, time_med_ms=0.0 if k == "fp" else A[k].median(), n=len(v),
                       tilt_med=v.median(), tilt_q1=v.quantile(.25), tilt_q3=v.quantile(.75),
                       abs_le5=(v.abs() <= 5).mean(), abs_le2=(v.abs() <= 2).mean(),
                       ay_med=A[f"ay_{k}"].median()))
    q1 = pd.DataFrame(q1)
    q1.to_csv(OUT / "q1_tilt_at_onset.csv", index=False)
    for z in q1.itertuples():
        print(f"Q1 {z.event:6s} t {z.time_med_ms:+6.0f} ms  tilt {z.tilt_med:+5.1f} [{z.tilt_q1:+5.1f},"
              f"{z.tilt_q3:+5.1f}]  |tilt|<=5 {z.abs_le5:.0%}")

    # Q2/Q3 timing
    rng = np.random.default_rng(0)
    for lv in ("level", "near5"):
        print(f"Q2 {lv}: reached {A[lv].notna().mean():.0%}, already at PKH {A[lv + '_at_pkh'].mean():.0%}, "
              f"reached before rotation-speed peak {(A[lv] <= A.peak).mean():.0%}, median {A[lv].median():+.0f} ms")
    q2 = []
    for lv in ("level", "near5"):
        for k in ONSETS:
            gap = (A[k] - A[lv])  # positive = level reached before onset
            ok = gap.notna()
            rr, n, m = r_two_level(A, lv, k, rng)
            q2.append(dict(level_def=lv, onset=k, n=n, pitchers=m, gap_med=gap.median(), gap_q1=gap.quantile(.25),
                           gap_q3=gap.quantile(.75), level_first=(gap[ok] >= 0).mean(),
                           within30=(gap[ok].abs() <= 30).mean(),
                           r_between=rr["r_between"], rb_lo=rr["r_between_ci"][0], rb_hi=rr["r_between_ci"][1],
                           r_within=rr["r_within"], rw_lo=rr["r_within_ci"][0], rw_hi=rr["r_within_ci"][1]))
    q2 = pd.DataFrame(q2)
    q2.to_csv(OUT / "q2_q3_timing.csv", index=False)
    for z in q2.itertuples():
        print(f"Q2 {z.level_def:5s} {z.onset:6s} gap {z.gap_med:+5.0f} [{z.gap_q1:+.0f},{z.gap_q3:+.0f}] "
              f"level-first {z.level_first:.0%} |gap|<=30 {z.within30:.0%} | r_btw {z.r_between:+.2f} "
              f"[{z.rb_lo:+.2f},{z.rb_hi:+.2f}] r_win {z.r_within:+.2f} [{z.rw_lo:+.2f},{z.rw_hi:+.2f}]")

    # Q4 speed
    q4 = []
    for k in ["tilt_closed", "tilt_on0", "tilt_on10", "tilt_fp"]:
        res, n, m = slope_two_level(A, k, rng)
        q4.append(dict(predictor=k, n=n, pitchers=m, b_between=res["b_between"], bb_lo=res["b_between_ci"][0],
                       bb_hi=res["b_between_ci"][1], b_within=res["b_within"], bw_lo=res["b_within_ci"][0],
                       bw_hi=res["b_within_ci"][1]))
    q4 = pd.DataFrame(q4)
    q4.to_csv(OUT / "q4_speed.csv", index=False)
    for z in q4.itertuples():
        print(f"Q4 {z.predictor:11s} btw {z.b_between:+.2f} [{z.bb_lo:+.2f},{z.bb_hi:+.2f}] "
              f"win {z.b_within:+.3f} [{z.bw_lo:+.3f},{z.bw_hi:+.3f}] mph/SD")

    # Q5 pitcher-specific threshold, Q6 common threshold scan
    q5 = q5_pitcher_value(A, curves, rng)
    q5.to_csv(OUT / "q5_pitcher_specific_value.csv", index=False)
    for z in q5.itertuples():
        print(f"Q5 {z.onset:6s} vs {z.ref:6s} n {z.n} SD_within {z.sd_within_actual:.2f} vs {z.sd_within_ref:.2f} deg "
              f"ratio {z.sd_ratio:.2f} [{z.lo:.2f},{z.hi:.2f}] | pitcher means SD {z.sd_between_pitcher_means:.1f}")
    q6, q6b = q6_threshold_scan(A, rng)
    q6.to_csv(OUT / "q6_threshold_scan.csv", index=False)
    q6b.to_csv(OUT / "q6_best_threshold.csv", index=False)
    print(f"Q6 scanned c {q6.c.min():+.0f}..{q6.c.max():+.0f}; max precede_all per onset: " + ", ".join(
        f"{k} {s.precede_all.max():.0%} (c {s.loc[s.precede_all.idxmax(), 'c']:+.0f}, "
        f"SDratio vs FP {s.loc[s.precede_all.idxmax(), 'sdr_fp']:.2f})" for k, s in q6.groupby("onset", sort=False)))
    for z in q6b.itertuples():
        print(f"Q6 {z.onset:6s} best c {z.c:+.0f} n {z.n:.0f} precede {z.precede_all:.0%} gap {z.gap_med:+.0f} ms "
              f"SDratio vs FP {z.sdr_fp:.2f} [{z.sdr_fp_lo:.2f},{z.sdr_fp_hi:.2f}] vs PKH {z.sdr_pkh:.2f} "
              f"r_win {z.r_within:+.2f} (SD onset-FP {z.sd_onset_fp_ms:.0f} ms)")


if __name__ == "__main__":
    main()
