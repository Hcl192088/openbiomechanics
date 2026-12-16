"""Follow-up (2026-12-16) to analyze_pelvis_level_before_rotation.py:
"Maybe it is not a tilt value but the pelvis *starting to level* that goes with rotation onset."

Leveling = hip-line tilt (tilt_lm, + = throwing-side hip higher) moving toward level.  Leveling rate =
np.gradient(tilt_lm, time) in deg/s, no extra filtering (rate difference lag-1 autocorr ~ +0.67, smooth).
Window PKH -> t_maxtilt (time of max tilt in PKH -> MER_time); peak leveling rate inside it.
Leveling onsets, built like the rotation onsets so they can be paired:
  most_tilted : min tilt in PKH -> t_maxtilt                    <-> closed (min pelvis_angle_z, PKH -> FP)
  lv0         : last upward crossing of rate 0 before peak rate  <-> on0
  lv10 / lv30 : last upward crossing of 10% / 30% of peak rate   <-> on10 / on30
All times in ms relative to FP = fp_poi_time.

Tests per pair (and all 4 x 4 cross pairs in the CSV):
  order   : gap = rotation onset - leveling onset (positive = leveling first); share leveling first.
  coupling: pitcher-level and within-pitcher r of the two times (pitcher bootstrap 2,000, seed 0).
  locking : within-pitcher SD(rotation onset - leveling onset) / SD(rotation onset - FP).  < 1 means leveling
            onset is a better anchor for rotation onset than foot plant is.
  partial : pitcher-level r of matched pairs after partialling out pitcher mean PKH time (stride duration).
Outputs: pelvis_leveling_onset_outputs/{per_pitch.csv, pairs.csv, pairs_between_partial_pkh.csv, trajectory.csv};
figure imgs/pelvis_leveling_rate_vs_rotation_speed.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pelvis_level_before_rotation import (ONSETS, cross_up, keep_multi, load, r_two_level, sd_ratio,
                                                  within_ss)

HERE = Path(__file__).resolve().parent
OUT = HERE / "pelvis_leveling_onset_outputs"
LEVELS = ["most_tilted", "lv0", "lv10", "lv30"]
PAIRS = dict(zip(ONSETS, LEVELS))
GRID = np.arange(-650, 151, 5)


def per_pitch(d, ev):
    rows, grid_rows = [], []
    for sp, g in d.groupby("session_pitch"):
        pkh, fp, mer, br = g[ev].iloc[0]
        if np.isnan([pkh, fp, mer, br]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        t = g.time.to_numpy()
        w = g.pelvis_velo_z.to_numpy()
        tl = g.tilt_lm.to_numpy()
        rate = np.gradient(tl, t)
        ip = int(np.argmax(w))
        pre = t <= fp
        r = {"session_pitch": sp,
             "closed": t[pre][np.argmin(g.pelvis_angle_z.to_numpy()[pre])],
             "on0": cross_up(t, w, 0.0, ip), "on10": cross_up(t, w, 0.1 * w[ip], ip),
             "on30": cross_up(t, w, 0.3 * w[ip], ip)}
        im = int(np.argmax(np.where(t <= mer, tl, -np.inf)))  # t_maxtilt
        iq = int(np.argmax(rate[: im + 1]))
        r.update({"t_maxtilt": t[im], "peak_rate": t[iq], "peak_rate_dps": rate[iq],
                  "most_tilted": t[int(np.argmin(tl[: im + 1]))],
                  "lv0": cross_up(t, rate, 0.0, iq), "lv10": cross_up(t, rate, 0.1 * rate[iq], iq),
                  "lv30": cross_up(t, rate, 0.3 * rate[iq], iq)})
        for k in [*ONSETS, *LEVELS, "t_maxtilt", "peak_rate"]:
            r[k] = 1e3 * (r[k] - fp)
        r["pkh"] = 1e3 * (pkh - fp)
        rows.append(r)
        tg = fp + GRID / 1e3
        ok = (tg >= t[0]) & (tg <= t[-1])
        grid_rows.append(np.r_[np.where(ok, np.interp(tg, t, rate / rate[iq]), np.nan),
                               np.where(ok, np.interp(tg, t, w / w[ip]), np.nan)])
    G = np.array(grid_rows)
    traj = pd.DataFrame({"ms_from_fp": GRID})
    for j, p in enumerate(("level_rate", "rot_speed")):
        X = G[:, j * len(GRID):(j + 1) * len(GRID)]
        n_ok = np.isfinite(X).sum(0)
        for q, nm in [(25, "q1"), (50, "med"), (75, "q3")]:
            traj[f"{p}_{nm}"] = np.where(n_ok >= 200, np.nanpercentile(X, q, axis=0), np.nan)
    return pd.DataFrame(rows), traj


def pair_stats(A, on, lv, rng):
    B = keep_multi(A[["session", on, lv]].dropna())
    gap = B[on] - B[lv]
    rr, n, m = r_two_level(B, lv, on, rng)
    ratio, lo, hi = sd_ratio(within_ss(gap, B.session), within_ss(B[on], B.session), rng)
    dfw = len(B) - B.session.nunique()
    return dict(onset=on, leveling=lv, n=n, pitchers=m, rot_med=B[on].median(), lev_med=B[lv].median(),
                gap_med=gap.median(), gap_q1=gap.quantile(.25), gap_q3=gap.quantile(.75),
                lev_first=(gap > 0).mean(), within30=(gap.abs() <= 30).mean(),
                r_between=rr["r_between"], rb_lo=rr["r_between_ci"][0], rb_hi=rr["r_between_ci"][1],
                r_within=rr["r_within"], rw_lo=rr["r_within_ci"][0], rw_hi=rr["r_within_ci"][1],
                sd_gap_ms=np.sqrt(within_ss(gap, B.session).sum() / dfw),
                sd_on_fp_ms=np.sqrt(within_ss(B[on], B.session).sum() / dfw),
                sd_lev_fp_ms=np.sqrt(within_ss(B[lv], B.session).sum() / dfw),
                lock_ratio=ratio, lock_lo=lo, lock_hi=hi)


def make_figure(traj, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, c_rot, c_lev = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    x = traj.ms_from_fp.to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for p, c, lab in [("rot_speed", c_rot, "Pelvis rotation speed (pelvis_velo_z)"),
                      ("level_rate", c_lev, "Pelvis leveling rate (d tilt / dt, + toward throwing-side hip up)")]:
        ax.fill_between(x, 100 * traj[f"{p}_q1"], 100 * traj[f"{p}_q3"], color=c, alpha=0.16, lw=0)
        ax.plot(x, 100 * traj[f"{p}_med"], color=c, lw=2, label=lab)
    ax.axhline(0, color=muted, lw=1)
    ev = [("lv10", "leveling 10%"), ("on10", "rotation 10%"), ("fp", "FP"), ("mer", None)]
    t_ev = {"lv10": A.lv10.median(), "on10": A.on10.median(), "fp": 0.0}
    top = 112
    for k, lab in ev[:3]:
        ax.axvline(t_ev[k], color=muted, lw=1, ls=(0, (3, 3)))
        left = k == "lv10"  # put the leveling label left of its line so it does not collide with rotation's
        ax.text(t_ev[k] + (-6 if left else 6), top, f"{lab}\n{t_ev[k]:+.0f} ms", fontsize=7.5, color=muted,
                va="top", ha="right" if left else "left")
    ax.set_ylim(-60, 115)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("% of each pitch's own peak", fontsize=9, color=ink)
    ax.set_xlabel("Time from foot plant (ms, FP = fp_poi_time); dashed = median event times; bands = IQR",
                  fontsize=9, color=ink)
    ax.set_title("Pelvis leveling rate vs rotation speed (median of 411 pitches)", fontsize=10, color=ink, loc="left")
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=ink)
    ax.grid(axis="y", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=8)
    fig.tight_layout()
    path = HERE.parents[1] / "imgs" / "pelvis_leveling_rate_vs_rotation_speed.png"
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    d, P, ev = load()
    A, traj = per_pitch(d, ev)
    A = A.merge(P, on="session_pitch", validate="one_to_one")
    A.to_csv(OUT / "per_pitch.csv", index=False)
    traj.to_csv(OUT / "trajectory.csv", index=False)
    print(f"pitches {len(A)}; peak leveling rate median {A.peak_rate_dps.median():.0f} deg/s at "
          f"{A.peak_rate.median():+.0f} ms; max tilt at {A.t_maxtilt.median():+.0f} ms")
    print("figure", make_figure(traj, A).name)
    rng = np.random.default_rng(0)
    rows = [pair_stats(A, on, lv, rng) for on in ONSETS for lv in LEVELS]
    S = pd.DataFrame(rows)
    S["matched"] = [PAIRS[o] == l for o, l in zip(S.onset, S.leveling)]
    S.to_csv(OUT / "pairs.csv", index=False)
    for z in S[S.matched].itertuples():
        print(f"{z.onset:6s}<->{z.leveling:11s} n {z.n} rot {z.rot_med:+.0f} lev {z.lev_med:+.0f} gap {z.gap_med:+.0f} "
              f"[{z.gap_q1:+.0f},{z.gap_q3:+.0f}] lev-first {z.lev_first:.0%} |gap|<=30 {z.within30:.0%} | "
              f"r_btw {z.r_between:+.2f} [{z.rb_lo:+.2f},{z.rb_hi:+.2f}] r_win {z.r_within:+.2f} "
              f"[{z.rw_lo:+.2f},{z.rw_hi:+.2f}] | lock {z.lock_ratio:.2f} [{z.lock_lo:.2f},{z.lock_hi:.2f}] "
              f"(SD gap {z.sd_gap_ms:.0f} vs on-FP {z.sd_on_fp_ms:.0f}, lev-FP {z.sd_lev_fp_ms:.0f} ms)")
    # Between-pitcher r partly reflects PKH -> FP duration (events near PKH shift with it): partial out pitcher
    # mean PKH time (ms before FP).
    M = A.groupby("session")[[*ONSETS, *LEVELS, "pkh"]].mean()

    def resid(y):
        ok = y.notna() & M.pkh.notna()
        return (y - np.polyval(np.polyfit(M.pkh[ok], y[ok], 1), M.pkh)).where(ok)

    part = pd.DataFrame([dict(onset=o, leveling=l, r_between=M[o].corr(M[l]),
                              r_between_partial_pkh=resid(M[o]).corr(resid(M[l]))) for o, l in PAIRS.items()])
    part.to_csv(OUT / "pairs_between_partial_pkh.csv", index=False)
    print("between r -> partial PKH: " + ", ".join(f"{z.onset}<->{z.leveling} {z.r_between:+.2f}->"
                                                   f"{z.r_between_partial_pkh:+.2f}" for z in part.itertuples()))
    b = S.loc[S.lock_ratio.idxmin()]
    print(f"best cross pair by lock: {b.onset}<->{b.leveling} lock {b.lock_ratio:.2f} [{b.lock_lo:.2f},{b.lock_hi:.2f}] "
          f"r_win {b.r_within:+.2f}; max r_win {S.r_within.max():+.2f} ({S.loc[S.r_within.idxmax(), 'onset']}<->"
          f"{S.loc[S.r_within.idxmax(), 'leveling']})")


if __name__ == "__main__":
    main()
