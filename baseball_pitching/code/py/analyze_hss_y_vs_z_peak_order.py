"""Claim (2026-12-16): "Y-axis hip-shoulder separation peaks first, then Z."

Variables (joint angle of thorax RTA relative to pelvis RPV, code/v3d/CMO.v3s TORSO_PELVIS_ANGLE, default XYZ
Cardan; left-handers mirrored to right-handed convention):
  torso_pelvis_angle_z : axial rotation = hip-shoulder separation (+ separated), peak = max in PKH -> BR.
  torso_pelvis_angle_y : lateral bend.  Sign validated here against landmarks: + = thorax leans toward the glove
                         side relative to the pelvis (per-pitch r with a landmark lean measure, sign_check below).
  The claim does not say which y direction, so both peaks are tested:
    ymin = max bend toward the throwing side relative to the pelvis (frontal-plane "separation" during the stride)
    ymax = max bend toward the glove side (trunk lateral flexion into release)
  All times in ms relative to FP = fp_poi_time; window PKH -> BR_time.

Tests (per y peak):
  order   : gap = t_zmax - t_y (positive = y first); share y first.
  coupling: pitcher-level / within-pitcher r of the two peak times (pitcher bootstrap 2,000, seed 0).
  locking : within-pitcher SD(t_zmax - t_y) / SD(t_zmax - FP); < 1 = z peak follows the y peak more tightly
            than it follows foot plant.
  speed   : exploratory two-level slopes (mph per SD) of |ymin| magnitude and of the ymin -> zmax gap.
Decomposition (landmarks, approximate frontal-plane projection): relative lean ~= trunk lab lean toward glove
side - pelvis hip-line tilt (tilt_lm, + = throwing-side hip higher), reported at the ymin time.
Outputs: hss_y_vs_z_outputs/{per_pitch.csv, order_coupling.csv, speed.csv, trajectory.csv, sign_check.csv};
figure imgs/hss_lateral_bend_vs_rotation_separation.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pelvis_level_before_rotation import keep_multi, r_two_level, sd_ratio, slope_two_level, within_ss

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "hss_y_vs_z_outputs"
GRID = np.arange(-650, 151, 5)
EV = ["pkh_time", "fp_poi_time", "MER_time", "BR_time"]


def load():
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=["session_pitch", "time", *EV, "torso_pelvis_angle_y", "torso_pelvis_angle_z"])
    pts = ("thorax_prox", "thorax_dist", "rear_hip", "lead_hip")
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", *[f"{p}_{a}" for p in pts for a in "xyz"]])
    d = J.merge(L, on=["session_pitch", "time"], validate="one_to_one")
    P = {p: d[[f"{p}_{a}" for a in "xyz"]].to_numpy() for p in pts}
    win = ((d.time >= d.pkh_time) & (d.time <= d.BR_time)).to_numpy()
    if not (P["thorax_prox"][win, 2] > P["thorax_dist"][win, 2]).all():  # 90 follow-through frames are outside
        raise ValueError("thorax_prox is not always above thorax_dist in PKH -> BR; check the thorax axis")
    ax = P["thorax_prox"] - P["thorax_dist"]
    ax /= np.linalg.norm(ax, axis=1)[:, None]
    ml = P["lead_hip"] - P["rear_hip"]  # toward glove side for both hands
    mlu = ml / np.linalg.norm(ml, axis=1)[:, None]
    mlh = ml * np.array([1, 1, 0])
    mlh /= np.linalg.norm(mlh, axis=1)[:, None]
    # Dot products are invariant to the (unmirrored) left-hander landmark frame.
    d["lean_rel"] = np.degrees(np.arcsin(np.einsum("ij,ij->i", ax, mlu)))  # thorax lean to glove side vs hip line
    d["lean_lab"] = np.degrees(np.arcsin(np.einsum("ij,ij->i", ax, mlh)))  # thorax lean to glove side vs vertical
    d["tilt_lm"] = np.degrees(np.arcsin(ml[:, 2] / np.linalg.norm(ml, axis=1)) * -1)  # + = rear (throwing) hip up
    Pm = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "session", "pitch_speed_mph"])
    return d, Pm


def per_pitch(d):
    rows, signs, grid = [], [], []
    for sp, g in d.groupby("session_pitch"):
        pkh, fp, mer, br = g[EV].iloc[0]
        if np.isnan([pkh, fp, mer, br]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        t = g.time.to_numpy()
        y, z = g.torso_pelvis_angle_y.to_numpy(), g.torso_pelvis_angle_z.to_numpy()
        signs.append({"session_pitch": sp, "r_y_lean_rel": np.corrcoef(y, g.lean_rel)[0, 1]})
        i_min, i_max, i_z = int(y.argmin()), int(y.argmax()), int(z.argmax())
        r = {"session_pitch": sp, "ymin": t[i_min], "ymax": t[i_max], "zmax": t[i_z], "mer": mer, "br": br,
             "pkh": pkh, "ymin_deg": y[i_min], "ymax_deg": y[i_max], "zmax_deg": z[i_z],
             "ymin_edge": i_min in (0, len(t) - 1), "ymax_edge": i_max in (0, len(t) - 1),
             "zmax_edge": i_z in (0, len(t) - 1),
             "lean_lab_at_ymin": g.lean_lab.to_numpy()[i_min], "tilt_at_ymin": g.tilt_lm.to_numpy()[i_min],
             "lean_rel_at_ymin": g.lean_rel.to_numpy()[i_min], "z_at_ymin": z[i_min], "y_at_zmax": y[i_z]}
        for k in ("ymin", "ymax", "zmax", "mer", "br", "pkh"):
            r[k] = 1e3 * (r[k] - fp)
        rows.append(r)
        tg = fp + GRID / 1e3
        ok = (tg >= t[0]) & (tg <= t[-1])
        grid.append(np.r_[np.where(ok, np.interp(tg, t, y), np.nan), np.where(ok, np.interp(tg, t, z), np.nan)])
    G = np.array(grid)
    traj = pd.DataFrame({"ms_from_fp": GRID})
    for j, p in enumerate(("y", "z")):
        X = G[:, j * len(GRID):(j + 1) * len(GRID)]
        n_ok = np.isfinite(X).sum(0)
        for q, nm in [(25, "q1"), (50, "med"), (75, "q3")]:
            traj[f"{p}_{nm}"] = np.where(n_ok >= 200, np.nanpercentile(X, q, axis=0), np.nan)
    return pd.DataFrame(rows), pd.DataFrame(signs), traj


def order_coupling(A, ycol, rng):
    B = keep_multi(A[["session", ycol, "zmax"]].dropna())
    gap = B.zmax - B[ycol]
    rr, n, m = r_two_level(B, ycol, "zmax", rng)
    ratio, lo, hi = sd_ratio(within_ss(gap, B.session), within_ss(B.zmax, B.session), rng)
    dfw = len(B) - B.session.nunique()
    return dict(y_peak=ycol, n=n, pitchers=m, t_y_med=B[ycol].median(), t_z_med=B.zmax.median(),
                gap_med=gap.median(), gap_q1=gap.quantile(.25), gap_q3=gap.quantile(.75), y_first=(gap > 0).mean(),
                r_between=rr["r_between"], rb_lo=rr["r_between_ci"][0], rb_hi=rr["r_between_ci"][1],
                r_within=rr["r_within"], rw_lo=rr["r_within_ci"][0], rw_hi=rr["r_within_ci"][1],
                sd_y_fp_ms=np.sqrt(within_ss(B[ycol], B.session).sum() / dfw),
                sd_z_fp_ms=np.sqrt(within_ss(B.zmax, B.session).sum() / dfw),
                lock_ratio=ratio, lock_lo=lo, lock_hi=hi)


def make_figure(traj, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, c_z, c_y = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    x = traj.ms_from_fp.to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for p, c, lab in [("z", c_z, "Separation Z: torso_pelvis_angle_z (rotation, + separated)"),
                      ("y", c_y, "Separation Y: torso_pelvis_angle_y (lateral bend, + toward glove side)")]:
        ax.fill_between(x, traj[f"{p}_q1"], traj[f"{p}_q3"], color=c, alpha=0.16, lw=0)
        ax.plot(x, traj[f"{p}_med"], color=c, lw=2, label=lab)
    ax.axhline(0, color=muted, lw=1)
    t = {k: A[k].median() for k in ("ymin", "zmax", "ymax", "mer")}
    labels = [("ymin", f"Y peak to\nthrowing side\n{t['ymin']:+.0f} ms", "right", 44),
              ("zmax", f"Z peak\n{t['zmax']:+.0f} ms", "left", -14),
              ("ymax", f"Y peak to\nglove side {t['ymax']:+.0f} ms\n(MER {t['mer']:+.0f} ms)", "right", 44)]
    for k in t:
        ax.axvline(t[k], color=muted, lw=1, ls=(0, (3, 3)))
    for k, lab, ha, yy in labels:
        ax.text(t[k] + (6 if ha == "left" else -6), yy, lab, fontsize=7.5, color=muted, va="top", ha=ha)
    ax.set_ylim(-22, 45)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("Torso relative to pelvis (deg)", fontsize=9, color=ink)
    ax.set_xlabel("Time from foot plant (ms, FP = fp_poi_time = 0); dashed = median peak / event times; bands = IQR",
                  fontsize=9, color=ink)
    ax.set_title("Lateral-bend (Y) vs rotation (Z) hip-shoulder separation (median of 411 pitches)", fontsize=10,
                 color=ink, loc="left")
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=ink)
    ax.grid(axis="y", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=8)
    fig.tight_layout()
    path = HERE.parents[1] / "imgs" / "hss_lateral_bend_vs_rotation_separation.png"
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    d, Pm = load()
    A, S, traj = per_pitch(d)
    A = A.merge(Pm, on="session_pitch", validate="one_to_one")
    A["ymin_mag"] = -A.ymin_deg
    A["gap_ymin_z"] = A.zmax - A.ymin
    A.to_csv(OUT / "per_pitch.csv", index=False)
    S.to_csv(OUT / "sign_check.csv", index=False)
    traj.to_csv(OUT / "trajectory.csv", index=False)
    print(f"pitches {len(A)}, sessions {A.session.nunique()}; sign r(y, landmark lean to glove side) median "
          f"{S.r_y_lean_rel.median():+.2f}, min {S.r_y_lean_rel.min():+.2f}; edge peaks ymin {A.ymin_edge.mean():.0%} "
          f"ymax {A.ymax_edge.mean():.0%} zmax {A.zmax_edge.mean():.0%}")
    m = A.median(numeric_only=True)
    print(f"peaks deg: ymin {m.ymin_deg:+.1f}, ymax {m.ymax_deg:+.1f}, zmax {m.zmax_deg:+.1f}; at ymin: lean_rel "
          f"{m.lean_rel_at_ymin:+.1f} = trunk lab lean {m.lean_lab_at_ymin:+.1f} - pelvis tilt {m.tilt_at_ymin:+.1f}; "
          f"z at ymin {m.z_at_ymin:+.1f}, y at zmax {m.y_at_zmax:+.1f}")
    print("figure", make_figure(traj, A).name)
    rng = np.random.default_rng(0)
    oc = pd.DataFrame([order_coupling(A, y, rng) for y in ("ymin", "ymax")])
    oc.to_csv(OUT / "order_coupling.csv", index=False)
    for z in oc.itertuples():
        print(f"{z.y_peak}: t_y {z.t_y_med:+.0f} t_z {z.t_z_med:+.0f} gap {z.gap_med:+.0f} [{z.gap_q1:+.0f},{z.gap_q3:+.0f}] "
              f"y-first {z.y_first:.0%} | r_btw {z.r_between:+.2f} [{z.rb_lo:+.2f},{z.rb_hi:+.2f}] r_win "
              f"{z.r_within:+.2f} [{z.rw_lo:+.2f},{z.rw_hi:+.2f}] | lock {z.lock_ratio:.2f} [{z.lock_lo:.2f},"
              f"{z.lock_hi:.2f}] (SD y-FP {z.sd_y_fp_ms:.0f}, z-FP {z.sd_z_fp_ms:.0f} ms)")
    sp = []
    for k in ("ymin_mag", "gap_ymin_z", "zmax_deg"):
        res, n, npit = slope_two_level(A, k, rng)
        sp.append(dict(predictor=k, n=n, pitchers=npit, b_between=res["b_between"], bb_lo=res["b_between_ci"][0],
                       bb_hi=res["b_between_ci"][1], b_within=res["b_within"], bw_lo=res["b_within_ci"][0],
                       bw_hi=res["b_within_ci"][1]))
    sp = pd.DataFrame(sp)
    sp.to_csv(OUT / "speed.csv", index=False)
    for z in sp.itertuples():
        print(f"speed ~ {z.predictor:10s} btw {z.b_between:+.2f} [{z.bb_lo:+.2f},{z.bb_hi:+.2f}] "
              f"win {z.b_within:+.3f} [{z.bw_lo:+.3f},{z.bw_hi:+.3f}] mph/SD")


if __name__ == "__main__":
    main()
