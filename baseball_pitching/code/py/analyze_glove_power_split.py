"""Split thorax_dist_glove_seg_pwr (glove shoulder -> thorax) into joint-force power and joint-moment power.

P_thorax = F . v_joint + M . omega_thorax, with F, M = glove_shoulder_thorax_force/moment (thorax frame),
v_joint = d/dt glove_shoulder_jc (lab), omega = torso_velo (deg/s -> rad/s).
The mapping from the landmark-built thorax frame to the force axes and the moment signs are fitted per
handedness on a subset, then checked on every pitch (validation_*.csv). Window: fp_poi_time -> peak of torso_velo_z.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_q import bootstrap, r

PY = Path(__file__).resolve().parent
DATA = PY.parents[1] / "data"
OUT = PY / "glove_power_split_outputs"
ID, SPEED = "session_pitch", "pitch_speed_mph"
FP = "fp_poi_time"
XYZ = "xyz"
GLOVE = "thorax_dist_glove_seg_pwr"
NAMES = ["force", "moment", "moment_long", "moment_other", "actual", "residual"]


def groups(name, cols):
    f = pd.read_csv(DATA / f"full_sig/{name}.csv", usecols=[ID, "time", *cols], dtype={ID: str})
    assert not f.duplicated([ID, "time"]).any()
    return {k: g.sort_values("time").reset_index(drop=True) for k, g in f.groupby(ID)}


def signed_perms():
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            Q = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, sg)):
                Q[i, p] = s
            out.append(Q)
    return out


def thorax_rotation(lm, mirror):
    """Columns = thorax axes in lab, built from landmarks (y mirrored for left-handers)."""
    flip = np.array([1, -1, 1]) if mirror else 1
    pts = {n: lm[[f"{n}_{a}" for a in XYZ]].to_numpy() * flip
           for n in ("thorax_prox", "thorax_dist", "thorax_ap", "glove_shoulder_jc")}
    z = pts["thorax_prox"] - pts["thorax_dist"]
    z /= np.linalg.norm(z, axis=1)[:, None]
    ap = pts["thorax_ap"] - pts["thorax_dist"]
    y = ap - (ap * z).sum(1)[:, None] * z
    y /= np.linalg.norm(y, axis=1)[:, None]
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=2), pts["glove_shoulder_jc"]


def series(d, key, hand, Q, msign):
    lm, fm, jv, ef = (d[n][key] for n in ("lm", "fm", "jv", "ef"))
    assert all(np.array_equal(lm.time, x.time) for x in (fm, jv, ef))
    t = lm.time.to_numpy()
    R, g = thorax_rotation(lm, hand == "L")
    v = np.gradient(g, t, axis=0)
    F = fm[[f"glove_shoulder_thorax_force_{a}" for a in XYZ]].to_numpy()
    M = fm[[f"glove_shoulder_thorax_moment_{a}" for a in XYZ]].to_numpy()
    w = jv[[f"torso_velo_{a}" for a in XYZ]].to_numpy() * np.pi / 180
    pf = (np.einsum("nij,nj->ni", R, F @ Q.T) * v).sum(1)
    return t, pf, M * w * msign, ef[GLOVE].to_numpy(), jv.torso_velo_z.to_numpy()


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[ID, "session", "p_throws", SPEED, FP],
                      dtype={ID: str}).set_index(ID, drop=False)
    mass = pd.read_csv(DATA / "metadata.csv", usecols=[ID, "session_mass_kg"], dtype={ID: str}).set_index(ID).session_mass_kg
    d = {"lm": groups("landmarks", [f"{p}_{a}" for p in ("glove_shoulder_jc", "thorax_ap", "thorax_dist", "thorax_prox") for a in XYZ]),
         "fm": groups("forces_moments", [f"glove_shoulder_thorax_{k}_{a}" for k in ("force", "moment") for a in XYZ]),
         "jv": groups("joint_velos", ["torso_velo_x", "torso_velo_y", "torso_velo_z"]),
         "ef": groups("energy_flow", [GLOVE, "BR_time"])}
    ref = set(pd.read_csv(PY / "pitching_batch_t_outputs/glove_pitches.csv", usecols=[ID], dtype={ID: str})[ID])
    keys = [k for k in poi.index if k in ref]
    assert len(keys) == len(ref) == 403

    # 1) fit axis mapping and moment signs per handedness on a subset
    Qs, signs = signed_perms(), [np.array(s) for s in itertools.product([1, -1], repeat=3)]
    chosen = {}
    for hand in "RL":
        sub = [k for k in keys if poi.p_throws[k] == hand][::6][:25]

        def rmse(Q, s):
            e = []
            for k in sub:
                t, pf, pm, p, _ = series(d, k, hand, Q, s)
                m = np.isfinite(pf + pm.sum(1) + p)
                e.append(np.sqrt(np.mean((pf[m] + pm[m].sum(1) - p[m])**2)))
            return np.mean(e)

        Q = min(Qs, key=lambda q: rmse(q, np.array([-1, 1, 1])))
        s = min(signs, key=lambda x: rmse(Q, x))
        chosen[hand] = (Q, s)
        print(hand, "Q", Q.astype(int).tolist(), "moment signs", s.tolist(), "subset RMSE W", round(rmse(Q, s), 1))

    # 2) per-pitch components, validation, windowed work (FP -> torso_velo_z peak)
    val, rows = [], []
    for k in keys:
        hand = poi.p_throws[k]
        Q, s = chosen[hand]
        t, pf, pm, p, wz = series(d, k, hand, Q, s)
        br = d["ef"][k].BR_time.iloc[0]
        fp = poi.loc[k, FP]
        assert t[0] - .00015 <= fp < br <= t[-1] + .00015
        inside = (t > fp) & (t < br)
        tw = np.r_[fp, t[inside], br]
        raw = {"force": pf, "moment": pm.sum(1), "moment_long": pm[:, 2], "moment_other": pm[:, :2].sum(1), "actual": p}
        full = {n: np.interp(tw, t, c) for n, c in raw.items()}
        assert all(np.isfinite(c).all() for c in full.values())
        recon = full["force"] + full["moment"]
        full["residual"] = full["actual"] - recon
        val.append({ID: k, "hand": hand, "r": r(recon, full["actual"]),
                    "rmse_W": np.sqrt(np.mean(full["residual"]**2)),
                    "rms_actual_W": np.sqrt(np.mean(full["actual"]**2))})
        peak = tw[np.interp(tw, t, wz).argmax()]
        assert fp < peak < br
        sel = tw <= peak
        tp = tw[sel]
        row = {ID: k, "session": poi.session[k], SPEED: poi[SPEED][k], "peak_ms": (peak - fp) * 1000}
        for n, c in full.items():
            cc = c[sel]
            work = np.trapezoid(cc, tp) / mass[k]
            row[f"{n}_Jkg"] = work
            row[f"{n}_Wkg"] = work / (peak - fp)
            row[f"{n}_peak_pct"] = 100 * (tp[cc.argmax()] - fp) / (peak - fp)
        rows.append(row)
    val, per = pd.DataFrame(val), pd.DataFrame(rows)
    vs = val.groupby("hand").agg(pitches=(ID, "size"), r_median=("r", "median"), r_min=("r", "min"),
                                 rmse_median_W=("rmse_W", "median"), rmse_p90_W=("rmse_W", lambda x: x.quantile(.9)),
                                 rms_actual_median_W=("rms_actual_W", "median")).round(3)
    vs.to_csv(OUT / "validation_summary.csv")
    val.to_csv(OUT / "validation_per_pitch.csv", index=False)
    per.to_csv(OUT / "per_pitch.csv", index=False)
    print("validation, FP->BR window, recon vs thorax_dist_glove_seg_pwr\n" + vs.to_string())
    pm_ = per.groupby("session").actual_Wkg.mean().mean()
    assert abs(pm_ - 13.79) < .05, pm_

    # 3) pitcher-cluster bootstrap
    cols = [c for n in NAMES for c in (f"{n}_Jkg", f"{n}_Wkg")]

    def metric(x):
        out = {}
        for i, c in enumerate(cols):
            out[f"mean_{c}"] = x[:, i].mean()
            out[f"r_{c}_speed"] = r(x[:, i], x[:, -1])
        return out

    stats = bootstrap(per, [*cols, SPEED], metric)
    stats.to_csv(OUT / "stats.csv", index=False)
    tim = per[[f"{n}_peak_pct" for n in NAMES]].quantile([.25, .5, .75]).T
    tim.to_csv(OUT / "peak_timing.csv")
    b = stats[stats.level == "between"].set_index("metric")
    w = stats[stats.level == "within"].set_index("metric")

    def f(s, m, nd=2):
        return f"{s.loc[m, 'estimate']:+.{nd}f}[{s.loc[m, 'lo']:+.{nd}f},{s.loc[m, 'hi']:+.{nd}f}]"

    for n in NAMES:
        print(f"{n:12s} work {f(b, f'mean_{n}_Jkg', 3)} J/kg | power {f(b, f'mean_{n}_Wkg')} W/kg | "
              f"r_btw {f(b, f'r_{n}_Wkg_speed')} r_wthn {f(w, f'r_{n}_Wkg_speed')} | "
              f"peak% {tim.loc[f'{n}_peak_pct', .5]:.0f} (IQR {tim.loc[f'{n}_peak_pct', .25]:.0f}-{tim.loc[f'{n}_peak_pct', .75]:.0f})"
              f" | work>0 {np.mean(per[f'{n}_Jkg'] > 0):.2f}")
    print("work r with speed (J/kg):", {n: (round(b.loc[f'r_{n}_Jkg_speed', 'estimate'], 2), round(w.loc[f'r_{n}_Jkg_speed', 'estimate'], 2)) for n in NAMES})


if __name__ == "__main__":
    main()
