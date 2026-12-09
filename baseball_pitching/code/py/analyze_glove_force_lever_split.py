"""Exact split of the glove-shoulder joint-force power F.v_shoulder (thorax-end glove power, see analyze_glove_power_split.py):
F.v_shoulder = F.v_ref + F.(v_shoulder - v_ref); v_ref = velocity of midpoint(thorax_prox, thorax_dist) (no thorax COM in data).
Axis map Q and handedness handling reused exactly from analyze_glove_power_split (not refit). Window fp_poi_time -> torso_velo_z peak.
Descriptive check: fraction of variance of (v_shoulder - v_ref) explained by omega x r with omega derived from the landmark thorax frame
(torso_velo as omega failed the rigid-body check, see rigid_body_validation_*.csv).
"""
import numpy as np, pandas as pd
from analyze_glove_power_split import groups, thorax_rotation, DATA, PY, ID, SPEED, FP, XYZ
from analyze_glove_power_split import OUT as _O
from analyze_pitching_batch_q import bootstrap, r

OUT = _O.parent / "glove_force_lever_split_outputs"
QS = {"R": np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float), "L": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)}
NAMES = ["total", "ref", "rel"]


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[ID, "session", "p_throws", SPEED, FP], dtype={ID: str}).set_index(ID, drop=False)
    mass = pd.read_csv(DATA / "metadata.csv", usecols=[ID, "session_mass_kg"], dtype={ID: str}).set_index(ID).session_mass_kg
    lmd = groups("landmarks", [f"{p}_{a}" for p in ("glove_shoulder_jc", "thorax_ap", "thorax_dist", "thorax_prox") for a in XYZ])
    fmd = groups("forces_moments", [f"glove_shoulder_thorax_force_{a}" for a in XYZ])
    jv = groups("joint_velos", ["torso_velo_z"])
    ef = groups("energy_flow", ["thorax_dist_glove_seg_pwr", "BR_time"])
    ref = set(pd.read_csv(PY / "pitching_batch_t_outputs/glove_pitches.csv", usecols=[ID], dtype={ID: str})[ID])
    keys = [k for k in poi.index if k in ref]
    assert len(keys) == 403
    rows = []
    for k in keys:
        hand = poi.p_throws[k]; lm, fm = lmd[k], fmd[k]
        assert np.array_equal(lm.time, fm.time) and np.array_equal(lm.time, jv[k].time) and np.array_equal(lm.time, ef[k].time)
        t = lm.time.to_numpy()
        R, g = thorax_rotation(lm, hand == "L")
        fl = np.array([1, -1, 1]) if hand == "L" else 1
        P = lambda n: lm[[f"{n}_{a}" for a in XYZ]].to_numpy() * fl
        rf = (P("thorax_prox") + P("thorax_dist")) / 2
        v, vr = np.gradient(g, t, axis=0), np.gradient(rf, t, axis=0)
        F = np.einsum("nij,nj->ni", R, fm[[f"glove_shoulder_thorax_force_{a}" for a in XYZ]].to_numpy() @ QS[hand].T)
        W = np.gradient(R, t, axis=0) @ np.swapaxes(R, 1, 2)
        wf = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)
        pred, act = np.cross(wf, g - rf), v - vr
        br, fp = ef[k].BR_time.iloc[0], poi.loc[k, FP]
        assert t[0] - .00015 <= fp < br <= t[-1] + .00015
        inside = (t > fp) & (t < br)
        tw = np.r_[fp, t[inside], br]
        raw = {"total": (F * v).sum(1), "ref": (F * vr).sum(1), "rel": (F * act).sum(1)}
        full = {n: np.interp(tw, t, c) for n, c in raw.items()}
        assert all(np.isfinite(c).all() for c in full.values())
        ident = np.abs(full["total"] - full["ref"] - full["rel"]).max()
        wz = jv[k].torso_velo_z.to_numpy()
        peak = tw[np.interp(tw, t, wz).argmax()]
        assert fp < peak < br
        sel = tw <= peak; tp = tw[sel]
        m = (t >= fp) & (t <= peak) & np.isfinite(pred + act).all(1)
        fe = 1 - ((pred[m] - act[m])**2).sum() / ((act[m] - act[m].mean(0))**2).sum()
        row = {ID: k, "session": poi.session[k], SPEED: poi[SPEED][k], "ident_max_W": ident, "frac_var_expl": fe}
        for n, c in full.items():
            work = np.trapezoid(c[sel], tp) / mass[k]
            row[f"{n}_Jkg"] = work; row[f"{n}_Wkg"] = work / (peak - fp)
        rows.append(row)
    per = pd.DataFrame(rows); per.to_csv(OUT / "per_pitch.csv", index=False)
    print(f"identity max |total-ref-rel| W: {per.ident_max_W.max():.2e}; frac var (v_sh-v_ref) explained by frame omega x r (FP->peak): median {per.frac_var_expl.median():.2f}, IQR {per.frac_var_expl.quantile(.25):.2f}-{per.frac_var_expl.quantile(.75):.2f}")
    cols = [c for n in NAMES for c in (f"{n}_Jkg", f"{n}_Wkg")]

    def metric(x):
        o = {}
        for i, c in enumerate(cols):
            o[f"mean_{c}"] = x[:, i].mean(); o[f"r_{c}_speed"] = r(x[:, i], x[:, -1])
        return o
    stats = bootstrap(per, [*cols, SPEED], metric); stats.to_csv(OUT / "stats.csv", index=False)
    b = stats[stats.level == "between"].set_index("metric"); w = stats[stats.level == "within"].set_index("metric")
    f = lambda s, m, nd=2: f"{s.loc[m, 'estimate']:+.{nd}f}[{s.loc[m, 'lo']:+.{nd}f},{s.loc[m, 'hi']:+.{nd}f}]"
    for n in NAMES:
        print(f"{n:6s} work {f(b, f'mean_{n}_Jkg', 3)} | power {f(b, f'mean_{n}_Wkg')} | r_btw {f(b, f'r_{n}_Wkg_speed')} r_wthn {f(w, f'r_{n}_Wkg_speed')} | "
              f"work r btw/wthn {b.loc[f'r_{n}_Jkg_speed','estimate']:+.2f}/{w.loc[f'r_{n}_Jkg_speed','estimate']:+.2f} | work>0 {np.mean(per[f'{n}_Jkg'] > 0):.2f}")


if __name__ == "__main__":
    main()
