"""Glove-arm energy budget: where does the energy the glove arm delivers to the thorax come from?
Windows: W2 = fp_poi_time -> positive peak of torso_velo_z (event marker only, not used as lab omega; as in analyze_glove_power_split);
W1 = pkh_time -> fp_poi_time.  Arm = glove upper arm + forearm (hand excluded).
Exact power identities (checked here): glove_upper_arm_prox + thorax_dist_glove = glove_shoulder_energy_generated (shoulder moment power),
glove_upper_arm_dist + glove_forearm_prox = glove_elbow_energy_generated, so
  sum of 4 arm segment powers = -TDG + G_sh + G_el + FA_dist   and   TDG = -dE_arm + G_sh + G_el + FA_dist.
Independent arm energy dE_arm from landmarks: de Leva 1996 male segment parameters (no sex column in data), segment as thin rod
(translational KE of COM + PE + rotational KE about transverse axes from u x du/dt; long-axis spin ignored).
Direction: glove-shoulder joint force on thorax (axis map Q reused from analyze_glove_force_lever_split) vs thorax-centre velocity.
"""
import numpy as np, pandas as pd
from analyze_glove_power_split import groups, thorax_rotation, DATA, PY, ID, SPEED, FP, XYZ
from analyze_glove_force_lever_split import QS

OUT = PY / "glove_arm_energy_source_outputs"
SEG = (("ua", "glove_shoulder_jc", "glove_elbow_jc", .0271, .5772, .277), ("fa", "glove_elbow_jc", "glove_wrist_jc", .0162, .4574, .2705))
PW = ["glove_upper_arm_prox_seg_pwr", "glove_upper_arm_dist_seg_pwr", "glove_forearm_prox_seg_pwr", "glove_forearm_dist_seg_pwr",
      "thorax_dist_glove_seg_pwr", "glove_shoulder_energy_generated", "glove_elbow_energy_generated"]
TERMS = ("dE_lm", "dE_pw", "tdg", "gsh", "gel", "wrist", "closure_resid", "dE_tke", "dE_rke", "dE_pe")


def integ(t, y, a, b):
    m = (t > a) & (t < b)
    tt = np.r_[a, t[m], b]
    return np.trapezoid(np.interp(tt, t, y), tt)


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[ID, "session", "p_throws", SPEED, FP], dtype={ID: str}).set_index(ID, drop=False)
    mass = pd.read_csv(DATA / "metadata.csv", usecols=[ID, "session_mass_kg"], dtype={ID: str}).set_index(ID).session_mass_kg
    pts = [f"{p}_{a}" for p in ("glove_shoulder_jc", "glove_elbow_jc", "glove_wrist_jc", "thorax_ap", "thorax_dist", "thorax_prox") for a in XYZ]
    lmd, ef = groups("landmarks", pts), groups("energy_flow", PW + ["BR_time", "pkh_time"])
    fmd = groups("forces_moments", [f"glove_shoulder_thorax_force_{a}" for a in XYZ])
    jv = groups("joint_velos", ["torso_velo_z"])
    ref = set(pd.read_csv(PY / "pitching_batch_t_outputs/glove_pitches.csv", usecols=[ID], dtype={ID: str})[ID])
    keys = [k for k in poi.index if k in ref]
    assert len(keys) == 403
    rows, idres = [], []
    for k in keys:
        lm, e, fm, hand, m = lmd[k], ef[k], fmd[k], poi.p_throws[k], mass[k]
        assert np.array_equal(lm.time, e.time) and np.array_equal(lm.time, fm.time) and np.array_equal(lm.time, jv[k].time)
        t = lm.time.to_numpy()
        pw = {c: e[c].to_numpy() for c in PW}
        ok1, ok2 = np.isfinite(pw[PW[5]]), np.isfinite(pw[PW[6]])
        idres.append(max(np.abs(pw[PW[0]] + pw[PW[4]] - pw[PW[5]])[ok1].max(), np.abs(pw[PW[1]] + pw[PW[2]] - pw[PW[6]])[ok2].max()))
        P = lambda n: lm[[f"{n}_{a}" for a in XYZ]].to_numpy()
        E = {}
        for name, a, b, mf, cf, rg in SEG:
            A, B = P(a), P(b)
            c = A + cf * (B - A)
            v = np.gradient(c, t, axis=0)
            L = np.linalg.norm(B - A, axis=1)
            u = (B - A) / L[:, None]
            wp = np.cross(u, np.gradient(u, t, axis=0))
            E[name + "_tke"] = mf * m * .5 * (v**2).sum(1)
            E[name + "_pe"] = mf * m * 9.81 * c[:, 2]
            E[name + "_rke"] = mf * m * .5 * (rg * L)**2 * (wp**2).sum(1)
        fp, br, pkh = poi.loc[k, FP], e.BR_time.iloc[0], e.pkh_time.iloc[0]
        assert t[0] - .00015 <= pkh < fp < br <= t[-1] + .00015
        inside = (t > fp) & (t < br)
        tw = np.r_[fp, t[inside], br]
        peak = tw[np.interp(tw, t, jv[k].torso_velo_z.to_numpy()).argmax()]
        assert fp < peak < br
        row = {ID: k, "session": poi.session[k], SPEED: poi[SPEED][k], "w2_ms": 1000 * (peak - fp), "w1_ms": 1000 * (fp - pkh)}
        for w, (a, b) in (("w1", (pkh, fp)), ("w2", (fp, peak))):
            d = {n: np.diff(np.interp([a, b], t, E[n]))[0] for n in E}
            row[f"{w}_dE_lm"] = sum(d.values()) / m
            for part in ("tke", "rke", "pe"):
                row[f"{w}_dE_{part}"] = sum(d[s[0] + "_" + part] for s in SEG) / m
            row[f"{w}_dE_pw"] = integ(t, sum(pw[c] for c in PW[:4]), a, b) / m
            row[f"{w}_tdg"] = integ(t, pw[PW[4]], a, b) / m
            row[f"{w}_gsh"] = integ(t, pw[PW[5]], a, b) / m
            row[f"{w}_gel"] = integ(t, pw[PW[6]], a, b) / m
            row[f"{w}_wrist"] = integ(t, pw[PW[3]], a, b) / m
            row[f"{w}_closure_resid"] = row[f"{w}_dE_lm"] - row[f"{w}_dE_pw"]
        R, g = thorax_rotation(lm, hand == "L")
        fl = np.array([1, -1, 1]) if hand == "L" else 1
        Pm = lambda n: lm[[f"{n}_{a}" for a in XYZ]].to_numpy() * fl
        vr = np.gradient((Pm("thorax_prox") + Pm("thorax_dist")) / 2, t, axis=0)
        F = np.einsum("nij,nj->ni", R, fm[[f"glove_shoulder_thorax_force_{a}" for a in XYZ]].to_numpy() @ QS[hand].T)
        sel = (t >= fp) & (t <= peak)
        Fs, Vs = F[sel], vr[sel]
        row["dir_power_cos"] = (Fs * Vs).sum() / (np.linalg.norm(Fs, axis=1) * np.linalg.norm(Vs, axis=1)).sum()
        Fm, Vm = Fs.mean(0), Vs.mean(0)
        row["dir_mean_vec_angle_deg"] = np.degrees(np.arccos(Fm @ Vm / np.linalg.norm(Fm) / np.linalg.norm(Vm)))
        row["F_mean_x_N_kg"], row["V_mean_x_m_s"] = Fm[0] / m, Vm[0]
        rows.append(row)
    df = pd.DataFrame(rows)
    for w in ("w1", "w2"):
        for c in TERMS[:7]:
            df[f"{w}_{c}_Wkg"] = df[f"{w}_{c}"] / (df[f"{w}_ms"] / 1000)
    df["neg_dE_lm_w2"] = -df["w2_dE_lm"]
    df["neg_dE_lm_w2_Wkg"] = -df["w2_dE_lm_Wkg"]
    print("identity max abs resid W:", round(max(idres), 4))
    boot(df)
    df.to_csv(OUT / "per_pitch.csv", index=False)


def means(d, c):
    return d.groupby("session")[c].mean().mean()


def r_bw(d, x, y):
    b = d.groupby("session")[[x, y]].mean()
    w = d[[x, y]] - d.groupby("session")[[x, y]].transform("mean")
    return b[x].corr(b[y]), w[x].corr(w[y])


def boot(df):
    rng = np.random.default_rng(0)
    sess = np.sort(df.session.unique())
    g = {s: d for s, d in df.groupby("session")}
    draws = [pd.concat([g[sess[i]].assign(session=j) for j, i in enumerate(rng.integers(len(sess), size=len(sess)))]) for _ in range(2000)]
    skip = (ID, "session", "p_throws")
    stat = [c for c in df.columns if c not in skip]
    res = []
    for c in stat:
        dr = [means(d, c) for d in draws]
        res.append(dict(var=c, mean_of_pitcher_means=means(df, c), lo=np.nanpercentile(dr, 2.5), hi=np.nanpercentile(dr, 97.5)))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "stats.csv", index=False)
    s = res.set_index("var")
    half = np.array_split(np.random.default_rng(0).permutation(sess), 2)
    link = ["neg_dE_lm_w2", "w2_dE_pw", "w2_tdg", "w2_gsh", "w2_gel", "w2_wrist", "w1_dE_lm", "w1_tdg", "w1_gsh", "w1_gel", "w1_wrist", "dir_power_cos",
            "neg_dE_lm_w2_Wkg", "w2_tdg_Wkg", "w2_gsh_Wkg", "w2_gel_Wkg", "w2_wrist_Wkg"]
    links = []
    for c in link:
        b, w = r_bw(df, c, SPEED)
        pairs = [r_bw(d, c, SPEED) for d in draws]
        hw = [r_bw(df[df.session.isin(h)], c, SPEED)[1] for h in half]
        links.append(dict(var=c, r_between=b, b_lo=np.nanpercentile([p[0] for p in pairs], 2.5), b_hi=np.nanpercentile([p[0] for p in pairs], 97.5),
                          r_within=w, w_lo=np.nanpercentile([p[1] for p in pairs], 2.5), w_hi=np.nanpercentile([p[1] for p in pairs], 97.5),
                          within_half1=hw[0], within_half2=hw[1]))
    links = pd.DataFrame(links)
    links.to_csv(OUT / "speed_links.csv", index=False)
    for v in ["w2_dE_lm", "w2_dE_pw", "w2_tdg", "w2_gsh", "w2_gel", "w2_wrist", "w2_closure_resid", "w2_dE_tke", "w2_dE_rke", "w2_dE_pe",
              "w1_dE_lm", "w1_dE_pw", "w1_tdg", "w1_gsh", "w1_gel", "w1_wrist", "w1_closure_resid", "dir_power_cos", "dir_mean_vec_angle_deg",
              "F_mean_x_N_kg", "V_mean_x_m_s", "w1_ms", "w2_ms"]:
        print(f"{v}: {s.at[v, 'mean_of_pitcher_means']:+.3f} [{s.at[v, 'lo']:+.3f}, {s.at[v, 'hi']:+.3f}]")
    print(links.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
