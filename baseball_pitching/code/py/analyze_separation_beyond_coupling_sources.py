"""Why do some pitchers separate beyond the pelvis-torso coupling?

Target (from separation_sources_outputs/per_pitch.csv, analyze_separation_sources.py):
  t_maxsep = argmax torso_pelvis_angle_z in [pkh_time, BR_time]
  pelvis_at_maxsep, torso_at_maxsep (rotation, + = more open toward home)
  closed_resid = -(torso - fit(torso ~ pelvis))  -> + = torso more closed than coupling predicts
  between: fit on pitcher (session) means; within: fit on session-centred values.

Candidates (fixed-length windows):
  Wsep = [t_maxsep - 100 ms, t_maxsep]   (separation opening)
  W2   = [fp_poi_time - 150 ms, fp_poi_time - 50 ms]  (sensitivity)
  1. Arm inertia about thorax long axis (thorax_dist -> thorax_prox), point-mass segments
     (de Leva 1996 male mass fractions / COM): upper arm 2.71 % @ 57.7 % from shoulder,
     forearm 1.62 % @ 45.7 % from elbow, hand 0.61 % at hand_jc. Normalised by mass*height^2.
     Distances are mirror-invariant, so left-handers need no M R M.
  2. Rear / lead hip torque power on pelvis axial rotation, per kg (J/kg):
     s_z * M_hip_z * omega_pelvis_z, signs fitted per side x handedness so the 3-axis sum
     reproduces pelvis_<side>hip_seg_pwr - JFP (same method as analyze_pelvis_rotation_sources.py),
     must reach r >= 0.95.
Outputs: code/py/separation_beyond_coupling_outputs/{per_pitch.csv, screen.csv, checks.csv, partial.csv}
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FS = ROOT / "data/full_sig"
OUT = HERE / "separation_beyond_coupling_outputs"
OUT.mkdir(exist_ok=True)
KEY = ["session_pitch", "time"]
NB = 2000
SEG = {  # name: (proximal, distal, mass fraction, com fraction from proximal)
    "throw_upper": ("shoulder_jc", "elbow_jc", 0.0271, 0.5772),
    "throw_fore": ("elbow_jc", "wrist_jc", 0.0162, 0.4574),
    "throw_hand": ("hand_jc", "hand_jc", 0.0061, 0.0),
    "glove_upper": ("glove_shoulder_jc", "glove_elbow_jc", 0.0271, 0.5772),
    "glove_fore": ("glove_elbow_jc", "glove_wrist_jc", 0.0162, 0.4574),
    "glove_hand": ("glove_hand_jc", "glove_hand_jc", 0.0061, 0.0),
}

# ---------------- target ----------------
sep = pd.read_csv(HERE / "separation_sources_outputs/per_pitch.csv", encoding="utf-8-sig",
                  usecols=["session_pitch", "session", "p_throws", "pitch_speed_mph", "t_maxsep",
                           "sep_max", "pelvis_at_maxsep", "torso_at_maxsep", "fp_poi_time",
                           "shoulder_ha_fp", "glove_shoulder_abd_fp"])
meta = pd.read_csv(ROOT / "data/metadata.csv",
                   usecols=["session_pitch", "session_mass_kg", "session_height_m"])
sep = sep.merge(meta, on="session_pitch", validate="one_to_one")
sep["session_pitch"] = sep["session_pitch"].astype(str)

# ---------------- landmarks: arm inertia ----------------
pts = sorted({p for s in SEG.values() for p in s[:2]} | {"thorax_dist", "thorax_prox"})
lm = pd.read_csv(FS / "landmarks.csv", usecols=KEY + [f"{p}_{a}" for p in pts for a in "xyz"],
                 dtype={"session_pitch": str})
lm = lm[lm["session_pitch"].isin(sep["session_pitch"])]
P = {p: lm[[f"{p}_{a}" for a in "xyz"]].to_numpy(float) for p in pts}
axis = P["thorax_prox"] - P["thorax_dist"]
u = axis / np.linalg.norm(axis, axis=1, keepdims=True)
mass_lm = lm["session_pitch"].map(sep.set_index("session_pitch")["session_mass_kg"]).to_numpy(float)
I = {"throw": np.zeros(len(lm)), "glove": np.zeros(len(lm))}
seglen = {}
for name, (a, b, mf, cf) in SEG.items():
    com = P[a] + cf * (P[b] - P[a])
    r = com - P["thorax_dist"]
    d2 = (r ** 2).sum(1) - ((r * u).sum(1)) ** 2
    I[name.split("_")[0]] += mf * mass_lm * d2
    if a != b:
        seglen[name] = np.nanmedian(np.linalg.norm(P[b] - P[a], axis=1))
lm = lm[KEY].assign(I_throw=I["throw"], I_glove=I["glove"])
lm["I_arms"] = lm["I_throw"] + lm["I_glove"]

# ---------------- hip axial torque power ----------------
e = pd.read_csv(FS / "energy_flow.csv", usecols=KEY + [
    "pelvis_leadhip_seg_pwr", "pelvis_rearhip_seg_pwr",
    "lead_hip_energy_transfer_jfp", "rear_hip_energy_transfer_jfp"], dtype={"session_pitch": str})
f = pd.read_csv(FS / "forces_moments.csv", dtype={"session_pitch": str},
                usecols=KEY + [f"{s}_hip_pelvis_moment_{a}" for s in ["lead", "rear"] for a in "xyz"])
v = pd.read_csv(FS / "joint_velos.csv", usecols=KEY + [f"pelvis_velo_{a}" for a in "xyz"],
                dtype={"session_pitch": str})
h = e.merge(f, on=KEY, validate="one_to_one").merge(v, on=KEY, validate="one_to_one")
h = h[h["session_pitch"].isin(sep["session_pitch"])].merge(
    sep[["session_pitch", "p_throws", "t_maxsep", "fp_poi_time"]], on="session_pitch")
# restrict sign fit to PKH-BR-like span around the windows: t_maxsep - 0.5 s .. t_maxsep + 0.2 s
h = h[(h["time"] >= h["t_maxsep"] - 0.5) & (h["time"] <= h["t_maxsep"] + 0.2)].dropna().copy()
Wv = np.radians(h[[f"pelvis_velo_{a}" for a in "xyz"]].to_numpy(float))
checks = {}
for side in ["lead", "rear"]:
    M = h[[f"{side}_hip_pelvis_moment_{a}" for a in "xyz"]].to_numpy(float)
    sp = h[f"pelvis_{side}hip_seg_pwr"].to_numpy(float)
    jfp = h[f"{side}_hip_energy_transfer_jfp"].to_numpy(float)
    pz = np.full(len(h), np.nan)
    for hand in ["R", "L"]:
        m = (h["p_throws"] == hand).to_numpy()
        best = None
        for js in (1.0, -1.0):
            tgt = sp[m] - js * jfp[m]
            for s in product([1.0, -1.0], repeat=3):
                c = (M[m] * Wv[m] * np.array(s)).sum(1)
                mae = np.mean(np.abs(tgt - c))
                if best is None or mae < best[0]:
                    best = (mae, np.array(s), float(np.corrcoef(tgt, c)[0, 1]))
        _, s, r = best
        checks[f"{side}_{hand}_r"] = round(r, 4)
        if r < 0.95:
            raise SystemExit(f"{side} {hand}: STP reconstruction r = {r:.3f} < 0.95; stop")
        pz[m] = s[2] * M[m, 2] * Wv[m, 2]
    h[f"{side}_z_pwr"] = pz

# ---------------- per-pitch window features ----------------
def wmean(g, col, t0, t1):
    m = (g["time"] >= t0) & (g["time"] <= t1)
    return g.loc[m, col].mean() if m.sum() >= 5 else np.nan


def wwork(g, col, t0, t1):
    m = ((g["time"] >= t0) & (g["time"] <= t1)).to_numpy()
    if m.sum() < 5:
        return np.nan
    return float(np.trapezoid(g[col].to_numpy(float)[m], g["time"].to_numpy(float)[m]))


ev = sep.set_index("session_pitch")
rows = []
lm_g = dict(tuple(lm.groupby("session_pitch")))
h_g = dict(tuple(h.groupby("session_pitch")))
for spid, r in ev.iterrows():
    ts, fp = r["t_maxsep"], r["fp_poi_time"]
    row = {"session_pitch": spid}
    wins = {"wsep": (ts - 0.100, ts), "w2": (fp - 0.150, fp - 0.050)}
    g = lm_g.get(spid)
    for wn, (a, b) in wins.items():
        for c in ["I_arms", "I_throw", "I_glove"]:
            row[f"{c}_{wn}"] = wmean(g, c, a, b) if g is not None else np.nan
        gh = h_g.get(spid)
        for side in ["rear", "lead"]:
            row[f"{side}_zwork_{wn}"] = (wwork(gh, f"{side}_z_pwr", a, b) / r["session_mass_kg"]
                                         if gh is not None else np.nan)
    rows.append(row)
d = sep.merge(pd.DataFrame(rows), on="session_pitch")
norm = d["session_mass_kg"] * d["session_height_m"] ** 2
for c in [c for c in d.columns if c.startswith("I_")]:
    d[c + "_norm"] = d[c] / norm  # dimensionless

CANDS = ([f"I_arms_{w}_norm" for w in ["wsep", "w2"]] + ["I_throw_wsep_norm", "I_glove_wsep_norm"]
         + [f"{s}_zwork_{w}" for s in ["rear", "lead"] for w in ["wsep", "w2"]]
         + ["shoulder_ha_fp", "glove_shoulder_abd_fp"])

# ---------------- targets ----------------
def resid_closed(Pv, Tv):
    b = np.cov(Pv, Tv, ddof=1)[0, 1] / np.var(Pv, ddof=1)
    return -(Tv - Tv.mean() - b * (Pv - Pv.mean())), b


cols = ["pelvis_at_maxsep", "torso_at_maxsep", "sep_max", "pitch_speed_mph"] + CANDS
sess = d.groupby("session")[cols + ["session_mass_kg", "session_height_m"]].mean()
sess["closed_resid"], b_between = resid_closed(sess["pelvis_at_maxsep"].to_numpy(),
                                               sess["torso_at_maxsep"].to_numpy())
wd = d[["session"] + cols].copy()
for c in cols:
    wd[c] = wd[c] - d.groupby("session")[c].transform("mean")
wd["closed_resid"], b_within = resid_closed(wd["pelvis_at_maxsep"].to_numpy(),
                                            wd["torso_at_maxsep"].to_numpy())
checks.update(slope_between=round(b_between, 3), slope_within=round(b_within, 3),
              r_resid_sep_between=round(sess["closed_resid"].corr(sess["sep_max"]), 3),
              **{f"len_{k}": round(v, 3) for k, v in seglen.items()})


def corr_ci(df, x, y, groups=None, seed=0):
    sub = df[[x, y] + ([groups] if groups else [])].dropna()
    r = sub[x].corr(sub[y])
    rng = np.random.default_rng(seed)
    if groups is None:
        bs = [sub.iloc[rng.integers(0, len(sub), len(sub))][[x, y]].corr().iat[0, 1] for _ in range(NB)]
    else:
        idx = {g: np.flatnonzero(sub[groups].to_numpy() == g) for g in sub[groups].unique()}
        keys = list(idx)
        bs = []
        for _ in range(NB):
            pick = np.concatenate([idx[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
            bs.append(sub.iloc[pick][[x, y]].corr().iat[0, 1])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return r, lo, hi, len(sub)


# split-half by pitcher (rng 0)
ss = sess.index.to_numpy()
half = set(np.random.default_rng(0).permutation(ss)[: len(ss) // 2])
screen = []
sess_r = sess.reset_index()
for c in CANDS:
    rb, lo, hi, n = corr_ci(sess_r, c, "closed_resid")
    h1 = sess_r[sess_r["session"].isin(half)]
    h2 = sess_r[~sess_r["session"].isin(half)]
    rw, wlo, whi, nw = corr_ci(wd, c, "closed_resid", groups="session")
    screen.append(dict(
        candidate=c, n_pitchers=n,
        r_between=rb, lo=lo, hi=hi,
        half1=h1[c].corr(h1["closed_resid"]), half2=h2[c].corr(h2["closed_resid"]),
        r_pelvis=sess_r[c].corr(sess_r["pelvis_at_maxsep"]),
        r_torso=sess_r[c].corr(sess_r["torso_at_maxsep"]),
        r_sep=sess_r[c].corr(sess_r["sep_max"]),
        r_speed=sess_r[c].corr(sess_r["pitch_speed_mph"]),
        r_height=sess_r[c].corr(sess_r["session_height_m"]),
        r_within=rw, w_lo=wlo, w_hi=whi))
screen = pd.DataFrame(screen)

# partial: does arm inertia carry the arm-posture (shoulder HA) link? (between)
def partial(df, x, y, z):
    sub = df[[x, y] + z].dropna()
    X = np.column_stack([np.ones(len(sub)), sub[z].to_numpy(float)])
    rx = sub[x] - X @ np.linalg.lstsq(X, sub[x], rcond=None)[0]
    ry = sub[y] - X @ np.linalg.lstsq(X, sub[y], rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


part = pd.DataFrame([
    dict(x="I_arms_wsep_norm", control="shoulder_ha_fp",
         pr=partial(sess_r, "I_arms_wsep_norm", "closed_resid", ["shoulder_ha_fp"])),
    dict(x="shoulder_ha_fp", control="I_arms_wsep_norm",
         pr=partial(sess_r, "shoulder_ha_fp", "closed_resid", ["I_arms_wsep_norm"])),
    dict(x="I_arms_wsep_norm", control="height",
         pr=partial(sess_r, "I_arms_wsep_norm", "closed_resid", ["session_height_m"])),
    dict(x="rear_zwork_wsep", control="I_arms_wsep_norm",
         pr=partial(sess_r, "rear_zwork_wsep", "closed_resid", ["I_arms_wsep_norm"])),
])

d.to_csv(OUT / "per_pitch.csv", index=False)
screen.to_csv(OUT / "screen.csv", index=False)
part.to_csv(OUT / "partial.csv", index=False)
pd.Series(checks).to_csv(OUT / "checks.csv", header=["value"])

print("checks:", checks)
print(screen[["candidate", "r_between", "lo", "hi", "half1", "half2", "r_pelvis", "r_torso",
              "r_speed", "r_within", "w_lo", "w_hi"]].round(2).to_string(index=False))
print(part.round(2).to_string(index=False))
