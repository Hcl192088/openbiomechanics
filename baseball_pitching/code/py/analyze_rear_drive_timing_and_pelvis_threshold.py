"""(A) Does WHEN the rear leg drives explain separation beyond the pelvis-torso coupling?
(B) Threshold hypothesis: below some pelvis angle, separation is limited by pelvis rotation;
    above it, by whether the torso stays closed.

Target / angles from separation_sources_outputs/per_pitch.csv (t_maxsep, pelvis_at_maxsep,
torso_at_maxsep, sep_max; rotation + = more open toward home). closed_resid as in
analyze_separation_beyond_coupling_sources.py (+ = torso more closed than coupling predicts).

(A) timing features, ms relative to fp_poi_time (and to t_maxsep):
  rear hip axial torque power s_z*M_z*w_z (sign fit per handedness, r >= 0.95 vs official):
    t_rear_peak  : time of max power in [pkh_time, t_maxsep]
    t_rear_half  : time cumulative positive work from pkh_time reaches 50 % of its total by FP
    t_rear_on1   : first time power >= 1 W/kg after pkh_time (fixed threshold)
  rear foot (force_plate, 1080 Hz; lab +x toward home, not handedness-dependent):
    t_rear_fx_peak : time of peak rear_force_x in [pkh_time, BR_time]
    t_rear_off     : first time rear_force_z < 10 % body weight after pkh_time (NaN if none by BR)
(B) segmented regression torso ~ pelvis with breakpoint c (pelvis 20-80 % quantiles), between
    pitchers; bootstrap re-searches c. Group comparison below/above c and within-pitcher slopes
    for low- vs high-pelvis pitchers. Speed interaction: speed ~ pelvis + closed_resid +
    pelvis x closed_resid (+ mass, height).
Outputs: code/py/rear_drive_timing_threshold_outputs/
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FS = ROOT / "data/full_sig"
OUT = HERE / "rear_drive_timing_threshold_outputs"
OUT.mkdir(exist_ok=True)
KEY = ["session_pitch", "time"]
NB = 2000

sep = pd.read_csv(HERE / "separation_sources_outputs/per_pitch.csv", encoding="utf-8-sig",
                  usecols=["session_pitch", "session", "p_throws", "pitch_speed_mph", "t_maxsep",
                           "sep_max", "pelvis_at_maxsep", "torso_at_maxsep", "fp_poi_time",
                           "pkh_time", "BR_time"], dtype={"session_pitch": str})
meta = pd.read_csv(ROOT / "data/metadata.csv", usecols=["session_pitch", "session_mass_kg",
                                                        "session_height_m"], dtype={"session_pitch": str})
sep = sep.merge(meta, on="session_pitch", validate="one_to_one")
mass = sep.set_index("session_pitch")["session_mass_kg"]

# ---------------- (A) rear hip axial power ----------------
e = pd.read_csv(FS / "energy_flow.csv", usecols=KEY + ["pelvis_rearhip_seg_pwr",
                "rear_hip_energy_transfer_jfp"], dtype={"session_pitch": str})
f = pd.read_csv(FS / "forces_moments.csv", usecols=KEY + [f"rear_hip_pelvis_moment_{a}" for a in "xyz"],
                dtype={"session_pitch": str})
v = pd.read_csv(FS / "joint_velos.csv", usecols=KEY + [f"pelvis_velo_{a}" for a in "xyz"],
                dtype={"session_pitch": str})
h = e.merge(f, on=KEY, validate="one_to_one").merge(v, on=KEY, validate="one_to_one")
h = h.merge(sep[["session_pitch", "p_throws", "pkh_time", "BR_time"]], on="session_pitch")
h = h[(h["time"] >= h["pkh_time"]) & (h["time"] <= h["BR_time"])].dropna().sort_values(KEY).copy()
M = h[[f"rear_hip_pelvis_moment_{a}" for a in "xyz"]].to_numpy(float)
W = np.radians(h[[f"pelvis_velo_{a}" for a in "xyz"]].to_numpy(float))
sp = h["pelvis_rearhip_seg_pwr"].to_numpy(float)
jfp = h["rear_hip_energy_transfer_jfp"].to_numpy(float)
pz = np.full(len(h), np.nan)
checks = {}
for hand in ["R", "L"]:
    m = (h["p_throws"] == hand).to_numpy()
    best = None
    for js in (1.0, -1.0):
        for s in product([1.0, -1.0], repeat=3):
            c = (M[m] * W[m] * np.array(s)).sum(1)
            mae = np.mean(np.abs(sp[m] - js * jfp[m] - c))
            if best is None or mae < best[0]:
                best = (mae, np.array(s), float(np.corrcoef(sp[m] - js * jfp[m], c)[0, 1]))
    checks[f"rear_{hand}_r"] = round(best[2], 4)
    if best[2] < 0.95:
        raise SystemExit(f"rear {hand}: r = {best[2]:.3f} < 0.95; stop")
    pz[m] = best[1][2] * M[m, 2] * W[m, 2]
h["rear_z_pwr"] = pz

fpl = pd.read_csv(FS / "force_plate.csv", usecols=["session_pitch", "time", "rear_force_x", "rear_force_z"],
                  dtype={"session_pitch": str})

ev = sep.set_index("session_pitch")
rows = []
hg = dict(tuple(h.groupby("session_pitch")))
fg = dict(tuple(fpl.groupby("session_pitch")))
for spid, r in ev.iterrows():
    pkh, fp, br, ts, mk = r["pkh_time"], r["fp_poi_time"], r["BR_time"], r["t_maxsep"], r["session_mass_kg"]
    row = {"session_pitch": spid}
    g = hg.get(spid)
    if g is not None and len(g) > 10:
        t = g["time"].to_numpy(float)
        p = g["rear_z_pwr"].to_numpy(float) / mk
        m1 = t <= ts
        if m1.sum() > 5:
            row["t_rear_peak"] = t[m1][np.argmax(p[m1])]
        m2 = t <= fp
        if m2.sum() > 5:
            cw = np.concatenate([[0], np.cumsum(np.maximum(p[m2][1:], 0) * np.diff(t[m2]))])
            if cw[-1] > 0:
                row["t_rear_half"] = np.interp(0.5 * cw[-1], cw, t[m2])
        on = np.flatnonzero(p >= 1.0)
        if len(on):
            row["t_rear_on1"] = t[on[0]]
    gf = fg.get(spid)
    if gf is not None:
        gf = gf[(gf["time"] >= pkh) & (gf["time"] <= br)]
        if len(gf) > 10:
            row["t_rear_fx_peak"] = gf["time"].iat[int(np.argmax(gf["rear_force_x"].to_numpy()))]
            off = np.flatnonzero(gf["rear_force_z"].to_numpy() < 0.1 * 9.81 * mk)
            if len(off):
                row["t_rear_off"] = gf["time"].iat[off[0]]
    rows.append(row)
tf = pd.DataFrame(rows)
TCOLS = ["t_rear_peak", "t_rear_half", "t_rear_on1", "t_rear_fx_peak", "t_rear_off"]
d = sep.merge(tf, on="session_pitch", how="left")
for c in TCOLS:
    d[c + "_fp"] = 1e3 * (d[c] - d["fp_poi_time"])
    d[c + "_ms"] = 1e3 * (d[c] - d["t_maxsep"])
checks["n_rear_off_missing"] = int(d["t_rear_off"].isna().sum())
CANDS = [c + "_fp" for c in TCOLS] + [c + "_ms" for c in TCOLS]


def resid_closed(P, T):
    b = np.cov(P, T, ddof=1)[0, 1] / np.var(P, ddof=1)
    return -(T - T.mean() - b * (P - P.mean())), b


base = ["pelvis_at_maxsep", "torso_at_maxsep", "sep_max", "pitch_speed_mph"]
sess = d.groupby("session")[base + CANDS + ["session_mass_kg", "session_height_m"]].mean().reset_index()
sess["closed_resid"], _ = resid_closed(sess["pelvis_at_maxsep"].to_numpy(), sess["torso_at_maxsep"].to_numpy())
wd = d[["session"] + base + CANDS].copy()
for c in base + CANDS:
    wd[c] = wd[c] - d.groupby("session")[c].transform("mean")
wd["closed_resid"], b_w = resid_closed(wd["pelvis_at_maxsep"].to_numpy(), wd["torso_at_maxsep"].to_numpy())


def boot_r(df, x, y, grp=None, seed=0):
    sub = df[[x, y] + ([grp] if grp else [])].dropna()
    r0 = sub[x].corr(sub[y])
    rng = np.random.default_rng(seed)
    if grp is None:
        bs = [sub.iloc[rng.integers(0, len(sub), len(sub))][[x, y]].corr().iat[0, 1] for _ in range(NB)]
    else:
        idx = [np.flatnonzero(sub[grp].to_numpy() == g) for g in sub[grp].unique()]
        bs = [sub.iloc[np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])][[x, y]]
              .corr().iat[0, 1] for _ in range(NB)]
    return r0, *np.nanpercentile(bs, [2.5, 97.5]), len(sub)


half = set(np.random.default_rng(0).permutation(sess["session"].to_numpy())[: len(sess) // 2])
A = []
for c in CANDS:
    rb, lo, hi, n = boot_r(sess, c, "closed_resid")
    rw, wlo, whi, _ = boot_r(wd, c, "closed_resid", "session")
    h1, h2 = sess[sess["session"].isin(half)], sess[~sess["session"].isin(half)]
    A.append(dict(candidate=c, n=n, median=d[c].median(), r_between=rb, lo=lo, hi=hi,
                  half1=h1[c].corr(h1["closed_resid"]), half2=h2[c].corr(h2["closed_resid"]),
                  r_pelvis=sess[c].corr(sess["pelvis_at_maxsep"]), r_torso=sess[c].corr(sess["torso_at_maxsep"]),
                  r_speed=sess[c].corr(sess["pitch_speed_mph"]), r_within=rw, w_lo=wlo, w_hi=whi))
A = pd.DataFrame(A)
A.to_csv(OUT / "rear_timing_screen.csv", index=False)

# ---------------- (B) threshold / segmented ----------------
Pb, Tb = sess["pelvis_at_maxsep"].to_numpy(), sess["torso_at_maxsep"].to_numpy()


def seg_fit(P, T):
    best = None
    for c in np.quantile(P, np.linspace(0.2, 0.8, 25)):
        X = np.column_stack([np.ones_like(P), P, np.maximum(P - c, 0)])
        b, *_ = np.linalg.lstsq(X, T, rcond=None)
        sse = ((T - X @ b) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c, b)
    X1 = np.column_stack([np.ones_like(P), P])
    b1, *_ = np.linalg.lstsq(X1, T, rcond=None)
    sse1 = ((T - X1 @ b1) ** 2).sum()
    return dict(c=best[1], slope_low=best[2][1], slope_high=best[2][1] + best[2][2], kink=best[2][2],
                d_r2=(sse1 - best[0]) / ((T - T.mean()) ** 2).sum())


seg0 = seg_fit(Pb, Tb)
rng = np.random.default_rng(0)
bs = [seg_fit(Pb[i], Tb[i]) for i in (rng.integers(0, len(Pb), len(Pb)) for _ in range(NB))]
bsd = pd.DataFrame(bs)
# null for d_r2: residual-permuted linear data
X1 = np.column_stack([np.ones_like(Pb), Pb])
b1, *_ = np.linalg.lstsq(X1, Tb, rcond=None)
res1 = Tb - X1 @ b1
null = [seg_fit(Pb, X1 @ b1 + rng.permutation(res1))["d_r2"] for _ in range(1000)]
B = pd.DataFrame([dict(
    breakpoint=seg0["c"], slope_low=seg0["slope_low"], slope_high=seg0["slope_high"],
    kink=seg0["kink"], kink_lo=bsd["kink"].quantile(.025), kink_hi=bsd["kink"].quantile(.975),
    d_r2=seg0["d_r2"], p_d_r2=float(np.mean(np.array(null) >= seg0["d_r2"])))])

# group comparison at median pelvis (pre-specified) and at fitted breakpoint
grp_rows = []
for label, cut in [("median", np.median(Pb)), ("fitted", seg0["c"])]:
    for name, mk in [("low", sess["pelvis_at_maxsep"] <= cut), ("high", sess["pelvis_at_maxsep"] > cut)]:
        s = sess[mk]
        Xs = np.column_stack([np.ones(len(s)), s["pelvis_at_maxsep"]])
        bt, *_ = np.linalg.lstsq(Xs, s["torso_at_maxsep"].to_numpy(), rcond=None)
        res = -(s["torso_at_maxsep"] - Xs @ bt)
        # within-pitcher slope for pitchers in this group
        wsub = wd[wd["session"].isin(s["session"])]
        bw = np.cov(wsub["pelvis_at_maxsep"], wsub["torso_at_maxsep"])[0, 1] / wsub["pelvis_at_maxsep"].var()
        grp_rows.append(dict(cut=label, cut_deg=cut, group=name, n=len(s),
                             pelvis_mean=s["pelvis_at_maxsep"].mean(), sep_mean=s["sep_max"].mean(),
                             slope_T_on_P=bt[1], within_slope_T_on_P=bw,
                             r_sep_pelvis=s["sep_max"].corr(s["pelvis_at_maxsep"]),
                             r_sep_resid=s["sep_max"].corr(res),
                             r_speed_pelvis=s["pitch_speed_mph"].corr(s["pelvis_at_maxsep"]),
                             r_speed_resid=s["pitch_speed_mph"].corr(res)))
G = pd.DataFrame(grp_rows)

# speed interaction (between)
def inter_beta(s):
    Z = s[["pelvis_at_maxsep", "closed_resid", "session_mass_kg", "session_height_m"]].to_numpy(float)
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    X = np.column_stack([np.ones(len(s)), Z, Z[:, 0] * Z[:, 1]])
    b, *_ = np.linalg.lstsq(X, s["pitch_speed_mph"].to_numpy(float), rcond=None)
    return b[[1, 2, 5]]


ib = inter_beta(sess)
ibs = np.array([inter_beta(sess.iloc[rng.integers(0, len(sess), len(sess))]) for _ in range(NB)])
I = pd.DataFrame(dict(term=["pelvis", "closed_resid", "pelvis_x_resid"], mph_per_sd=ib,
                      lo=np.percentile(ibs, 2.5, 0), hi=np.percentile(ibs, 97.5, 0)))

B.to_csv(OUT / "segmented.csv", index=False)
G.to_csv(OUT / "groups.csv", index=False)
I.to_csv(OUT / "speed_interaction.csv", index=False)
d.to_csv(OUT / "per_pitch.csv", index=False)
pd.Series(checks).to_csv(OUT / "checks.csv", header=["value"])

print("checks:", checks)
print(A[["candidate", "median", "r_between", "lo", "hi", "half1", "half2", "r_pelvis", "r_torso",
         "r_within"]].round(2).to_string(index=False))
print(B.round(3).to_string(index=False))
print(G.round(2).to_string(index=False))
print(I.round(2).to_string(index=False))
