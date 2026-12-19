"""(A) Use foot plant as an external anchor: is larger max separation carried by an earlier
pelvis onset ("pelvis leaves early") or a later thorax onset ("thorax waits")?
(B) Does separation already present at pelvis onset (or at fixed early times) set the total?
(C) Pitch speed vs that early separation, alone and at equal max separation
    (between: pitcher means + mass/height; within: centred), mph per SD, pitcher bootstrap CI.

Inputs: separation_stage_outputs/per_pitch.csv (analyze_separation_stage_decomposition.py):
  {d10,v200}_tP / _tT = pelvis / thorax onset, ms relative to fp_poi_time; S_max; {tag}_s0..s2.
  joint_angles.csv for pkh_time and torso_pelvis_angle_z at PKH and FP-300/-200 ms.
(A) S_max ~ tP + tT (z-scored; between = pitcher means + mass/height, within = centred),
    anchors: ms rel FP; % of PKH->FP (0 = PKH, 100 = FP); also ms model + stride duration.
(B) r(S_max, s0), r(s0, s1+s2); r(S_max, S at PKH / FP-300 ms / FP-200 ms).
Outputs: code/py/separation_anchor_preset_outputs/
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "separation_anchor_preset_outputs"
OUT.mkdir(exist_ok=True)
NB = 2000

d = pd.read_csv(HERE / "separation_stage_outputs/per_pitch.csv", dtype={"session_pitch": str})
ang = pd.read_csv(ROOT / "data/full_sig/joint_angles.csv", dtype={"session_pitch": str},
                  usecols=["session_pitch", "time", "torso_pelvis_angle_z", "pkh_time", "fp_poi_time"])
rows = []
for spid, g in ang.groupby("session_pitch"):
    g = g.dropna(subset=["torso_pelvis_angle_z"]).sort_values("time")
    t, S = g["time"].to_numpy(float), g["torso_pelvis_angle_z"].to_numpy(float)
    pkh, fp = g["pkh_time"].iat[0], g["fp_poi_time"].iat[0]
    rows.append(dict(session_pitch=spid, stride_ms=1e3 * (fp - pkh), S_pkh=np.interp(pkh, t, S),
                     S_fpm300=np.interp(fp - 0.3, t, S), S_fpm200=np.interp(fp - 0.2, t, S)))
d = d.merge(pd.DataFrame(rows), on="session_pitch", validate="one_to_one")
for tag in ["d10", "v200"]:
    for e in ["tP", "tT"]:
        d[f"{tag}_{e}_pct"] = 100 * (1 + d[f"{tag}_{e}"] / d["stride_ms"])  # 0 = PKH, 100 = FP


def zfit(df, y, xs):
    Z = df[xs].to_numpy(float)
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    X = np.column_stack([np.ones(len(df)), Z])
    b, *_ = np.linalg.lstsq(X, df[y].to_numpy(float), rcond=None)
    return b[1:] / df[y].std()  # standardized beta


def boot(df, fn, grp=None, seed=0):
    rng = np.random.default_rng(seed)
    if grp is None:
        return np.array([fn(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(NB)])
    idx = [np.flatnonzero(df[grp].to_numpy() == g) for g in df[grp].unique()]
    return np.array([fn(df.iloc[np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])])
                     for _ in range(NB)])


BODY = ["session_mass_kg", "session_height_m"]
A = []
for tag in ["d10", "v200"]:
    for anchor, xs, extra in [("ms_rel_FP", [f"{tag}_tP", f"{tag}_tT"], []),
                              ("ms_rel_FP+stride", [f"{tag}_tP", f"{tag}_tT"], ["stride_ms"]),
                              ("pct_PKH_FP", [f"{tag}_tP_pct", f"{tag}_tT_pct"], [])]:
        cols = xs + extra
        sub = d.dropna(subset=cols + ["S_max"])
        sess = sub.groupby("session")[["S_max"] + cols + BODY].mean().reset_index()
        wd = sub[["session", "S_max"] + cols].copy()
        for c in ["S_max"] + cols:
            wd[c] = wd[c] - sub.groupby("session")[c].transform("mean")
        for lvl, df, xx, grp in [("between", sess, cols + BODY, None), ("within", wd, cols, "session")]:
            b = zfit(df, "S_max", xx)
            bs = boot(df, lambda s: zfit(s, "S_max", xx), grp)
            for k, x in enumerate(xs):
                A.append(dict(onset=tag, anchor=anchor, level=lvl, term="pelvis_onset" if k == 0 else "thorax_onset",
                              beta=b[k], lo=np.percentile(bs[:, k], 2.5), hi=np.percentile(bs[:, k], 97.5),
                              r_tP_tT=df[xs[0]].corr(df[xs[1]])))
A = pd.DataFrame(A)

B = []
for tag in ["d10", "d20", "v200"]:
    sub = d.dropna(subset=[f"{tag}_s0", f"{tag}_s1", f"{tag}_s2"]).copy()
    sub["later"] = sub[f"{tag}_s1"] + sub[f"{tag}_s2"]
    sess = sub.groupby("session")[["S_max", f"{tag}_s0", "later"]].mean()
    wd = sub[["S_max", f"{tag}_s0", "later"]] - sub.groupby("session")[["S_max", f"{tag}_s0", "later"]].transform("mean")
    for lvl, df in [("between", sess), ("within", wd)]:
        B.append(dict(measure=f"s0_at_pelvis_onset_{tag}", level=lvl, r_with_Smax=df["S_max"].corr(df[f"{tag}_s0"]),
                      r_s0_later=df[f"{tag}_s0"].corr(df["later"]), mean=sub[f"{tag}_s0"].mean()))
for m in ["S_pkh", "S_fpm300", "S_fpm200"]:
    sess = d.groupby("session")[["S_max", m]].mean()
    wd = d[["S_max", m]] - d.groupby("session")[["S_max", m]].transform("mean")
    for lvl, df in [("between", sess), ("within", wd)]:
        B.append(dict(measure=m, level=lvl, r_with_Smax=df["S_max"].corr(df[m]),
                      r_s0_later=df[m].corr(df["S_max"] - df[m]), mean=d[m].mean()))
B = pd.DataFrame(B)

C = []
d["pitch_speed_mph"] = d["pitch_speed_mph"].astype(float)
for m in ["d10_s0", "d20_s0", "v200_s0", "S_pkh", "S_fpm300", "S_fpm200", "S_max"]:
    sub = d.dropna(subset=[m, "S_max"])
    for model, xs in [("alone", [m]), ("given_S_max", [m, "S_max"])]:
        if m == "S_max" and model == "given_S_max":
            continue
        cols = list(dict.fromkeys(xs + ["S_max"]))
        sess = sub.groupby("session")[["pitch_speed_mph"] + cols + BODY].mean().reset_index()
        wd = sub[["session", "pitch_speed_mph"] + cols].copy()
        for c in ["pitch_speed_mph"] + cols:
            wd[c] = wd[c] - sub.groupby("session")[c].transform("mean")
        for lvl, df, xx, grp in [("between", sess, xs + BODY, None), ("within", wd, xs, "session")]:
            f = lambda q: zfit(q, "pitch_speed_mph", xx) * q["pitch_speed_mph"].std()
            b = f(df)
            bs = boot(df, f, grp)
            C.append(dict(measure=m, model=model, level=lvl, mph_per_sd=b[0],
                          lo=np.percentile(bs[:, 0], 2.5), hi=np.percentile(bs[:, 0], 97.5)))
C = pd.DataFrame(C)
C.to_csv(OUT / "speed.csv", index=False)
A.to_csv(OUT / "anchor_models.csv", index=False)
B.to_csv(OUT / "preset.csv", index=False)
print(A.round(2).to_string(index=False))
print(B.round(2).to_string(index=False))
print(C.round(2).to_string(index=False))
