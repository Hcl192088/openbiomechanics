"""Where does the between-pitcher difference in max hip-shoulder separation accumulate?

Identity (per pitch, S = torso_pelvis_angle_z, + = separated):
  S_max = S(t_Pon) + [S(t_Ton) - S(t_Pon)] + [S(t_maxsep) - S(t_Ton)]
          stage0: already at pelvis onset
          stage1: gap (pelvis turning, thorax not yet)
          stage2: both turning, until max separation
Onsets (primary, D1 of 肩髖分離大小的來源): each segment's first time after its own most-closed
angle in [pkh_time, t_maxsep] at which it has rotated 10 deg toward home
(pelvis_angle_z / torso_angle_z, + = more open). Sensitivity: 20 deg; fixed 200 deg/s on
pelvis_velo_z / torso_velo_z (scalar use only).
t_maxsep = argmax torso_pelvis_angle_z in [pkh_time, BR_time]. FP = fp_poi_time.
Shares: cov(S_max, stage_k) / var(S_max), sum = 1; between = pitcher means, within = centred.
Outputs: code/py/separation_stage_outputs/
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FS = ROOT / "data/full_sig"
OUT = HERE / "separation_stage_outputs"
OUT.mkdir(exist_ok=True)
KEY = ["session_pitch", "time"]
NB = 2000

ang = pd.read_csv(FS / "joint_angles.csv", dtype={"session_pitch": str},
                  usecols=KEY + ["pelvis_angle_z", "torso_angle_z", "torso_pelvis_angle_z",
                                 "pkh_time", "BR_time", "fp_poi_time"])
vel = pd.read_csv(FS / "joint_velos.csv", dtype={"session_pitch": str},
                  usecols=KEY + ["pelvis_velo_z", "torso_velo_z"])
sig = ang.merge(vel, on=KEY, validate="one_to_one").sort_values(KEY)
poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", dtype={"session_pitch": str},
                  usecols=["session_pitch", "session", "pitch_speed_mph"])
meta = pd.read_csv(ROOT / "data/metadata.csv", dtype={"session_pitch": str},
                   usecols=["session_pitch", "session_mass_kg", "session_height_m"])
ref = pd.read_csv(HERE / "separation_sources_outputs/per_pitch.csv", encoding="utf-8-sig",
                  dtype={"session_pitch": str}, usecols=["session_pitch", "t_maxsep", "sep_max"])


def onset_angle(t, a, deg):
    i0 = int(np.argmin(a))
    hit = np.flatnonzero(a[i0:] >= a[i0] + deg)
    return t[i0 + hit[0]] if len(hit) else np.nan


def onset_vel(t, w, thr=200.0):
    hit = np.flatnonzero(w >= thr)
    return t[hit[0]] if len(hit) else np.nan


rows = []
for spid, g in sig.groupby("session_pitch"):
    pkh, br, fp = g[["pkh_time", "BR_time", "fp_poi_time"]].iloc[0]
    w = g[(g["time"] >= pkh) & (g["time"] <= br)].dropna(subset=["torso_pelvis_angle_z",
                                                                  "pelvis_angle_z", "torso_angle_z"])
    if len(w) < 30:
        continue
    t = w["time"].to_numpy(float)
    S = w["torso_pelvis_angle_z"].to_numpy(float)
    im = int(np.argmax(S))
    tm = t[im]
    pre = t <= tm
    row = dict(session_pitch=spid, t_maxsep=tm, S_max=S[im], fp=fp)
    for tag, kind, arg in [("d10", "ang", 10), ("d20", "ang", 20), ("v200", "vel", 200)]:
        if kind == "ang":
            tp = onset_angle(t[pre], w["pelvis_angle_z"].to_numpy(float)[pre], arg)
            tt = onset_angle(t[pre], w["torso_angle_z"].to_numpy(float)[pre], arg)
            # thorax may reach +10 deg only after max separation: search full window then
            if np.isnan(tt):
                tt = onset_angle(t, w["torso_angle_z"].to_numpy(float), arg)
        else:
            tp = onset_vel(t, w["pelvis_velo_z"].to_numpy(float), arg)
            tt = onset_vel(t, w["torso_velo_z"].to_numpy(float), arg)
        if np.isnan(tp) or np.isnan(tt):
            continue
        Sp, St = np.interp(tp, t, S), np.interp(tt, t, S)
        row.update({f"{tag}_tP": 1e3 * (tp - fp), f"{tag}_tT": 1e3 * (tt - fp),
                    f"{tag}_gap_ms": 1e3 * (tt - tp), f"{tag}_both_ms": 1e3 * (tm - tt),
                    f"{tag}_s0": Sp, f"{tag}_s1": St - Sp, f"{tag}_s2": S[im] - St,
                    f"{tag}_rate1": (St - Sp) / (tt - tp) if tt != tp else np.nan,
                    f"{tag}_rate2": (S[im] - St) / (tm - tt) if tm != tt else np.nan})
    rows.append(row)

d = (pd.DataFrame(rows).merge(poi, on="session_pitch").merge(meta, on="session_pitch")
     .merge(ref, on="session_pitch", suffixes=("", "_ref")))
checks = {"n_pitches": len(d), "max_abs_tmaxsep_diff_ms": 1e3 * (d["t_maxsep"] - d["t_maxsep_ref"]).abs().max(),
          "max_abs_Smax_diff": (d["S_max"] - d["sep_max"]).abs().max()}
for tag in ["d10", "d20", "v200"]:
    ok = d[[f"{tag}_s0", f"{tag}_s1", f"{tag}_s2"]].notna().all(1)
    checks[f"{tag}_n"] = int(ok.sum())
    checks[f"{tag}_identity_err"] = float((d.loc[ok, [f"{tag}_s0", f"{tag}_s1", f"{tag}_s2"]].sum(1)
                                           - d.loc[ok, "S_max"]).abs().max())
    checks[f"{tag}_thorax_after_maxsep"] = int((d[f"{tag}_both_ms"] < 0).sum())
    checks[f"{tag}_thorax_before_pelvis"] = int((d[f"{tag}_gap_ms"] < 0).sum())
d.to_csv(OUT / "per_pitch.csv", index=False)


def shares(df, tag):
    S = df["S_max"].to_numpy(float)
    vs = np.var(S, ddof=1)
    return [np.cov(S, df[f"{tag}_{k}"].to_numpy(float), ddof=1)[0, 1] / vs for k in ["s0", "s1", "s2"]]


res, desc = [], []
for tag in ["d10", "d20", "v200"]:
    cols = [f"{tag}_{k}" for k in ["s0", "s1", "s2", "gap_ms", "both_ms", "rate1", "rate2", "tP", "tT"]]
    sub = d.dropna(subset=cols[:3])
    sess = sub.groupby("session")[["S_max", "pitch_speed_mph", "session_mass_kg", "session_height_m"]
                                  + cols].mean().reset_index()
    wd = sub[["session", "S_max", "pitch_speed_mph"] + cols].copy()
    for c in ["S_max", "pitch_speed_mph"] + cols:
        wd[c] = wd[c] - sub.groupby("session")[c].transform("mean")
    rng = np.random.default_rng(0)
    for lvl, df in [("between", sess), ("within", wd)]:
        sh = shares(df, tag)
        if lvl == "between":
            bs = np.array([shares(df.iloc[rng.integers(0, len(df), len(df))], tag) for _ in range(NB)])
        else:
            idx = [np.flatnonzero(df["session"].to_numpy() == g) for g in df["session"].unique()]
            bs = np.array([shares(df.iloc[np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])],
                                  tag) for _ in range(NB)])
        for k, name in enumerate(["s0_at_pelvis_onset", "s1_gap", "s2_both_turning"]):
            c = f"{tag}_{['s0', 's1', 's2'][k]}"
            res.append(dict(onset=tag, level=lvl, stage=name, share=sh[k],
                            lo=np.percentile(bs[:, k], 2.5), hi=np.percentile(bs[:, k], 97.5),
                            mean=sub[c].mean() if lvl == "between" else np.nan, sd=df[c].std(),
                            r_speed=df[c].corr(df["pitch_speed_mph"])))
        if lvl == "between":
            # inside each stage: duration vs mean relative rate
            for st, dur, rate in [("s1", "gap_ms", "rate1"), ("s2", "both_ms", "rate2")]:
                desc.append(dict(onset=tag, stage=st, median_ms=sub[f"{tag}_{dur}"].median(),
                                 r_stage_duration=df[f"{tag}_{st}"].corr(df[f"{tag}_{dur}"]),
                                 r_stage_rate=df[f"{tag}_{st}"].corr(df[f"{tag}_{rate}"]),
                                 r_s1_s2=df[f"{tag}_s1"].corr(df[f"{tag}_s2"]),
                                 median_tP=sub[f"{tag}_tP"].median(), median_tT=sub[f"{tag}_tT"].median()))
R = pd.DataFrame(res)
D = pd.DataFrame(desc)
R.to_csv(OUT / "stage_shares.csv", index=False)
D.to_csv(OUT / "stage_inside.csv", index=False)
print("checks:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in checks.items()})
print(R.round(2).to_string(index=False))
print(D.round(2).to_string(index=False))
