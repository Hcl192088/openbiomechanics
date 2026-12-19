"""Split thorax rotation-speed build-up at max hip-shoulder separation.

Stage "carried": thorax already rotating forward but slower than pelvis
  (separation still increasing) -> thorax speed reached at max separation.
Stage "overtake": after max separation, thorax rotates faster than pelvis
  (separation closing) -> speed added from max separation to thorax peak.

Signals (full_sig, 360 Hz):
  torso_pelvis_angle_z : hip-shoulder separation (+ = separated)
  torso_velo_z / pelvis_velo_z : segment rotation speed, deg/s (scalar use only;
     local-frame vectors, see 結論/細節/torso_velo與pelvis_velo座標系稽核.md)
Window: pkh_time -> BR_time. FP = fp_poi_time.
Speed: between pitcher (session means, + mass/height), within (demeaned).
Output: code/py/thorax_carried_vs_overtake_outputs/
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "thorax_carried_vs_overtake_outputs"
OUT.mkdir(exist_ok=True)
FS = ROOT / "data/full_sig"

ang = pd.read_csv(FS / "joint_angles.csv",
                  usecols=["session_pitch", "time", "torso_pelvis_angle_z",
                           "pkh_time", "BR_time", "fp_poi_time", "MER_time"])
vel = pd.read_csv(FS / "joint_velos.csv",
                  usecols=["session_pitch", "time", "torso_velo_z", "pelvis_velo_z"])
sig = ang.merge(vel, on=["session_pitch", "time"], how="inner")

poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv",
                  usecols=["session_pitch", "session", "p_throws", "pitch_speed_mph",
                           "max_torso_rotational_velo",
                           "rotation_hip_shoulder_separation_fp"])
meta = pd.read_csv(ROOT / "data/metadata.csv",
                   usecols=["session_pitch", "session_mass_kg", "session_height_m"])

rows = []
for sp, g in sig.groupby("session_pitch"):
    g = g.sort_values("time")
    pkh, br, fp = g["pkh_time"].iat[0], g["BR_time"].iat[0], g["fp_poi_time"].iat[0]
    if np.isnan([pkh, br, fp]).any():
        continue
    w = g[(g["time"] >= pkh) & (g["time"] <= br)]
    if len(w) < 20 or w[["torso_pelvis_angle_z", "torso_velo_z"]].isna().any().any():
        continue
    i_sep = w["torso_pelvis_angle_z"].to_numpy().argmax()
    t_sep = w["time"].iat[i_sep]
    tv = w["torso_velo_z"].to_numpy()
    pv = w["pelvis_velo_z"].to_numpy()
    after = w["time"].to_numpy() >= t_sep
    i_pk = np.flatnonzero(after)[tv[after].argmax()]
    # onset: last frame with torso_velo_z <= 0 before max separation
    neg = np.flatnonzero(tv[: i_sep + 1] <= 0)
    t_on = w["time"].iat[neg[-1]] if len(neg) else np.nan
    rows.append(dict(
        session_pitch=sp,
        max_sep=w["torso_pelvis_angle_z"].iat[i_sep],
        t_sep_ms=(t_sep - fp) * 1000,
        t_peak_ms=(w["time"].iat[i_pk] - fp) * 1000,
        t_onset_ms=(t_on - fp) * 1000,
        w_sep=tv[i_sep], pelvis_w_sep=pv[i_sep],
        w_peak=tv[i_pk], pelvis_w_peak_window=np.nanmax(pv),
    ))

d = pd.DataFrame(rows).merge(poi, on="session_pitch").merge(meta, on="session_pitch")
d["gain_overtake"] = d["w_peak"] - d["w_sep"]
d["share_carried"] = d["w_sep"] / d["w_peak"]
d.to_csv(OUT / "per_pitch.csv", index=False)

# ---- validation ----
val = {
    "r_maxsep_vs_poi_fpsep": d["max_sep"].corr(d["rotation_hip_shoulder_separation_fp"]),
    "r_wpeak_vs_poi_R": d.query("p_throws=='R'")["w_peak"].corr(d.query("p_throws=='R'")["max_torso_rotational_velo"]),
    "r_wpeak_vs_poi_L": d.query("p_throws=='L'")["w_peak"].corr(d.query("p_throws=='L'")["max_torso_rotational_velo"]),
    "median_abs_wpeak_minus_poi": (d["w_peak"] - d["max_torso_rotational_velo"]).abs().median(),
}


def boot_ci(fn, data, groups, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = groups.unique()
    idx = {g: np.flatnonzero(groups.to_numpy() == g) for g in ug}
    est = []
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        est.append(fn(data.iloc[np.concatenate([idx[g] for g in pick])]))
    est = np.array(est)
    return np.nanpercentile(est, [2.5, 97.5], axis=0)


def std_beta(df, y, xs):
    Z = df[xs].to_numpy(float)
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    X = np.column_stack([np.ones(len(df)), Z])
    b, *_ = np.linalg.lstsq(X, df[y].to_numpy(float), rcond=None)
    return b[1:]


BODY = ["session_mass_kg", "session_height_m"]
METRICS = ["w_sep", "gain_overtake", "w_peak", "share_carried", "t_sep_ms",
           "t_onset_ms", "pelvis_w_sep", "max_sep"]
sess = d.groupby("session")[METRICS + BODY + ["pitch_speed_mph"]].mean().reset_index()
wd = d.copy()
for c in METRICS + ["pitch_speed_mph"]:
    wd[c] = wd[c] - wd.groupby("session")[c].transform("mean")

models = {
    "w_sep": ["w_sep"],
    "gain_overtake": ["gain_overtake"],
    "w_peak": ["w_peak"],
    "w_sep+gain_overtake": ["w_sep", "gain_overtake"],
    "share_carried|w_peak": ["share_carried", "w_peak"],
    "w_sep|w_peak": ["w_sep", "w_peak"],
    "pelvis_w_sep": ["pelvis_w_sep"],
    "w_sep|max_sep": ["w_sep", "max_sep"],
    "max_sep": ["max_sep"],
}
out = []
for lvl, data, extra, grp in [("between", sess, BODY, sess["session"]),
                              ("within", wd, [], wd["session"])]:
    for name, xs in models.items():
        cols = xs + extra
        sub = data.dropna(subset=cols + ["pitch_speed_mph"])
        b = std_beta(sub, "pitch_speed_mph", cols)
        ci = boot_ci(lambda s: std_beta(s, "pitch_speed_mph", cols), sub,
                     grp.loc[sub.index])
        for k, x in enumerate(xs):
            out.append(dict(level=lvl, model=name, term=x, mph_per_sd=b[k],
                            lo=ci[0][k], hi=ci[1][k], n=len(sub)))
res = pd.DataFrame(out)
res.to_csv(OUT / "speed_models.csv", index=False)

desc = d[["t_onset_ms", "t_sep_ms", "t_peak_ms", "w_sep", "pelvis_w_sep",
          "w_peak", "gain_overtake", "share_carried"]].median()
desc.to_csv(OUT / "descriptive_median.csv")
pm = d.groupby("session")[["share_carried"]].mean()
icc_like = sess["share_carried"].var() / (sess["share_carried"].var() + wd["share_carried"].var())

print(f"pitches={len(d)}, pitchers={d['session'].nunique()}")
print("validation:", {k: round(v, 3) for k, v in val.items()})
print("median:", desc.round(1).to_dict())
print(f"share_carried between-SD={sess['share_carried'].std():.3f}, "
      f"within-SD={wd['share_carried'].std():.3f}, var-ratio={icc_like:.2f}")
print(res.round(2).to_string(index=False))
print(f"r(w_sep,w_peak) between={sess['w_sep'].corr(sess['w_peak']):+.2f}, "
      f"within={wd['w_sep'].corr(wd['w_peak']):+.2f}; "
      f"r(w_sep,max_sep) between={sess['w_sep'].corr(sess['max_sep']):+.2f}, "
      f"within={wd['w_sep'].corr(wd['max_sep']):+.2f}")
