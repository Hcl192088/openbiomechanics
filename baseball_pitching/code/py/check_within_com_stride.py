# Supervisor check 2026-12-10: within-pitcher links among peak COM forward velocity, stride length, pelvis/torso peak velocity and speed (POI only). Run from code/py.
import numpy as np, pandas as pd
d = pd.read_csv("../../data/poi/poi_metrics.csv", usecols=["session","pitch_speed_mph","max_cog_velo_x","stride_length","max_pelvis_rotational_velo","max_torso_rotational_velo"])
cols = [c for c in d.columns if c != "session"]
w = d[cols] - d.groupby("session")[cols].transform("mean")
rng = np.random.default_rng(0); S = d.session.unique(); out = []
pairs = [("max_cog_velo_x","stride_length"),("stride_length","pitch_speed_mph"),("max_cog_velo_x","max_pelvis_rotational_velo"),("max_pelvis_rotational_velo","pitch_speed_mph"),("max_cog_velo_x","max_torso_rotational_velo")]
idx = {s: np.flatnonzero(d.session.values == s) for s in S}
for a, b in pairs:
    r = w[[a, b]].dropna().corr().iloc[0, 1]; bs = []
    for _ in range(2000):
        ii = np.concatenate([idx[s] for s in rng.choice(S, len(S))]); bs.append(w.iloc[ii][[a, b]].corr().iloc[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5]); out.append((a, b, r, lo, hi)); print(f"within {a} vs {b}: {r:+.3f} [{lo:+.3f},{hi:+.3f}]")
pd.DataFrame(out, columns=["a","b","r_within","lo","hi"]).to_csv("within_com_velocity_speed_outputs/com_stride_within.csv", index=False)
