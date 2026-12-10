# Supervisor check 2026-12-10: rear-foot toe-off time relative to FP (5% BW drop, from analyze_torso_wait_sources_fixed.py) vs pitch speed.
# Reads torso_wait_sources_fixed_outputs/per_pitch.csv. Run from code/py.
import numpy as np, pandas as pd
d = pd.read_csv("torso_wait_sources_fixed_outputs/per_pitch.csv", usecols=["session","pitch_speed_mph","w2_rear_toe_off_rel_fp_ms"]).dropna()
x, y = "w2_rear_toe_off_rel_fp_ms", "pitch_speed_mph"
S = d.session.unique(); idx = {s: np.flatnonzero(d.session.values == s) for s in S}
def stats(df):
    m = df.groupby("session")[[x, y]].mean(); c = df[[x, y]] - df.groupby("session")[[x, y]].transform("mean")
    return np.corrcoef(m[x], m[y])[0, 1], np.corrcoef(c[x], c[y])[0, 1]
rb, rw = stats(d); rng = np.random.default_rng(0); B = []
for _ in range(2000):
    s = rng.choice(S, len(S)); parts = [d.iloc[idx[q]].assign(session=f"{q}_{i}") for i, q in enumerate(s)]; B.append(stats(pd.concat(parts)))
B = np.array(B); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
print(f"n={len(d)}/{len(S)} toe-off rel FP med={d[x].median():+.1f} ms IQR=[{d[x].quantile(.25):+.1f},{d[x].quantile(.75):+.1f}]")
print(f"between r={rb:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] | within r={rw:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]")
pd.DataFrame([dict(r_between=rb, lo_b=lo[0], hi_b=hi[0], r_within=rw, lo_w=lo[1], hi_w=hi[1], n=len(d))]).to_csv("torso_wait_sources_fixed_outputs/rear_toe_off_speed.csv", index=False)
