# Supervisor check 2026-12-10: does release extension -> speed (between, height-controlled) survive playing-level control?
# Same extension definition as analyze_release_extension.py: hand_jc_x(BR) - rear_ankle_jc_x(PKH). Run from code/py.
import numpy as np, pandas as pd
lm = pd.read_csv("../../data/full_sig/landmarks.csv", usecols=["session_pitch","time","pkh_time","BR_time","hand_jc_x","rear_ankle_jc_x"])
rows = []
for sp, g in lm.groupby("session_pitch"):
    t = g.time.values; ib = np.argmin(abs(t - g.BR_time.iloc[0])); ip = np.argmin(abs(t - g.pkh_time.iloc[0]))
    rows.append((sp, g.hand_jc_x.values[ib] - g.rear_ankle_jc_x.values[ip]))
e = pd.DataFrame(rows, columns=["session_pitch","ext"])
m = pd.read_csv("../../data/metadata.csv", usecols=["session","session_pitch","session_height_m","session_mass_kg","playing_level","pitch_speed_mph"]).merge(e, on="session_pitch")
p = m.groupby("session").agg(ext=("ext","mean"), spd=("pitch_speed_mph","mean"), h=("session_height_m","first"), w=("session_mass_kg","first"), lvl=("playing_level","first"))
print("levels:", p.lvl.value_counts().to_dict())
def pr(df, ctrl):
    X = pd.get_dummies(df[ctrl], columns=[c for c in ctrl if df[c].dtype == object], drop_first=True).astype(float); X.insert(0, "c", 1.0)
    res = lambda v: v - X.values @ np.linalg.lstsq(X.values, v, rcond=None)[0]
    return np.corrcoef(res(df.ext.values), res(df.spd.values))[0, 1]
rng = np.random.default_rng(0); out = []
for ctrl in (["h"], ["h","lvl"], ["h","w","lvl"]):
    r = pr(p, ctrl); bs = [pr(p.iloc[rng.integers(0, len(p), len(p))], ctrl) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); out.append(("+".join(ctrl), r, lo, hi)); print(f"ext~speed | {'+'.join(ctrl)}: {r:+.3f} [{lo:+.3f},{hi:+.3f}]")
pd.DataFrame(out, columns=["controls","partial_r","lo","hi"]).to_csv("release_extension_outputs/level_control.csv", index=False)
