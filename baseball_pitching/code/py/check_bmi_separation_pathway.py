# Supervisor check 2026-12-10: where does the separation x BMI interaction act? Between pitchers (pitcher means, z-scored),
# outcome ~ sep_max + BMI + height + mass + sep*BMI, for outcomes torso peak velo, pelvis peak velo, max shoulder IR velo, speed.
# sep_max from separation_sources_outputs/per_pitch.csv (same as analyze_tall_separation_moderators.py). Run from code/py.
import numpy as np, pandas as pd
s = pd.read_csv("separation_sources_outputs/per_pitch.csv", usecols=["session_pitch","session","sep_max"])
p = pd.read_csv("../../data/poi/poi_metrics.csv", usecols=["session_pitch","max_torso_rotational_velo","max_pelvis_rotational_velo","max_shoulder_internal_rotational_velo"])
m = pd.read_csv("../../data/metadata.csv", usecols=["session_pitch","session_height_m","session_mass_kg","pitch_speed_mph"])
d = s.merge(p, on="session_pitch").merge(m, on="session_pitch").drop(columns="session_pitch").groupby("session").mean()
d["bmi"] = d.session_mass_kg / d.session_height_m ** 2
z = (d - d.mean()) / d.std()
def fit(df, y):
    X = np.column_stack([np.ones(len(df)), df.sep_max, df.bmi, df.session_height_m, df.session_mass_kg, df.sep_max * df.bmi])
    return np.linalg.lstsq(X, df[y].values, rcond=None)[0][[1, 5]]
rng = np.random.default_rng(0); out = []
for y in ["max_torso_rotational_velo","max_pelvis_rotational_velo","max_shoulder_internal_rotational_velo","pitch_speed_mph"]:
    b = fit(z, y); bs = []
    for _ in range(2000):
        zz = z.iloc[rng.integers(0, len(z), len(z))]; zz = (zz - zz.mean()) / zz.std(); bs.append(fit(zz, y))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    out.append((y, b[0], lo[0], hi[0], b[1], lo[1], hi[1])); print(f"{y:40s} sep={b[0]:+.3f}[{lo[0]:+.3f},{hi[0]:+.3f}] sepxBMI={b[1]:+.3f}[{lo[1]:+.3f},{hi[1]:+.3f}]")
pd.DataFrame(out, columns=["outcome","b_sep","lo","hi","b_int","lo_i","hi_i"]).to_csv("tall_separation_moderators_outputs/bmi_pathway.csv", index=False)
