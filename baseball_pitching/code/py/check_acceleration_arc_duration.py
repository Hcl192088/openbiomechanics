# Supervisor check 2026-12-10: is the acceleration-arc -> speed link (between) just FP->BR duration or MER?
# Reads acceleration_arc_outputs/per_pitch.csv. Run from code/py.
import numpy as np, pandas as pd
d = pd.read_csv("acceleration_arc_outputs/per_pitch.csv", usecols=["session","pitch_speed_mph","session_height_m","session_mass_kg","fp_br_ms","arc_over_height","max_shoulder_external_rotation"])
p = d.groupby("session").mean(numeric_only=True)
def pr(df, x, y, ctrl):
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in ctrl]); res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return np.corrcoef(res(df[x].values), res(df[y].values))[0, 1]
rng = np.random.default_rng(0); out = []
specs = [("fp_br_ms","pitch_speed_mph",["session_height_m","session_mass_kg"]),
         ("arc_over_height","pitch_speed_mph",["session_height_m","session_mass_kg","fp_br_ms"]),
         ("arc_over_height","pitch_speed_mph",["session_height_m","session_mass_kg","fp_br_ms","max_shoulder_external_rotation"])]
for x, y, c in specs:
    r = pr(p, x, y, c); bs = [pr(p.iloc[rng.integers(0, len(p), len(p))], x, y, c) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); out.append((x, "+".join(c), r, lo, hi)); print(f"btw {x}~speed | {'+'.join(c)}: {r:+.3f} [{lo:+.3f},{hi:+.3f}]")
pd.DataFrame(out, columns=["x","controls","partial_r","lo","hi"]).to_csv("acceleration_arc_outputs/duration_control.csv", index=False)
