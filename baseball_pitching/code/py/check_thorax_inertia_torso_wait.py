# Supervisor check 2026-12-10: does thorax axial inertia (rta_izz, normalised by mass*height^2) relate to torso wait or max separation? Between pitchers only.
# Reads data/poi/thorax_inertia_estimates.csv and separation_threshold_free_timing_outputs/per_pitch.csv. Run from code/py.
import numpy as np, pandas as pd
ti = pd.read_csv("../../data/poi/thorax_inertia_estimates.csv", usecols=["session","body_mass_kg","height_m","rta_izz_kg_m2"])
ti["izz_norm"] = ti.rta_izz_kg_m2 / (ti.body_mass_kg * ti.height_m ** 2)
t = pd.read_csv("separation_threshold_free_timing_outputs/per_pitch.csv", usecols=["session","sep_max","d1_wait_angle_10_ms","d3_wait_abs200_ms","pitch_speed_mph"])
p = t.groupby("session").mean().reset_index(); p["session"] = p.session.astype(str); ti["session"] = ti.session.astype(str)
p = p.merge(ti, on="session"); rng = np.random.default_rng(0); out = []
for x in ["izz_norm", "rta_izz_kg_m2"]:
    for y in ["d1_wait_angle_10_ms", "d3_wait_abs200_ms", "sep_max", "pitch_speed_mph"]:
        r = np.corrcoef(p[x], p[y])[0, 1]; bs = []
        for _ in range(2000):
            b = p.iloc[rng.integers(0, len(p), len(p))]; bs.append(np.corrcoef(b[x], b[y])[0, 1])
        lo, hi = np.percentile(bs, [2.5, 97.5]); out.append((x, y, r, lo, hi)); print(f"btw {x} vs {y}: {r:+.3f} [{lo:+.3f},{hi:+.3f}] (n={len(p)})")
pd.DataFrame(out, columns=["x","y","r","lo","hi"]).to_csv("separation_threshold_free_timing_outputs/thorax_inertia_links.csv", index=False)
