"""Does the HSS -> speed relationship depend on pelvis rotation at FP?  (External claim, J. Thorne thread
2025-12-27: R^2 of peak HSS vs velocity is 2.4% / 19.2% / 5.8% for pelvis at FP <30 / 30-40 / >40 deg,
pitch-level linear fits.)

x = POI max_rotation_hip_shoulder_separation, band from POI pelvis_rotation_fp (FP = fp_poi_time).
1. Pitch level (411, as the external post): R^2 and slope per band (descriptive; ignores repeated pitches).
2. Athlete means (100): slope per band with athlete-bootstrap CI; interaction test
   speed ~ mass + height + x * band (F-test of the x:band terms) and the same with continuous pelvis
   angle (x * pelvis_rotation_fp, and x * (pelvis - 35)^2 for an inverted-U moderation).
Outputs: hss_by_pelvis_band_outputs/{bands.csv, interaction.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "hss_by_pelvis_band_outputs"
NB = 2000
EDGES, LABELS = [-np.inf, 30, 40, np.inf], ["closed_lt30", "medium_30_40", "open_gt40"]


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "max_rotation_hip_shoulder_separation",
                                                            "pelvis_rotation_fp"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = poi.merge(meta, on="session_pitch", validate="one_to_one").rename(
        columns={"max_rotation_hip_shoulder_separation": "hss", "pelvis_rotation_fp": "pelvis",
                 "pitch_speed_mph": "speed", "session_mass_kg": "mass", "session_height_m": "height"})
    A = P.drop(columns="session_pitch").groupby("session").mean().reset_index()
    rows = []
    for lvl, T in [("pitch", P), ("athlete", A)]:
        T = T.assign(band=pd.cut(T.pelvis, EDGES, labels=LABELS, right=False))
        for b in LABELS:
            g = T[T.band == b]
            r = np.corrcoef(g.hss, g.speed)[0, 1]
            sl = np.polyfit(g.hss, g.speed, 1)[0]
            rec = {"level": lvl, "band": b, "n": len(g), "r2_pct": 100 * r * r, "slope_mph_per_deg": sl}
            if lvl == "athlete":
                rng = np.random.default_rng(0)
                bs = []
                for _ in range(NB):
                    s = g.iloc[rng.integers(0, len(g), len(g))]
                    if s.hss.std() > 0:
                        bs.append(np.polyfit(s.hss, s.speed, 1)[0])
                rec["slope_lo"], rec["slope_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(rec)
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "bands.csv", index=False)
    for r in B.itertuples():
        ci = f" ({r.slope_lo:+.2f},{r.slope_hi:+.2f})" if r.level == "athlete" else ""
        print(f"{r.level:7s} {r.band:13s} n {r.n:3d} R2 {r.r2_pct:5.1f}% slope {r.slope_mph_per_deg:+.3f}{ci}")

    A["band"] = pd.cut(A.pelvis, EDGES, labels=LABELS, right=False)
    A["pc"] = A.pelvis - 35
    A["pc2"] = A.pc ** 2
    full = smf.ols("speed ~ mass + height + hss * C(band)", A).fit()
    red = smf.ols("speed ~ mass + height + hss + C(band)", A).fit()
    f_band = full.compare_f_test(red)
    lin = smf.ols("speed ~ mass + height + hss * pc", A).fit()
    quad = smf.ols("speed ~ mass + height + hss * pc + hss:pc2 + pc2", A).fit()
    inter = pd.DataFrame([
        {"model": "hss x band (F test)", "stat": f_band[0], "p": f_band[1]},
        {"model": "hss x pelvis (linear)", "stat": lin.params["hss:pc"], "p": lin.pvalues["hss:pc"]},
        {"model": "hss x (pelvis-35)^2", "stat": quad.params["hss:pc2"], "p": quad.pvalues["hss:pc2"]}])
    inter.to_csv(OUT / "interaction.csv", index=False)
    for r in inter.itertuples():
        print(f"athlete interaction {r.model:22s} stat {r.stat:+.4f} p {r.p:.3f}")


if __name__ == "__main__":
    main()
