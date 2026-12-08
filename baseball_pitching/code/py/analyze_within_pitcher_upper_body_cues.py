"""Within the same pitcher: do pitches with more throwing-shoulder horizontal abduction or a higher glove arm at FP
keep the torso more closed, widen separation, and come out faster?  (2026-12-08)

Follow-up to analyze_pelvis_open_torso_closed_drivers.py (between pitchers: HA and glove abduction go with a more
closed torso for a given pelvis angle) and analyze_within_pitcher_landing_delay_speed.py (same layout).
Cues (x): shoulder_horizontal_abduction_fp (POI), shoulder_ha_max_pkh_fp (max shoulder_angle_x PKH->FP,
Horizontal Ab (+)/Adduction (-)), glove_shoulder_abduction_fp (POI).
Per cue, 411 pitches / 100 pitchers:
  1. what it moves (within): r and degrees per within-SD of x for pelvis_rotation_fp, torso_rotation_fp, sep_fp
  2. speed: mixed model speed ~ x_within + x_between (random intercept per pitcher); mph per within-SD
  3. chain x -> sep_fp -> speed on within deviations, pitcher-bootstrap CI
FP = fp_poi_time, PKH = pkh_time.  Input: pelvis_open_torso_closed_outputs/per_pitch.csv.
Output: within_upper_body_cues_outputs/{moves.csv, speed.csv, chain.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
OUT = HERE / "within_upper_body_cues_outputs"
NB = 2000
CUES = ["shoulder_horizontal_abduction_fp", "shoulder_ha_max_pkh_fp", "glove_shoulder_abduction_fp"]


def main():
    OUT.mkdir(exist_ok=True)
    P = pd.read_csv(HERE / "pelvis_open_torso_closed_outputs/per_pitch.csv")
    P["sep_fp"] = P.pelvis_rotation_fp - P.torso_rotation_fp
    c = CUES + ["pelvis_rotation_fp", "torso_rotation_fp", "sep_fp", "pitch_speed_mph"]
    W = P[c] - P.groupby("session")[c].transform("mean")
    W["session"] = P.session
    groups = [g for _, g in W.groupby("session")]
    rng = np.random.default_rng(0)
    moves, speed, chains = [], [], []
    for x in CUES:
        sd = W[x].std()
        for y in ["pelvis_rotation_fp", "torso_rotation_fp", "sep_fp"]:
            moves.append(dict(cue=x, y=y, within_r=W[x].corr(W[y]),
                              deg_per_within_sd=np.polyfit(W[x], W[y], 1)[0] * sd))
        d = P[["session", "pitch_speed_mph", x]].copy()
        d["xb"] = d.groupby("session")[x].transform("mean")
        d["xw"] = d[x] - d.xb
        m = smf.mixedlm("pitch_speed_mph ~ xw + xb", d, groups=d.session).fit(reml=True)
        ci = m.conf_int().loc["xw"]
        speed.append(dict(cue=x, within_sd=sd, within_r=W[x].corr(W.pitch_speed_mph),
                          mph_per_within_sd=m.params["xw"] * sd, lo=ci[0] * sd, hi=ci[1] * sd, p=m.pvalues["xw"],
                          between_mph_per_deg=m.params["xb"], between_p=m.pvalues["xb"]))

        def chain(D):
            a = np.polyfit(D[x], D.sep_fp, 1)[0]
            X = np.c_[np.ones(len(D)), D.sep_fp, D[x]]
            b, cc = np.linalg.lstsq(X, D.pitch_speed_mph.to_numpy(), rcond=None)[0][1:]
            return a * b * sd, cc * sd

        est = chain(W)
        bt = np.array([chain(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
                       for _ in range(NB)])
        lo, hi = np.quantile(bt, [0.025, 0.975], axis=0)
        chains.append(dict(cue=x, indirect_via_sep_mph=est[0], ind_lo=lo[0], ind_hi=hi[0],
                           direct_mph=est[1], dir_lo=lo[1], dir_hi=hi[1]))
    pd.DataFrame(moves).to_csv(OUT / "moves.csv", index=False)
    pd.DataFrame(speed).to_csv(OUT / "speed.csv", index=False)
    pd.DataFrame(chains).to_csv(OUT / "chain.csv", index=False)
    print(f"within-pitcher speed SD {W.pitch_speed_mph.std():.2f} mph")
    for r in moves:
        print(f"moves {r['cue']:34s} -> {r['y']:18s} r {r['within_r']:+.2f}  {r['deg_per_within_sd']:+.2f} deg/SD")
    for r in speed:
        print(f"speed {r['cue']:34s} SD {r['within_sd']:.1f} deg  r {r['within_r']:+.2f}  "
              f"{r['mph_per_within_sd']:+.3f} mph/SD [{r['lo']:+.3f},{r['hi']:+.3f}] p {r['p']:.3f}")
    for r in chains:
        print(f"chain {r['cue']:34s} via sep {r['indirect_via_sep_mph']:+.3f} [{r['ind_lo']:+.3f},{r['ind_hi']:+.3f}] "
              f"direct {r['direct_mph']:+.3f} [{r['dir_lo']:+.3f},{r['dir_hi']:+.3f}] mph/SD")


if __name__ == "__main__":
    main()
