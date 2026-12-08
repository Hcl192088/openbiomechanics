"""Within the same pitcher, are pitches that land later (longer PKH -> FP) also faster?  (2026-12-08)

Follow-up to analyze_pelvis_open_torso_closed_drivers.py: within-pitcher, longer PKH->FP goes with a more open
pelvis at FP (r +0.31).  Here: does it carry to speed?
Mixed model (random intercept per pitcher, 411 pitches): speed ~ x_within + x_between (within = pitch minus pitcher
mean, between = pitcher mean), for x in PKH->FP ms, stride length, FP pelvis angle, FP separation, and pelvis
velocity 20 frames before FP.  Also chain: within duration -> within pelvis FP -> within speed (product of
within-pitcher slopes, pitcher-bootstrap CI).
FP = fp_poi_time, PKH = pkh_time.  Inputs: pelvis_open_torso_closed_outputs/per_pitch.csv.
Output: within_landing_delay_speed_outputs/{mixed.csv, chain.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
OUT = HERE / "within_landing_delay_speed_outputs"
NB = 2000


def main():
    OUT.mkdir(exist_ok=True)
    P = pd.read_csv(HERE / "pelvis_open_torso_closed_outputs/per_pitch.csv")
    P["sep_fp"] = P.pelvis_rotation_fp - P.torso_rotation_fp
    xs = ["pkh_fp_ms", "stride_pct_height", "pelvis_rotation_fp", "sep_fp", "w_m20f"]
    sd_w = (P.pitch_speed_mph - P.groupby("session").pitch_speed_mph.transform("mean")).std()
    print(f"pitches {len(P)} pitchers {P.session.nunique()}  within-pitcher speed SD {sd_w:.2f} mph")
    rows = []
    for x in xs:
        d = P[["session", "pitch_speed_mph", x]].dropna().copy()
        d["xb"] = d.groupby("session")[x].transform("mean")
        d["xw"] = d[x] - d.xb
        m = smf.mixedlm("pitch_speed_mph ~ xw + xb", d, groups=d.session).fit(reml=True)
        sdw = d.xw.std()
        ci = m.conf_int().loc["xw"]
        wr = np.corrcoef(d.xw, d.pitch_speed_mph - d.groupby("session").pitch_speed_mph.transform("mean"))[0, 1]
        rows.append(dict(x=x, within_slope=m.params["xw"], lo=ci[0], hi=ci[1], p=m.pvalues["xw"],
                         mph_per_within_sd=m.params["xw"] * sdw, within_sd=sdw, within_r=wr,
                         between_slope=m.params["xb"], between_p=m.pvalues["xb"]))
        z = rows[-1]
        print(f"{x:20s} within r {wr:+.2f}  per within-SD {z['mph_per_within_sd']:+.2f} mph "
              f"(slope CI {ci[0]:+.4f},{ci[1]:+.4f}; p {z['p']:.3f})  within SD {sdw:.1f}")
    pd.DataFrame(rows).to_csv(OUT / "mixed.csv", index=False)

    # Does landing later open the pelvis only, or the torso too?  (within-pitcher, deg per within-SD of PKH->FP)
    c = ["pkh_fp_ms", "pelvis_rotation_fp", "torso_rotation_fp", "sep_fp"]
    Wd = P[c] - P.groupby("session")[c].transform("mean")
    sdd = Wd.pkh_fp_ms.std()
    op = pd.DataFrame([dict(y=k, within_r=Wd.pkh_fp_ms.corr(Wd[k]),
                            deg_per_within_sd=np.polyfit(Wd.pkh_fp_ms, Wd[k], 1)[0] * sdd) for k in c[1:]])
    op.to_csv(OUT / "duration_opens_what.csv", index=False)
    for r in op.itertuples():
        print(f"later landing -> {r.y:20s} within r {r.within_r:+.2f}  {r.deg_per_within_sd:+.2f} deg per {sdd:.0f} ms")

    # chain on within-pitcher deviations: duration -> pelvis FP -> speed (speed model also holds duration)
    W = P[["pkh_fp_ms", "pelvis_rotation_fp", "pitch_speed_mph"]] - \
        P.groupby("session")[["pkh_fp_ms", "pelvis_rotation_fp", "pitch_speed_mph"]].transform("mean")
    W["session"] = P.session
    groups = [g for _, g in W.groupby("session")]
    rng = np.random.default_rng(0)

    def chain(D):
        a = np.polyfit(D.pkh_fp_ms, D.pelvis_rotation_fp, 1)[0]
        X = np.c_[np.ones(len(D)), D.pelvis_rotation_fp, D.pkh_fp_ms]
        b, c = np.linalg.lstsq(X, D.pitch_speed_mph.to_numpy(), rcond=None)[0][1:]
        return a, b, c, a * b

    est = chain(W)
    boot = np.array([chain(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
                     for _ in range(NB)])
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    names = ["a_dur_to_pelvis_deg_per_ms", "b_pelvis_to_speed_mph_per_deg", "c_direct_mph_per_ms",
             "indirect_mph_per_ms"]
    ch = pd.DataFrame(dict(term=names, est=est, lo=lo, hi=hi))
    ch.to_csv(OUT / "chain.csv", index=False)
    sd = P.pkh_fp_ms.sub(P.groupby("session").pkh_fp_ms.transform("mean")).std()
    for r in ch.itertuples():
        print(f"chain {r.term:32s} {r.est:+.4f} [{r.lo:+.4f},{r.hi:+.4f}]")
    print(f"indirect per within-SD of PKH->FP ({sd:.0f} ms): {est[3] * sd:+.3f} mph "
          f"[{lo[3] * sd:+.3f},{hi[3] * sd:+.3f}]")


if __name__ == "__main__":
    main()
