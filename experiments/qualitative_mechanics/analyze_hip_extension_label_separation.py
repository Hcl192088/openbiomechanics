"""Where does the larger FP hip-shoulder separation of `hip_extension = good` come from? (exploratory, 2026-12-08)

1 rater, 30 pitches (good 21 / bad 9), 18 pitchers.  Separation = POI rotation_hip_shoulder_separation_fp
(= pelvis_rotation_fp - torso_rotation_fp at FP = fp_poi_time).

A. Pelvis vs torso share of the gap.
B. Pitcher trait or pitch-level?  (i) pitcher-mean separation over ALL of that pitcher's pitches (not only labelled ones)
   vs the pitcher's share of 'good'; (ii) pitchers with both labels: within-pitcher good - bad.
C. Which known separation drivers (from 骨盆開與軀幹關的來源 / 肩髖分離與骨盆早轉 and earlier label checks) absorb the
   gap: OLS sep ~ good (+ driver), pitcher-cluster SE; gap shrink in %.
Output: hip_extension_separation_outputs/{pitches.csv, drivers.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "baseball_pitching"
PY = ROOT / "code/py"
OUT = HERE / "hip_extension_separation_outputs"
DRIVERS = {
    "shoulder_horizontal_abduction_fp": "throwing-arm horizontal abduction at FP",
    "glove_shoulder_abduction_fp": "glove arm height (abduction) at FP",
    "pkh_fp_ms": "PKH->FP duration (ms)",
    "stride_angle": "stride direction (+ = cross-body)",
    "stride_pct_height": "stride length / height",
    "torso_rotation_min": "torso counter-rotation (min torso angle)",
    "pelvis_min_pkh_fp": "pelvis most closed PKH->FP",
    "max_rear_hip_flexion": "rear hip max flexion",
    "head_forward_cm": "head ahead(+)/behind(-) pelvis at FP",
    "elev_fp": "COM velocity direction at FP (- = downward)",
    "max_cog_velo_x": "peak COM velocity toward home",
}


def main():
    OUT.mkdir(exist_ok=True)
    lab = pd.read_csv(HERE / "labels.csv", dtype={"session_pitch": str, "pitcher_id": str})
    lab = lab.loc[lab.hip_extension.isin(["good", "bad"]), ["session_pitch", "pitcher_id", "hip_extension"]]
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", dtype={"session_pitch": str},
                      usecols=["session_pitch", "session", "pelvis_rotation_fp", "torso_rotation_fp",
                               "rotation_hip_shoulder_separation_fp", "pitch_speed_mph"])
    drv = pd.read_csv(PY / "pelvis_open_torso_closed_outputs/per_pitch.csv", dtype={"session_pitch": str})
    drv = drv[["session_pitch"] + [c for c in DRIVERS if c in drv.columns]]
    head = pd.read_csv(PY / "head_trunk_stack_fp_outputs/per_pitch.csv", dtype={"session_pitch": str},
                       usecols=["session_pitch", "head_forward_cm"])
    com = pd.read_csv(PY / "com_direction_hip_extension_outputs/per_pitch.csv", dtype={"session_pitch": str},
                      usecols=["session_pitch", "elev_fp"])
    D = lab.merge(poi, on="session_pitch").merge(drv, on="session_pitch", how="left") \
        .merge(head, on="session_pitch", how="left").merge(com, on="session_pitch", how="left")
    D["good"] = (D.hip_extension == "good").astype(int)
    D["sep"] = D.rotation_hip_shoulder_separation_fp
    missing = [c for c in DRIVERS if c not in D or D[c].isna().any()]
    if missing:
        raise RuntimeError(f"driver columns missing for labelled pitches: {missing}")
    D.to_csv(OUT / "pitches.csv", index=False)
    g, b = D[D.good == 1], D[D.good == 0]

    # A. pelvis vs torso
    print(f"n {len(D)} (good {len(g)}, bad {len(b)}), pitchers {D.pitcher_id.nunique()}")
    print(f"A. sep gap {g.sep.mean() - b.sep.mean():+.1f} deg = pelvis {g.pelvis_rotation_fp.mean() - b.pelvis_rotation_fp.mean():+.1f}"
          f" minus torso {g.torso_rotation_fp.mean() - b.torso_rotation_fp.mean():+.1f}")

    # B. pitcher trait?
    allp = poi.groupby("session").rotation_hip_shoulder_separation_fp.mean()
    share = D.groupby("session").agg(share_good=("good", "mean"), n=("good", "size"))
    share["sep_all_pitches"] = allp.reindex(share.index)
    r = share.share_good.corr(share.sep_all_pitches)
    hi = share[share.share_good >= .5].sep_all_pitches.mean()
    lo = share[share.share_good < .5].sep_all_pitches.mean()
    mixed = D.groupby("session").filter(lambda x: x.good.nunique() == 2)
    wd = mixed.groupby("session").apply(lambda x: x.loc[x.good == 1, "sep"].mean() - x.loc[x.good == 0, "sep"].mean())
    print(f"B. pitcher level ({len(share)} pitchers): r(share good, mean sep over ALL their pitches) {r:+.2f}; "
          f"mostly-good pitchers {hi:.1f} vs mostly-bad {lo:.1f} deg")
    print(f"   pitchers with both labels: {len(wd)}; within good - bad sep: " + ", ".join(f"{v:+.1f}" for v in wd)
          + f" (mean {wd.mean():+.1f})")
    all_sd_within = (poi.rotation_hip_shoulder_separation_fp - poi.groupby("session")
                     .rotation_hip_shoulder_separation_fp.transform("mean")).std()
    print(f"   reference: within-pitcher SD of FP separation over all 411 pitches {all_sd_within:.1f} deg")

    # C. drivers
    cl = dict(cov_type="cluster", cov_kwds={"groups": D.pitcher_id})
    base = smf.ols("sep ~ good", D).fit(**cl)
    gap0 = base.params["good"]
    rows = []
    for c, desc in DRIVERS.items():
        m = smf.ols(f"sep ~ good + {c}", D).fit(**cl)
        rows.append(dict(driver=c, desc=desc, good_mean=g[c].mean(), bad_mean=b[c].mean(),
                         r_driver_sep=D[c].corr(D.sep), gap_after=m.params["good"],
                         shrink_pct=100 * (1 - m.params["good"] / gap0), driver_p=m.pvalues[c]))
    R = pd.DataFrame(rows).sort_values("shrink_pct", ascending=False)
    R.to_csv(OUT / "drivers.csv", index=False)
    print(f"C. baseline gap {gap0:+.1f} deg (cluster p {base.pvalues['good']:.3f}); top drivers by gap shrink:")
    for x in R.head(5).itertuples():
        print(f"   {x.driver:34s} good {x.good_mean:7.1f} bad {x.bad_mean:7.1f} | r with sep {x.r_driver_sep:+.2f} | "
              f"gap -> {x.gap_after:+.1f} ({x.shrink_pct:+.0f}%)")


if __name__ == "__main__":
    main()
