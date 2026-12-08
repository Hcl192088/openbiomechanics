"""Does sitting less deep into the rear hip go with a more open pelvis at foot plant? (2026-12-08)

Hypothesis (from the qualitative `hip_extension` label: 'good' pitches had less max rear hip flexion, 72.6 vs 84.5 deg,
and a more open pelvis / more separation at FP): less rear-hip sit -> pelvis opens more at FP without the torso
following -> more separation.  Prior: delaying FP opened pelvis and torso together (骨盆開與軀幹關的來源).

Per pitch (joint_angles.csv, 360 Hz; window start = pkh_time, end = fp_poi_time):
  sit_depth       max rear hip flexion PKH->FP = -min(rear_hip_angle_x) (extension +/flexion -), deg
  sit_time_pct    when it happens, % of PKH->FP
  hip_flex_fp     -rear_hip_angle_x at FP (flexion still held at FP)
  hip_ext_range   sit_depth - hip_flex_fp (how much the rear hip extends from deepest sit to FP)
Outcomes (POI, FP = fp_poi_time): pelvis_rotation_fp, torso_rotation_fp, rotation_hip_shoulder_separation_fp,
  'torso closed' = torso_rotation_fp residualised on pelvis_rotation_fp, pitch_speed_mph.
between: pitcher means, bootstrap r and partial | mass + height; within: mixed model (pitcher random intercept).
Output: rear_hip_sit_pelvis_outputs/{per_pitch.csv, results.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_shoulder_transfer_within_cues import mixed
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "rear_hip_sit_pelvis_outputs"
NB = 2000
XS = ["sit_depth", "hip_flex_fp", "hip_ext_range"]
YS = ["pelvis_rotation_fp", "torso_rotation_fp", "torso_closed", "rotation_hip_shoulder_separation_fp",
      "pitch_speed_mph"]


def per_pitch():
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "rear_hip_angle_x"])
    rows = []
    for sp, g in J.groupby("session_pitch"):
        pkh, fp = g[["pkh_time", "fp_poi_time"]].iloc[0]
        if np.isnan([pkh, fp]).any():
            continue
        g = g.sort_values("time")
        t, a = g.time.to_numpy(), g.rear_hip_angle_x.to_numpy()
        i0, i1 = int(np.argmin(np.abs(t - pkh))), int(np.argmin(np.abs(t - fp)))
        w = a[i0:i1 + 1]
        k = int(np.argmin(w))
        rows.append(dict(session_pitch=sp, sit_depth=-w[k], sit_time_pct=100 * k / max(len(w) - 1, 1),
                         hip_flex_fp=-a[i1]))
    P = pd.DataFrame(rows)
    P["hip_ext_range"] = P.sit_depth - P.hip_flex_fp
    return P


def main():
    OUT.mkdir(exist_ok=True)
    P = per_pitch()
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "pelvis_rotation_fp", "torso_rotation_fp",
                                                             "rotation_hip_shoulder_separation_fp",
                                                             "max_rear_hip_flexion"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = P.merge(poi, on="session_pitch").merge(meta, on="session_pitch").dropna()
    b = np.polyfit(P.pelvis_rotation_fp, P.torso_rotation_fp, 1)
    P["torso_closed"] = P.torso_rotation_fp - np.polyval(b, P.pelvis_rotation_fp)  # + = more open than pelvis predicts
    P.to_csv(OUT / "per_pitch.csv", index=False)
    print(f"pitches {len(P)} pitchers {P.session.nunique()}; sit_depth median {P.sit_depth.median():.1f} deg "
          f"(r with POI max_rear_hip_flexion {P.sit_depth.corr(P.max_rear_hip_flexion):+.3f}); deepest sit at "
          f"{P.sit_time_pct.median():.0f}% of PKH->FP (IQR {P.sit_time_pct.quantile(.25):.0f}-"
          f"{P.sit_time_pct.quantile(.75):.0f}); flexion at FP {P.hip_flex_fp.median():.1f} deg")
    A = P.groupby("session").mean(numeric_only=True)
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for x in XS:
        for y in YS:
            a, c = A[x].to_numpy(), A[y].to_numpy()
            rb = [np.corrcoef(a[i], c[i])[0, 1] for i in idx]
            w = mixed(P, y, x)
            rows.append(dict(x=x, y=y, btw_r=np.corrcoef(a, c)[0, 1], lo=np.quantile(rb, .025),
                             hi=np.quantile(rb, .975),
                             btw_partial_mh=partial(A, x, y, ["session_mass_kg", "session_height_m"]),
                             within_r=w["within_r"], within_per_sd=w["per_sd"], within_lo=w["lo"],
                             within_hi=w["hi"], within_p=w["p"], x_within_sd=w["x_within_sd"]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "results.csv", index=False)
    for r in R.itertuples():
        print(f"{r.x:13s} -> {r.y:36s} btw r {r.btw_r:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] |m,h {r.btw_partial_mh:+.2f} | "
              f"within r {r.within_r:+.2f} ({r.within_per_sd:+.2f}/SD {r.x_within_sd:.1f}deg, p {r.within_p:.3f})")


if __name__ == "__main__":
    main()
