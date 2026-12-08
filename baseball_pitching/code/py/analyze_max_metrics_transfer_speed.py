"""Use whole-pitch maxima instead of FP snapshots: do they relate to shoulder transfer and speed?  (2026-12-08)

FP snapshots depend on when FP falls in the motion; maxima do not.  Shoulder transfer = PKH->BR positive shoulder
transfer (tr_pkh_br, see 肩部轉移的積分窗與同投手內來源), between pitchers per kg and partial on mass.
Variables: POI max_* summaries, paired with their FP counterpart where one exists.
  max_rotation_hip_shoulder_separation  vs rotation_hip_shoulder_separation_fp
  max_shoulder_horizontal_abduction     vs shoulder_horizontal_abduction_fp  (Horizontal Ab (+)/Adduction (-))
  max_shoulder_external_rotation        vs shoulder_external_rotation_fp
  max_torso_rotational_velo, max_pelvis_rotational_velo, max_cog_velo_x, max_shoulder_internal_rotational_velo,
  max_elbow_extension_velo, lead_knee_extension_angular_velo_max, max_rear_hip_flexion
Between (100 pitcher means): r with speed, r with transfer/kg, partial r with transfer | mass.
Within (410 pitches, mixed model, per within-SD): transfer (J) and speed.
Output: max_metrics_transfer_speed_outputs/max_metrics.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_shoulder_transfer_within_cues import DATA, mixed, window_transfers
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
OUT = HERE / "max_metrics_transfer_speed_outputs"
PAIRS = [("max_rotation_hip_shoulder_separation", "rotation_hip_shoulder_separation_fp"),
         ("max_shoulder_horizontal_abduction", "shoulder_horizontal_abduction_fp"),
         ("max_shoulder_external_rotation", "shoulder_external_rotation_fp"),
         ("max_torso_rotational_velo", None), ("max_pelvis_rotational_velo", None), ("max_cog_velo_x", None),
         ("max_shoulder_internal_rotational_velo", None), ("max_elbow_extension_velo", None),
         ("lead_knee_extension_angular_velo_max", None), ("max_rear_hip_flexion", None)]


def main():
    OUT.mkdir(exist_ok=True)
    cols = sorted({c for p in PAIRS for c in p if c})
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch"] + cols)
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg"])
    P = poi.merge(meta, on="session_pitch", validate="one_to_one").merge(window_transfers(), on="session_pitch",
                                                                         validate="one_to_one")
    P = P[P.tr_pkh_br.notna()].copy()
    P["tr_kg"] = P.tr_pkh_br / P.session_mass_kg
    A = P.groupby("session").mean(numeric_only=True)
    rows = []
    for mx, fp in PAIRS:
        for kind, x in [("max", mx), ("fp", fp)]:
            if x is None:
                continue
            t = mixed(P, "tr_pkh_br", x)
            s = mixed(P, "pitch_speed_mph", x)
            rows.append(dict(pair=mx, kind=kind, var=x, btw_r_speed=A[x].corr(A.pitch_speed_mph),
                             btw_r_tr_kg=A[x].corr(A.tr_kg), btw_partial_tr_mass=partial(A, x, "tr_pkh_br",
                                                                                     ["session_mass_kg"]),
                             win_r_tr=t["within_r"], win_tr_J_per_sd=t["per_sd"], win_tr_p=t["p"],
                             win_r_speed=s["within_r"], win_speed_mph_per_sd=s["per_sd"], win_speed_p=s["p"],
                             within_sd=s["x_within_sd"]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "max_metrics.csv", index=False)
    print(f"pitches {len(P)} pitchers {len(A)}")
    for r in R.itertuples():
        print(f"{r.kind:3s} {r.var:40s} btw spd {r.btw_r_speed:+.2f} tr/kg {r.btw_r_tr_kg:+.2f} tr|m "
              f"{r.btw_partial_tr_mass:+.2f} | win tr {r.win_r_tr:+.2f} ({r.win_tr_J_per_sd:+.1f} J p {r.win_tr_p:.3f}) "
              f"spd {r.win_r_speed:+.2f} ({r.win_speed_mph_per_sd:+.3f} mph p {r.win_speed_p:.3f})")


if __name__ == "__main__":
    main()
