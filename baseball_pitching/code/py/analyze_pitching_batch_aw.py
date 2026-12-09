"""AW: five pre-stated speed-relevant models."""
import argparse

import numpy as np

from analyze_pitching_batch_ae import MASS
from analyze_pitching_batch_ao import prior
from analyze_pitching_batch_ar import PKH, samples
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, load
import analyze_pitching_batch_av as av

OUT = PY / "pitching_batch_aw_outputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    av.OUT = OUT
    poi = load(
        "poi/poi_metrics.csv", "session", FP, SPEED, "stride_angle",
        "stride_length", "lead_grf_mag_max", "glove_shoulder_abduction_fp",
        "glove_shoulder_horizontal_abduction_fp", "max_torso_rotational_velo",
    ).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100

    if stage in ("first", "all"):
        mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
        assert set(mass.index) == set(poi.index) and mass[MASS].gt(0).all()
        force = poi[["session", "stride_angle", "stride_length", "lead_grf_mag_max"]].join(mass)
        force["lead_peak_N_kg"] = force.lead_grf_mag_max / force[MASS]
        assert force.lead_peak_N_kg.notna().sum() == 403
        av.analyze("q146_stride_angle_force", force, "lead_peak_N_kg", "stride_angle",
                   "stride_length")

        glove = ["glove_shoulder_abduction_fp", "glove_shoulder_horizontal_abduction_fp"]
        av.analyze("q147_glove_abduction_speed", poi[["session", SPEED, *glove]].copy(),
                   SPEED, *glove)

        knee = samples(poi, "joint_angles", (PKH,), ("rear_knee_angle_x",),
                       ("pkh_rear_knee_deg",))
        knee = poi[["session", SPEED, FP]].join(knee)
        knee["pkh_fp_ms"] = 1000 * (knee[FP] - knee[PKH])
        assert knee.pkh_fp_ms.gt(0).all()
        av.analyze("q148_rear_knee_speed", knee, SPEED, "pkh_rear_knee_deg", "pkh_fp_ms")

    if stage in ("last", "all"):
        flex = samples(poi, "joint_velos", (BR,), ("torso_velo_x",), ("br_torso_x_deg_s",))
        flex["br_flexion_deg_s"] = -flex.br_torso_x_deg_s
        peak = "max_torso_rotational_velo"
        av.analyze("q149_release_flexion_speed", poi[["session", SPEED, peak]].join(flex),
                   SPEED, "br_flexion_deg_s", peak)

        position, speed = "br_relative_y_m", "br_wrist_x_m_s"
        wrist = prior("pitching_batch_av_outputs/q144_elbow_wrist_speed_pitches.csv",
                      "session", BR, position, speed)
        assert set(wrist.index) == set(poi.index)
        np.testing.assert_array_equal(wrist.session, poi.session.reindex(wrist.index))
        av.analyze("q150_release_lateral_speed", wrist.join(poi[[SPEED]]),
                   SPEED, position, speed)


if __name__ == "__main__":
    main()
