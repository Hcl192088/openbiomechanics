"""Run the five fixed BB gap-map models (171–175)."""
import argparse

import numpy as np

from analyze_pitching_batch_ar import samples
import analyze_pitching_batch_av as batch
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load

OUT = PY / "pitching_batch_bb_outputs"
POI_MODELS = (
    ("q171_stride_angle_speed", "stride_angle", "stride_length"),
    ("q172_fp_pelvis_lateral_tilt_speed", "pelvis_lateral_tilt_fp", "pelvis_anterior_tilt_fp"),
    ("q173_pelvis_torso_peak_gap_speed", "timing_peak_torso_to_peak_pelvis_rot_velo",
     "max_torso_rotational_velo"),
    ("q174_mer_torso_flexion_speed", "torso_anterior_tilt_mer", "torso_anterior_tilt_fp"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    fields = [field for _, *terms in POI_MODELS for field in terms]
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, *fields).set_index(
        ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert np.isfinite(poi[[SPEED, FP, *fields]]).all().all()
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)

    models = POI_MODELS[:3] if stage == "first" else POI_MODELS[3:] if stage == "last" else POI_MODELS
    for name, predictor, control in models:
        batch.analyze(name, poi[["session", SPEED, predictor, control]].copy(),
                      SPEED, predictor, control)

    if stage != "first":
        angles = samples(poi, "joint_angles", (BR, MER), ("elbow_angle_x",) * 2,
                         ("br_elbow_flexion_deg", "mer_elbow_flexion_deg"))
        assert np.isfinite(angles).all().all()
        assert angles[MER].gt(poi[FP]).all() and angles[BR].gt(angles[MER]).all()
        batch.analyze("q175_br_elbow_flexion_speed", poi[["session", SPEED, FP]].join(angles),
                      SPEED, "br_elbow_flexion_deg", "mer_elbow_flexion_deg")


if __name__ == "__main__":
    main()
