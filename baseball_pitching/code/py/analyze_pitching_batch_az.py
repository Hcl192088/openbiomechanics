"""Run the five fixed AZ gap-map questions (161–165)."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model, prior
from analyze_pitching_batch_ar import PKH, samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load
import analyze_pitching_batch_av as batch

OUT = PY / "pitching_batch_az_outputs"
GLOVE_ER = "glove_shoulder_external_rotation_fp"
GLOVE_AB = "glove_shoulder_abduction_fp"


def confirm(poi, name, source, direction, *predictors):
    fields = ["session", SPEED, *predictors]
    data = prior(f"pitching_batch_ay_outputs/{source}_pitches.csv",
                 *fields, "within_included")
    assert data.index.equals(poi.index)
    assert data[["session", SPEED]].equals(poi[["session", SPEED]])
    frozen = data.loc[data.within_included, fields]
    assert np.isfinite(frozen[fields[1:]]).all().all()
    assert frozen.session.value_counts().ge(2).all()
    halves = np.array_split(np.random.default_rng(0).permutation(
        np.sort(frozen.session.unique())), 2)
    data["split"] = pd.Series(index=data.index, dtype="string")
    metric = model(SPEED, *predictors)
    rows = []
    for label, half in zip(("first", "check"), halves):
        sample = frozen.loc[frozen.session.isin(half)]
        data.loc[sample.index, "split"] = label
        rows.append(estimates(sample, "within", metric).assign(mode=label))
    summary = pd.concat(rows, ignore_index=True)
    effect = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
    bound = "low" if direction > 0 else "high"
    summary["confirmation_passed"] = (
        (direction * effect.estimate).gt(0).all()
        and direction * effect.at["check", bound] > 0
    )
    batch.save(name, data, summary, predictors[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    if stage in ("first", "all"):
        confirm(poi, "q161_mer_torso_tilt_confirm", "q158_mer_torso_lateral_tilt_speed", 1,
                "mer_torso_tilt_deg", "fp_torso_tilt_deg", "max_torso_rotational_velo")
        confirm(poi, "q162_followthrough_duration_confirm", "q160_followthrough_duration_speed", -1,
                "br_mir_ms", "br_shoulder_er_deg")
        hip = samples(poi, "joint_angles", (PKH,), ("rear_hip_angle_x",), ("pkh_rear_hip_deg",))
        hip = poi.join(hip)
        hip["pkh_fp_ms"] = 1000 * (hip[FP] - hip[PKH])
        assert hip.pkh_fp_ms.gt(0).all() and np.isfinite(hip.pkh_rear_hip_deg).all()
        batch.analyze("q163_lift_rear_hip_speed", hip, SPEED, "pkh_rear_hip_deg", "pkh_fp_ms")
    if stage in ("last", "all"):
        glove = load("poi/poi_metrics.csv", GLOVE_ER, GLOVE_AB).set_index(ID, verify_integrity=True)
        assert glove.index.equals(poi.index) and np.isfinite(glove).all().all()
        batch.analyze("q164_plant_glove_external_rotation_speed", poi.join(glove),
                      SPEED, GLOVE_ER, GLOVE_AB)
        angle = "glove_elbow_angle_x"
        elbow = samples(poi, "joint_angles", (MER, BR), (angle, angle),
                        ("mer_glove_elbow_deg", "br_glove_elbow_deg"))
        assert elbow[BR].gt(elbow[MER]).all() and np.isfinite(elbow).all().all()
        batch.analyze("q165_release_glove_elbow_speed", poi.join(elbow),
                      SPEED, "br_glove_elbow_deg", "mer_glove_elbow_deg")


if __name__ == "__main__":
    main()
