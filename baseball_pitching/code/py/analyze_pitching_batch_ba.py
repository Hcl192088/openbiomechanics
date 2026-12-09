"""Run the five pre-registered BA gap-map questions (166–170)."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS
from analyze_pitching_batch_ao import prior
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load
import analyze_pitching_batch_av as batch

OUT = PY / "pitching_batch_ba_outputs"
ER = "glove_shoulder_external_rotation_fp"
AB = "glove_shoulder_abduction_fp"
IR = "max_shoulder_internal_rotational_velo"
TORSO = "max_torso_rotational_velo"


def confirm(poi, name, source, *predictors):
    fields = ["session", SPEED, *predictors]
    data = prior(f"pitching_batch_az_outputs/{source}_pitches.csv",
                 *fields, "within_included")
    assert data.index.equals(poi.index)
    assert data[["session", SPEED]].equals(poi[["session", SPEED]])
    batch.analyze(name, data, SPEED, *predictors, frozen=True)


def force_direction(poi):
    axes = [f"lead_force_{axis}" for axis in "xyz"]
    traces = groups("force_plate", FP, BR, *axes)
    assert len(traces) == 403 and set(traces) <= set(poi.index)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert set(mass.index) == set(poi.index) and mass[MASS].gt(0).all()
    rows = []
    for key, trace in traces.items():
        fp, br = trace[[FP, BR]].iloc[0]
        assert fp == poi.at[key, FP] and trace.time.is_monotonic_increasing
        assert trace.time.iat[0] <= fp < br <= trace.time.iat[-1]
        native = trace.loc[trace.time.between(fp, br)]
        force = native[axes].to_numpy()
        resultant = np.linalg.norm(force, axis=1)
        assert len(resultant) > 1 and np.isfinite(resultant).all()
        peak = resultant.argmax()
        magnitude = resultant[peak]
        assert magnitude > 0
        rows.append({ID: key, BR: br, "peak_time": native.time.iat[peak],
                     "peak_vertical_share": force[peak, 2] / magnitude,
                     "lead_peak_N_kg": magnitude / mass.at[key, MASS]})
    return poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, IR, TORSO, "arm_slot")
    poi = poi.set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert np.isfinite(poi.drop(columns="session")).all().all()
    if stage in ("first", "all"):
        confirm(poi, "q166_glove_external_rotation_confirm",
                "q164_plant_glove_external_rotation_speed", ER, AB)
        confirm(poi, "q167_glove_elbow_confirm", "q165_release_glove_elbow_speed",
                "br_glove_elbow_deg", "mer_glove_elbow_deg")
        batch.analyze("q168_force_vertical_share_speed", force_direction(poi), SPEED,
                      "peak_vertical_share", "lead_peak_N_kg")
    if stage in ("last", "all"):
        batch.analyze("q169_shoulder_internal_rotation_speed", poi, SPEED, IR, TORSO)
        tilt = samples(poi, "joint_angles", (BR,), ("torso_angle_y",), ("br_torso_tilt_deg",))
        assert np.isfinite(tilt).all().all()
        batch.analyze("q170_release_arm_slot_speed", poi.join(tilt), SPEED,
                      "arm_slot", "br_torso_tilt_deg")


if __name__ == "__main__":
    main()
