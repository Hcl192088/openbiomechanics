"""BG: two frozen pitcher splits and three fixed ball-speed models."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ao import model, prior
from analyze_pitching_batch_ar import PKH, integrals, samples
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load

OUT = PY / "pitching_batch_bg_outputs"
DURATION = "pkh_fp_ms"
GLOVE = "glove_elbow_energy_generated"
TILT = ("pelvis_anterior_tilt_fp", "torso_anterior_tilt_fp")
HIP = ("lead_hip_transfer_J_kg", "fp_poi_time_to_BR_time_ms")


def confirm(name, source, poi, predictors, counts):
    fields = ["session", SPEED, *predictors]
    data = prior(f"pitching_batch_bf_outputs/{source}_pitches.csv", *fields, "within_included")
    pd.testing.assert_frame_equal(data[["session", SPEED]], poi[["session", SPEED]])
    data["between_included"] = data[fields].notna().all(axis=1)
    complete = data.loc[data.between_included, fields]
    within = data.between_included & data.session.map(complete.session.value_counts()).ge(2)
    pd.testing.assert_series_equal(data.within_included, within, check_names=False)
    roster = np.sort(complete.session.unique())
    assert (len(complete), len(roster), int(within.sum())) == counts
    assert np.isfinite(complete[[SPEED, *predictors]]).all().all()
    metric = model(SPEED, *predictors)
    results = [estimates(complete, mode, metric) for mode in ("between", "within")]
    data["split"] = pd.Series(index=data.index, dtype="string")
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    for label, half in zip(("first", "check"), halves):
        selected = complete.loc[complete.session.isin(half)]
        data.loc[selected.index, "split"] = label
        results.append(estimates(selected, "between", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
    summary["confirmation_passed"] = (
        primary.loc[["first", "check"], "estimate"].gt(0).all()
        and primary.at["check", "low"] > 0
    )
    batch.save(name, data, summary, predictors[0])


def stride(data):
    data[DURATION] = 1000 * (data[FP] - data[PKH])
    assert data[DURATION].gt(0).all()
    return data


def knee(poi):
    data = poi.join(samples(poi, "joint_angles", (PKH,), ("rear_knee_angle_x",),
                            ("pkh_rear_knee_deg",)))
    assert np.isfinite(data.pkh_rear_knee_deg).all()
    batch.analyze("q198_pkh_rear_knee_speed", stride(data), SPEED, "pkh_rear_knee_deg", DURATION)


def glove(poi):
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    events = groups("energy_flow", PKH, FP)
    assert set(mass.index) == set(events) == set(poi.index)
    assert mass[MASS].gt(0).all()
    pkh = pd.Series({key: trace[PKH].iat[0] for key, trace in events.items()}, name=PKH)
    data = stride(poi.join(mass).join(pkh))
    predictor = "glove_elbow_net_J_kg"
    data = integrals(data, "energy_flow", GLOVE, PKH, FP, predictor)
    assert data.index[data[predictor].isna()].tolist() == ["1371_2"]
    assert data.at["1371_2", "exclusion_reason"] == "missing power in window"
    batch.analyze("q199_stride_glove_elbow_work_speed", data, SPEED, predictor, DURATION)


def release(poi):
    angles = samples(poi, "joint_angles", (BR, BR), ("elbow_angle_z", "elbow_angle_x"),
                     ("br_pronation_deg", "br_elbow_flexion_deg"))
    assert np.isfinite(angles).all().all()
    batch.analyze("q200_br_pronation_speed", poi.join(angles), SPEED,
                  "br_pronation_deg", "br_elbow_flexion_deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if stage != "last":
        confirm("q196_fp_pelvis_tilt_speed_confirm", "q193_fp_pelvis_tilt_speed",
                poi, TILT, (411, 100, 411))
        confirm("q197_fp_br_lead_hip_transfer_speed_confirm", "q194_fp_br_lead_hip_transfer_speed",
                poi, HIP, (403, 100, 402))
        knee(poi)
    if stage != "first":
        glove(poi)
        release(poi)


if __name__ == "__main__":
    main()
