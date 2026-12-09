"""Test the five models registered in the AX gap map."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, prior, velocity
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, groups, load
import analyze_pitching_batch_av as batch

OUT = PY / "pitching_batch_ay_outputs"
MIR = "MIR_time"


def confirm(poi):
    primary = "fp_mer_ms"
    predictors = (primary, "pkh_mer_ms")
    fields = ["session", SPEED, *predictors]
    data = prior("pitching_batch_ax_outputs/q155_cocking_duration_speed_pitches.csv",
                 *fields, "within_included")
    assert data.index.equals(poi.index)
    assert data[["session", SPEED]].equals(poi[["session", SPEED]])
    frozen = data.loc[data.within_included, fields]
    assert np.isfinite(frozen[fields[1:]]).all().all()
    assert frozen.session.value_counts().ge(2).all()
    halves = np.array_split(np.random.default_rng(0).permutation(
        np.sort(frozen.session.unique())), 2)
    data["split"] = pd.Series(index=data.index, dtype="string")
    rows = []
    for label, half in zip(("first", "check"), halves):
        sample = frozen.loc[frozen.session.isin(half)]
        data.loc[sample.index, "split"] = label
        rows.append(estimates(sample, "within", model(SPEED, *predictors)).assign(mode=label))
    summary = pd.concat(rows, ignore_index=True)
    effect = summary.loc[summary.term.eq(primary)].set_index("mode")
    summary["confirmation_passed"] = effect.estimate.lt(0).all() and effect.at["check", "high"] < 0
    batch.save("q156_cocking_duration_confirm", data, summary, primary)


def lateral_com(poi):
    columns = ["centerofmass_x", "centerofmass_y"]
    traces = groups("landmarks", *columns)
    assert set(traces) == set(poi.index)
    rows = []
    for key, trace in traces.items():
        time = trace.time.to_numpy()
        fp, = event_frames(time, [poi.at[key, FP]])
        vx, vy = velocity(trace[columns].to_numpy(), time, fp)
        sign = {"R": 1, "L": -1}[poi.at[key, "p_throws"]]
        rows.append({ID: key, "fp_sample_time": time[fp], "fp_com_x_m_s": vx,
                     "fp_com_glove_m_s": sign * vy})
    data = poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))
    batch.analyze("q157_plant_lateral_com_speed", data, SPEED,
                  "fp_com_glove_m_s", "fp_com_x_m_s")


def force_peak(poi):
    columns = [f"lead_force_{axis}" for axis in "xyz"]
    traces = groups("force_plate", FP, BR, *columns)
    assert len(traces) == 403 and set(traces) <= set(poi.index)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert set(mass.index) == set(poi.index) and mass[MASS].gt(0).all()
    rows = []
    for key, trace in traces.items():
        fp, br = trace[[FP, BR]].iloc[0]
        assert fp == poi.at[key, FP] and trace.time.is_monotonic_increasing
        assert trace.time.iat[0] <= fp < br <= trace.time.iat[-1]
        native = trace.loc[trace.time.between(fp, br)]
        resultant = np.linalg.norm(native[columns].to_numpy(), axis=1)
        assert np.isfinite(resultant).all() and len(resultant) > 1
        peak = resultant.argmax()
        peak_time = native.time.iat[peak]
        rows.append({ID: key, BR: br, "peak_time": peak_time,
                     "fp_force_peak_ms": (peak_time - fp) * 1000,
                     "lead_peak_N_kg": resultant[peak] / mass.at[key, MASS],
                     "native_frames": len(native)})
    data = poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))
    batch.analyze("q159_plant_force_peak_time_speed", data, SPEED,
                  "fp_force_peak_ms", "lead_peak_N_kg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    rotation = "max_torso_rotational_velo"
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, "p_throws", rotation)
    poi = poi.set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    if stage in ("first", "all"):
        confirm(poi)
        lateral_com(poi)
        angle = "torso_angle_y"
        tilt = samples(poi, "joint_angles", (FP, MER), (angle, angle),
                       ("fp_torso_tilt_deg", "mer_torso_tilt_deg"))
        batch.analyze("q158_mer_torso_lateral_tilt_speed", poi.join(tilt.drop(columns=FP)),
                      SPEED, "mer_torso_tilt_deg", "fp_torso_tilt_deg", rotation)
    if stage in ("last", "all"):
        force_peak(poi)
        angle = "shoulder_angle_z"
        events = samples(poi, "joint_angles", (BR, MIR), (angle, angle),
                         ("br_shoulder_er_deg", "mir_shoulder_er_deg"))
        follow = poi.join(events[[BR, MIR, "br_shoulder_er_deg"]])
        follow["br_mir_ms"] = 1000 * (follow[MIR] - follow[BR])
        assert follow.br_mir_ms.gt(0).all()
        batch.analyze("q160_followthrough_duration_speed", follow, SPEED,
                      "br_mir_ms", "br_shoulder_er_deg")


if __name__ == "__main__":
    main()
