"""Run the five fixed BE ball-speed analyses (186–190)."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import PKH, model, prior, velocity
from analyze_pitching_batch_bc import work_model
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load

OUT = PY / "pitching_batch_be_outputs"
COM = ("pkh_com_vx_m_s", "pkh_fp_ms")
GLOVE = ("glove_shoulder_abduction_mer", "glove_shoulder_abduction_fp")
KNEE = "lead_knee_angle_x"
HIP = "rear_hip_energy_generated"
WRIST = ("wrist_jc_z", "wrist_jc_x")


def confirm(poi):
    data = prior("pitching_batch_bd_outputs/q182_pkh_com_speed_pitches.csv",
                 "session", SPEED, FP, PKH, *COM, "within_included")
    pd.testing.assert_frame_equal(data[["session", SPEED, FP]],
                                  poi[["session", SPEED, FP]], check_exact=False)
    fields = ["session", SPEED, *COM]
    complete = data[fields].dropna()
    roster = np.sort(complete.session.unique())
    assert len(complete) == 410 and len(roster) == 100
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    metric = model(SPEED, *COM)
    results = [estimates(complete, mode, metric) for mode in ("between", "within")]
    data["split"] = pd.Series(index=data.index, dtype="string")
    for label, half in zip(("first", "check"), halves):
        selected = complete.loc[complete.session.isin(half)]
        data.loc[selected.index, "split"] = label
        results.append(estimates(selected, "between", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(COM[0])].set_index("mode")
    summary["confirmation_passed"] = (
        primary.loc[["first", "check"], "estimate"].gt(0).all()
        and primary.at["check", "low"] > 0
    )
    batch.save("q186_pkh_com_speed_confirm", data, summary, COM[0])


def knee_speed(poi):
    signals = groups("joint_angles", FP, KNEE)
    assert set(signals) == set(poi.index)
    rows = []
    for key, trace in signals.items():
        fp, = trace[FP].unique()
        i, = event_frames(trace.time.to_numpy(), [fp])
        rows.append({ID: key, FP: fp, "fp_frame_time": trace.time.iat[i],
                     KNEE: trace[KNEE].iat[i]})
    data = poi[["session", SPEED, "stride_length"]].join(pd.DataFrame(rows).set_index(ID))
    np.testing.assert_allclose(data[FP], poi[FP], atol=.00015, rtol=0)
    assert np.isfinite(data[KNEE]).all()
    data["stride_pct_height"] = 100 * data.stride_length
    batch.analyze("q187_fp_knee_speed", data, SPEED, KNEE, "stride_pct_height")


def wrist_speed(poi):
    signals = groups("landmarks", BR, *WRIST)
    assert set(signals) == set(poi.index)
    rows = []
    for key, trace in signals.items():
        br, = trace[BR].unique()
        time = trace.time.to_numpy()
        i, = event_frames(time, [br])
        neighbors = 0 < i < len(time) - 1
        speeds = [velocity(trace[c].to_numpy(), time, i) if neighbors else np.nan
                  for c in WRIST]
        rows.append({ID: key, BR: br, "br_frame_time": time[i], "has_neighbors": neighbors,
                     "br_wrist_z_m_s": speeds[0], "br_wrist_x_m_s": speeds[1]})
    data = poi[["session", SPEED]].join(pd.DataFrame(rows).set_index(ID))
    batch.analyze("q189_br_wrist_vertical_speed", data, SPEED,
                  "br_wrist_z_m_s", "br_wrist_x_m_s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    fields = [SPEED, FP, "stride_length", *GLOVE]
    poi = load("poi/poi_metrics.csv", "session", *fields).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert np.isfinite(poi[fields]).all().all()
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if stage != "last":
        confirm(poi)
        knee_speed(poi)
        batch.analyze("q188_mer_glove_abduction_speed",
                      poi[["session", SPEED, *GLOVE]].copy(), SPEED, *GLOVE)
    if stage != "first":
        wrist_speed(poi)
        mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
        signals = groups("energy_flow", PKH, FP, HIP)
        assert set(signals) == set(mass.index) == set(poi.index)
        assert mass[MASS].gt(0).all()
        work_model("q190_stride_rear_hip_generation_speed", poi.join(mass), signals,
                   PKH, FP, HIP, 1, "rear_hip_generation_J_kg")


if __name__ == "__main__":
    main()

