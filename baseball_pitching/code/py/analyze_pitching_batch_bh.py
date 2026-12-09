"""BH: one frozen pitcher split and four fixed ball-speed models."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_bg import DURATION, confirm, stride
from analyze_pitching_batch_ar import PKH, event_frames, samples
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load

OUT = PY / "pitching_batch_bh_outputs"


def snapshot(poi, name, source, event, columns):
    fields = tuple(columns)
    values = samples(poi, source, (event,) * len(fields), fields, tuple(columns.values()))
    data = poi.join(values.drop(columns=FP) if event == FP else values)
    assert np.isfinite(data[list(columns.values())]).all().all()
    batch.analyze(name, data, SPEED, *columns.values())


def descent(poi):
    signals = groups("landmarks", PKH, "centerofmass_z")
    assert set(signals) == set(poi.index)
    rows = []
    for key, trace in signals.items():
        event = trace[PKH].iat[0]
        times = trace.time.to_numpy()
        index, = event_frames(times, (event,))
        if index in (0, len(times) - 1):
            rows.append((key, event, np.nan, "missing adjacent native frame"))
            continue
        dt = times[index + 1] - times[index - 1]
        assert abs(dt - 2 / 360) < 0.00015
        z = trace.centerofmass_z
        down = (z.iat[index - 1] - z.iat[index + 1]) / dt
        rows.append((key, event, down, ""))
    columns = [ID, PKH, "pkh_com_down_m_s", "exclusion_reason"]
    values = pd.DataFrame(rows, columns=columns).set_index(ID, verify_integrity=True)
    assert values.index[values.pkh_com_down_m_s.isna()].tolist() == ["1371_2"]
    batch.analyze("q203_pkh_com_down_speed", stride(poi.join(values)), SPEED,
                  "pkh_com_down_m_s", DURATION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    peak = "max_torso_rotational_velo"
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, peak).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert np.isfinite(poi[[SPEED, FP, peak]]).all().all()
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if stage != "last":
        confirm("q201_stride_glove_elbow_work_speed_confirm",
                "../pitching_batch_bg_outputs/q199_stride_glove_elbow_work_speed",
                poi, ("glove_elbow_net_J_kg", DURATION), (410, 100, 409))
        snapshot(poi, "q202_fp_lead_ankle_speed", "joint_angles", FP,
                 {"lead_ankle_angle_x": "fp_lead_ankle_deg", "lead_knee_angle_x": "fp_lead_knee_deg"})
        descent(poi)
    if stage != "first":
        values = samples(poi, "joint_velos", (BR,), ("torso_velo_z",), ("br_torso_rot_deg_s",))
        assert np.isfinite(values.br_torso_rot_deg_s).all()
        batch.analyze("q204_br_torso_rotation_speed", poi.join(values), SPEED, "br_torso_rot_deg_s", peak)
        snapshot(poi, "q205_br_shoulder_horizontal_abduction_speed", "joint_angles", BR,
                 {"shoulder_angle_x": "br_shoulder_horizontal_abduction_deg",
                  "shoulder_angle_y": "br_shoulder_abduction_deg"})


if __name__ == "__main__":
    main()
