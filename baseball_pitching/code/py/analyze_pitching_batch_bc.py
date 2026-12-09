"""Run the five preregistered BC ball-speed models (176–180)."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ao import PKH, model, prior
import analyze_pitching_batch_av as batch
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load, positive, window

OUT = PY / "pitching_batch_bc_outputs"
STRIDE = ("stride_angle", "stride_length")
PRONATION = ("elbow_pronation_fp", "elbow_flexion_fp")
EXTERNAL_ROTATION = ("max_shoulder_external_rotation", "shoulder_external_rotation_fp")
HIP = "lead_hip_energy_generated"
KNEE = "rear_knee_energy_generated"


def confirm(poi):
    data = prior("pitching_batch_bb_outputs/q171_stride_angle_speed_pitches.csv",
                 "session", SPEED, *STRIDE)
    fields = ["session", SPEED, *STRIDE]
    pd.testing.assert_frame_equal(data, poi[fields], check_exact=False)
    roster = np.sort(data.session.unique())
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    results = [estimates(data, mode, model(SPEED, *STRIDE)) for mode in ("between", "within")]
    data["split"] = pd.Series(index=data.index, dtype="string")
    for label, half in zip(("first", "check"), halves):
        mask = data.session.isin(half)
        data.loc[mask, "split"] = label
        results.append(estimates(data.loc[mask, fields], "between", model(SPEED, *STRIDE))
                       .assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(STRIDE[0])].set_index("mode")
    summary["confirmation_passed"] = (
        primary.loc[["first", "check"], "estimate"].lt(0).all()
        and primary.at["check", "high"] < 0
    )
    batch.save("q176_stride_angle_confirm", data, summary, STRIDE[0])


def work_model(name, poi, signals, start, end, power, sign, predictor):
    rows = []
    duration = f"{start}_to_{end}_ms"
    for key, trace in signals.items():
        events = trace[[start, end]].drop_duplicates()
        assert len(events) == 1
        lo, hi = events.iloc[0]
        t = trace.time.to_numpy()
        left = max(0, np.searchsorted(t, lo, side="right") - 1)
        right = min(len(t) - 1, np.searchsorted(t, hi))
        values = trace[power].iloc[left:right + 1]
        work = np.nan
        missing = int(values.isna().sum())
        if missing == 0:
            times, p = window(trace, lo, hi, [power])
            work = positive(times, sign * p[:, 0]) / poi.at[key, MASS]
        rows.append({ID: key, start: lo, end: hi, duration: 1000 * (hi - lo),
                     predictor: work, "missing_power_frames": missing})
    data = poi[["session", SPEED, MASS]].join(pd.DataFrame(rows).set_index(ID))
    assert data[duration].gt(0).all()
    fp = data[start if start == FP else end]
    np.testing.assert_allclose(fp, poi[FP], atol=.00015, rtol=0)
    batch.analyze(name, data, SPEED, predictor, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    fields = [SPEED, FP, *STRIDE, *PRONATION, *EXTERNAL_ROTATION]
    poi = load("poi/poi_metrics.csv", "session", *fields).set_index(ID, verify_integrity=True)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert set(poi.index) == set(mass.index) and mass[MASS].gt(0).all()
    assert np.isfinite(poi[fields]).all().all()
    poi = poi.join(mass)
    signals = groups("energy_flow", PKH, FP, BR, HIP, KNEE)
    assert set(signals) == set(poi.index)
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if stage != "last":
        confirm(poi)
        work_model("q177_lead_hip_absorption_speed", poi, signals, FP, BR, HIP, -1,
                   "lead_hip_absorption_J_kg")
        batch.analyze("q178_fp_pronation_speed", poi[["session", SPEED, *PRONATION]].copy(),
                      SPEED, *PRONATION)
    if stage != "first":
        work_model("q179_rear_knee_generation_speed", poi, signals, PKH, FP, KNEE, 1,
                   "rear_knee_generation_J_kg")
        batch.analyze("q180_max_external_rotation_speed",
                      poi[["session", SPEED, *EXTERNAL_ROTATION]].copy(),
                      SPEED, *EXTERNAL_ROTATION)


if __name__ == "__main__":
    main()
