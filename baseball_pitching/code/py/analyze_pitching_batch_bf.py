"""BF: five fixed ball-speed models registered in the gap map after BE."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ao import PKH, model, prior
from analyze_pitching_batch_t import BR, FP, ID, PY, SPEED, groups, load, signed, window

OUT = PY / "pitching_batch_bf_outputs"
WRIST = ("br_wrist_z_m_s", "br_wrist_x_m_s")
TILT = ("pelvis_anterior_tilt_fp", "torso_anterior_tilt_fp")
ARM = ("max_elbow_extension_velo", "max_shoulder_internal_rotational_velo")
HIP = {
    side: tuple(f"{side}_hip_energy_transfer_{part}" for part in ("stp", "jfp"))
    for side in ("rear", "lead")
}


def confirm(poi):
    data = prior("pitching_batch_be_outputs/q189_br_wrist_vertical_speed_pitches.csv",
                 "session", SPEED, BR, *WRIST, "within_included")
    pd.testing.assert_frame_equal(data[["session", SPEED]], poi[["session", SPEED]])
    fields = ["session", SPEED, *WRIST]
    frozen = data.loc[data.within_included, fields]
    roster = np.sort(frozen.session.unique())
    assert len(frozen) == 411 and len(roster) == 100
    assert np.isfinite(frozen[[SPEED, *WRIST]]).all().all()
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    metric = model(SPEED, *WRIST)
    results = [estimates(frozen, mode, metric) for mode in ("between", "within")]
    data["split"] = pd.Series(index=data.index, dtype="string")
    for label, half in zip(("first", "check"), halves):
        selected = frozen.loc[frozen.session.isin(half)]
        data.loc[selected.index, "split"] = label
        results.append(estimates(selected, "within", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(WRIST[0])].set_index("mode")
    summary["confirmation_passed"] = (
        primary.loc[["first", "check"], "estimate"].lt(0).all()
        and primary.at["check", "high"] < 0
    )
    batch.save("q191_br_wrist_vertical_speed_confirm", data, summary, WRIST[0])


def hip_transfer(name, poi, side, start, end):
    power = HIP[side]
    signals = groups("energy_flow", start, end, *power)
    assert set(signals) == set(poi.index)
    rows = []
    duration = f"{start}_to_{end}_ms"
    predictor = f"{side}_hip_transfer_J_kg"
    for key, trace in signals.items():
        events = trace[[start, end]].drop_duplicates()
        assert len(events) == 1
        lo, hi = events.iloc[0]
        t = trace.time.to_numpy()
        assert t[0] - .00015 <= lo < hi <= t[-1] + .00015
        left = max(0, np.searchsorted(t, lo, side="right") - 1)
        right = np.searchsorted(t, hi)
        missing = int(trace[list(power)].iloc[left:right + 1].isna().any(axis=1).sum())
        transfer = np.nan
        if missing == 0:
            times, values = window(trace, lo, hi, power)
            transfer = signed(times, values.sum(axis=1)) / poi.at[key, MASS]
        rows.append({ID: key, start: lo, end: hi, duration: 1000 * (hi - lo),
                     predictor: transfer, "missing_power_frames": missing})
    data = poi[["session", SPEED, MASS]].join(pd.DataFrame(rows).set_index(ID))
    np.testing.assert_allclose(data[FP], poi[FP], atol=.00015, rtol=0)
    batch.analyze(name, data, SPEED, predictor, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    fields = (SPEED, FP, *TILT, *ARM)
    poi = load("poi/poi_metrics.csv", "session", *fields).set_index(ID, verify_integrity=True)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert set(mass.index) == set(poi.index) and mass[MASS].gt(0).all()
    assert np.isfinite(poi[list(fields)]).all().all()
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if stage != "last":
        confirm(poi)
        hip_transfer("q192_stride_rear_hip_transfer_speed", poi.join(mass), "rear", PKH, FP)
        batch.analyze("q193_fp_pelvis_tilt_speed", poi[["session", SPEED, *TILT]].copy(),
                      SPEED, *TILT)
    if stage != "first":
        hip_transfer("q194_fp_br_lead_hip_transfer_speed", poi.join(mass), "lead", FP, BR)
        batch.analyze("q195_peak_elbow_extension_speed", poi[["session", SPEED, *ARM]].copy(),
                      SPEED, *ARM)


if __name__ == "__main__":
    main()
