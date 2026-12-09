"""Execute the five fixed BD ball-speed questions (181–185)."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import MASS
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import PKH, prior, velocity
from analyze_pitching_batch_bc import EXTERNAL_ROTATION
from analyze_pitching_batch_t import BR, FP, ID, KNEE, MIR, PY, SPEED, groups, load, window

OUT = PY / "pitching_batch_bd_outputs"
GLOVE = ("glove_shoulder_horizontal_abduction_fp", "glove_shoulder_abduction_fp")
ROTATION = ("max_pelvis_rotational_velo", "max_torso_rotational_velo")
COM = "centerofmass_x"


def pkh_speed(poi):
    markers = groups("landmarks", PKH, COM)
    assert set(markers) == set(poi.index)
    rows = []
    for key, trace in markers.items():
        pkh, = trace[PKH].unique()
        times = trace.time.to_numpy()
        i, = event_frames(times, np.array([pkh]))
        has_neighbors = 0 < i < len(times) - 1
        vx = velocity(trace[COM].to_numpy(), times, i) if has_neighbors else np.nan
        rows.append({ID: key, PKH: pkh, "pkh_frame_time": times[i],
                     "pkh_has_neighbors": has_neighbors, "pkh_com_vx_m_s": vx})
    data = poi[["session", SPEED, FP]].join(pd.DataFrame(rows).set_index(ID))
    data["pkh_fp_ms"] = 1000 * (data[FP] - data[PKH])
    assert data.pkh_fp_ms.gt(0).all()
    batch.analyze("q182_pkh_com_speed", data, SPEED, "pkh_com_vx_m_s", "pkh_fp_ms")


def followthrough(poi):
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    signals = groups("energy_flow", BR, MIR, KNEE)
    assert set(signals) == set(mass.index) == set(poi.index)
    assert mass[MASS].gt(0).all()
    rows = []
    for key, trace in signals.items():
        br, = trace[BR].unique()
        mir, = trace[MIR].unique()
        times = trace.time.to_numpy()
        left = max(0, np.searchsorted(times, br, side="right") - 1)
        right = min(len(times) - 1, np.searchsorted(times, mir))
        missing = trace[KNEE].iloc[left:right + 1].isna().sum()
        assert times[0] - .00015 <= br < mir <= times[-1] + .00015
        work = np.nan
        if missing == 0:
            t, power = window(trace, br, mir, [KNEE])
            work = np.trapezoid(power[:, 0], t) / mass.at[key, MASS]
        rows.append({ID: key, BR: br, MIR: mir, "br_mir_ms": 1000 * (mir - br),
                     "lead_knee_net_J_kg": work, "missing_power_frames": missing})
    data = poi[["session", SPEED]].join(mass).join(pd.DataFrame(rows).set_index(ID))
    batch.analyze("q184_followthrough_knee_speed", data, SPEED, "lead_knee_net_J_kg", "br_mir_ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    fields = [SPEED, FP, *EXTERNAL_ROTATION, *GLOVE, *ROTATION]
    poi = load("poi/poi_metrics.csv", "session", *fields).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert np.isfinite(poi[fields]).all().all()
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)

    if stage != "last":
        rotation_fields = ["session", SPEED, *EXTERNAL_ROTATION]
        data = prior("pitching_batch_bc_outputs/q180_max_external_rotation_speed_pitches.csv",
                     *rotation_fields, "within_included")
        pd.testing.assert_frame_equal(data[rotation_fields], poi[rotation_fields], check_exact=False)
        assert data.within_included.all()
        batch.analyze("q181_max_external_rotation_confirm", data, SPEED, *EXTERNAL_ROTATION,
                      frozen=True)
        pkh_speed(poi)

        prefix = "pitching_batch_aw_outputs/q147_glove_abduction_speed"
        glove_fields = ["session", SPEED, *GLOVE]
        data = prior(f"{prefix}_pitches.csv", *glove_fields, "within_included")
        pd.testing.assert_frame_equal(data[glove_fields], poi[glove_fields], check_exact=False)
        assert data.within_included.all()
        summary = pd.read_csv(PY / f"{prefix}_summary.csv")
        batch.save("q183_fp_glove_horizontal_abduction_speed", data, summary, GLOVE[0])

    if stage != "first":
        followthrough(poi)
        batch.analyze("q185_pelvis_peak_rotation_speed",
                      poi[["session", SPEED, *ROTATION]].copy(), SPEED, *ROTATION)


if __name__ == "__main__":
    main()

