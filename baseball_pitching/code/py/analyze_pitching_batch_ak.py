"""Five fixed comparisons registered in the AJ gap-map handoff."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS
from analyze_pitching_batch_ag import correlation
from analyze_pitching_batch_ah import event_frames, prior
from analyze_pitching_batch_ai import MODES, OUT as AI, PKH, central
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SHOULDER, groups, load, window

OUT = PY / "pitching_batch_ak_outputs"


def save(name, data, summary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in summary.itertuples():
        half = getattr(row, "half", "")
        print(f"{name} {half} {row.mode}: {row.estimate:+.3f} "
              f"[{row.low:+.3f}, {row.high:+.3f}] {row.pitches}/{row.pitchers}", flush=True)


def confirm(poi):
    data = prior(AI, "q84_vertical_support")
    pd.testing.assert_series_equal(data.session.sort_index(), poi.session.sort_index())
    sample = data.loc[data.included]
    x, y = "lead_vertical_Ns_kg", "com_vz_change_m_s"
    assert len(sample) == 403 and np.isfinite(sample[[x, y]]).all().all()
    first, check = np.array_split(np.random.default_rng(0).permutation(
        sorted(sample.session.unique())), 2)
    half = data.session.map({**dict.fromkeys(first, "first"), **dict.fromkeys(check, "check")})
    counts = sample.session.value_counts()
    summary = pd.concat([
        correlation(sample.loc[half.eq(label)], x, y, mode).assign(half=label)
        for label in ("first", "check") for mode in MODES])
    within = summary.query("mode == 'within'").set_index("half")
    passed = within.estimate.gt(0).all() and within.at["check", "low"] > 0
    save("q91_vertical_confirm", data.assign(
        half=half, within_included=data.included & data.session.isin(counts[counts >= 2].index)),
        summary.assign(passes_within_rule=passed))
    print(f"q91 confirmation passed: {passed}", flush=True)


def relation(name, data, x, y):
    included = data[[x, y]].notna().all(axis=1)
    sample = data.loc[included]
    assert np.isfinite(sample[[x, y]]).all().all()
    save(name, data.assign(included=included), pd.concat([
        correlation(sample, x, y, mode) for mode in MODES]))


def net_work(pitch, energy, start, end, column):
    times, values = window(energy, start, end, [column])
    return np.trapezoid(values[:, 0], times) / pitch[MASS]


def first_stage(poi):
    confirm(poi)
    angles = groups("joint_angles", BR, MER, "shoulder_angle_z", "torso_angle_x")
    energy = groups("energy_flow", BR, MER, SHOULDER, "lead_hip_energy_generated")
    assert set(angles) == set(energy) == set(poi.index)
    force_sample = prior(AI, "q84_vertical_support").included
    assert set(force_sample.index) == set(poi.index)
    shoulder_rows, hip_rows = [], []
    for key, pitch in poi.iterrows():
        a, e = angles[key], energy[key]
        fp = pitch[FP]
        br, mer = a[[BR, MER]].iloc[0]
        np.testing.assert_allclose(e[[BR, MER]].iloc[0], [br, mer], atol=.00015, rtol=0)
        assert fp < mer < br
        f, b = event_frames(a.time.to_numpy(), [fp, br])
        shoulder_rows.append({ID: key, FP: fp, MER: mer, "fp_shoulder_er_deg": a.shoulder_angle_z.iat[f],
                              "shoulder_net_Jkg": net_work(pitch, e, fp, mer, SHOULDER)})
        hip_power = "lead_hip_energy_generated"
        if force_sample.at[key]:
            hip_work = net_work(pitch, e, fp, br, hip_power)
        else:
            assert e[hip_power].isna().all()
            hip_work = np.nan
        hip_rows.append({ID: key, FP: fp, BR: br, "lead_hip_net_Jkg": hip_work,
                         "torso_flexion_change_deg": a.torso_angle_x.iat[b] - a.torso_angle_x.iat[f]})
    relation("q92_shoulder_cocking", with_session(poi, shoulder_rows),
             "fp_shoulder_er_deg", "shoulder_net_Jkg")
    relation("q93_hip_trunk_flexion", with_session(poi, hip_rows),
             "lead_hip_net_Jkg", "torso_flexion_change_deg")


def with_session(poi, rows):
    return poi[["session"]].join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))


def last_stage(poi):
    markers = groups("landmarks", BR, MER, "wrist_jc_x")
    assert set(markers) == set(poi.index)
    rows = []
    for key, g in markers.items():
        br, mer = g[[BR, MER]].iloc[0]
        assert mer < br
        b, = event_frames(g.time.to_numpy(), [br])
        rows.append({ID: key, MER: mer, BR: br, "mer_br_s": br - mer,
                     "br_wrist_vx_m_s": central(g, "wrist_jc_x", b)})
    relation("q94_release_timing", with_session(poi, rows), "mer_br_s", "br_wrist_vx_m_s")

    column = "glove_elbow_energy_generated"
    angles = groups("joint_angles", PKH, "glove_elbow_angle_x")
    energy = groups("energy_flow", PKH, column)
    assert set(angles) == set(energy) == set(poi.index)
    rows = []
    for key, pitch in poi.iterrows():
        a, e = angles[key], energy[key]
        pkh, fp = a[PKH].iat[0], pitch[FP]
        np.testing.assert_allclose(e[PKH].iat[0], pkh, atol=.00015, rtol=0)
        f, = event_frames(a.time.to_numpy(), [fp])
        # The exported power starts two frames after PKH for this pitch.
        if key == "1371_2":
            assert e.loc[e.time.between(pkh, fp) & e[column].isna(), "time"].tolist() == [0.0, 0.0028]
            work = np.nan
        else:
            work = net_work(pitch, e, pkh, fp, column)
        rows.append({ID: key, PKH: pkh, FP: fp, "fp_glove_elbow_flexion_deg": a.glove_elbow_angle_x.iat[f],
                     "glove_elbow_net_Jkg": work})
    relation("q95_glove_elbow", with_session(poi, rows), "glove_elbow_net_Jkg",
             "fp_glove_elbow_flexion_deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage in ("first", "all"):
        first_stage(poi)
    if stage in ("last", "all"):
        last_stage(poi)


if __name__ == "__main__":
    main()
