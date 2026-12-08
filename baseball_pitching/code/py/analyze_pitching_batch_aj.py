"""AJ fixed analyses, in the order registered by the AI handoff."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates, partial
from analyze_pitching_batch_ag import correlation
from analyze_pitching_batch_ah import event_frames, prior
from analyze_pitching_batch_ai import MODES, OUT as AI
from analyze_pitching_batch_t import (
    BR, FP, GLOVE_NET, ID, MIR, PY, SHOULDER, groups, load, window,
)

OUT = PY / "pitching_batch_aj_outputs"


def save(name, data, summary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(name, summary.round(4).to_string(index=False), flush=True)


def ai_data(poi, name):
    data = prior(AI, name)
    pd.testing.assert_series_equal(data.session.sort_index(), poi.session.sort_index())
    return data


def relation(name, data, x, y, controls=()):
    cols = [x, y, *controls]
    valid = data[cols].notna().all(axis=1)
    sample = data.loc[valid, ["session", *cols]]
    assert np.isfinite(sample[cols]).all().all()
    term = "partial_r" if controls else "pearson_r"
    summary = pd.concat([estimates(sample, mode, lambda d: {term: partial(d, x, y, controls)})
                         for mode in MODES])
    save(name, data.assign(included=valid), summary)


def confirm(poi):
    data = ai_data(poi, "q82_com_drop")
    sample = data.loc[data.included]
    x, y = "com_drop_m", "fp_com_vx_m_s"
    assert np.isfinite(sample[[x, y]]).all().all()
    first, check = np.array_split(np.random.default_rng(0).permutation(
        sorted(sample.session.unique())), 2)
    half = data.session.map({**dict.fromkeys(first, "first"), **dict.fromkeys(check, "check")})
    counts = sample.session.value_counts()
    summary = pd.concat([
        correlation(sample.loc[half.eq(label)], x, y, mode).assign(half=label)
        for label in ("first", "check") for mode in MODES])
    within = summary.query("mode == 'within'").set_index("half")
    passes = within.estimate.gt(0).all() and within.at["check", "low"] > 0
    save("q86_com_confirm", data.assign(half=half, within_included=(
        data.included & data.session.isin(counts[counts >= 2].index))),
        summary.assign(passes_within_rule=passes))


def rotation(poi):
    data = ai_data(poi, "q83_rotation")
    assert data.included.all()
    velocities = groups("joint_velos", BR, "pelvis_velo_z", "torso_velo_z")
    assert set(velocities) == set(data.index)
    control = "fp_torso_deg_s"
    for key, g in velocities.items():
        f, b = event_frames(g.time.to_numpy(), [poi.at[key, FP], g[BR].iat[0]])
        assert f < b
        np.testing.assert_allclose(
            [g.pelvis_velo_z.iat[f], g.torso_velo_z.iat[b] - g.torso_velo_z.iat[f]],
            data.loc[key, ["fp_pelvis_deg_s", "torso_gain_deg_s"]].astype(float),
            atol=1e-9, rtol=0)
        data.at[key, control] = g.torso_velo_z.iat[f]
    relation("q87_rotation_adjusted", data, "fp_pelvis_deg_s", "torso_gain_deg_s", (control,))


def closure(poi):
    data = ai_data(poi, "q84_vertical_support")
    force_cols = ["lead_force_z", "rear_force_z"]
    force = groups("force_plate", BR, MIR, *force_cols)
    markers = groups("landmarks", BR, MIR)
    assert set(markers) == set(data.index)
    assert set(force) == set(data.index[data.included]) and len(force) == 403
    rows = []
    for key, g in force.items():
        br, mir = markers[key][[BR, MIR]].iloc[0]
        np.testing.assert_allclose(g[[BR, MIR]].iloc[0], [br, mir], atol=.00015, rtol=0)
        times, fz = window(g, br, mir, force_cols)
        lead, rear = np.trapezoid(fz, times, axis=0) / poi.at[key, MASS]
        np.testing.assert_allclose(lead, data.at[key, "lead_vertical_Ns_kg"], atol=1e-9, rtol=0)
        rows.append({ID: key, "rear_vertical_Ns_kg": rear, "gravity_m_s": -9.81 * (mir - br)})
    data = data.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))
    data["predicted_dvz_m_s"] = data.lead_vertical_Ns_kg + data.rear_vertical_Ns_kg + data.gravity_m_s
    data["residual_m_s"] = data.com_vz_change_m_s - data.predicted_dvz_m_s
    sample = data.loc[data.included]
    assert np.isfinite(sample.residual_m_s).all()
    blocks = sample.residual_m_s.abs().groupby(sample.session).mean().to_numpy()
    draws = blocks[np.random.default_rng(0).integers(len(blocks), size=(2000, len(blocks)))].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    summary = pd.DataFrame([dict(term="equal_pitcher_MAE_m_s", estimate=blocks.mean(),
                                 low=low, high=high, mode="absolute", pitchers=len(blocks),
                                 pitches=len(sample))])
    summary = pd.concat([summary, *(correlation(sample, "predicted_dvz_m_s",
                                                "com_vz_change_m_s", mode) for mode in MODES)])
    save("q88_vertical_closure", data, summary)


def shoulders(poi):
    energy = groups("energy_flow", BR, MIR, GLOVE_NET, SHOULDER)
    assert set(energy) == set(poi.index)
    rows = []
    for key, g in energy.items():
        br, mir = g[[BR, MIR]].iloc[0]
        times, powers = window(g, br, mir, [GLOVE_NET, SHOULDER])
        glove, throwing = np.trapezoid(powers, times, axis=0) / poi.at[key, MASS]
        rows.append({ID: key, "glove_net_Jkg": glove, "throwing_net_abs_Jkg": -throwing})
    relation("q89_shoulder_work", poi[["session"]].join(pd.DataFrame(rows).set_index(ID)),
             "glove_net_Jkg", "throwing_net_abs_Jkg")


def release_height(poi):
    markers = groups("landmarks", BR, "centerofmass_z", "wrist_jc_z", "shoulder_jc_z")
    assert set(markers) == set(poi.index)
    rows = []
    for key, g in markers.items():
        f, b = event_frames(g.time.to_numpy(), [poi.at[key, FP], g[BR].iat[0]])
        assert f < b
        rows.append({ID: key, "fp_com_z_m": g.centerofmass_z.iat[f],
                     "br_wrist_relative_z_m": g.wrist_jc_z.iat[b] - g.shoulder_jc_z.iat[b]})
    relation("q90_release_height", poi[["session"]].join(pd.DataFrame(rows).set_index(ID)),
             "fp_com_z_m", "br_wrist_relative_z_m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage in ("first", "all"):
        confirm(poi)
        rotation(poi)
        closure(poi)
    if stage in ("last", "all"):
        shoulders(poi)
        release_height(poi)


if __name__ == "__main__":
    main()
