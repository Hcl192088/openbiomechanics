"""Batch AM: five fixed gap-map questions (101–105)."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates, partial
from analyze_pitching_batch_ah import event_frames, prior
from analyze_pitching_batch_ai import MODES, central
from analyze_pitching_batch_ak import OUT as AK, with_session
from analyze_pitching_batch_al import OUT as AL
from analyze_pitching_batch_t import BR, FP, ID, MER, MIR, PY, SHOULDER, groups, load, window

OUT = PY / "pitching_batch_am_outputs"


def frozen(poi, folder, name):
    data = prior(folder, name)
    assert data.session.sort_index().equals(poi.session.sort_index())
    return data


def measure(data, x, y, controls=()):
    sample = data.loc[data.included, ["session", x, y, *controls]]
    assert np.isfinite(sample.drop(columns="session")).all().all()
    return pd.concat([estimates(sample, mode, lambda frame: {
        "partial_r" if controls else "pearson_r": partial(frame, x, y, controls)
    }) for mode in MODES], ignore_index=True)


def save(name, data, result):
    subset = ["half", "session"] if "half" in data else ["session"]
    counts = data.groupby(subset).included.transform("sum")
    data.assign(within_included=data.included & counts.ge(2)).reset_index().to_csv(
        OUT / f"{name}_pitches.csv", index=False)
    result.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in result.itertuples():
        print(f"{name} {getattr(row, 'half', '')} {row.mode}: {row.estimate:+.3f} "
              f"[{row.low:+.3f}, {row.high:+.3f}] {row.pitches}/{row.pitchers}", flush=True)


def confirm(poi):
    data = frozen(poi, AL, "q97_glove_start")
    assert list(data.index[~data.included]) == ["1371_2"]
    pitchers = sorted(data.loc[data.included, "session"].unique())
    first, check = np.array_split(np.random.default_rng(0).permutation(pitchers), 2)
    data["half"] = data.session.map({**dict.fromkeys(first, "first"),
                                     **dict.fromkeys(check, "check")})
    results = pd.concat([
        measure(data.loc[data.half.eq(half)], "glove_elbow_net_Jkg",
                "fp_glove_elbow_flexion_deg", ("pkh_glove_elbow_flexion_deg",)).assign(half=half)
        for half in ("first", "check")
    ])
    within = results.query("mode == 'within'").set_index("half")
    passed = within.estimate.gt(0).all() and within.at["check", "low"] > 0
    save("q101_glove_confirm", data, results.assign(passes_within_rule=passed))
    print(f"q101 passes: {passed}", flush=True)


def early(poi):
    confirm(poi)
    markers = groups("landmarks", FP, MER, BR, "wrist_jc_y", "shoulder_jc_y",
                     "lead_ankle_jc_x", "centerofmass_x")
    assert set(markers) == set(poi.index)
    lateral = frozen(poi, AL, "q100_wrist_lateral")
    braking = frozen(poi, AL, "q98_com_braking")
    assert lateral.included.sum() == 411 and braking.included.sum() == 403
    relative, distances = [], {}
    for key, g in markers.items():
        mer, br = lateral.loc[key, [MER, BR]]
        fp = poi.at[key, FP]
        np.testing.assert_allclose([fp, mer, br], g[[FP, MER, BR]].iloc[0], atol=.00015, rtol=0)
        f, m, b = event_frames(g.time.to_numpy(), [fp, mer, br])
        side = -1 if poi.at[key, "p_throws"] == "L" else 1
        np.testing.assert_allclose(side * g.wrist_jc_y.iloc[[m, b]],
                                   lateral.loc[key, ["mer_wrist_y_m", "br_wrist_y_m"]].astype(float))
        y = side * (g.wrist_jc_y - g.shoulder_jc_y)
        relative.append({ID: key, "mer_relative_y_m": y.iat[m], "br_relative_y_m": y.iat[b]})
        distances[key] = g.lead_ankle_jc_x.iat[f] - g.centerofmass_x.iat[f]
        if braking.at[key, "included"]:
            np.testing.assert_allclose(braking.loc[key, [FP, MER]].astype(float), [fp, mer])
    lateral = lateral.join(pd.DataFrame(relative).set_index(ID, verify_integrity=True))
    save("q102_relative_wrist", lateral, measure(lateral, "mer_relative_y_m", "br_relative_y_m"))
    braking["fp_ankle_ahead_com_m"] = pd.Series(distances)
    save("q103_braking_reach", braking, measure(braking, "fp_com_vx_m_s",
         "lead_x_signed_Ns_kg", ("fp_ankle_ahead_com_m",)))


def late(poi):
    markers = groups("landmarks", MER, BR, "wrist_jc_x")
    timing = frozen(poi, AK, "q94_release_timing")
    assert set(markers) == set(poi.index) and timing.included.all()
    mer_speed = {}
    for key, g in markers.items():
        mer, br = timing.loc[key, [MER, BR]]
        np.testing.assert_allclose([mer, br], g[[MER, BR]].iloc[0], atol=.00015, rtol=0)
        m, b = event_frames(g.time.to_numpy(), [mer, br])
        assert m < b
        np.testing.assert_allclose(central(g, "wrist_jc_x", b), timing.at[key, "br_wrist_vx_m_s"])
        mer_speed[key] = central(g, "wrist_jc_x", m)
    timing["mer_wrist_vx_m_s"] = pd.Series(mer_speed)
    timing["wrist_vx_gain_m_s"] = timing.br_wrist_vx_m_s - timing.mer_wrist_vx_m_s
    save("q104_timing_wrist_gain", timing, measure(timing, "mer_br_s",
         "wrist_vx_gain_m_s", ("mer_wrist_vx_m_s",)))

    velocity = groups("joint_velos", BR, "torso_velo_z")
    powers = groups("energy_flow", BR, MIR, SHOULDER)
    assert set(velocity) == set(powers) == set(poi.index)
    rows = []
    for key, g in powers.items():
        br, mir = g[[BR, MIR]].iloc[0]
        v = velocity[key]
        np.testing.assert_allclose([br, br], [v[BR].iat[0], markers[key][BR].iat[0]],
                                   atol=.00015, rtol=0)
        b, = event_frames(v.time.to_numpy(), [br])
        times, watts = window(g, br, mir, [SHOULDER])
        rows.append({ID: key, BR: br, MIR: mir, "br_torso_deg_s": v.torso_velo_z.iat[b],
                     "throwing_shoulder_net_Jkg": np.trapezoid(watts[:, 0], times) / poi.at[key, MASS]})
    data = with_session(poi, rows).assign(included=True)
    save("q105_torso_shoulder", data, measure(data, "br_torso_deg_s", "throwing_shoulder_net_Jkg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, "p_throws").set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    assert poi.p_throws.isin(["L", "R"]).all()
    if stage in ("first", "all"):
        early(poi)
    if stage in ("last", "all"):
        late(poi)


if __name__ == "__main__":
    main()
