"""Batch AL. Fixed definitions from the AK gap-map handoff, questions 96–100."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates, partial
from analyze_pitching_batch_ag import correlation
from analyze_pitching_batch_ah import event_frames, prior
from analyze_pitching_batch_ai import MODES, PKH, central
from analyze_pitching_batch_ak import OUT as AK, with_session
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, groups, load, window

OUT = PY / "pitching_batch_al_outputs"


def save(name, data, summary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in summary.itertuples():
        print(f"{name} {getattr(row, 'half', '')} {row.mode}: {row.estimate:+.3f} "
              f"[{row.low:+.3f}, {row.high:+.3f}] {row.pitches}/{row.pitchers}", flush=True)


def relation(name, data, x, y, controls=()):
    columns = [x, y, *controls]
    sample = data.loc[data.included, ["session", *columns]]
    assert np.isfinite(sample[columns]).all().all()
    counts = sample.session.value_counts()
    result = pd.concat([estimates(sample, mode, lambda frame: {
        "partial_r" if controls else "pearson_r": partial(frame, x, y, controls)
    }) for mode in MODES])
    save(name, data.assign(within_included=data.included &
                           data.session.isin(counts[counts >= 2].index)), result)


def confirm(poi):
    data = prior(AK, "q94_release_timing")
    assert data.session.sort_index().equals(poi.session.sort_index())
    sample = data.loc[data.included]
    x, y = "mer_br_s", "br_wrist_vx_m_s"
    assert len(sample) == 411 and np.isfinite(sample[[x, y]]).all().all()
    first, check = np.array_split(np.random.default_rng(0).permutation(
        sorted(sample.session.unique())), 2)
    half = data.session.map({**dict.fromkeys(first, "first"), **dict.fromkeys(check, "check")})
    counts = sample.session.value_counts()
    result = pd.concat([
        correlation(sample.loc[half.eq(label)], x, y, mode).assign(half=label)
        for label in ("first", "check") for mode in MODES])
    within = result.query("mode == 'within'").set_index("half")
    passed = within.estimate.lt(0).all() and within.at["check", "high"] < 0
    save("q96_release_confirm", data.assign(
        half=half, within_included=data.included & data.session.isin(counts[counts >= 2].index)),
        result.assign(passes_within_rule=passed))
    print(f"q96 confirmation passed: {passed}", flush=True)


def glove(poi, angles):
    data = prior(AK, "q95_glove_elbow")
    assert data.session.sort_index().equals(poi.session.sort_index())
    assert list(data.index[~data.included]) == ["1371_2"]
    rows = {}
    for key, g in angles.items():
        pkh, fp = data.loc[key, [PKH, FP]]
        np.testing.assert_allclose(pkh, g[PKH].iat[0], atol=.00015, rtol=0)
        p, f = event_frames(g.time.to_numpy(), [pkh, fp])
        np.testing.assert_allclose(g.glove_elbow_angle_x.iat[f],
                                   data.at[key, "fp_glove_elbow_flexion_deg"])
        rows[key] = g.glove_elbow_angle_x.iat[p]
    data["pkh_glove_elbow_flexion_deg"] = pd.Series(rows)
    relation("q97_glove_start", data, "glove_elbow_net_Jkg", "fp_glove_elbow_flexion_deg",
             ("pkh_glove_elbow_flexion_deg",))


def braking(poi, markers):
    force = groups("force_plate", FP, MER, "lead_force_x")
    assert len(force) == 403 and set(force) <= set(poi.index)
    rows, speeds = [], {}
    for key, g in markers.items():
        f, = event_frames(g.time.to_numpy(), [poi.at[key, FP]])
        speeds[key] = central(g, "centerofmass_x", f)
    for key, g in force.items():
        fp, mer = poi.at[key, FP], markers[key][MER].iat[0]
        np.testing.assert_allclose(g[[FP, MER]].iloc[0], [fp, mer], atol=.00015, rtol=0)
        t, values = window(g, fp, mer, ["lead_force_x"])
        rows.append({ID: key, FP: fp, MER: mer,
                     "lead_x_signed_Ns_kg": np.trapezoid(values[:, 0], t) / poi.at[key, MASS]})
    data = with_session(poi, rows)
    data["fp_com_vx_m_s"] = pd.Series(speeds)
    data["included"] = data.index.isin(force)
    data["exclusion_reason"] = np.where(data.included, "", "no_force_plate")
    relation("q98_com_braking", data, "fp_com_vx_m_s", "lead_x_signed_Ns_kg")


def lateral(poi, markers, angles):
    foot, wrist = [], []
    for key, g in markers.items():
        fp, mer, br = poi.at[key, FP], g[MER].iat[0], g[BR].iat[0]
        assert fp < mer < br
        f, m, b = event_frames(g.time.to_numpy(), [fp, mer, br])
        a = angles[key]
        np.testing.assert_allclose(a[BR].iat[0], br, atol=.00015, rtol=0)
        af, ab = event_frames(a.time.to_numpy(), [fp, br])
        at_fp = g.iloc[f]
        # +lab y points to first base, the glove side of a right-handed pitcher.
        side = -1 if poi.at[key, "p_throws"] == "R" else 1
        foot.append({ID: key, FP: fp, BR: br, "throwing_hand": poi.at[key, "p_throws"],
                     "fp_ankle_throwing_side_m": side * (at_fp.lead_ankle_jc_y -
                                                        (at_fp.lead_hip_y + at_fp.rear_hip_y) / 2),
                     "torso_glove_side_change_deg": a.torso_angle_y.iat[ab] - a.torso_angle_y.iat[af]})
        reflection = -1 if poi.at[key, "p_throws"] == "L" else 1
        wrist.append({ID: key, MER: mer, BR: br, "throwing_hand": poi.at[key, "p_throws"],
                      "mer_wrist_y_m": reflection * g.wrist_jc_y.iat[m],
                      "br_wrist_y_m": reflection * g.wrist_jc_y.iat[b]})
    relation("q99_ankle_tilt", with_session(poi, foot).assign(included=True),
             "fp_ankle_throwing_side_m", "torso_glove_side_change_deg")
    relation("q100_wrist_lateral", with_session(poi, wrist).assign(included=True),
             "mer_wrist_y_m", "br_wrist_y_m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, "p_throws").set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    assert poi.p_throws.isin(["L", "R"]).all()
    angles = groups("joint_angles", PKH, BR, "glove_elbow_angle_x", "torso_angle_y")
    markers = groups("landmarks", BR, MER, "centerofmass_x", "lead_ankle_jc_y",
                     "lead_hip_y", "rear_hip_y", "wrist_jc_y")
    assert set(angles) == set(markers) == set(poi.index)
    if stage in ("first", "all"):
        confirm(poi)
        glove(poi, angles)
        braking(poi, markers)
    if stage in ("last", "all"):
        lateral(poi, markers, angles)


if __name__ == "__main__":
    main()
