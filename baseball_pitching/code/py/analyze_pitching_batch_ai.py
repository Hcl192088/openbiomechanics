"""AI round: fixed endpoints and analysis order from the AH gap-map handoff."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ag import correlation
from analyze_pitching_batch_ah import OUT as AH, event_frames, prior
from analyze_pitching_batch_t import BR, FP, ID, MIR, PY, groups, load, window

OUT = PY / "pitching_batch_ai_outputs"
PKH = "pkh_time"
MODES = ("within", "between")


def save(name, data, summary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(name, summary.round(4).to_string(index=False), flush=True)


def relation(name, data, x, y):
    valid = data[[x, y]].notna().all(axis=1)
    assert np.isfinite(data.loc[valid, [x, y]]).all().all()
    save(name, data.assign(included=valid), pd.concat([
        correlation(data.loc[valid], x, y, mode) for mode in MODES]))


def confirm(poi):
    data = prior(AH, "q79_elbow")
    assert data.session.sort_index().equals(poi.session.sort_index())
    x, y = "elbow_net_Jkg", "relative_vx_gain_m_s"
    sample = data.loc[data.included]
    assert np.isfinite(sample[[x, y]]).all().all()
    first, check = np.array_split(np.random.default_rng(0).permutation(
        sorted(sample.session.unique())), 2)
    half = data.session.map({**dict.fromkeys(first, "first"), **dict.fromkeys(check, "check")})
    counts = sample.session.value_counts()
    summary = pd.concat([
        correlation(sample.loc[half.eq(label)], x, y, mode).assign(half=label)
        for label in ("first", "check") for mode in MODES])
    within = summary.query("mode == 'within'").set_index("half")
    passes = within.estimate.lt(0).all() and within.at["check", "high"] < 0
    save("q81_elbow_confirm", data.assign(half=half, within_included=(
        data.included & data.session.isin(counts[counts >= 2].index))),
        summary.assign(passes_within_rule=passes))


def central(g, column, i):
    assert 0 < i < len(g) - 1
    return (g[column].iat[i+1] - g[column].iat[i-1]) / (g.time.iat[i+1] - g.time.iat[i-1])


def contact(poi):
    markers = groups("landmarks", PKH, "centerofmass_x", "centerofmass_z")
    assert set(markers) == set(poi.index)
    rows = []
    for key, g in markers.items():
        p, f = event_frames(g.time.to_numpy(), [g[PKH].iat[0], poi.at[key, FP]])
        assert p < f
        rows.append({ID: key, "com_drop_m": g.centerofmass_z.iat[p] - g.centerofmass_z.iat[f],
                     "fp_com_vx_m_s": central(g, "centerofmass_x", f)})
    relation("q82_com_drop", poi[["session"]].join(pd.DataFrame(rows).set_index(ID)),
             "com_drop_m", "fp_com_vx_m_s")


def rotation(poi):
    velocities = groups("joint_velos", BR, "pelvis_velo_z", "torso_velo_z")
    assert set(velocities) == set(poi.index)
    rows = []
    for key, g in velocities.items():
        f, b = event_frames(g.time.to_numpy(), [poi.at[key, FP], g[BR].iat[0]])
        assert f < b
        rows.append({ID: key, "fp_pelvis_deg_s": g.pelvis_velo_z.iat[f],
                     "torso_gain_deg_s": g.torso_velo_z.iat[b] - g.torso_velo_z.iat[f]})
    relation("q83_rotation", poi[["session"]].join(pd.DataFrame(rows).set_index(ID)),
             "fp_pelvis_deg_s", "torso_gain_deg_s")


def support(poi):
    markers = groups("landmarks", BR, MIR, "centerofmass_z")
    force = groups("force_plate", BR, MIR, "lead_force_z")
    assert set(force) <= set(markers) == set(poi.index) and len(force) == 403
    rows = []
    for key, g in markers.items():
        br, mir = g[[BR, MIR]].iloc[0]
        b, m = event_frames(g.time.to_numpy(), [br, mir])
        assert b < m
        row = {ID: key, "com_vz_change_m_s": central(g, "centerofmass_z", m)
               - central(g, "centerofmass_z", b)}
        if key in force:
            fg = force[key]
            np.testing.assert_allclose(fg[[BR, MIR]].iloc[0], [br, mir], atol=.00015, rtol=0)
            times, fz = window(fg, br, mir, ["lead_force_z"])
            row["lead_vertical_Ns_kg"] = np.trapezoid(fz[:, 0], times) / poi.at[key, MASS]
        rows.append(row)
    relation("q84_vertical_support", poi[["session"]].join(pd.DataFrame(rows).set_index(ID)),
             "lead_vertical_Ns_kg", "com_vz_change_m_s")


def release(poi):
    ankle, shoulder, relative = "fp_ankle_x_m", "br_shoulder_x_m", "br_shoulder_from_ankle_m"
    markers = groups("landmarks", BR, "lead_ankle_jc_x", "shoulder_jc_x")
    assert set(markers) == set(poi.index)
    rows = []
    for key, g in markers.items():
        f, b = event_frames(g.time.to_numpy(), [poi.at[key, FP], g[BR].iat[0]])
        assert f < b
        rows.append({ID: key, ankle: g.lead_ankle_jc_x.iat[f], shoulder: g.shoulder_jc_x.iat[b]})
    data = poi[["session"]].join(pd.DataFrame(rows).set_index(ID))
    data[relative] = data[shoulder] - data[ankle]
    assert np.isfinite(data[[shoulder, relative]]).all().all()
    # Equal pitcher weights: ratio of the average within-pitcher variances.
    variances = data.groupby("session")[[shoulder, relative]].var()
    pairs = variances.dropna().to_numpy()
    draws = pairs[np.random.default_rng(0).integers(len(pairs), size=(2000, len(pairs)))].mean(axis=1)
    low, high = np.quantile(draws[:, 1] / draws[:, 0], [.025, .975])
    raw, adjusted = pairs.mean(axis=0)
    summary = pd.DataFrame([dict(term="relative_to_raw_variance", estimate=adjusted/raw,
                                 low=low, high=high, mode="within", pitchers=len(pairs),
                                 pitches=data.session.isin(variances.dropna().index).sum(),
                                 raw_sd_m=np.sqrt(raw), relative_sd_m=np.sqrt(adjusted))])
    summary = pd.concat([summary, estimates(data[["session", shoulder, relative]], "between",
                        lambda frame: {"relative_to_raw_variance":
                                       frame[relative].var() / frame[shoulder].var()})])
    save("q85_release_origin", data.assign(within_included=data.session.isin(
        variances.dropna().index)), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["first", "last", "all"], default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage in ("first", "all"):
        confirm(poi)
        contact(poi)
        rotation(poi)
    if stage in ("last", "all"):
        support(poi)
        release(poi)


if __name__ == "__main__":
    main()
