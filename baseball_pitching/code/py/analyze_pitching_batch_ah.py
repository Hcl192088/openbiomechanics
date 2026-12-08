"""AH gap-map round: one fixed definition per variable, before estimates."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, STRIDE
from analyze_pitching_batch_af import xyz
from analyze_pitching_batch_ag import OUT as AG, correlation
from analyze_pitching_batch_t import BR, ELBOW, FP, ID, KNEE, MER, MIR, PY, groups, load, window

OUT = PY / "pitching_batch_ah_outputs"
AE = PY / "pitching_batch_ae_outputs"
TOLERANCE = .00015


def save(data, summary, name):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(name, summary.round(4).to_string(index=False), flush=True)


def relation(data, name, x, y):
    included = data[[x, y]].notna().all(axis=1)
    assert np.isfinite(data.loc[included, [x, y]]).all().all()
    summary = pd.concat([correlation(data.loc[included], x, y, mode)
                         for mode in ("between", "within")])
    save(data.assign(included=included), summary, name)


def prior(folder, name):
    return pd.read_csv(folder / f"{name}_pitches.csv", dtype={ID: str}).set_index(
        ID, verify_integrity=True)


def confirm(poi):
    direction = prior(AG, "q74_stride").query("included").copy()
    magnitude = prior(AE, "stride")
    samples = [("primary", direction, "peak_vertical_share", -1),
               ("secondary", magnitude, "grf_Nkg", 1)]
    for _, data, y, _ in samples:
        assert data.session.equals(poi.loc[data.index, "session"])
        np.testing.assert_allclose(data[STRIDE], poi.loc[data.index, STRIDE], rtol=0, atol=0)
        assert np.isfinite(data[[STRIDE, y]]).all().all()
    common = sorted(set(direction.session) & set(magnitude.session))
    first, check = np.array_split(np.random.default_rng(0).permutation(common), 2)
    halves = {**dict.fromkeys(first, "first"), **dict.fromkeys(check, "check")}
    audit, results = [], []
    for role, data, y, sign in samples:
        half = data.session.map(halves)
        counts = data.loc[half.notna()].session.value_counts()
        audit.append(data.assign(endpoint=role, half=half,
                                 within_included=data.session.isin(counts[counts >= 2].index)))
        summary = pd.concat([correlation(data.loc[half.eq(label)], STRIDE, y, mode)
                             .assign(half=label, endpoint=role)
                             for label in ("first", "check") for mode in ("between", "within")])
        within = summary[summary["mode"].eq("within")].set_index("half")
        bound = "high" if sign < 0 else "low"
        passes = (sign * within.estimate).gt(0).all() and sign * within.at["check", bound] > 0
        results.append(summary.assign(passes_within_rule=passes))
    save(pd.concat(audit), pd.concat(results), "q76_confirm")


def event_frames(times, events):
    indices = np.abs(times[:, None] - events).argmin(axis=0)
    assert np.max(np.abs(times[indices] - events)) < TOLERANCE
    return indices


def early(poi):
    wrist, shoulder, glove, origin = map(xyz, ("glove_wrist_jc", "shoulder_jc",
                                              "glove_shoulder_jc", "thorax_dist"))
    markers = groups("landmarks", BR, *wrist, *shoulder, *glove, *origin, "wrist_jc_x")
    torso = groups("joint_velos", "torso_velo_z")
    assert set(markers) == set(torso) == set(poi.index)
    release_rows, glove_rows = [], []
    for key, g in markers.items():
        fp = poi.at[key, FP]
        br = g[BR].iat[0]
        times = g.time.to_numpy()
        f, b = event_frames(times, [fp, br])
        at_fp, at_br = g.iloc[f], g.iloc[b]
        release_rows.append({ID: key, "fp_shoulder_x_m": at_fp.shoulder_jc_x,
                             "br_wrist_relative_shoulder_x_m": at_br.wrist_jc_x - at_br.shoulder_jc_x})
        axis = at_fp[shoulder].to_numpy(float) - at_fp[glove].to_numpy(float)
        position = (at_fp[wrist].to_numpy(float) - at_fp[origin].to_numpy(float)) @ (
            axis / np.linalg.norm(axis))
        t, velocity = window(torso[key], fp, br, ["torso_velo_z"])
        v = velocity[:, 0]
        threshold = v.max() / 2
        assert threshold > 0
        i = np.flatnonzero(v >= threshold)[0]
        # If already above half peak at contact, the first observed time is FP.
        half_time = np.interp(threshold, v[i-1:i+1], t[i-1:i+1]) if i else fp
        glove_rows.append({ID: key, "fp_glove_wrist_lateral_m": position,
                           "torso_half_peak_ms": 1000 * (half_time - fp)})
    relation(poi[["session"]].join(pd.DataFrame(release_rows).set_index(ID)),
             "q77_release", "fp_shoulder_x_m", "br_wrist_relative_shoulder_x_m")
    relation(poi[["session"]].join(pd.DataFrame(glove_rows).set_index(ID)),
             "q78_glove", "fp_glove_wrist_lateral_m", "torso_half_peak_ms")


def late(poi):
    power = groups("energy_flow", MER, BR, MIR, ELBOW, KNEE)
    markers = groups("landmarks", MER, BR, "wrist_jc_x", "elbow_jc_x")
    braking = prior(AG, "q73_follow")
    assert set(power) == set(markers) == set(braking.index) == set(poi.index)
    assert braking.session.equals(poi.loc[braking.index, "session"])
    assert braking.post_braking_Ns_kg.count() == 403
    arm_rows, knee_rows = [], []
    for key, g in power.items():
        mass = poi.at[key, MASS]
        mer, br, mir = g[[MER, BR, MIR]].iloc[0]
        marker = markers[key]
        np.testing.assert_allclose(marker[[MER, BR]].iloc[0], [mer, br],
                                   atol=TOLERANCE, rtol=0)
        t, p = window(g, mer, br, [ELBOW])
        mt = marker.time.to_numpy()
        frames = event_frames(mt, [mer, br])
        assert frames[0] > 0 and frames[1] < len(mt) - 1
        relative = (marker.wrist_jc_x - marker.elbow_jc_x).to_numpy()
        velocities = (relative[frames+1] - relative[frames-1]) / (mt[frames+1] - mt[frames-1])
        arm_rows.append({ID: key, "elbow_net_Jkg": np.trapezoid(p[:, 0], t) / mass,
                         "mer_relative_vx_m_s": velocities[0], "br_relative_vx_m_s": velocities[1],
                         "relative_vx_gain_m_s": velocities[1] - velocities[0]})
        if pd.notna(braking.at[key, "post_braking_Ns_kg"]):
            t, p = window(g, br, mir, [KNEE])
            knee_rows.append({ID: key, "lead_knee_net_Jkg": np.trapezoid(p[:, 0], t) / mass})
    relation(poi[["session"]].join(pd.DataFrame(arm_rows).set_index(ID)),
             "q79_elbow", "elbow_net_Jkg", "relative_vx_gain_m_s")
    relation(braking[["session", "post_braking_Ns_kg"]].join(pd.DataFrame(knee_rows).set_index(ID)),
             "q80_knee", "post_braking_Ns_kg", "lead_knee_net_Jkg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["early", "late", "all"], default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, STRIDE).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage in ("early", "all"):
        confirm(poi)
        early(poi)
    if stage in ("late", "all"):
        late(poi)


if __name__ == "__main__":
    main()
