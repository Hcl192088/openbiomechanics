"""AG gap-map round. Fixed endpoints registered before computing estimates."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import GRF, MASS, STRIDE, estimates, partial
from analyze_pitching_batch_af import OUT as AF, xyz
from analyze_pitching_batch_t import BR, FP, ID, MIR, PY, SHOULDER, groups, load, positive, window

OUT = PY / "pitching_batch_ag_outputs"


def save(frame, name, kind):
    frame.to_csv(OUT / f"{name}_{kind}.csv", index=False)


def correlation(sample, x, y, mode):
    return estimates(sample[["session", x, y]], mode,
                     lambda centered: {"pearson_r": partial(centered, x, y)})


def report(summary, name):
    save(summary, name, "summary")
    print(name, summary.round(4).to_string(index=False), flush=True)


def relation(data, name, x, y):
    included = data[[x, y]].notna().all(axis=1)
    save(data.assign(included=included).reset_index(), name, "pitches")
    report(pd.concat([correlation(data.loc[included], x, y, mode)
                      for mode in ("between", "within")]), name)


def prior(name):
    return pd.read_csv(AF / f"{name}_pitches.csv", dtype={ID: str}).set_index(
        ID, verify_integrity=True)


def confirm(poi):
    x = "pkh_com_m_s"
    endpoints = {"primary": ("q69_release", "br_shoulder_x_m"),
                 "secondary": ("q66_braking", "braking_Ns_kg")}
    samples = {role: prior(file) for role, (file, _) in endpoints.items()}
    for data in samples.values():
        assert data.session.sort_index().equals(poi.session.sort_index())
    np.testing.assert_allclose(samples["primary"][x].sort_index(),
                               samples["secondary"][x].sort_index(), atol=0, rtol=0)
    common = sorted(set.intersection(*(set(g.loc[g.included, "session"]) for g in samples.values())))
    first, second = np.array_split(np.random.default_rng(0).permutation(common), 2)
    rows, audit = [], []
    for role, (_, y) in endpoints.items():
        data = samples[role].copy()
        data["half"] = data.session.map({**dict.fromkeys(first, "first"),
                                         **dict.fromkeys(second, "check")})
        eligible = data.included & data.half.notna()
        counts = data.loc[eligible].session.value_counts()
        data["within_included"] = eligible & data.session.isin(counts[counts >= 2].index)
        audit.append(data.reset_index().assign(endpoint=role))
        result = pd.concat([correlation(data.loc[eligible & data.half.eq(half)], x, y, mode)
                            .assign(half=half, endpoint=role)
                            for half in ("first", "check") for mode in ("within", "between")])
        within = result[result["mode"].eq("within")].set_index("half")
        passes = within.estimate.gt(0).all() and within.at["check", "low"] > 0
        rows.append(result.assign(passes=passes))
    save(pd.concat(audit), "q71_confirm", "pitches")
    report(pd.concat(rows), "q71_confirm")


def glove_timing(poi):
    wrist, shoulder, glove, origin = map(xyz, ("glove_wrist_jc", "shoulder_jc",
                                              "glove_shoulder_jc", "thorax_dist"))
    landmarks = groups("landmarks", *wrist, *shoulder, *glove, *origin)
    torso = groups("joint_velos", "torso_velo_z")
    assert set(landmarks) == set(torso) == set(poi.index)
    rows = []
    for key, g in landmarks.items():
        fp, br = poi.loc[key, [FP, BR]]
        t = g.time.to_numpy()
        axis = g[shoulder].to_numpy() - g[glove].to_numpy()
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        pos = ((g[wrist].to_numpy() - g[origin].to_numpy()) * axis).sum(axis=1)
        # Centered derivatives use native marker frames, including support outside the window.
        mid = t[1:-1]
        inside = (mid >= fp - .00015) & (mid <= br + .00015)
        speed = ((pos[2:] - pos[:-2]) / (t[2:] - t[:-2]))[inside]
        tt, vv = window(torso[key], fp, br, ["torso_velo_z"])
        assert np.isfinite(speed).all() and len(speed)
        rows.append({ID: key, "glove_peak_ms": 1000 * (mid[inside][speed.argmax()] - fp),
                     "torso_peak_ms": 1000 * (tt[vv[:, 0].argmax()] - fp),
                     "torso_peak_deg_s": vv.max(), "glove_peak_m_s": speed.max()})
    data = poi[["session", "max_torso_rotational_velo"]].join(pd.DataFrame(rows).set_index(ID))
    assert data.torso_peak_deg_s.corr(data.max_torso_rotational_velo) > .95
    data["glove_minus_torso_ms"] = data.glove_peak_ms - data.torso_peak_ms
    relation(data, "q72_glove", "glove_peak_ms", "torso_peak_ms")
    print("q72 lag quantiles", data.glove_minus_torso_ms.quantile([.25, .5, .75]).round(2).tolist(),
          "glove earlier", data.glove_minus_torso_ms.lt(-.15).sum(), flush=True)


def force_metrics(poi):
    columns = xyz("lead_force")
    force = groups("force_plate", *columns)
    energy = groups("energy_flow", BR, MIR, SHOULDER)
    assert len(force) == 403 and set(force) <= set(poi.index) == set(energy)
    rows = []
    for key, g in energy.items():
        fp, br, mass = poi.loc[key, [FP, BR, MASS]]
        official_br, mir = g[[BR, MIR]].iloc[0]
        assert abs(br - official_br) < .00015
        t, power = window(g, official_br, mir, [SHOULDER])
        # Net absorption includes positive work as an offset and can be negative.
        row = {ID: key, "net_shoulder_abs_Jkg": -np.trapezoid(power[:, 0], t) / mass}
        if key in force:
            t, f = window(force[key], official_br, mir, [columns[0]])
            row["post_braking_Ns_kg"] = positive(t, f[:, 0]) / mass
            native = force[key]
            f = native.loc[native.time.between(fp, br), columns].to_numpy()
            mag = np.linalg.norm(f, axis=1)
            assert np.isfinite(mag).all() and mag.max() > 0
            peak = mag.argmax()
            row.update(peak_force_N=mag[peak], peak_vertical_share=f[peak, 2] / mag[peak])
        rows.append(row)
    return poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))


def levels(poi):
    level = "playing_level"
    outcome = "braking_Ns_kg"
    data = prior("q70_levels").join(prior("q66_braking")[[outcome]])
    assert data.session.sort_index().equals(poi.session.sort_index())
    roster = data.overlap_high_school
    valid = roster & data[outcome].notna()
    save(data.assign(included=valid).reset_index(), "q75_levels", "pitches")
    means = data.loc[valid].groupby(["session", level])[outcome].mean()
    high = means.xs("high_school", level=level).to_numpy()
    college = means.xs("college", level=level).to_numpy()
    assert (len(high), len(college)) == (7, 19)
    rng = np.random.default_rng(0)
    draws = (rng.choice(high, size=(2000, len(high))).mean(axis=1)
             - rng.choice(college, size=(2000, len(college))).mean(axis=1))
    low, upper = np.quantile(draws, [.025, .975])
    report(pd.DataFrame([dict(high_n=len(high), college_n=len(college), pitches=valid.sum(),
                              high_mean=high.mean(), college_mean=college.mean(),
                              estimate=high.mean()-college.mean(), low=low, high=upper)]),
           "q75_levels")


def main():
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, STRIDE, GRF, "max_torso_rotational_velo")
    poi = poi.set_index(ID, verify_integrity=True).join(
        load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    events = load("full_sig/landmarks.csv", BR).drop_duplicates().set_index(ID, verify_integrity=True)
    assert set(events.index) == set(poi.index)
    poi = poi.join(events)
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    confirm(poi)
    glove_timing(poi)
    force = force_metrics(poi)
    relation(force[["session", "net_shoulder_abs_Jkg", "post_braking_Ns_kg"]],
             "q73_follow", "net_shoulder_abs_Jkg", "post_braking_Ns_kg")
    comparison = force[["session", STRIDE, GRF, "peak_force_N", "peak_vertical_share"]]
    print("q74 recorded vs POI peak r", round(comparison.peak_force_N.corr(comparison[GRF]), 4),
          "vertical share range", comparison.peak_vertical_share.agg(["min", "max"]).round(4).tolist(),
          flush=True)
    relation(comparison, "q74_stride", STRIDE, "peak_vertical_share")
    levels(poi)


if __name__ == "__main__":
    main()
