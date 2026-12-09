"""Batch AV: five fixed models, in gap-map order."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_af import HEIGHT, LEVEL
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, prior, velocity
from analyze_pitching_batch_ar import PKH, STRIDE, samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, groups, load

OUT = PY / "pitching_batch_av_outputs"
XYZ = [f"wrist_jc_{axis}" for axis in "xyz"]
DURATION = "mer_br_ms"


def save(name, data, summary, term):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in summary.loc[summary.term.eq(term)].itertuples():
        print(f"{name} {row.mode}: {row.estimate:+.6f} "
              f"[{row.low:+.6f}, {row.high:+.6f}] {row.pitches}/{row.pitchers}", flush=True)


def analyze(name, data, target, *predictors, frozen=False):
    fields = ["session", target, *predictors]
    complete = data[fields].dropna()
    assert np.isfinite(complete[fields[1:]]).all().all()
    included = data.index.isin(complete.index) & data.session.map(
        complete.session.value_counts()).ge(2)
    if frozen:
        assert data.within_included.equals(included)
    else:
        data["within_included"] = included
    metric = model(target, *predictors)
    results = [estimates(complete, mode, metric) for mode in ("between", "within")]
    if frozen:
        roster = np.sort(data.loc[included, "session"].unique())
        halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
        data["split"] = pd.Series(index=data.index, dtype="string")
        for label, half in zip(("first", "check"), halves):
            mask = included & data.session.isin(half)
            data.loc[mask, "split"] = label
            results.append(estimates(data.loc[mask, fields], "within", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    if frozen:
        primary = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
        summary["confirmation_passed"] = (
            primary.loc[["first", "check"], "estimate"].gt(0).all()
            and primary.at["check", "low"] > 0
        )
    save(name, data, summary, predictors[0])


def shoulder():
    target = "shoulder_net_J_kg"
    predictors = ("br_wrist_x_m_s", SPEED, "br_mir_ms")
    data = prior("pitching_batch_au_outputs/q140_wrist_shoulder_pitches.csv",
                 "session", target, *predictors, "within_included")
    analyze("q141_wrist_shoulder_confirm", data, target, *predictors, frozen=True)


def knee(poi):
    angle = "lead_knee_angle_x"
    data = poi[["session", "stride_length"]].join(
        samples(poi, "joint_angles", (PKH, FP), (angle, angle),
                ("pkh_knee_deg", "fp_knee_deg")))
    data[STRIDE] = 100 * data.stride_length
    data["pkh_fp_ms"] = 1000 * (data[FP] - data[PKH])
    assert data.pkh_fp_ms.gt(0).all()
    analyze("q142_stride_knee", data, "fp_knee_deg", STRIDE, "pkh_knee_deg", "pkh_fp_ms")


def wrist_frames(poi, events, with_velocity):
    signals = groups("landmarks", *events, *XYZ, "shoulder_jc_y")
    assert set(signals) == set(poi.index)
    rows = []
    for key, trace in signals.items():
        time = trace.time.to_numpy()
        stamps = trace[list(events)].iloc[0].to_dict()
        indices = event_frames(time, list(stamps.values()))
        release = indices[-1]
        row = {ID: key, **stamps, **trace[XYZ].iloc[release].to_dict()}
        if MER in events:
            sign = {"R": 1, "L": -1}[poi.at[key, "p_throws"]]
            lateral = sign * (trace.wrist_jc_y - trace.shoulder_jc_y)
            row.update(mer_relative_y_m=lateral.iat[indices[0]],
                       br_relative_y_m=lateral.iat[release])
        if with_velocity:
            x = trace.wrist_jc_x.to_numpy()
            for name, i in zip(("mer_wrist_x_m_s", "br_wrist_x_m_s"), indices):
                row[name] = velocity(x, time, i) if 0 < i < len(time) - 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index(ID, verify_integrity=True)


def arm(poi, wrist, question):
    data = poi[["session"]].join(wrist)
    data[DURATION] = 1000 * (data[BR] - data[MER])
    assert data[DURATION].gt(0).all()
    name, angle, predictor, target, baseline = question
    angles = samples(poi, "joint_angles", (MER,), (angle,), (predictor,))
    np.testing.assert_allclose(angles[MER], data[MER], atol=.00015, rtol=0)
    analyze(name, data.join(angles[[predictor]]), target, predictor, baseline, DURATION)


def levels(poi, wrist):
    data = poi[["session", LEVEL, HEIGHT, MASS, SPEED]].join(wrist)
    assert np.isfinite(data[[HEIGHT, MASS, SPEED, *XYZ]]).all().all()
    grouped = data.groupby("session")
    assert grouped[[LEVEL, HEIGHT, MASS]].nunique().eq(1).all().all()
    covariates = [HEIGHT, MASS, SPEED]
    means = grouped[covariates].mean().join(grouped[LEVEL].first())
    counts = grouped.size()
    data["wrist_squared_residual_m2"] = ((data[XYZ] - grouped[XYZ].transform("mean")) ** 2).sum(axis=1)
    means["wrist_scatter_m"] = np.sqrt(
        data.groupby("session").wrist_squared_residual_m2.sum() / (counts - 1))
    pair = means.loc[means[LEVEL].isin(["high_school", "college"]) & counts.ge(3)]
    by_level = pair.groupby(LEVEL)[covariates]
    lo, hi = by_level.min().max(), by_level.max().min()
    overlap = pair.loc[(pair[covariates].ge(lo) & pair[covariates].le(hi)).all(axis=1)]
    strata = [overlap.loc[overlap[LEVEL].eq(level), ["wrist_scatter_m", *covariates]].to_numpy()
              for level in ("high_school", "college")]

    def coefficient(school, college):
        xy = np.vstack([school, college])
        indicator = np.repeat([0, 1], [len(school), len(college)])
        design = np.column_stack([np.ones(len(xy)), indicator, xy[:, 1:]])
        fit, _, rank, _ = np.linalg.lstsq(design, xy[:, 0], rcond=None)
        assert rank == design.shape[1]
        return fit[1]

    rng = np.random.default_rng(0)
    draws = [coefficient(*(rows[rng.integers(len(rows), size=len(rows))] for rows in strata))
             for _ in range(2000)]
    low, high = np.quantile(draws, [.025, .975])
    data["wrist_scatter_m"] = data.session.map(means.wrist_scatter_m)
    data["between_included"] = data.session.isin(overlap.index)
    summary = pd.DataFrame([dict(term="college_minus_high_school", mode="between",
                                 estimate=coefficient(*strata), low=low, high=high,
                                 pitches=int(data.between_included.sum()), pitchers=len(overlap),
                                 high_school=len(strata[0]), college=len(strata[1]),
                                 **{f"{c}_{bound}": values[c] for bound, values in
                                    (("min", lo), ("max", hi)) for c in covariates})])
    save("q145_level_wrist_scatter", data, summary, "college_minus_high_school")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, SPEED, "stride_length",
               "p_throws").set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    if stage == "first":
        shoulder()
        knee(poi)
        arm(poi, wrist_frames(poi, (MER, BR), False),
            ("q143_torso_lateral_wrist", "torso_angle_y", "mer_torso_lateral_deg",
             "br_relative_y_m", "mer_relative_y_m"))
    else:
        wrist = wrist_frames(poi, (MER, BR), True)
        arm(poi, wrist,
            ("q144_elbow_wrist_speed", "elbow_angle_x", "mer_elbow_deg",
             "br_wrist_x_m_s", "mer_wrist_x_m_s"))
        metadata = load("metadata.csv", HEIGHT, MASS, LEVEL).set_index(ID, verify_integrity=True)
        assert set(metadata.index) == set(poi.index)
        levels(poi.join(metadata), wrist[[BR, *XYZ]])


if __name__ == "__main__":
    main()
