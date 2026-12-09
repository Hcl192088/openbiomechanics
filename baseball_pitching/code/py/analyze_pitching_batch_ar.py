"""Five fixed gap-map models for batch AR."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_af import HEIGHT, LEVEL
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model
from analyze_pitching_batch_t import BR, ELBOW, FP, ID, MER, MIR, PY, SPEED, groups, load, signed, window

OUT = PY / "pitching_batch_ar_outputs"
PKH = "pkh_time"
STRIDE = "stride_pct_height"


def save(name, data, summary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)


def analyze(name, data, target, *predictors):
    fields = ["session", target, *predictors]
    assert not np.isinf(data[fields[1:]]).any().any()
    data["included"] = data[fields].notna().all(axis=1)
    complete = data.loc[data.included, fields]
    data["within_included"] = data.included & data.session.map(complete.session.value_counts()).ge(2)
    summary = pd.concat([estimates(complete, mode, model(target, *predictors))
                         for mode in ("between", "within")], ignore_index=True)
    save(name, data, summary)
    for row in summary.loc[summary.term.eq(predictors[0])].itertuples():
        print(f"{name} {row.mode}: {row.estimate:+.6f} "
              f"[{row.low:+.6f}, {row.high:+.6f}] {row.pitches}/{row.pitchers}", flush=True)


def samples(poi, name, events, columns, names):
    signals = groups(name, *[e for e in events if e != FP], *dict.fromkeys(columns))
    assert set(signals) == set(poi.index)
    rows = []
    for key, g in signals.items():
        times = [poi.at[key, e] if e == FP else g[e].iat[0] for e in events]
        indices = event_frames(g.time.to_numpy(), times)
        rows.append({ID: key, **dict(zip(events, times)),
                     **{n: g[c].iat[i] for n, c, i in zip(names, columns, indices)}})
    return pd.DataFrame(rows).set_index(ID, verify_integrity=True)


def integrals(data, name, signal, start, end, label):
    traces = groups(name, start, end, signal)
    assert set(traces) <= set(data.index)
    assert len(traces) == (403 if name == "force_plate" else len(data))
    data[label] = np.nan
    data["exclusion_reason"] = "missing " + name + " pitch"
    for key, g in traces.items():
        a, b = data.loc[key, [start, end]]
        np.testing.assert_allclose([a, b], [g[start].iat[0], g[end].iat[0]], atol=.00015, rtol=0)
        try:
            t, values = window(g, a, b, [signal])
        except ValueError as error:
            data.at[key, "exclusion_reason"] = str(error)
            continue
        data.at[key, label] = signed(t, values[:, 0]) / data.at[key, MASS]
        data.at[key, "exclusion_reason"] = ""
    return data


def levels(poi):
    name = "q125_level_stride"
    covariates = [HEIGHT, MASS, SPEED]
    groups_by_pitcher = poi.groupby("session")
    assert groups_by_pitcher[[LEVEL, HEIGHT, MASS]].nunique().eq(1).all().all()
    means = groups_by_pitcher[[STRIDE, *covariates]].mean().join(groups_by_pitcher[LEVEL].first())
    pair = means.loc[means[LEVEL].isin(["college", "high_school"])]
    by_level = pair.groupby(LEVEL)[covariates]
    lo, hi = by_level.min().max(), by_level.max().min()
    overlap = pair.loc[(pair[covariates].ge(lo) & pair[covariates].le(hi)).all(axis=1)]
    college, school = [overlap.loc[overlap[LEVEL].eq(level), [STRIDE, *covariates]].to_numpy()
                       for level in ("college", "high_school")]

    def difference(college_rows, school_rows):
        xy = np.vstack([college_rows, school_rows])
        school_indicator = np.repeat([0, 1], [len(college_rows), len(school_rows)])
        centered = xy[:, 1:] - xy[:, 1:].mean(axis=0)
        design = np.column_stack([np.ones(len(xy)), school_indicator, centered])
        fit, _, rank, _ = np.linalg.lstsq(design, xy[:, 0], rcond=None)
        assert rank == design.shape[1]
        return fit[1]

    rng = np.random.default_rng(0)
    draws = [difference(college[rng.integers(len(college), size=len(college))],
                        school[rng.integers(len(school), size=len(school))]) for _ in range(2000)]
    low, high = np.quantile(draws, [.025, .975])
    estimate = difference(college, school)
    data = poi.join(means[[STRIDE, *covariates]].add_prefix("pitcher_mean_"), on="session")
    data["included"] = data.session.isin(overlap.index)
    data["within_included"] = False
    save(name, data, pd.DataFrame([dict(mode="between", term="high_school_minus_college",
         estimate=estimate, low=low, high=high, pitches=data.included.sum(), pitchers=len(overlap),
         college_n=len(college), school_n=len(school), college_before=by_level.size()["college"],
         school_before=by_level.size()["high_school"],
         **{f"{c}_{side}": bounds[c] for side, bounds in (("lo", lo), ("hi", hi))
            for c in covariates})]))
    print(f"{name}: {estimate:+.6f} [{low:+.6f}, {high:+.6f}], "
          f"{data.included.sum()} pitches, {len(school)}/{len(college)} pitchers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, SPEED, "stride_length").set_index(
        ID, verify_integrity=True)
    metadata = load("metadata.csv", LEVEL, MASS, HEIGHT).set_index(ID, verify_integrity=True)
    assert set(poi.index) == set(metadata.index)
    poi = poi.join(metadata)
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    poi[STRIDE] = 100 * poi.stride_length
    base = poi[["session", MASS]]
    if stage != "last":
        torso = "torso_velo_x"
        data = base.join(samples(poi, "joint_velos", (FP, MER), (torso, torso),
                                 ("fp_torso_raw", "mer_torso_raw")))
        data["fp_flex_deg_s"], data["mer_flex_deg_s"] = -data.fp_torso_raw, -data.mer_torso_raw
        data["fp_mer_ms"] = 1000 * (data[MER] - data[FP])
        assert data.fp_mer_ms.gt(0).all()
        integrals(data, "force_plate", "lead_force_z", FP, MER, "lead_impulse_Ns_kg")
        analyze("q121_support_flex", data, "mer_flex_deg_s",
                "lead_impulse_Ns_kg", "fp_flex_deg_s", "fp_mer_ms")

        hip = samples(poi, "joint_angles", (PKH,), ("rear_hip_angle_x",), ("pkh_hip_deg",))
        com = samples(poi, "landmarks", (PKH,), ("centerofmass_z",), ("pkh_com_z_m",))
        np.testing.assert_allclose(hip[PKH], com[PKH], atol=.00015, rtol=0)
        data = poi[["session", "stride_length", STRIDE]].join(hip).join(com[["pkh_com_z_m"]])
        analyze("q122_hip_stride", data, STRIDE, "pkh_hip_deg", "pkh_com_z_m")

        elbow = "elbow_velo_x"
        mer_torso = samples(poi, "joint_velos", (MER,), (torso,), ("mer_torso_raw",))
        data = poi[["session"]].join(samples(poi, "joint_velos", (MER, BR), (elbow, elbow),
                                            ("mer_elbow_ext_deg_s", "br_elbow_ext_deg_s")))
        data = data.join(mer_torso[["mer_torso_raw"]])
        data["mer_flex_deg_s"] = -data.mer_torso_raw
        data["mer_br_ms"] = 1000 * (data[BR] - data[MER])
        assert data.mer_br_ms.gt(0).all()
        analyze("q123_flex_elbow", data, "br_elbow_ext_deg_s",
                "mer_flex_deg_s", "mer_elbow_ext_deg_s", "mer_br_ms")

    if stage != "first":
        data = poi[["session", MASS, SPEED]].join(samples(poi, "joint_velos", (BR, MIR),
                 ("elbow_velo_x",), ("br_elbow_ext_deg_s",)))
        assert data[MIR].gt(data[BR]).all()
        integrals(data, "energy_flow", ELBOW, BR, MIR, "elbow_net_J_kg")
        analyze("q124_elbow_work", data, "elbow_net_J_kg", "br_elbow_ext_deg_s", SPEED)
        levels(poi[["session", LEVEL, HEIGHT, MASS, SPEED, STRIDE]])


if __name__ == "__main__":
    main()

