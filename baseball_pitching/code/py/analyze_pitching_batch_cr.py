"""CR: pelvis work-energy closure from PKH to reconstructed foot plant."""
import numpy as np
import pandas as pd

from analyze_pelvis_rotation_force_lever import frames
from analyze_pitching_batch_ca import integrate
from analyze_pitching_batch_cq import FP, KEY, PKH, SESSION, WORK
from analyze_pitching_batch_ghi import DATA, HERE, MASS, corr, load, output, summarize

OUT = HERE / "pitching_batch_cr_outputs"
ID = KEY[0]
HAND = "p_throws"
HIPS = [[f"{leg}_hip_{axis}" for axis in "xyz"] for leg in ("rear", "lead")]
ANGLES = [f"pelvis_angle_{axis}" for axis in "xyz"]
OMEGA = [f"pelvis_velo_{axis}" for axis in "xyz"]
POWERS = [f"pelvis_{end}_seg_pwr" for end in ("rearhip", "leadhip", "thorax")]
NET = ["rear_in_j_kg", "lead_in_j_kg", "lumbar_in_j_kg"]
PEAK = "max_torso_rotational_velo"
FP_ROT = "fp_pelvis_rot_deg_s"
MASS_FRACTION = .142
DEPTH = .106824  # RPV_Segment_Depth in v6_model_hybrid_lm.mdh


def budget(reference):
    inputs = [
        ("energy_flow", [PKH, FP, *POWERS]),
        ("landmarks", sum(HIPS, [])),
        ("joint_angles", ANGLES),
        ("joint_velos", OMEGA),
    ]
    signals = [pd.read_csv(DATA / f"full_sig/{name}.csv", usecols=KEY + columns)
               for name, columns in inputs]
    signal = signals[0]
    for extra in signals[1:]:
        signal = signal.merge(extra, on=KEY, validate="one_to_one")
    assert all(len(signal) == len(table) for table in signals)
    assert set(signal[ID]) == set(reference.index)
    rows = []
    for pitch, group in signal.sort_values(KEY).groupby(ID):
        hand, mass = reference.loc[pitch, [HAND, MASS]]
        pkh, fp = group[[PKH, FP]].iloc[0]
        t = group.time.to_numpy()
        limits = np.searchsorted(t, [pkh, fp])
        np.testing.assert_allclose(t[limits], [pkh, fp], atol=1e-10, rtol=0)
        window = slice(limits[0], limits[1] + 1)
        powers = group[POWERS].to_numpy()[window]
        row = {ID: pitch, PKH: pkh, FP: fp, FP_ROT: group[OMEGA[-1]].iloc[limits[1]]}
        if np.isnan(powers).all():
            rows.append(dict(row, budget_status="no_end_power"))
            continue
        if not np.isfinite(powers).all():
            assert pitch == "1371_2", pitch
            rows.append(dict(row, budget_status="incomplete_end_power"))
            continue
        t, rotation, _, hip_alignment = frames(group, hand)
        assert abs(hip_alignment) > .99, pitch
        rear, lead = (group[columns].to_numpy() for columns in HIPS)
        # The model places hips at +/-0.36 of ASIS_Distance, which is
        # 1.5 times measured ASIS width. Use rigid hip spacing to recover it.
        model_width = np.median(np.linalg.norm(lead - rear, axis=1)) / .72
        radius_ml, radius_ap = model_width / 3, DEPTH / 2
        length = .30 * model_width
        # Uniform elliptical cylinder, centered halfway vertically between
        # ASIS and hip levels and half the model depth behind the ASIS origin.
        offset = np.array([0, .19 * model_width - radius_ap, length / 2])
        com = (rear + lead) / 2 + rotation @ offset
        velocity = np.gradient(com, t, axis=0, edge_order=2)
        omega = np.radians(group[OMEGA].to_numpy())
        inertia_per_kg = MASS_FRACTION * np.array([
            (3 * radius_ap**2 + length**2) / 12,
            (3 * radius_ml**2 + length**2) / 12,
            (radius_ap**2 + radius_ml**2) / 4,
        ])
        change = np.array([
            .5 * MASS_FRACTION * np.diff(np.sum(velocity[limits]**2, axis=1))[0],
            .5 * np.diff(omega[limits]**2, axis=0)[0] @ inertia_per_kg,
            9.80665 * MASS_FRACTION * np.diff(com[limits, 2])[0],
        ])
        ends = np.trapezoid(powers, t[window], axis=0) / mass
        residual = change.sum() - ends.sum()
        rows.append(dict(row, budget_status="included", **dict(zip(NET, ends)),
                         delta_translation_j_kg=change[0], delta_rotation_j_kg=change[1],
                         delta_gravity_j_kg=change[2], delta_mechanical_j_kg=change.sum(),
                         net_ends_j_kg=ends.sum(), residual_j_kg=residual,
                         relative_error_pct=100 * abs(residual) / abs(ends.sum())))
    return pd.DataFrame(rows).set_index(ID, verify_integrity=True)


def pearson(data, x, y, levels=("between", "within")):
    return summarize(data, [x, y], lambda values, _: {"r": corr(*values.T)},
                     f"{x}_vs_{y}", levels=levels)


def routing(data, cq):
    rows = []
    for x, y in [(NET[0], NET[1]), (NET[0], NET[2]), (NET[1], NET[2])]:
        rows.extend(pearson(data, x, y))
        rows.append(dict(model=f"{x}_vs_{y}", level="per_pitch", term="r",
                         estimate=corr(data[x], data[y]), pitches=len(data),
                         pitchers=data[SESSION].nunique()))
    # Use the CQ contact-capped window for both operands in work comparisons.
    rows.extend(pearson(cq, "rear_hip_into_pelvis_j_kg", WORK))
    positive = data.loc[data[NET[0]].gt(0)].copy()
    positive["lead_out_over_rear_in"] = (-positive[NET[1]]).clip(lower=0) / positive[NET[0]]
    rows.extend(summarize(positive, ["lead_out_over_rear_in"],
                          lambda values, _: {"median_share": np.median(values)},
                          "lead_net_out_over_positive_rear_net_in", levels=("between",)))
    rows.append(dict(model="lead_net_out_over_positive_rear_net_in", level="per_pitch",
                     term="median_share", estimate=positive.lead_out_over_rear_in.median(),
                     pitches=len(positive), pitchers=positive[SESSION].nunique()))
    return rows


def main():
    reference = load(DATA / "poi/poi_metrics.csv", [SESSION, HAND, PEAK]).join(
        load(DATA / "metadata.csv", [MASS]), validate="one_to_one")
    result = reference.join(budget(reference), validate="one_to_one")
    included = result.loc[result.budget_status.eq("included")]
    force_ids = pd.read_csv(DATA / "full_sig/force_plate.csv", usecols=[ID])[ID].unique()
    assert len(result) == 411 and set(included.index) == set(force_ids) - {"1371_2"}
    closure = included.groupby(HAND).agg(
        pitches=(SESSION, "size"), pitchers=(SESSION, "nunique"),
        median_relative_error_pct=("relative_error_pct", "median"),
        median_abs_residual_j_kg=("residual_j_kg", lambda x: x.abs().median()),
    )
    closure["passed"] = closure.median_relative_error_pct.le(20)
    assert set(closure.index) == {"L", "R"}

    cq = output("pitching_batch_cq", "per_pitch", [WORK, FP, "rear_hip_into_pelvis_j_kg"])
    np.testing.assert_allclose(result.loc[cq.index, FP], cq[FP], atol=1e-10, rtol=0)
    fp_check = output("pitching_batch_bi", "q208_fp_pelvis_rotation_speed_pitches", [FP_ROT])
    np.testing.assert_allclose(result.loc[cq.index, FP_ROT], fp_check.loc[cq.index, FP_ROT],
                               atol=1e-10, rtol=0)
    links = cq.drop(columns=FP).join(result[[SESSION, FP_ROT, PEAK]], validate="one_to_one")
    assert len(links) == 402 and links[SESSION].nunique() == 100
    rows = pearson(links, WORK, FP_ROT) + pearson(links, WORK, PEAK)
    if closure.passed.all():
        rows.extend(routing(included, links))
    associations = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    result.join(cq[[WORK]], validate="one_to_one").to_csv(OUT / "per_pitch.csv")
    closure.to_csv(OUT / "closure.csv")
    associations.to_csv(OUT / "associations.csv", index=False)
    print(closure.round(4).to_string())
    print("Item 2:", "run" if closure.passed.all() else "skipped, closure >20%")
    print(associations[["model", "level", "estimate", "low", "high"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
