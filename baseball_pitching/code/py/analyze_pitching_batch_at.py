"""Batch AT: five fixed gap-map questions."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, prior, velocity
from analyze_pitching_batch_ar import PKH, integrals, samples
from analyze_pitching_batch_t import BR, FP, ID, KNEE, MER, MIR, PY, groups, load

OUT = PY / "pitching_batch_at_outputs"


def save(name, data, summary, predictor):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in summary.loc[summary.term.eq(predictor)].itertuples():
        print(f"{name} {row.mode}: {row.estimate:+.6f} "
              f"[{row.low:+.6f}, {row.high:+.6f}] {row.pitches}/{row.pitchers}", flush=True)


def confirm():
    target = "br_wrist_rel_cm"
    predictors = ("mer_shoulder_abduction_deg", "mer_wrist_rel_cm")
    fields = ["session", target, *predictors]
    data = prior("pitching_batch_as_outputs/q130_shoulder_wrist_pitches.csv",
                 *fields, "within_included")
    assert data[fields].notna().all().all()
    assert data.within_included.equals(data.session.map(data.session.value_counts()).ge(2))
    roster = np.sort(data.loc[data.within_included, "session"].unique())
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    metric = model(target, *predictors)
    results = [estimates(data[fields], "between", metric)]
    data["split"] = pd.Series(index=data.index, dtype="string")
    for label, half in zip(("first", "check"), halves):
        mask = data.within_included & data.session.isin(half)
        data.loc[mask, "split"] = label
        results.append(estimates(data.loc[mask, fields], "within", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
    summary["confirmation_passed"] = (
        primary.loc[["first", "check"], "estimate"].lt(0).all()
        and primary.at["check", "high"] < 0
    )
    save("q131_shoulder_wrist", data, summary, predictors[0])


def analyze(name, data, target, *predictors):
    fields = ["session", target, *predictors]
    assert not np.isinf(data[fields[1:]]).any().any()
    data["included"] = data[fields].notna().all(axis=1)
    complete = data.loc[data.included, fields]
    data["within_included"] = data.included & data.session.map(complete.session.value_counts()).ge(2)
    metric = model(target, *predictors)
    summary = pd.concat([estimates(complete, mode, metric)
                         for mode in ("between", "within")], ignore_index=True)
    save(name, data, summary, predictors[0])


def com_velocity(poi, event, end, axis, label):
    coordinate = "centerofmass_" + axis
    signals = groups("landmarks", event, end, coordinate)
    assert set(signals) == set(poi.index)
    rows = []
    for key, g in signals.items():
        start_time, end_time = g[[event, end]].iloc[0]
        if event == FP:
            np.testing.assert_allclose(start_time, poi.at[key, FP], atol=.00015, rtol=0)
            start_time = poi.at[key, FP]
        time = g.time.to_numpy()
        index, = event_frames(time, [start_time])
        rows.append({ID: key, event: start_time, end: end_time,
                     label: velocity(g[coordinate].to_numpy(), time, index)})
    return pd.DataFrame(rows).set_index(ID, verify_integrity=True)


def first(poi):
    confirm()
    separation = "torso_pelvis_angle_z"
    data = poi[["session"]].join(samples(poi, "joint_angles", (PKH, FP),
                                        (separation, separation), ("pkh_sep_deg", "fp_sep_deg")))
    data["pkh_fp_ms"] = 1000 * (data[FP] - data[PKH])
    assert data.pkh_fp_ms.gt(0).all()
    analyze("q132_pkh_separation", data, "fp_sep_deg", "pkh_sep_deg", "pkh_fp_ms")

    data = poi[["session", MASS]].join(com_velocity(poi, FP, MER, "x", "fp_com_x_m_s"))
    knee = samples(poi, "joint_angles", (FP,), ("lead_knee_angle_x",), ("fp_knee_deg",))
    data = data.join(knee[["fp_knee_deg"]])
    data["fp_mer_ms"] = 1000 * (data[MER] - data[FP])
    assert data.fp_mer_ms.gt(0).all()
    integrals(data, "force_plate", "lead_force_x", FP, MER, "lead_signed_Ns_kg")
    data["locked_negative_lead_Ns_kg"] = -data.lead_signed_Ns_kg
    analyze("q133_knee_braking", data, "locked_negative_lead_Ns_kg",
            "fp_knee_deg", "fp_com_x_m_s", "fp_mer_ms")


def last(poi):
    data = poi[["session"]].join(samples(
        poi, "joint_velos", (MER, MER, BR), ("pelvis_velo_z", "torso_velo_z", "torso_velo_z"),
        ("mer_pelvis_deg_s", "mer_torso_deg_s", "br_torso_deg_s")))
    data["mer_br_ms"] = 1000 * (data[BR] - data[MER])
    assert data.mer_br_ms.gt(0).all()
    analyze("q134_pelvis_torso", data, "br_torso_deg_s",
            "mer_pelvis_deg_s", "mer_torso_deg_s", "mer_br_ms")

    data = poi[["session", MASS]].join(com_velocity(poi, BR, MIR, "z", "br_com_z_m_s"))
    knee = samples(poi, "joint_angles", (BR,), ("lead_knee_angle_x",), ("br_knee_deg",))
    np.testing.assert_allclose(data[BR], knee.loc[data.index, BR], atol=.00015, rtol=0)
    data = data.join(knee[["br_knee_deg"]])
    data["br_down_m_s"] = -data.br_com_z_m_s
    data["br_mir_ms"] = 1000 * (data[MIR] - data[BR])
    assert data.br_mir_ms.gt(0).all()
    integrals(data, "energy_flow", KNEE, BR, MIR, "knee_net_J_kg")
    analyze("q135_com_knee", data, "knee_net_J_kg", "br_down_m_s", "br_knee_deg", "br_mir_ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP).set_index(ID, verify_integrity=True)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert set(mass.index) == set(poi.index)
    poi = poi.join(mass)
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage != "last":
        first(poi)
    if stage != "first":
        last(poi)


if __name__ == "__main__":
    main()
