"""Batch AP: five fixed gap-map analyses."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ao import (
    BR_X, FIN, FORCE, LOSS, MER_X, PKH, TIMING, model, prior, velocity,
)
from analyze_pitching_batch_ae import MASS, STRIDE, TORSO, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_t import (
    BR, FP, ID, MER, MIR, PY, SHOULDER, SPEED, TRANSFER, groups, load,
    positive, signed, window,
)

OUT = PY / "pitching_batch_ap_outputs"
AO = "pitching_batch_ao_outputs"
REAR = "rear_grf_x_max"
COM = "centerofmass_x"
HAB = "shoulder_horizontal_abduction_fp"
ER = "shoulder_external_rotation_fp"
KNEE = "lead_knee_angle_x"


def save(name, data, results, primary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    results.to_csv(OUT / f"{name}_summary.csv", index=False)
    selected = results[results.term.isin(primary)]
    for row in selected.itertuples():
        print(f"{name} {row.cohort}/{row.mode} {row.term}: "
              f"{row.estimate:+.4f} [{row.low:+.4f}, {row.high:+.4f}] "
              f"{row.pitches} pitches/{row.pitchers} pitchers", flush=True)


def confirm(name, source, target, predictors, primary):
    fields = ["session", target, *predictors]
    data = prior(f"{AO}/{source}_pitches.csv", *fields, "included", "within_included")
    complete = data.loc[data.included, fields]
    eligible = data.loc[data.within_included, fields]
    counts = complete.session.value_counts()
    assert data.within_included.equals(data.included & data.session.map(counts).ge(2))
    ids = np.random.default_rng(0).permutation(np.sort(eligible.session.unique()))
    data["split"] = pd.Series(index=data.index, dtype="string")
    results = [estimates(complete, "between", model(target, *predictors)).assign(cohort="all")]
    for name_half, half in zip(("first", "check"), np.array_split(ids, 2)):
        mask = data.within_included & data.session.isin(half)
        data.loc[mask, "split"] = name_half
        results.append(estimates(data.loc[mask, fields], "within",
                                 model(target, *predictors)).assign(cohort=name_half))
    results = pd.concat(results, ignore_index=True)
    selected = results[results.term.isin(primary)]
    passed = (selected.loc[selected["mode"].eq("within"), "estimate"].gt(0).all()
              and selected.loc[selected.cohort.eq("check"), "low"].gt(0).all())
    results["confirmation_passed"] = passed
    save(name, data, results, primary)


def report(name, data, target, *predictors):
    fields = ["session", target, *predictors]
    assert not np.isinf(data[fields[1:]]).any().any()
    data["included"] = data[fields].notna().all(axis=1)
    complete = data.loc[data.included, fields]
    counts = complete.session.value_counts()
    data["within_included"] = data.included & data.session.map(counts).ge(2)
    results = pd.concat([estimates(complete, mode, model(target, *predictors))
                         for mode in ("between", "within")], ignore_index=True)
    save(name, data, results.assign(cohort="all"), [predictors[0]])


def rear_push(poi):
    markers = groups("landmarks", PKH, FP, COM)
    assert set(markers) == set(poi.index)
    rows = []
    for key, g in markers.items():
        pkh, fp = g[PKH].iat[0], poi.at[key, FP]
        np.testing.assert_allclose(g[FP].iat[0], fp, atol=.00015, rtol=0)
        assert pkh < fp
        time = g.time.to_numpy()
        a, b = event_frames(time, [pkh, fp])
        points = g[COM].to_numpy()
        row = {ID: key, PKH: pkh, "pkh_fp_ms": 1000 * (fp - pkh),
               "fp_com_x_m_s": velocity(points, time, b)}
        if 0 < a < len(time) - 1:
            row["pkh_com_x_m_s"] = velocity(points, time, a)
        else:
            row["pkh_exclusion"] = "PKH lacks a neighboring native frame"
        rows.append(row)
    data = poi[["session", FP, REAR, MASS]].join(pd.DataFrame(rows).set_index(ID))
    data["rear_Nkg"] = data[REAR] / data[MASS]
    report("q113_rear_push", data, "fp_com_x_m_s", "rear_Nkg", "pkh_com_x_m_s", "pkh_fp_ms")


def shoulder(poi):
    energy = groups("energy_flow", FP, MER, BR, MIR, SHOULDER, *TRANSFER)
    angles = groups("joint_angles", BR, KNEE)
    assert set(energy) == set(angles) == set(poi.index)
    rows = []
    for key, g in energy.items():
        fp = poi.at[key, FP]
        mer, br, mir = g[[MER, BR, MIR]].iloc[0]
        np.testing.assert_allclose(g[FP].iat[0], fp, atol=.00015, rtol=0)
        assert fp < mer < br < mir
        a = angles[key]
        np.testing.assert_allclose(a[BR].iat[0], br, atol=.00015, rtol=0)
        knee = a[KNEE].iat[event_frames(a.time.to_numpy(), [br])[0]]
        row = {ID: key, MER: mer, BR: br, MIR: mir, "fp_mer_ms": 1000 * (mer - fp),
               "br_knee_deg": knee}
        for label, start, end, columns in (
            ("transfer", fp, mer, TRANSFER), ("net", br, mir, [SHOULDER]),
        ):
            try:
                times, power = window(g, start, end, columns)
            except ValueError as error:
                if str(error) != "missing power in window":
                    raise
                row[f"{label}_exclusion"] = str(error)
                continue
            watts = power.sum(axis=1)
            integrate = positive if label == "transfer" else signed
            row[f"{label}_Jkg"] = integrate(times, watts) / poi.at[key, MASS]
        rows.append(row)
    data = poi[["session", FP, HAB, ER, SPEED, MASS]].join(pd.DataFrame(rows).set_index(ID))
    for label in ("transfer", "net"):
        if f"{label}_exclusion" not in data:
            data[f"{label}_exclusion"] = ""
    report("q114_shoulder_cocking",
           data[["session", FP, MER, MASS, HAB, ER, "fp_mer_ms", "transfer_Jkg", "transfer_exclusion"]].copy(),
           "transfer_Jkg", HAB, ER, "fp_mer_ms")
    report("q115_knee_followthrough",
           data[["session", BR, MIR, MASS, SPEED, "br_knee_deg", "net_Jkg", "net_exclusion"]].copy(),
           "net_Jkg", "br_knee_deg", SPEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, REAR, HAB, ER, SPEED).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage != "last":
        confirm("q111_stride_trunk", "q108_stride_trunk", LOSS,
                (STRIDE, FORCE, TORSO), (STRIDE, FORCE))
        confirm("q112_fin_speed", "q109_timing_ball", SPEED,
                (TIMING, BR_X, FIN, MER_X), (FIN,))
        rear_push(poi)
    if stage != "first":
        shoulder(poi)


if __name__ == "__main__":
    main()
