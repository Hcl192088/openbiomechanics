"""Batch AQ: two frozen confirmations and three fixed gap-map regressions."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, prior, velocity
from analyze_pitching_batch_ap import ER, HAB
from analyze_pitching_batch_t import FP, ID, MER, PY, groups, load

OUT = PY / "pitching_batch_aq_outputs"
GLOVE = "glove_elbow_angle_x"
TILT = "torso_angle_y"
TURN = "torso_angle_z"
PELVIS = "pelvis_rotation_fp"
TORSO = "torso_rotation_fp"
FORCE = "lead_grf_mag_max"
SHOULDER = "shoulder_jc_x"


def analyze(name, data, target, predictors, confirm=False):
    fields = ["session", target, *predictors]
    assert data.session.notna().all()
    assert not np.isinf(data[fields[1:]]).any().any()
    included = data[fields].notna().all(axis=1)
    complete = data.loc[included, fields]
    within = included & data.session.map(complete.session.value_counts()).ge(2)
    if confirm:
        assert data.included.equals(included) and data.within_included.equals(within)
    data["included"], data["within_included"] = included, within

    fit = model(target, *predictors)
    summaries = [estimates(complete, "between", fit).assign(cohort="all")]
    if confirm:
        data["split"] = pd.Series(index=data.index, dtype="string")
        ids = np.random.default_rng(0).permutation(np.sort(data.loc[within, "session"].unique()))
        for cohort, half in zip(("first", "check"), np.array_split(ids, 2)):
            mask = within & data.session.isin(half)
            data.loc[mask, "split"] = cohort
            summaries.append(estimates(data.loc[mask, fields], "within", fit).assign(cohort=cohort))
    else:
        summaries.append(estimates(complete, "within", fit).assign(cohort="all"))

    results = pd.concat(summaries, ignore_index=True)
    primary = results.loc[results.term.eq(predictors[0])]
    if confirm:
        halves = primary.loc[primary["mode"].eq("within")]
        assert len(halves) == 2
        results["confirmation_passed"] = (
            halves.estimate.gt(0).all() and halves.loc[halves.cohort.eq("check"), "low"].gt(0).item()
        )
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    results.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in primary.itertuples():
        print(f"{name} {row.cohort}/{row.mode}: {row.estimate:+.4f} "
              f"[{row.low:+.4f}, {row.high:+.4f}] {row.pitches}/{row.pitchers}", flush=True)


def frozen(name, source, target, *predictors):
    data = prior(f"pitching_batch_ap_outputs/{source}_pitches.csv",
                 "session", target, *predictors, "included", "within_included")
    analyze(name, data, target, predictors, confirm=True)


def frames(group, fp):
    mer = group[MER].iat[0]
    np.testing.assert_allclose(group[FP].iat[0], fp, rtol=0, atol=.00015)
    assert fp < mer
    return mer, event_frames(group.time.to_numpy(), [fp, mer])


def angles(poi):
    signals = groups("joint_angles", FP, MER, GLOVE, TILT, TURN)
    assert set(signals) == set(poi.index)
    rows = []
    for key, group in signals.items():
        mer, (a, b) = frames(group, poi.at[key, FP])
        rows.append({ID: key, MER: mer, "fp_glove_flex_deg": group[GLOVE].iat[a],
                     "fp_tilt_deg": group[TILT].iat[a], "mer_tilt_deg": group[TILT].iat[b],
                     "mer_turn_deg": group[TURN].iat[b]})
    return poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))


def shoulder(poi):
    signals = groups("landmarks", FP, MER, SHOULDER)
    assert set(signals) == set(poi.index)
    rows = []
    for key, group in signals.items():
        fp = poi.at[key, FP]
        mer, (a, b) = frames(group, fp)
        x = group[SHOULDER].to_numpy()
        rows.append({ID: key, MER: mer, "shoulder_dx_m": x[b] - x[a],
                     "fp_shoulder_vx_m_s": velocity(x, group.time.to_numpy(), a),
                     "fp_mer_ms": 1000 * (mer - fp)})
    data = poi.join(pd.DataFrame(rows).set_index(ID, verify_integrity=True))
    data["lead_Nkg"] = data[FORCE] / data[MASS]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, PELVIS, TORSO, FORCE).set_index(
        ID, verify_integrity=True
    ).join(load("metadata.csv", MASS).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage != "last":
        frozen("q116_rear_confirm", "q113_rear_push", "fp_com_x_m_s",
               "rear_Nkg", "pkh_com_x_m_s", "pkh_fp_ms")
        frozen("q117_shoulder_confirm", "q114_shoulder_cocking", "transfer_Jkg",
               HAB, ER, "fp_mer_ms")
    angle_data = angles(poi[["session", FP, PELVIS, TORSO]])
    if stage != "last":
        analyze("q118_glove_tilt", angle_data.copy(), "mer_tilt_deg",
                ("fp_glove_flex_deg", "fp_tilt_deg"))
    if stage != "first":
        analyze("q119_pelvis_turn", angle_data.copy(), "mer_turn_deg", (PELVIS, TORSO))
        analyze("q120_lead_shoulder", shoulder(poi[["session", FP, FORCE, MASS]]),
                "shoulder_dx_m", ("lead_Nkg", "fp_shoulder_vx_m_s", "fp_mer_ms"))


if __name__ == "__main__":
    main()
