"""Batch AS: fixed gap-map models, with pitcher-cluster bootstrap."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model, prior
from analyze_pitching_batch_ar import PKH, samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load

OUT = PY / "pitching_batch_as_outputs"


def save(name, data, results, primary):
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    results.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in results.loc[results.term.eq(primary)].itertuples():
        print(f"{name} {row.mode}: {row.estimate:+.6f} "
              f"[{row.low:+.6f}, {row.high:+.6f}] {row.pitches}/{row.pitchers}", flush=True)


def confirm():
    specs = (
        ("q123_flex_elbow", "q126_flex_elbow", "br_elbow_ext_deg_s",
         ("mer_flex_deg_s", "mer_elbow_ext_deg_s", "mer_br_ms")),
        ("q124_elbow_work", "q126_elbow_work", "elbow_net_J_kg",
         ("br_elbow_ext_deg_s", SPEED)),
    )
    frozen = []
    for source, name, target, predictors in specs:
        fields = ["session", target, *predictors]
        data = prior(f"pitching_batch_ar_outputs/{source}_pitches.csv",
                     *fields, "included", "within_included")
        complete = data.loc[data.included, fields]
        assert data.within_included.equals(
            data.included & data.session.map(complete.session.value_counts()).ge(2))
        frozen.append((name, target, predictors, data, complete))
    roster = [np.sort(data.loc[data.within_included, "session"].unique())
              for _, _, _, data, _ in frozen]
    np.testing.assert_array_equal(*roster)
    halves = np.array_split(np.random.default_rng(0).permutation(roster[0]), 2)
    for name, target, predictors, data, complete in frozen:
        metric = model(target, *predictors)
        results = [estimates(complete, "between", metric)]
        data["split"] = pd.Series(index=data.index, dtype="string")
        for label, half in zip(("first", "check"), halves):
            mask = data.within_included & data.session.isin(half)
            data.loc[mask, "split"] = label
            results.append(estimates(data.loc[mask, complete.columns], "within", metric)
                           .assign(mode=label))
        results = pd.concat(results, ignore_index=True)
        primary = results.loc[results.term.eq(predictors[0])].set_index("mode")
        results["confirmation_passed"] = bool(
            primary.loc[["first", "check"], "estimate"].lt(0).all()
            and primary.at["check", "high"] < 0)
        save(name, data, results, predictors[0])


def analyze(name, data, target, predictor, control):
    fields = ["session", target, predictor, control]
    assert data[fields].notna().all().all()
    assert np.isfinite(data[fields[1:]]).all().all()
    data["within_included"] = data.session.map(data.session.value_counts()).ge(2)
    metric = model(target, predictor, control)
    results = pd.concat([estimates(data[fields], mode, metric)
                         for mode in ("between", "within")], ignore_index=True)
    save(name, data, results, predictor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, "p_throws",
               "stride_angle", "stride_length").set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert poi.p_throws.isin(["L", "R"]).all()
    base = poi[["session"]]
    if stage != "last":
        confirm()
        angles = samples(poi, "joint_angles", (PKH, FP),
                         ("pelvis_angle_y", "lead_hip_angle_y"),
                         ("pkh_pelvis_tilt_deg", "fp_lead_hip_abduction_deg"))
        com = samples(poi, "landmarks", (PKH, FP), ("centerofmass_y",) * 2,
                      ("pkh_com_y_raw", "fp_com_y_raw"))
        np.testing.assert_allclose(angles[[PKH, FP]], com.loc[angles.index, [PKH, FP]],
                                   atol=.00015, rtol=0)
        assert angles[PKH].lt(angles[FP]).all()
        data = base.join(poi[["p_throws"]]).join(angles[[PKH, FP, "pkh_pelvis_tilt_deg"]])
        data = data.join(com[["pkh_com_y_raw", "fp_com_y_raw"]])
        sign = data.p_throws.map({"R": -1, "L": 1})
        data["pkh_com_side_cm"] = 100 * sign * data.pkh_com_y_raw
        data["com_side_change_cm"] = 100 * sign * (data.fp_com_y_raw - data.pkh_com_y_raw)
        analyze("q127_pelvis_com", data, "com_side_change_cm",
                "pkh_pelvis_tilt_deg", "pkh_com_side_cm")

        data = poi[["session", "stride_angle", "stride_length"]].join(
            angles[[FP, "fp_lead_hip_abduction_deg"]])
        analyze("q128_stride_hip", data, "fp_lead_hip_abduction_deg",
                "stride_angle", "stride_length")

    if stage != "first":
        angles = samples(poi, "joint_angles", (FP, MER, MER),
                         ("torso_angle_y", "torso_angle_y", "shoulder_angle_y"),
                         ("fp_torso_side_deg", "mer_torso_side_deg", "mer_shoulder_abduction_deg"))
        points = samples(poi, "landmarks", (FP, FP, MER, MER, BR, BR),
                         ("glove_wrist_jc_z", "shoulder_jc_z", "wrist_jc_z",
                          "shoulder_jc_z", "wrist_jc_z", "shoulder_jc_z"),
                         ("fp_glove_z", "fp_shoulder_z", "mer_wrist_z",
                          "mer_shoulder_z", "br_wrist_z", "br_shoulder_z"))
        np.testing.assert_allclose(angles[[FP, MER]], points.loc[angles.index, [FP, MER]],
                                   atol=.00015, rtol=0)
        assert (points[FP].lt(points[MER]) & points[MER].lt(points[BR])).all()
        data = base.join(angles[[FP, MER, "fp_torso_side_deg", "mer_torso_side_deg"]])
        data = data.join(points[["fp_glove_z", "fp_shoulder_z"]])
        data["fp_glove_rel_cm"] = 100 * (data.fp_glove_z - data.fp_shoulder_z)
        analyze("q129_glove_torso", data, "mer_torso_side_deg",
                "fp_glove_rel_cm", "fp_torso_side_deg")

        data = base.join(points.drop(columns=[FP, "fp_glove_z", "fp_shoulder_z"]))
        data = data.join(angles[["mer_shoulder_abduction_deg"]])
        data["mer_wrist_rel_cm"] = 100 * (data.mer_wrist_z - data.mer_shoulder_z)
        data["br_wrist_rel_cm"] = 100 * (data.br_wrist_z - data.br_shoulder_z)
        analyze("q130_shoulder_wrist", data, "br_wrist_rel_cm",
                "mer_shoulder_abduction_deg", "mer_wrist_rel_cm")


if __name__ == "__main__":
    main()
