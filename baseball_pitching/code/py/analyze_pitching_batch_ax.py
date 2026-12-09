"""Run the five fixed AX gap-map models."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model, prior
from analyze_pitching_batch_ar import PKH, samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load
import analyze_pitching_batch_av as av

OUT = PY / "pitching_batch_ax_outputs"


def stride_confirmation():
    term = "stride_angle"
    fields = ["session", "lead_peak_N_kg", term, "stride_length"]
    data = prior("pitching_batch_aw_outputs/q146_stride_angle_force_pitches.csv", *fields)
    complete = data[fields].dropna()
    assert len(data) == 411 and len(complete) == 403
    assert np.isfinite(complete[fields[1:]]).all().all()
    roster = np.sort(complete.session.unique())
    halves = np.array_split(np.random.default_rng(0).permutation(roster), 2)
    data["split"] = pd.Series(index=data.index, dtype="string")
    results = []
    for label, half in zip(("first", "check"), halves):
        sample = complete.loc[complete.session.isin(half)]
        data.loc[sample.index, "split"] = label
        results.append(estimates(sample, "between", model(*fields[1:])).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(term)].set_index("mode")
    summary["confirmation_passed"] = (
        primary.estimate.lt(0).all() and primary.at["check", "high"] < 0
    )
    av.save("q151_stride_angle_force_confirm", data, summary, term)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("first", "last", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    av.OUT = OUT
    poi = load("poi/poi_metrics.csv", "session", FP, SPEED).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100

    if stage in ("first", "all"):
        stride_confirmation()

        angles = samples(poi, "joint_angles", (PKH,), ("torso_pelvis_angle_z",), ("pkh_sep_deg",))
        lift = poi.join(angles)
        lift["pkh_fp_ms"] = 1000 * (lift[FP] - lift[PKH])
        assert lift.pkh_fp_ms.gt(0).all()
        av.analyze("q152_lift_separation_speed", lift, SPEED, "pkh_sep_deg", "pkh_fp_ms")

        elbow = "glove_elbow_angle_x"
        glove = poi.join(samples(poi, "joint_angles", (FP, MER), (elbow, elbow),
                                 ("fp_glove_elbow_deg", "mer_glove_elbow_deg")).drop(columns=FP))
        glove["fp_mer_ms"] = 1000 * (glove[MER] - glove[FP])
        assert glove.fp_mer_ms.gt(0).all()
        av.analyze("q153_mer_glove_elbow_speed", glove, SPEED,
                   "mer_glove_elbow_deg", "fp_glove_elbow_deg", "fp_mer_ms")

    if stage in ("last", "all"):
        knee = samples(poi, "joint_angles", (BR,), ("lead_knee_angle_x",), ("br_knee_deg",))
        velocity = samples(poi, "joint_velos", (BR,), ("lead_knee_velo_x",), ("br_knee_ext_deg_s",))
        np.testing.assert_allclose(knee[BR], velocity[BR], rtol=0, atol=.00015)
        knee = poi.join(knee).join(velocity[["br_knee_ext_deg_s"]])
        av.analyze("q154_release_knee_speed", knee, SPEED, "br_knee_ext_deg_s", "br_knee_deg")

        # Read the native event stamps without using any signal as a model term.
        timings = poi.join(samples(poi, "joint_angles", (PKH, MER), ("elbow_angle_x",) * 2,
                                   ("pkh_elbow_deg", "mer_elbow_deg"))[[PKH, MER]])
        timings["fp_mer_ms"] = 1000 * (timings[MER] - timings[FP])
        timings["pkh_mer_ms"] = 1000 * (timings[MER] - timings[PKH])
        assert (timings.pkh_mer_ms > timings.fp_mer_ms).all() and timings.fp_mer_ms.gt(0).all()
        av.analyze("q155_cocking_duration_speed", timings, SPEED, "fp_mer_ms", "pkh_mer_ms")


if __name__ == "__main__":
    main()
