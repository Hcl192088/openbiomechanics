"""BI: frozen ankle split-half confirmation plus two fixed ball-speed models."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model
from analyze_pitching_batch_bg import DURATION, stride
from analyze_pitching_batch_ar import PKH, samples
from analyze_pitching_batch_t import FP, ID, PY, SPEED, load

OUT = PY / "pitching_batch_bi_outputs"


def confirm_negative(name, source, poi, predictors, counts):
    """Same frozen split as BG confirm(), but the primary coefficient must be negative."""
    fields = ["session", SPEED, *predictors]
    data = pd.read_csv(PY / source, usecols=[ID, *fields, "within_included"],
                       dtype={ID: str}).set_index(ID, verify_integrity=True)
    pd.testing.assert_frame_equal(data[["session", SPEED]], poi[["session", SPEED]])
    complete = data.loc[data[fields].notna().all(axis=1), fields]
    within = data.index.isin(complete.index) & data.session.map(
        complete.session.value_counts()).ge(2)
    assert (len(complete), complete.session.nunique(), int(within.sum())) == counts
    metric = model(SPEED, *predictors)
    results = [estimates(complete, mode, metric) for mode in ("between", "within")]
    data["split"] = pd.Series(index=data.index, dtype="string")
    roster = np.sort(complete.session.unique())
    for label, half in zip(("first", "check"),
                           np.array_split(np.random.default_rng(0).permutation(roster), 2)):
        selected = complete.loc[complete.session.isin(half)]
        data.loc[selected.index, "split"] = label
        results.append(estimates(selected, "between", metric).assign(mode=label))
    summary = pd.concat(results, ignore_index=True)
    primary = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
    summary["confirmation_passed"] = bool(
        primary.loc[["first", "check"], "estimate"].lt(0).all()
        and primary.at["check", "high"] < 0)
    batch.save(name, data, summary, predictors[0])


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    confirm_negative("q206_fp_lead_ankle_confirm",
                     "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv",
                     poi, ("fp_lead_ankle_deg", "fp_lead_knee_deg"), (411, 100, 411))
    height = load("metadata.csv", "session_height_m").set_index(ID, verify_integrity=True)
    assert set(height.index) == set(poi.index) and height.session_height_m.gt(1).all()
    data = poi.join(samples(poi, "landmarks", (PKH,), ("centerofmass_z",), ("pkh_com_z_m",)))
    data = stride(data.join(height))
    data["pkh_com_rel_height"] = data.pkh_com_z_m / data.session_height_m
    assert np.isfinite(data.pkh_com_rel_height).all()
    batch.analyze("q207_pkh_com_height_speed", data, SPEED, "pkh_com_rel_height", DURATION)
    values = samples(poi, "joint_velos", (FP, FP), ("pelvis_velo_z", "torso_velo_z"),
                     ("fp_pelvis_rot_deg_s", "fp_torso_rot_deg_s"))
    data = poi.join(values.drop(columns=FP))
    assert np.isfinite(data[["fp_pelvis_rot_deg_s", "fp_torso_rot_deg_s"]]).all().all()
    batch.analyze("q208_fp_pelvis_rotation_speed", data, SPEED,
                  "fp_pelvis_rot_deg_s", "fp_torso_rot_deg_s")
    uncontrolled = data[["session", SPEED, "fp_pelvis_rot_deg_s"]]
    res = pd.concat([estimates(uncontrolled, m, model(SPEED, "fp_pelvis_rot_deg_s"))
                     for m in ("between", "within")])
    res.to_csv(OUT / "q208_fp_pelvis_rotation_speed_uncontrolled_summary.csv", index=False)
    for r in res.loc[res.term.eq("fp_pelvis_rot_deg_s")].itertuples():
        print(f"q208 uncontrolled {r.mode}: {r.estimate:+.4f} [{r.low:+.4f}, {r.high:+.4f}]")


if __name__ == "__main__":
    main()
