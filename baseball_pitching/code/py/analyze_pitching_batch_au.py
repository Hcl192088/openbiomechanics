"""Run the five pre-specified questions in gap-map order."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import MASS, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, prior, velocity
from analyze_pitching_batch_ar import PKH, STRIDE, integrals, samples
from analyze_pitching_batch_t import BR, FP, ID, MER, MIR, PY, SHOULDER, SPEED, groups, load

OUT = PY / "pitching_batch_au_outputs"


def analyze(name, data, target, predictors, frozen=False):
    fields = ["session", target, *predictors]
    complete = data.dropna(subset=fields)[fields]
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
    primary = summary.loc[summary.term.eq(predictors[0])].set_index("mode")
    if frozen:
        summary["confirmation_passed"] = (
            primary.loc[["first", "check"], "estimate"].gt(0).all()
            and primary.at["check", "low"] > 0
        )
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv", index=False)
    for row in primary.itertuples():
        print(f"{name} {row.Index} {row.estimate:+.6f} "
              f"[{row.low:+.6f}, {row.high:+.6f}] {row.pitches}/{row.pitchers}", flush=True)


def confirm(name, source, target, *predictors):
    data = prior(f"pitching_batch_at_outputs/{source}_pitches.csv",
                 "session", target, *predictors, "within_included")
    analyze(name, data, target, predictors, frozen=True)


def landmark_velocity(poi, events, coordinate, label):
    signals = groups("landmarks", *events, coordinate)
    assert set(signals) == set(poi.index)
    rows = []
    for key, trace in signals.items():
        stamps = trace[list(events)].iloc[0].to_dict()
        time = trace.time.to_numpy()
        index, = event_frames(time, [stamps[events[0]]])
        values = trace[coordinate].to_numpy()
        has_neighbors = 0 < index < len(time) - 1
        rows.append({ID: key, **stamps, coordinate: values[index],
                     label: velocity(values, time, index) if has_neighbors else np.nan,
                     "velocity_exclusion": "" if has_neighbors else "event at boundary"})
    return pd.DataFrame(rows).set_index(ID, verify_integrity=True)


def stride(poi):
    data = poi[["session", FP, "stride_length"]].join(
        landmark_velocity(poi, (PKH,), "centerofmass_z", "pkh_up_m_s"))
    # Same percent-of-height conversion as batch AR.
    data[STRIDE] = 100 * data.stride_length
    data["pkh_down_m_s"] = -data.pop("pkh_up_m_s")
    data["pkh_fp_ms"] = 1000 * (data[FP] - data[PKH])
    assert data.pkh_fp_ms.gt(0).all()
    analyze("q138_pkh_stride", data, STRIDE,
            ("pkh_down_m_s", "centerofmass_z", "pkh_fp_ms"))


def glove(poi):
    elbow = samples(poi, "joint_angles", (FP,), ("glove_elbow_angle_x",), ("fp_glove_deg",))
    torso = samples(poi, "joint_velos", (FP, MER), ("torso_velo_z", "torso_velo_z"),
                    ("fp_torso_deg_s", "mer_torso_deg_s"))
    data = poi[["session"]].join(torso).join(elbow[["fp_glove_deg"]])
    data["fp_mer_ms"] = 1000 * (data[MER] - data[FP])
    assert data.fp_mer_ms.gt(0).all()
    analyze("q139_glove_torso", data, "mer_torso_deg_s",
            ("fp_glove_deg", "fp_torso_deg_s", "fp_mer_ms"))


def follow_through(poi):
    wrist = landmark_velocity(poi, (BR, MIR), "wrist_jc_x", "br_wrist_x_m_s")
    data = poi[["session", MASS, SPEED]].join(wrist)
    data["br_mir_ms"] = 1000 * (data[MIR] - data[BR])
    assert data.br_mir_ms.gt(0).all()
    integrals(data, "energy_flow", SHOULDER, BR, MIR, "shoulder_net_J_kg")
    analyze("q140_wrist_shoulder", data, "shoulder_net_J_kg",
            ("br_wrist_x_m_s", SPEED, "br_mir_ms"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", FP, SPEED, "stride_length").set_index(
        ID, verify_integrity=True)
    mass = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert set(mass.index) == set(poi.index)
    poi = poi.join(mass)
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi[MASS].gt(0).all()
    if stage != "last":
        confirm("q136_knee_braking", "q133_knee_braking", "locked_negative_lead_Ns_kg",
                "fp_knee_deg", "fp_com_x_m_s", "fp_mer_ms")
        confirm("q137_pelvis_torso", "q134_pelvis_torso", "br_torso_deg_s",
                "mer_pelvis_deg_s", "mer_torso_deg_s", "mer_br_ms")
        stride(poi)
    if stage != "first":
        glove(poi)
        follow_through(poi)


if __name__ == "__main__":
    main()
