"""Batch AO: five locked questions from the audited gap map."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_s as arm
from analyze_pitching_batch_ae import GRF, HEIGHT, MASS, STRIDE, TORSO, WRIST, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_t import (
    BR, FP, ID, MER, PY, SPEED, TRANSFER, groups, load, positive, window,
)

OUT = PY / "pitching_batch_ao_outputs"
PKH = "pkh_time"
ELBOW = "elbow_transfer_fp_br"
LEAN = "vx_sagittal_lean"
LOSS = "trunk_base_vx_loss_fp_br"
GLOVE = "glove_pre_Wkg"
BRAKE = "brake_Nkg"
FORCE = "lead_Nkg"
WRIST_SPEED = "br_wrist_m_s"
DURATION = "fp_br_ms"
TILT = "mer_br_lateral_deg"
ADVANCE = "pelvis_advance_ms"
TIMING = "mer_br_ms"
BR_X = "br_wrist_x_m_s"
MER_X = "mer_wrist_x_m_s"
FIN = "br_FIN_m_s"


def prior(path, *columns):
    return pd.read_csv(PY / path, usecols=[ID, *columns], dtype={ID: str}).set_index(
        ID, verify_integrity=True)


def velocity(points, time, i):
    assert 0 < i < len(time) - 1
    v = (points[i + 1] - points[i - 1]) / (time[i + 1] - time[i - 1])
    assert np.isfinite(v).all()
    return v


def event_row(g, fp):
    events = g[[PKH, FP, MER, BR]].iloc[0]
    assert events[PKH] < events[FP] < events[MER] < events[BR]
    np.testing.assert_allclose(events[FP], fp, atol=.00015, rtol=0)
    return events


def release(poi, include_fin):
    if include_fin:
        alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
        shift = alignment.loc[alignment.position_rmse_mm.idxmin(), "shift_frames"]
        assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
        paths = arm.load_input_table().set_index(ID, verify_integrity=True)
        eligible = pd.read_csv(arm.OUT / "S3_per_pitch.csv", usecols=[ID], dtype={ID: str})[ID]
        assert eligible.is_unique and set(eligible) <= set(paths.index) <= set(poi.index)
        eligible = set(eligible)
    rows = []
    markers = groups("landmarks", PKH, FP, MER, BR, *WRIST)
    assert set(markers) == set(poi.index)
    for key, g in markers.items():
        events = event_row(g, poi.at[key, FP])
        time = g.time.to_numpy()
        mer, br = event_frames(time, events[[MER, BR]].to_numpy())
        points = g[WRIST].to_numpy()
        wrist = velocity(points, time, br)
        row = {ID: key, **events.to_dict(), WRIST_SPEED: np.linalg.norm(wrist),
               BR_X: wrist[0], MER_X: velocity(points, time, mer)[0]}
        if include_fin and key in eligible:
            clock, raw = arm.raw(paths.at[key, "c3d_path"])
            label = poi.at[key, "p_throws"] + "FIN"
            marker, _ = arm.aligned(time, clock + shift * arm.DT, {label: raw[label]})
            row[FIN] = np.linalg.norm(velocity(marker[label], time, br))
        rows.append(row)
    data = pd.DataFrame(rows).set_index(ID)
    data[DURATION] = 1000 * (data[BR] - data[FP])
    data[TIMING] = 1000 * (data[BR] - data[MER])
    return poi.drop(columns=FP).join(data)


def regression(frame, target, predictors):
    x = frame[list(predictors)].to_numpy()
    scales = x.std(axis=0)
    assert np.all(scales > 0)
    design = x / scales
    coefficients, _, rank, _ = np.linalg.lstsq(design, frame[target], rcond=None)
    assert rank == len(predictors)
    return dict(zip(predictors, coefficients))


def model(target, *predictors):
    return lambda frame: regression(frame, target, predictors)


def mediation(frame):
    controls = (DURATION, TORSO)
    mediators = (TILT, WRIST_SPEED)
    b = regression(frame, SPEED, (GLOVE, *mediators, *controls))
    total = regression(frame, SPEED, (GLOVE, *controls))[GLOVE]
    result = {"total": total, "remaining": b[GLOVE]}
    for m in mediators:
        a = regression(frame, m, (GLOVE, *controls))[GLOVE]
        result[f"a_{m}"] = a
        result[f"b_{m}"] = b[m]
        result[f"indirect_{m}"] = a * b[m] / frame[m].to_numpy().std()
    np.testing.assert_allclose(total, result["remaining"] +
                               sum(result[f"indirect_{m}"] for m in mediators), atol=1e-9)
    return result


def report(name, data, columns, models, modes=("between", "within")):
    fields = list(dict.fromkeys(["session", *columns]))
    data = data[fields].copy()
    assert not np.isinf(data[fields[1:]]).any().any()
    data["included"] = data[fields].notna().all(axis=1)
    sample = data.loc[data.included, fields]
    counts = sample.session.value_counts()
    data["within_included"] = data.included & data.session.map(counts).ge(2)
    results = pd.concat([
        estimates(sample, mode, metric).assign(model=label)
        for mode in modes for label, metric in models.items()
    ], ignore_index=True)
    data.reset_index().to_csv(OUT / f"{name}_pitches.csv", index=False)
    results.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(f"{name}: {len(sample)} pitches, {len(counts)} pitchers", flush=True)


def first(data):
    glove = prior("pitching_batch_t_outputs/glove_pitches.csv", "pre_Wkg", "peak_ms")
    angles = groups("joint_angles", MER, BR, "torso_angle_y")
    assert set(angles) == set(data.index)
    tilt = {}
    for key, g in angles.items():
        events = data.loc[key, [MER, BR]].to_numpy(dtype=float)
        np.testing.assert_allclose(g[[MER, BR]].iloc[0], events, atol=.00015, rtol=0)
        mer, br = event_frames(g.time.to_numpy(), events)
        tilt[key] = g.torso_angle_y.iat[br] - g.torso_angle_y.iat[mer]
    sample = data.join(glove.rename(columns={"pre_Wkg": GLOVE}))
    sample[TILT] = pd.Series(tilt)
    sample["peak_minus_mer_ms"] = sample.peak_ms - 1000 * (sample[MER] - sample[FP])
    print(f"Q106: {(sample.peak_minus_mer_ms > .15).sum()} glove windows end after MER", flush=True)
    report("q106_glove_paths", sample,
           [GLOVE, TILT, WRIST_SPEED, SPEED, DURATION, TORSO, "peak_minus_mer_ms"],
           {"parallel_paths": mediation})

    controls = (MASS, HEIGHT, WRIST_SPEED, ELBOW)
    report("q107_braking", data, [BRAKE, SPEED, *controls],
           {"unadjusted_same_sample": model(SPEED, BRAKE),
            "adjusted": model(SPEED, BRAKE, *controls)}, ("between",))

    lean = prior("pitching_batch_def_outputs/e_pitches.csv", LEAN)
    loss = prior("trunk_base_ahead_of_com_outputs/per_pitch.csv", LOSS)
    assert set(lean.index) <= set(data.index) and set(loss.index) <= set(data.index)
    predictors = (STRIDE, FORCE, TORSO)
    report("q108_stride_trunk", data.join(lean).join(loss), [*predictors, LEAN, LOSS],
           {target: model(target, *predictors) for target in (LEAN, LOSS)})


def last(data):
    predictors = (TIMING, BR_X, FIN, MER_X)
    report("q109_timing_ball", data, [SPEED, *predictors],
           {"ball_speed": model(SPEED, *predictors)})

    advance = prior("pitching_batch_u_outputs/u7_pitches.csv", "advance_ms")
    assert set(advance.index) <= set(data.index)
    energy = groups("energy_flow", PKH, FP, MER, *TRANSFER)
    assert set(energy) == set(data.index)
    work = {}
    for key, g in energy.items():
        pkh, fp, mer = data.loc[key, [PKH, FP, MER]].to_numpy(dtype=float)
        np.testing.assert_allclose(g[[PKH, FP, MER]].iloc[0], [pkh, fp, mer],
                                   atol=.00015, rtol=0)
        try:
            time, watts = window(g, pkh, mer, TRANSFER)
        except ValueError as error:
            if str(error) != "missing power in window":
                raise
            print(f"Q110 excluded {key}: {error}", flush=True)
            continue
        work[key] = positive(time, watts.sum(axis=1)) / data.at[key, MASS]
    sample = data.join(advance.rename(columns={"advance_ms": ADVANCE}))
    sample["pkh_fp_ms"] = 1000 * (sample[FP] - sample[PKH])
    sample["fp_mer_ms"] = 1000 * (sample[MER] - sample[FP])
    sample["pre_mer_Jkg"] = pd.Series(work)
    predictors = (ADVANCE, "pkh_fp_ms", DURATION)
    report("q110_pelvis_cocking", sample, [*predictors, "fp_mer_ms", "pre_mer_Jkg"],
           {target: model(target, *predictors) for target in ("fp_mer_ms", "pre_mer_Jkg")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("first", "last", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", "p_throws", FP, SPEED, TORSO,
               STRIDE, GRF, "lead_grf_x_max", ELBOW).set_index(ID, verify_integrity=True)
    poi = poi.join(load("metadata.csv", MASS, HEIGHT).set_index(ID, verify_integrity=True))
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert poi[MASS].gt(0).all() and poi[HEIGHT].gt(0).all()
    assert poi.p_throws.isin(["L", "R"]).all()
    poi[BRAKE] = poi.lead_grf_x_max / poi[MASS]
    poi[FORCE] = poi[GRF] / poi[MASS]
    data = release(poi, include_fin=stage != "first")
    if stage != "last":
        first(data)
    if stage != "first":
        last(data)


if __name__ == "__main__":
    main()
