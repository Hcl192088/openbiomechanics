"""Five pitching-mechanism questions using the published OBP signals."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_q import bootstrap, r

PY = Path(__file__).resolve().parent
DATA = PY.parents[1] / "data"
OUT = PY / "pitching_batch_t_outputs"
ID = "session_pitch"
SPEED = "pitch_speed_mph"
FP, MER, BR, MIR = "fp_poi_time", "MER_time", "BR_time", "MIR_time"
KNEE, SHOULDER, ELBOW = [f"{j}_energy_generated" for j in ("lead_knee", "shoulder", "elbow")]
TRANSFER = ["shoulder_energy_transfer_stp", "shoulder_energy_transfer_jfp"]
GLOVE = "thorax_dist_glove_seg_pwr"
UPPER = "glove_upper_arm_prox_seg_pwr"
GLOVE_NET = "glove_shoulder_energy_generated"
CHECK_COLUMNS = [f"{j}_{kind}_fp_br" for j in ("lead_knee", "shoulder", "elbow")
                 for kind in ("generation", "absorption")]
AXES = ["x", "y", "z"]


def load(path, *columns):
    return pd.read_csv(DATA / path, usecols=[ID, *columns], dtype={ID: str})


def groups(name, *columns):
    frame = load(f"full_sig/{name}.csv", "time", *columns)
    assert not frame.duplicated([ID, "time"]).any()
    return {key: group.sort_values("time") for key, group in frame.groupby(ID)}


def window(g, start, end, columns):
    # Public event times can differ from their matching frame by rounding.
    t = g.time.to_numpy()
    assert t[0] - .00015 <= start < end <= t[-1] + .00015
    inside = (t > start) & (t < end)
    times = np.r_[start, t[inside], end]
    values = np.column_stack([np.interp(times, t, g[c]) for c in columns])
    if not np.isfinite(values).all():
        raise ValueError("missing power in window")
    return times, values


def positive(t, p):
    # Insert zero crossings so clipping a linearly interpolated signal preserves its area.
    a, b = p[:-1], p[1:]
    dt = np.diff(t)
    same = (a >= 0) == (b >= 0)
    pieces = np.empty_like(dt)
    pieces[same] = (np.maximum(a[same], 0) + np.maximum(b[same], 0)) * dt[same] / 2
    pieces[~same] = np.maximum(a[~same], b[~same])**2 * dt[~same] / (2 * abs(b[~same] - a[~same]))
    return pieces.sum()


def signed(t, p):
    return np.trapezoid(p, t)


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def report(name, rows, poi, columns, metric, exclusions):
    frame = pd.DataFrame(rows).merge(poi[[ID, "session", SPEED]].reset_index(drop=True), on=ID, validate="one_to_one")
    assert len(frame) + len(exclusions) == len(poi)
    assert len(set(frame[ID]) | {row[ID] for row in exclusions}) == len(poi)
    save(frame, f"{name}_pitches")
    save(pd.DataFrame(exclusions, columns=[ID, "reason"]), f"{name}_excluded")
    result = bootstrap(frame, [*columns, SPEED], metric)
    save(result, f"{name}_stats")
    print(f"{name}: {len(frame)} pitches, {frame.session.nunique()} pitchers, {len(exclusions)} exclusions")


def work_and_speed(names):
    def metric(x):
        result = {f"mean_{name}": x[:, i].mean() for i, name in enumerate(names)}
        result.update({f"r_{name}_speed": r(x[:, i], x[:, -1])
                       for i, name in enumerate(names)})
        return result
    return metric


def main():
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", "p_throws", SPEED, FP, *CHECK_COLUMNS,
               "max_shoulder_external_rotation", "max_torso_rotational_velo").set_index(ID, drop=False)
    load_mass = load("metadata.csv", "session_mass_kg").set_index(ID).session_mass_kg
    assert poi.index.is_unique and load_mass.index.is_unique
    power = [KNEE, SHOULDER, ELBOW, *TRANSFER, GLOVE, UPPER, GLOVE_NET]
    energy = groups("energy_flow", FP, MER, BR, MIR, *power)
    velocity = groups("joint_velos", "torso_velo_z")
    angles = groups("joint_angles", "shoulder_angle_z")
    points = [f"{p}_jc_{a}" for p in ("shoulder", "wrist") for a in AXES]
    marker = groups("landmarks", BR, *points)
    release_columns = [f"{part}_{a}_m" for part in ("shoulder", "wrist_relative_to_shoulder") for a in AXES]
    force_peaks = pd.read_csv(PY / "pitching_batch_def_outputs/d_pitches.csv",
                              usecols=[ID, "resultant_ms", "reversal_ms"], dtype={ID: str}).set_index(ID)

    records = {name: [] for name in ("knee", "glove", "mer", "decel", "release")}
    excluded = {name: [] for name in records}
    validation = []
    for key, row in poi.iterrows():
        g = energy[key]
        fp, mer, br, mir = g[[FP, MER, BR, MIR]].iloc[0]
        assert abs(fp - row[FP]) < .00015 and fp < mer < br
        assert abs(marker[key][BR].iloc[0] - br) < .00015
        mass = load_mass.loc[key]
        assert np.isfinite(mass) and mass > 0
        t_mark = marker[key].time.to_numpy()
        i = np.argmin(abs(t_mark - br))
        assert abs(t_mark[i] - br) < .00015
        shoulder, wrist = marker[key][points].iloc[i].to_numpy().reshape(2, 3)
        assert row.p_throws in ("L", "R")
        if row.p_throws == "L":
            shoulder[1] *= -1
            wrist[1] *= -1
        assert np.isfinite(np.r_[shoulder, wrist]).all()
        records["release"].append({ID: key, **dict(zip(release_columns, np.r_[shoulder, wrist - shoulder]))})

        try:
            full_t, full_p = window(g, fp, br, power)
        except ValueError as error:
            for name in ("knee", "glove", "mer", "decel"):
                excluded[name].append({ID: key, "reason": str(error)})
            continue

        val = {ID: key}
        for i, joint in enumerate(("lead_knee", "shoulder", "elbow")):
            for kind, sign in (("generation", 1), ("absorption", -1)):
                col = f"{joint}_{kind}_fp_br"
                val[col + "_reconstructed"] = positive(full_t, sign * full_p[:, i])
                val[col + "_poi"] = row[col]
        val["glove_balance_rmse_W"] = np.sqrt(np.mean((full_p[:, 5] + full_p[:, 6] - full_p[:, 7])**2))
        angle = angles[key]
        val["mer_angle_deg"] = np.interp(mer, angle.time, angle.shoulder_angle_z)
        val["poi_mer_angle_deg"] = row.max_shoulder_external_rotation
        v = velocity[key]
        vt, vv = window(v, fp, br, ["torso_velo_z"])
        peak = vt[vv[:, 0].argmax()]
        val["torso_peak"] = vv.max()
        val["poi_torso_peak"] = row.max_torso_rotational_velo
        validation.append(val)

        if key in force_peaks.index:
            f = force_peaks.loc[key]
            split = min(br, fp + f.resultant_ms / 1000)
            pre = 0.0
            if fp < split:
                pre_t, pre_p = window(g, fp, split, [KNEE])
                pre = signed(pre_t, pre_p[:, 0]) / mass
            post = 0.0
            if split < br:
                post_t, post_p = window(g, split, br, [KNEE])
                post = signed(post_t, post_p[:, 0]) / mass
            record = {ID: key, "peak_ms": f.resultant_ms,
                      "net_pre_Jkg": pre, "net_post_Jkg": post}
            if np.isfinite(f.reversal_ms) and f.reversal_ms < f.resultant_ms:
                turn_t, turn_p = window(g, fp + f.reversal_ms / 1000, split, [KNEE])
                record["net_reversal_to_peak_Jkg"] = signed(turn_t, turn_p[:, 0]) / mass
            records["knee"].append(record)
        else:
            excluded["knee"].append({ID: key, "reason": "missing force peak"})

        if fp < peak < br:
            a, p = window(g, fp, peak, [GLOVE])
            b, q = window(g, peak, br, [GLOVE])
            pre, post = signed(a, p[:, 0]) / mass, signed(b, q[:, 0]) / mass
            records["glove"].append({ID: key, "pre_Jkg": pre, "post_Jkg": post,
                                     "post_minus_pre_Jkg": post-pre,
                                     "pre_Wkg": pre/(peak-fp), "post_Wkg": post/(br-peak),
                                     "peak_ms": (peak-fp)*1000})
        else:
            excluded["glove"].append({ID: key, "reason": "thorax peak at FP/BR boundary"})

        a, p = window(g, fp, mer, TRANSFER)
        b, q = window(g, mer, br, TRANSFER)
        records["mer"].append({ID: key, "mer_deg": row.max_shoulder_external_rotation,
                               "pre_Jkg": positive(a, p.sum(axis=1))/mass,
                               "post_Jkg": positive(b, q.sum(axis=1))/mass,
                               "pre_duration_ms": (mer-fp)*1000, "post_duration_ms": (br-mer)*1000})

        if not np.isfinite(mir) or not br < mir <= g.time.iloc[-1] + .00015:
            excluded["decel"].append({ID: key, "reason": "BR to MIR window unavailable"})
            continue
        try:
            a, p = window(g, br, mir, [SHOULDER, ELBOW])
        except ValueError as error:
            excluded["decel"].append({ID: key, "reason": str(error)})
            continue
        shoulder, elbow = [positive(a, -y)/mass for y in p.T]
        records["decel"].append({ID: key, "shoulder_abs_Jkg": shoulder,
                                 "elbow_abs_Jkg": elbow, "shoulder_minus_elbow_Jkg": shoulder-elbow,
                                 "duration_ms": (mir-br)*1000})

    checks = pd.DataFrame(validation)
    save(checks, "signal_validation")
    for col in CHECK_COLUMNS:
        correlation = r(checks[col + "_reconstructed"], abs(checks[col + "_poi"]))
        print(f"{col}: reconstruction r={correlation:.3f}")
        if "_absorption_" in col:
            assert correlation > .8, col
    assert r(checks.mer_angle_deg, checks.poi_mer_angle_deg) > .99
    assert r(checks.torso_peak, checks.poi_torso_peak) > .95
    assert checks.glove_balance_rmse_W.max() < .01
    print(f"Glove segment balance median RMSE {checks.glove_balance_rmse_W.median():.4g} W")

    for name, columns in {
        "knee": ["net_pre_Jkg", "net_post_Jkg"],
        "glove": ["pre_Wkg", "post_Wkg", "post_minus_pre_Jkg", "pre_Jkg", "post_Jkg"],
        "decel": ["shoulder_abs_Jkg", "elbow_abs_Jkg", "shoulder_minus_elbow_Jkg"],
    }.items():
        report(name, records[name], poi, columns, work_and_speed(columns), excluded[name])

    knee = pd.DataFrame(records["knee"]).dropna(subset=["net_reversal_to_peak_Jkg"])
    knee = knee.merge(poi[[ID, "session", SPEED]].reset_index(drop=True), on=ID, validate="one_to_one")
    save(bootstrap(knee, ["net_reversal_to_peak_Jkg", SPEED],
                   lambda x: {"mean_Jkg": x[:, 0].mean(), "r_speed": r(x[:, 0], x[:, 1])}),
         "knee_reversal_stats")

    def mer_metric(x):
        degree, pre, post, dt_pre, dt_post, speed = x.T
        # Use duration-residualized work to test whether window length accounts for the contrast.
        design = np.column_stack([np.ones(len(x)), dt_pre, dt_post])
        z = x[:, :3] - design @ np.linalg.lstsq(design, x[:, :3], rcond=None)[0]
        a, b = r(degree, pre), r(degree, post)
        ar, br = r(z[:, 0], z[:, 1]), r(z[:, 0], z[:, 2])
        return {"r_pre": a, "r_post": b, "r_pre_minus_post": a-b,
                "r_pre_adjust_time": ar, "r_post_adjust_time": br, "r_diff_adjust_time": ar-br,
                "r_mer_speed": r(degree, speed)}

    report("mer", records["mer"], poi,
           ["mer_deg", "pre_Jkg", "post_Jkg", "pre_duration_ms", "post_duration_ms"],
           mer_metric, excluded["mer"])

    def release_metric(x):
        shoulder = x[:, :3]
        relative = x[:, 3:6]
        a = shoulder - shoulder.mean(axis=0)
        b = relative - relative.mean(axis=0)
        total = np.mean((a+b)**2, axis=0)
        contributions = np.stack([(a*a).mean(axis=0), (b*b).mean(axis=0), 2*(a*b).mean(axis=0)])
        assert np.allclose(contributions.sum(axis=0), total)
        result = {}
        for j, axis in enumerate(AXES):
            result[f"wrist_sd_{axis}_cm"] = 100*np.sqrt(total[j])
            for i, term in enumerate(("shoulder", "relative", "covariance")):
                result[f"{term}_{axis}_share"] = contributions[i, j]/total[j]
            result[f"wrist_{axis}_r_speed"] = r(a[:, j]+b[:, j], x[:, -1])
        return result

    report("release", records["release"], poi, release_columns, release_metric, excluded["release"])


if __name__ == "__main__":
    main()
