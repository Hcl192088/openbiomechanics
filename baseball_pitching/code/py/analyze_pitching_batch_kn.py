"""FP-to-BR audit and exploratory analyses K–N, using the active OBP CSVs."""
from itertools import product
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from analyze_shoulder_speed_sources import basis

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
KEY = ["session_pitch", "time"]
EVENTS = ["fp_poi_time", "BR_time"]
SPEED = "pitch_speed_mph"
MASS = "session_mass_kg"
AXES = "xyz"
FP = {
    **{f"{segment}_{name}": f"{segment}_angle_{axis}"
       for segment in ("pelvis", "torso")
       for name, axis in zip(("anterior_tilt", "lateral_tilt", "rotation"), AXES)},
    "rotation_hip_shoulder_separation": "torso_pelvis_angle_z",
    **{f"{side}_{name}": f"{side}_angle_{axis}"
       for side in ("shoulder", "glove_shoulder")
       for name, axis in zip(("horizontal_abduction", "abduction", "external_rotation"), AXES)},
    "elbow_flexion": "elbow_angle_x", "elbow_pronation": "elbow_angle_z",
}
BR = {name: col for name, col in FP.items() if name.startswith("torso_")}
POINTS = ("rear_hip", "lead_hip", "thorax_prox", "thorax_dist", "thorax_ap",
          "shoulder_jc", "glove_shoulder_jc", "wrist_jc", "elbow_jc")
SEP = ["torso_pelvis_angle_" + axis for axis in AXES]
POI = pd.read_csv(DATA / "poi/poi_metrics.csv").set_index("session_pitch", verify_integrity=True)
META = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", MASS]).set_index(
    "session_pitch", verify_integrity=True)


def read(name, columns):
    return pd.read_csv(DATA / "full_sig" / (name + ".csv"), usecols=KEY + list(columns))


def save(part, name, rows):
    out = HERE / "pitching_batch_kn_outputs" / part
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def attach(rows):
    df = pd.DataFrame(rows).join(POI[["session", "p_throws", SPEED, "arm_slot"]],
                                 on="session_pitch").join(META, on="session_pitch")
    assert df[["session", SPEED, MASS]].notna().all().all()
    return df


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def residual(y, x):
    design = np.column_stack([np.ones(len(y)), x])
    return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]


def summarize(df, columns, estimate, **labels):
    groups = [g[columns].to_numpy(float) for _, g in df.groupby("session")]
    assert np.isfinite(np.concatenate(groups)).all()
    means = [g.mean(axis=0) for g in groups]
    centered = [g - m for g, m in zip(groups, means)]
    draws = np.random.default_rng(0).integers(0, len(groups), (2000, len(groups)))
    for level, values in (("between", [m[None, :] for m in means]), ("within", centered)):
        point = np.atleast_1d(estimate(np.concatenate(values), level))
        samples = np.array([estimate(np.concatenate([values[i] for i in draw]), level)
                            for draw in draws]).reshape(2000, len(point))
        intervals = np.quantile(samples, [.025, .975], axis=0)
        for component, (value, lo, hi) in enumerate(zip(point, *intervals)):
            yield dict(**labels, component=component, level=level, estimate=value,
                       lo=lo, hi=hi, pitches=len(df), pitchers=len(groups))


def association(df, x, y=SPEED, adjusted=False):
    def estimate(values, level):
        a, b = values[:, :2].T
        if adjusted and level == "between":
            a, b = [residual(v, values[:, 2:]) for v in (a, b)]
        return corr(a, b)
    return list(summarize(df, [x, y] + ([MASS] if adjusted else []), estimate,
                          predictor=x, outcome=y, mass_adjusted_between=adjusted))


def phase(g):
    t = g.time.to_numpy()
    fp, br = g[EVENTS].iloc[0]
    indices = [int(np.argmin(np.abs(t - event))) for event in (fp, br)]
    assert indices[0] < indices[1] and np.max(np.abs(t[indices] - [fp, br])) < .0014
    return g.iloc[indices[0]:indices[1] + 1]


def point(g, name):
    return g[[name + "_" + a for a in AXES]].to_numpy()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def tilt(x):
    return np.degrees(np.arctan2(x[..., 0], x[..., 2]))


def kinematics():
    angle = read("joint_angles", sorted(set(FP.values()) | set(SEP)) + EVENTS)
    lm = read("landmarks", [p + "_" + a for p in POINTS for a in AXES])
    data = angle.merge(lm, on=KEY, validate="one_to_one")
    assert len(data) == len(angle) == len(lm)
    return data.sort_values(KEY)


def part_k(data):
    event_rows, rows = [], []
    for pitch, g in data.groupby("session_pitch"):
        g = phase(g)
        poi = POI.loc[pitch]
        hand = poi.p_throws
        for event, mapping, row in (("fp", FP, g.iloc[0]), ("br", BR, g.iloc[-1])):
            for name, col in mapping.items():
                field = name + "_" + event
                reference = poi[field]
                event_rows.append(dict(session_pitch=pitch, hand=hand, event=event, poi=field,
                                       signal=col, expected=reference, observed=row[col],
                                       error=row[col] - reference))
        line = point(g, "thorax_dist") - (point(g, "rear_hip") + point(g, "lead_hip")) / 2
        anatomical = basis(point(g, "thorax_prox"), point(g, "thorax_dist"), point(g, "thorax_ap"))
        metrics = dict(session_pitch=pitch, torso_x=g.torso_angle_x.iloc[-1],
                       line_lean=tilt(line[-1]), thorax_lean=tilt(anatomical[-1, :, 2]))
        mirror = np.diag([1, -1, 1])
        hip = unit(point(g, "lead_hip") - point(g, "rear_hip"))
        for segment in ("pelvis", "torso"):
            angles = g[[segment + "_angle_" + a for a in "zyx"]].to_numpy()
            for order in ("ZYX", "zyx"):
                mat = Rotation.from_euler(order, angles, degrees=True).as_matrix()
                for label, rot in (("raw", mat), ("mirror", mirror @ mat @ mirror)):
                    if segment == "pelvis":
                        agreement = np.abs(np.sum(rot[:, :, 0] * hip, axis=1))
                    else:
                        agreement = np.sum(rot[:, :, 2] * anatomical[:, :, 2], axis=1)
                        if label == ("mirror" if hand == "L" else "raw"):
                            metrics["euler_lean_" + order] = tilt(rot[-1, :, 2])
                    metrics[f"{segment}_{order}_{label}_axis_cos"] = np.median(agreement)
        rows.append(metrics)
    events = pd.DataFrame(event_rows)
    events["abs_error"] = events.error.abs()
    agreement = events.groupby(["event", "poi", "signal", "hand"]).agg(
        pitches=("session_pitch", "size"), mean_error=("error", "mean"),
        mae=("abs_error", "mean"), max_abs=("abs_error", "max")).reset_index()
    save("K", "event_errors", events)
    save("K", "agreement", agreement)
    df = attach(rows)
    save("K", "per_pitch", df)
    save("K", "frame_cosines", df.groupby("p_throws")[
        [c for c in df if c.endswith("_axis_cos")]].median().reset_index())
    lean_cols = ["line_lean", "torso_x", "thorax_lean", "euler_lean_ZYX", "euler_lean_zyx"]
    effects = [row for col in lean_cols for adjusted in (False, True)
               for row in association(df, col, adjusted=adjusted)]
    def contrast(v, level):
        line, torso, speed, mass = v.T
        if level == "between":
            line, torso, speed = [residual(x, mass) for x in (line, torso, speed)]
        return corr(line, speed) - corr(torso, speed)
    effects += list(summarize(df, ["line_lean", "torso_x", SPEED, MASS], contrast,
                              predictor="line_minus_torso_r", outcome=SPEED,
                              mass_adjusted_between=True))
    save("K", "lean_effects", effects)
    save("K", "pooled_legacy_comparison", [
        dict(metric=col, r=df[col].corr(df[SPEED])) for col in lean_cols])
    audit = []
    scripts = sorted(HERE.rglob("*.py"))
    for script in scripts:
        source = script.read_text(encoding="utf-8-sig")
        if script == Path(__file__).resolve():
            continue
        if re.search(r"\b(?:torso|pelvis)_angle_", source) and "landmarks" in source:
            audit.append(dict(script=str(script.relative_to(HERE)),
                              lines=" ".join(str(n) for n, line in enumerate(source.splitlines(), 1)
                                             if re.search(r"angle_|landmarks|p_throws|mirror", line))))
    save("K", "script_candidates", audit)
    print(f"K: {len(df)} pitches, {len(agreement)} field/hand checks, {len(scripts)} scripts screened")


def part_l():
    moment_names = ["rear_hip_pelvis_moment", "rear_hip_rear_thigh_moment"]
    velocities = ["rear_hip_velo", "pelvis_velo"]
    power_names = ["rear_hip_energy_generated", "rear_hip_energy_transfer_jfp",
                   "pelvis_rearhip_seg_pwr"]
    energy = read("energy_flow", EVENTS + power_names)
    data = energy.merge(read("forces_moments", [n + "_" + a for n in moment_names for a in AXES]),
                        on=KEY, validate="one_to_one").merge(
        read("joint_velos", [n + "_" + a for n in velocities for a in AXES]),
        on=KEY, validate="one_to_one")
    assert len(data) == len(energy)
    data = data.sort_values(KEY)
    available = [phase(g) for _, g in data.groupby("session_pitch")
                 if not g.pelvis_rearhip_seg_pwr.isna().all()]
    w = pd.concat(available).copy()
    assert w.notna().all().all()
    w["hand"] = w.session_pitch.map(POI.p_throws)
    checks, reconstructed = [], []
    for hand, g in w.groupby("hand"):
        for name, velocity, target, axes in (
            ("pelvis_stp", "pelvis_velo",
             g.pelvis_rearhip_seg_pwr - g.rear_hip_energy_transfer_jfp,
             ("tilt", "obliquity", "rotation")),
            ("relative_hip", "rear_hip_velo", g.rear_hip_energy_generated,
             ("extension", "abduction", "rotation")),
        ):
            for moment in moment_names[:1] if name == "pelvis_stp" else moment_names:
                axis_products = point(g, moment) * np.radians(point(g, velocity))
                candidates = []
                for signs in product((1, -1), repeat=3):
                    predicted = (axis_products * signs).sum(axis=1)
                    error = predicted - target
                    candidates.append((np.sqrt(np.mean(error**2)), signs, corr(predicted, target)))
                rmse, signs, r = min(candidates)
                nrmse = rmse / np.sqrt(np.mean(target**2))
                checks.append(dict(hand=hand, quantity=name, moment=moment, signs=str(signs),
                                   r=r, rmse_w=rmse, nrmse=nrmse))
                if (name == "pelvis_stp" and r >= .95) or (name == "relative_hip" and r >= .99 and nrmse < .10):
                    prefix = name if name == "pelvis_stp" else name + "_" + moment
                    reconstructed.append(pd.DataFrame(axis_products * signs, index=g.index,
                                                      columns=[prefix + "_" + a for a in axes]))
    save("L", "validation", checks)
    components = pd.concat([pd.concat([d for d in reconstructed if col in d])[col]
                            for col in sorted({c for d in reconstructed for c in d})], axis=1)
    components = components.dropna(axis=1)
    assert len(components.columns) == 6, "Expected both handedness groups to validate both three-axis sums"
    w = w.join(components)
    movement = {"extension": ("x", 1), "internal_rotation": ("z", -1)}
    for direction, (axis, sign) in movement.items():
        axis_name = "extension" if axis == "x" else "rotation"
        power = w["relative_hip_rear_hip_rear_thigh_moment_" + axis_name]
        moving = sign * w["rear_hip_velo_" + axis] > 0
        w[direction + "_motion"] = power.where(moving, 0)
        w[direction + "_opposite_motion"] = power.where(~moving, 0)
    w["pelvis_jfp"] = w.rear_hip_energy_transfer_jfp
    rows = []
    for pitch, g in w.groupby("session_pitch"):
        cols = [*components, "pelvis_jfp", "pelvis_rearhip_seg_pwr", "rear_hip_energy_generated",
                *[c for c in w if c.endswith("_motion")]]
        row = dict(session_pitch=pitch)
        for col in cols:
            p = g[col].to_numpy()
            for label, values in (("net", p), ("positive", p.clip(0)), ("negative", p.clip(max=0))):
                row[col + "_" + label] = np.trapezoid(values, g.time)
        rows.append(row)
    df = attach(rows)
    lean = pd.read_csv(HERE / "forward_lean_pelvis_vs_lumbar_outputs/per_pitch.csv",
                       usecols=["session_pitch", "jfp_pelvis_tilt"])
    df = df.merge(lean, on="session_pitch", validate="one_to_one")
    assert len(df) == len(rows)
    save("L", "per_pitch", df)
    effects = [row for c in df if c.endswith("_net") for y in (SPEED, "jfp_pelvis_tilt")
               for row in association(df, c, y, adjusted=True)]
    save("L", "effects", effects)
    covariance = []
    for outcome in (SPEED, "jfp_pelvis_tilt"):
        def covariances(v, level):
            if level == "between":
                v = np.column_stack([residual(col, v[:, -1]) for col in v[:, :-1].T])
            matrix = np.cov(v[:, :5], rowvar=False)
            return matrix[:4, 4]
        terms = ["pelvis_jfp_net", "pelvis_stp_tilt_net", "pelvis_stp_obliquity_net",
                 "pelvis_stp_rotation_net"]
        covariance += [dict(row, term=terms[row["component"]]) for row in
                       summarize(df, terms + [outcome, MASS], covariances, outcome=outcome)]
    save("L", "pelvis_budget_covariances", covariance)
    print(f"L: {len(df)} pitches, {df.session.nunique()} pitchers, {len(components.columns)} validated axes")


def part_mn(data):
    shoulder_rows, slot_rows = [], []
    for pitch, g in data.groupby("session_pitch"):
        g = phase(g)
        t = g.time.to_numpy()
        shoulder, glove, prox, dist, ap = [point(g, p) for p in
                                          ("shoulder_jc", "glove_shoulder_jc", "thorax_prox",
                                           "thorax_dist", "thorax_ap")]
        anatomical = basis(prox, dist, ap)[:, :, 1]
        across = unit(shoulder - glove)
        up = (shoulder + glove) / 2 - dist
        up = unit(up - (up * across).sum(axis=1, keepdims=True) * across)
        shoulder_ap = np.cross(across, up)
        shoulder_ap *= np.sign((shoulder_ap * anatomical).sum(axis=1, keepdims=True))
        local = ((shoulder - dist) * anatomical).sum(axis=1)
        shoulder_local = ((shoulder - dist) * shoulder_ap).sum(axis=1)
        backward = int(np.argmin(local))
        ha, er = [g["shoulder_angle_" + a].to_numpy() for a in "xz"]
        ha_peak, er_peak = np.argmax(ha), np.argmax(er)
        row = dict(session_pitch=pitch, back_depth_mm=1000 * (local[0] - local[backward]),
                   shoulder_frame_depth_mm=1000 * (shoulder_local[0] - shoulder_local.min()),
                   net_back_mm=1000 * (local[0] - local[-1]),
                   ha_peak_deg=ha[ha_peak], er_peak_deg=er[er_peak],
                   ha_change_deg=ha[ha_peak] - ha[0], er_change_deg=er[er_peak] - er[0],
                   back_minus_ha_ms=1000 * (t[backward] - t[ha_peak]),
                   back_minus_er_ms=1000 * (t[backward] - t[er_peak]),
                   trace_r_ha=corr(local, ha), trace_r_er=corr(local, er))
        shoulder_rows.append(row)
        fore = (point(g, "wrist_jc") - point(g, "elbow_jc"))[-1]
        slot_rows.append(dict(session_pitch=pitch,
                              forearm_elevation_br=np.degrees(np.arctan2(fore[2], abs(fore[1]))),
                              sagittal=g[SEP[0]].abs().max(),
                              coronal=g[SEP[1]].abs().max(), rotation=g[SEP[2]].max()))
    shoulder = attach(shoulder_rows)
    jfp = pd.read_csv(HERE / "shoulder_speed_sources_outputs/per_pitch.csv",
                      usecols=["session_pitch", "jfp_shoulder_rel_thorax"])
    paired = shoulder.merge(jfp, on="session_pitch", validate="one_to_one")
    save("M", "per_pitch", shoulder.merge(jfp, on="session_pitch", how="left", validate="one_to_one"))
    effects = [row for c in ("ha_peak_deg", "er_peak_deg", "ha_change_deg", "er_change_deg",
                             "shoulder_frame_depth_mm") for row in association(shoulder, c, "back_depth_mm")]
    effects += association(shoulder, "back_depth_mm", adjusted=True)
    effects += association(paired, "back_depth_mm", "jfp_shoulder_rel_thorax", adjusted=True)
    effects += association(paired, "jfp_shoulder_rel_thorax", adjusted=True)

    def angle_fit(values, level):
        depth = values[:, 0]
        return 1 - np.var(residual(depth, values[:, 1:])) / np.var(depth)

    effects += list(summarize(shoulder, ["back_depth_mm", "ha_change_deg", "er_change_deg"],
                              angle_fit, predictor="joint_angle_r2", outcome="back_depth_mm"))
    save("M", "effects", effects)
    print(f"M: {len(shoulder)} pitches; original JFP matched for {len(paired)} pitches")
    part_n(attach(slot_rows))


def part_n(df):
    assert df.arm_slot.notna().all()
    means = df.groupby("session").arm_slot.mean()
    low, high = means.quantile([1/3, 2/3])
    df["slot_group"] = df.session.map(pd.cut(means, [-np.inf, low, high, np.inf],
                                             labels=["low", "three-quarter", "high"]))
    save("N", "per_pitch", df)
    save("N", "cut_points", [dict(low_upper_deg=low, middle_upper_deg=high)])
    effects = association(df, "arm_slot", "forearm_elevation_br")
    for plane in ("sagittal", "coronal", "rotation"):
        for group, subset in df.groupby("slot_group", observed=True):
            effects.extend(dict(row, slot_group=group) for row in association(subset, plane))
        def interaction(values, level):
            separation, slot, speed = values.T
            separation = (separation - separation.mean()) / separation.std()
            slot = (slot - slot.mean()) / slot.std()
            design = np.column_stack([np.ones(len(slot)), separation, slot, separation * slot])
            return np.linalg.lstsq(design, speed, rcond=None)[0][-1]
        effects += list(summarize(df, [plane, "arm_slot", SPEED], interaction,
                                  predictor=plane, outcome=SPEED, slot_group="interaction"))
    save("N", "effects", effects)
    print(f"N: {len(means)} pitchers; POI slot tertiles = {low:.2f}, {high:.2f} deg")


def follow_up():
    from analyze_pitching_batch_ghi import mediation, output, read_signal

    force = read_signal("force_plate", ["lead_force_x", *EVENTS])
    force = force.loc[force.time.between(force.fp_poi_time, force.BR_time)]
    exposure = "native_braking_peak_N"
    peak = force.groupby("session_pitch").lead_force_x.max().rename(exposure)
    hand_groups = {
        "hand_base": ["COM", "COM->pelvis", "pelvis->lower_trunk"],
        "hand_upper_trunk": ["lower->upper_trunk", "upper_trunk->shoulder"],
        "hand_arm": ["upper_arm", "forearm", "hand"],
    }
    hand = output("hand_velocity_link_chain", "link_terms_at_br",
                  ["hand_vx", *[c for group in hand_groups.values() for c in group]])
    for name, cols in hand_groups.items():
        hand[name] = hand[cols].sum(axis=1)
    np.testing.assert_allclose(hand[list(hand_groups)].sum(axis=1), hand.hand_vx)
    slowdown = "trunk_base_vx_loss_fp_br"
    trunk = output("trunk_base_ahead_of_com", "per_pitch", [slowdown])
    lean = output("pelvis_tilt_drivers", "per_pitch", ["jfp_pelvis_tilt"])
    com = output("lead_grf_sources", "per_pitch", ["com_drop"])
    df = POI[["session", SPEED, "max_torso_rotational_velo"]].join(
        peak, how="inner").join([META, hand, trunk, lean, com])
    baseline = ["jfp_pelvis_tilt", "com_drop", "max_torso_rotational_velo"]
    rows = mediation(df, exposure, baseline + ["hand_vx", slowdown], "total_hand", scale=100)
    rows += mediation(df, exposure, baseline + [*hand_groups, slowdown], "hand_components", scale=100)
    save("H_followup", "per_pitch", df.reset_index())
    save("H_followup", "paths", rows)
    print(f"H follow-up: {len(df)} pitches, {df.session.nunique()} pitchers")


def main():
    import sys

    requested = set(sys.argv[1:] or ["K", "L", "M", "N", "H"])
    if requested & {"K", "M", "N"}:
        data = kinematics()
    if "K" in requested:
        part_k(data)
    if "L" in requested:
        part_l()
    if requested & {"M", "N"}:
        part_mn(data)


    if "H" in requested:
        follow_up()

if __name__ == "__main__":
    main()



