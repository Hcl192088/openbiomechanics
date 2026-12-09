"""CF: compare the two public shoulder moment exports on native BR–MIR frames."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from analyze_pitching_batch_br import (
    DATA, ID, KEY, MOMENT_SIGNS, OFFICIAL, nrmse, read_signal,
    relative_frame, torso_angle_frame, xyz,
)

OUT = Path(__file__).with_name("pitching_batch_cf_outputs")
ARM = "shoulder_upper_arm"
THORAX = "shoulder_thorax"
POINTS = ("shoulder_jc", "elbow_jc", "thorax_prox", "thorax_dist")
SIGNS = tuple(product((1, -1), repeat=3))
# A dual-pass filter squares the amplitude response. Compensating the
# one-pass design preserves the stated -3 dB cutoff of the combined filter.
FILTERS = {
    f"order{order}_{'compensated' if compensated else 'nominal'}": butter(
        order,
        (360 / np.pi * np.arctan(np.tan(np.pi * 20 / 360)
         / (np.sqrt(2) - 1) ** (1 / (2 * order)))) if compensated else 20,
        fs=360, output="sos",
    )
    for order in (2, 4)
    for compensated in (False, True)
}
FILTER = FILTERS["order4_nominal"]


def apply(rotation, vectors):
    return (rotation @ vectors[..., None])[..., 0]


def load():
    frame = read_signal("energy_flow", [OFFICIAL, "BR_time", "MIR_time"])
    for name, columns in (
        ("forces_moments", [column for label in (ARM, THORAX)
                            for kind in ("moment", "force") for column in xyz(f"{label}_{kind}")]),
        ("joint_angles", xyz("shoulder_angle") + xyz("torso_angle")),
        ("joint_velos", xyz("shoulder_velo")),
        ("landmarks", [column for point in POINTS for column in xyz(point)]),
    ):
        signal = read_signal(name, columns)
        count = len(frame)
        frame = frame.merge(signal, on=KEY, validate="one_to_one")
        if len(frame) != count or len(signal) != count:
            raise ValueError(f"{name} time keys differ from energy_flow")
    poi = pd.read_csv(DATA / "poi" / "poi_metrics.csv", usecols=[ID, "p_throws", "session"])
    frame = frame.merge(poi, on=ID, validate="many_to_one", how="left").sort_values(KEY)
    if frame[["p_throws", "session"]].isna().any().any():
        raise ValueError("Missing POI metadata")
    return frame


def filtered(values, indices, sos=FILTER):
    result = np.full_like(values, np.nan)
    for index in indices:
        finite = np.isfinite(values[index]).all(axis=1)
        runs = np.split(index[finite], np.flatnonzero(np.diff(index[finite]) != 1) + 1)
        for run in runs:
            if len(run) > 15:
                result[run] = sosfiltfilt(sos, values[run], axis=0)
    return result


def filter_improvement(group, phase, hand, original, corrected, target):
    """Paired NRMSE reduction, resampling pitchers as clusters."""
    before = np.sum((original[phase] - target[phase]) ** 2, axis=1)
    after = np.sum((corrected[phase] - target[phase]) ** 2, axis=1)
    scale = np.sum(target[phase] ** 2, axis=1)
    sums = pd.DataFrame(dict(session=group.loc[phase, "session"].to_numpy(),
                             before=before, after=after, scale=scale))
    totals = sums.groupby("session").sum().to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(totals), size=(2000, len(totals)))
    base, filtered_error, reference = totals[draws].sum(axis=1).T
    improvement = np.sqrt(base / reference) - np.sqrt(filtered_error / reference)
    low, high = np.quantile(improvement, [0.025, 0.975])
    return dict(hand=hand, pitchers=len(totals),
                nrmse_reduction=np.sqrt(before.sum() / scale.sum()) - np.sqrt(after.sum() / scale.sum()),
                ci_low=low, ci_high=high)


def analyze(group, hand):
    def get(name):
        return group[xyz(name)].to_numpy()

    phase = group.time.between(group.BR_time, group.MIR_time).to_numpy()
    if not np.isfinite(group.loc[phase].select_dtypes("number")).all().all():
        raise ValueError("Missing BR–MIR input")
    rotation = relative_frame(get("shoulder_angle"), hand)
    lab = torso_angle_frame(get("torso_angle"), hand)
    to_thorax = lab.transpose(0, 2, 1)
    arm_sign, thorax_sign = MOMENT_SIGNS[hand]
    arm_raw = get(f"{ARM}_moment")
    arm = apply(rotation, arm_raw * arm_sign)
    thorax_raw = get(f"{THORAX}_moment")
    thorax = thorax_raw * thorax_sign
    arm_force, thorax_force = get(f"{ARM}_force"), get(f"{THORAX}_force")
    rows = []

    def compare(name, left, right, **details):
        residual = left[phase] - right[phase]
        if not np.isfinite(residual).all():
            raise ValueError(f"Nonfinite residual: {name}")
        row = dict(hand=hand, test=name, residual_rms=np.linalg.norm(residual) / np.sqrt(phase.sum()),
                   normalized_residual=np.linalg.norm(residual) / np.linalg.norm(right[phase]), **details)
        rows.append(row)
        return row["normalized_residual"]

    compare("moment_vector_BR_signs", arm, thorax)
    compare("moment_magnitude", np.linalg.norm(arm, axis=1), np.linalg.norm(thorax, axis=1))
    compare("force_magnitude", np.linalg.norm(arm_force, axis=1), np.linalg.norm(thorax_force, axis=1))
    # Infer the two force export signs from agreement under the independent kinematic rotation.
    def force_error(signs):
        a, t = signs
        return nrmse(apply(rotation[phase], arm_force[phase] * a), thorax_force[phase] * t)

    a, t = min(product(SIGNS, repeat=2), key=force_error)
    force = thorax_force * t
    arm_force_in_thorax = apply(rotation, arm_force * a)
    compare("force_best_signs", apply(rotation, arm_force * a), force, arm_sign=a, thorax_sign=t)
    delta = arm - thorax
    unit_force = force / np.linalg.norm(force, axis=1, keepdims=True)
    parallel = np.sum(unit_force * delta, axis=1, keepdims=True) * unit_force
    compare("reference_point_lower_bound_any_r", thorax + parallel, thorax)
    shoulder, elbow, prox, dist = (get(name) for name in POINTS)
    lever_arms = {
        "upper_arm_proximal": np.zeros_like(shoulder),
        "upper_arm_midpoint": (elbow - shoulder) / 2,
        "thorax_proximal": prox - shoulder,
        "thorax_midpoint": (prox + dist) / 2 - shoulder,
        "thorax_distal": dist - shoulder,
    }
    for name, offset in lever_arms.items():
        transport = np.cross(apply(to_thorax, offset), force)
        for direction in (1, -1):
            compare(f"reference_{name}", arm - direction * transport, thorax, direction=direction)
    compare("opposite_segment", -arm, thorax)
    for a, t in product(SIGNS, repeat=2):
        compare("moment_axis_signs", apply(rotation, arm_raw * a), thorax_raw * t,
                arm_sign=a, thorax_sign=t)
    # Gravity-only contrast, per kg of upper-arm mass, about the shoulder.
    gravity = np.cross((elbow - shoulder) / 2, [0, 0, -9.81])
    gravity = apply(to_thorax, gravity)
    gain = np.sum(delta[phase] * gravity[phase]) / np.sum(gravity[phase] ** 2)
    compare("gravity_midpoint_best_constant_mass", arm - gain * gravity, thorax,
            signed_fitted_mass_kg=gain)

    indices = group.groupby(ID, sort=False).indices.values()
    arm_lp, thorax_lp = filtered(arm, indices), filtered(thorax, indices)
    compare("extra_20Hz_on_arm_in_thorax_frame", arm_lp, thorax)
    compare("extra_20Hz_on_thorax", arm, thorax_lp)
    compare("extra_20Hz_on_both_in_thorax_frame", arm_lp, thorax_lp)
    compare("20Hz_in_arm_frame_before_rotation", apply(rotation, filtered(arm_raw * arm_sign, indices)),
            thorax)
    compare("moment_magnitude_after_20Hz", np.linalg.norm(arm_lp, axis=1), np.linalg.norm(thorax, axis=1))

    arm_force_unit = arm_force_in_thorax / np.linalg.norm(arm_force_in_thorax, axis=1, keepdims=True)
    parallel = np.sum(arm_force_unit * delta, axis=1, keepdims=True) * arm_force_unit
    compare("reference_point_lower_bound_using_arm_force", thorax + parallel, thorax)
    for label, left, right in (("moment", arm, thorax), ("force", arm_force_in_thorax, force)):
        x, y = left[phase], right[phase]
        gain = np.sum(x * y) / np.sum(x ** 2)
        compare(f"{label}_constant_gain", left * gain, right, gain=gain)
    power_rows = []
    relative = np.radians(get("shoulder_velo")) * (-1 if hand == "L" else 1)
    official = group.loc[phase, OFFICIAL].to_numpy()
    to_arm = rotation.transpose(0, 2, 1)
    candidates = {"arm": arm_raw * arm_sign, "thorax": apply(to_arm, thorax)}
    for name, sos in FILTERS.items():
        smooth = filtered(arm, indices, sos)
        compare(f"arm_rotated_then_20Hz_{name}", smooth, thorax)
        compare(f"force_arm_rotated_then_20Hz_{name}", filtered(arm_force_in_thorax, indices, sos), force)
        candidates[f"arm_torque_filtered_in_thorax_{name}"] = apply(to_arm, smooth)
    # Compare filtering torque before multiplication with filtering the powers
    # after multiplication. Only the total has an official reference.
    candidates = {name: moment * relative for name, moment in candidates.items()}
    for name, sos in FILTERS.items():
        candidates[f"arm_axis_powers_filtered_{name}"] = filtered(candidates["arm"], indices, sos)
    for name, axes in candidates.items():
        power = axes[phase].sum(axis=1)
        if not np.isfinite(power).all():
            raise ValueError(f"Nonfinite reconstructed power: {name}")
        power_rows.append(dict(hand=hand, candidate=name, nrmse=nrmse(power, official),
                               r=np.corrcoef(power, official)[0, 1]))
    print(f"{hand}: {group.loc[phase, ID].nunique()} pitches, {phase.sum()} frames")
    return rows, power_rows, filter_improvement(group, phase, hand, arm, arm_lp, thorax)


def main():
    rows, powers, improvements = [], [], []
    for hand, group in load().groupby("p_throws"):
        diagnostics, power, improvement = analyze(group, hand)
        improvements.append(improvement)
        rows.extend(diagnostics)
        powers.extend(power)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "moment_diagnostics.csv", index=False)
    pd.DataFrame(powers).to_csv(OUT / "power_validation.csv", index=False)
    pd.DataFrame(improvements).to_csv(OUT / "filter_improvement.csv", index=False)


if __name__ == "__main__":
    main()




