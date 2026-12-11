"""Redo q16 thorax angular-momentum closure with landmark-derived arm loads.

Primary landmarks are the project's 360 Hz, fourth-order zero-phase 20 Hz
low-pass ``landmarks.csv``.  Velocities and accelerations use second-order
central differences on each pitch's actual time vector.  Left-handed axial
statistics follow the project convention: project onto the thorax long axis
and reverse the sign for left-handers.  Full 3D vectors remain in lab
coordinates; a separate M=diag(1,-1,1) reflection check verifies the left-hand
long-axis result.

Outputs are deliberately limited to the requested reproducible CSVs.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_u as prior
import analyze_pitching_batch_v as batch_v
import analyze_pitching_batch_w2 as batch_w2
import analyze_pitching_batch_q as batch_q
import analyze_pitching_batch_br as batch_br
from audit_segment_velocity_frames import export_signs, torso_angle_frame
from analyze_arm_torque_torso_lag import (
    MARKER_TOL_S,
    W3_END_REL_FP_S,
    W3_START_REL_FP_S,
    window_indices,
)
from analyze_pitching_batch_t import groups
import arm_kinematic_dynamics as arm_kin


ID = batch_v.ID
FP, PKH, BR = batch_v.FP, batch_v.PKH, batch_v.BR
MASS = batch_v.MASS
SPEED = batch_v.SPEED
OUT_DIR = HERE / "thorax_budget_kinematic_arms_outputs"
DATA_DIR = HERE.parents[1] / "data"

THORAX_POINTS = ("thorax_prox", "thorax_dist", "thorax_ap")
ARM_POINTS = {
    "pitching": ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc"),
    "glove": ("glove_shoulder_jc", "glove_elbow_jc", "glove_wrist_jc", "glove_hand_jc"),
}
SHOULDERS = ("pitching", "glove")
JFP_POWER = {
    "pitching": "shoulder_energy_transfer_jfp",
    "glove": "glove_shoulder_energy_transfer_jfp",
}
UPPER_SEGMENT_POWER = {
    "pitching": "thorax_dist_seg_pwr",
    "glove": "thorax_dist_glove_seg_pwr",
}
ENERGY_COLUMNS = [*JFP_POWER.values(), *UPPER_SEGMENT_POWER.values()]
PITCHING_THORAX_MOMENT_COLUMNS = [f"shoulder_thorax_moment_{axis}" for axis in "xyz"]
PITCHING_TORSO_VELOCITY_COLUMNS = [f"torso_velo_{axis}" for axis in "xyz"]
PITCHING_ANGLE_COLUMNS = [*arm.xyz("torso_angle", "shoulder_angle")]
PITCHING_AXIS_LABELS = {
    "x": "horizontal_abduction_adduction",
    "y": "abduction_adduction",
    "z": "external_internal_rotation",
}
Q16_COM_FRACTION = 0.50
Q16_HALF_WINDOW_S = 0.020
BOOT_REPS = 2000
BOOT_SEED = 0
FILTER_SENSITIVITY_HZ = (15.0, 25.0)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"STOP: {message}")


def _require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    _require(not missing, f"missing required columns in {source}: {missing}")


def _point(frame: pd.DataFrame, name: str) -> np.ndarray:
    return arm.point(frame, name)


def _build_thorax_basis(
    thorax_prox: np.ndarray,
    thorax_dist: np.ndarray,
    thorax_ap: np.ndarray,
) -> np.ndarray:
    """Exact q16 basis: columns are medio-lateral, anterior, long axis."""
    axial = thorax_prox - thorax_dist
    axial_norm = np.linalg.norm(axial, axis=1)
    if not np.isfinite(axial_norm).all() or (axial_norm <= 1e-9).any():
        raise ValueError("degenerate thorax long-axis landmarks")
    axial = axial / axial_norm[:, None]
    anterior = thorax_ap - (thorax_prox + thorax_dist) / 2.0
    anterior -= np.einsum("ij,ij->i", anterior, axial)[:, None] * axial
    anterior_norm = np.linalg.norm(anterior, axis=1)
    if not np.isfinite(anterior_norm).all() or (anterior_norm <= 1e-9).any():
        raise ValueError("degenerate thorax anterior-axis landmarks")
    anterior = anterior / anterior_norm[:, None]
    medial_lateral = np.cross(anterior, axial)
    basis = np.stack((medial_lateral, anterior, axial), axis=2)
    if not np.isfinite(basis).all():
        raise ValueError("nonfinite thorax basis")
    return basis


def _thorax_angular_state(
    time_s: np.ndarray,
    thorax_prox: np.ndarray,
    thorax_dist: np.ndarray,
    thorax_ap: np.ndarray,
    inertia_diag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use q16's landmark basis and existing project angular-velocity helper."""
    basis = _build_thorax_basis(thorax_prox, thorax_dist, thorax_ap)
    omega = arm.angular_velocity(basis)
    local_omega = np.einsum("nji,nj->ni", basis, omega)
    angular_momentum = np.einsum("nij,nj->ni", basis, local_omega * inertia_diag)
    if not (np.isfinite(omega).all() and np.isfinite(angular_momentum).all()):
        raise ValueError("nonfinite thorax angular velocity or angular momentum")
    return basis, omega, angular_momentum


def _event_indices(g: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    time_s = g["time"].to_numpy(float)
    events = {}
    for name in (PKH, FP, BR):
        value = float(g[name].iloc[0])
        index = prior.event_index(time_s, value)
        if not (0 <= index < len(time_s)):
            raise ValueError(f"invalid {name} index {index}")
        events[name] = index
    if not events[PKH] < events[FP] < events[BR]:
        raise ValueError(f"events are not ordered PKH < fp_poi_time < BR_time: {events}")
    return time_s, events


def _integral(values: np.ndarray, time_s: np.ndarray, a: int, b: int, label: str) -> np.ndarray:
    if not (0 <= a < b < len(time_s)):
        raise ValueError(f"invalid {label} window indices {a}:{b}")
    segment = np.asarray(values, dtype=float)[a : b + 1]
    if not np.isfinite(segment).all():
        raise ValueError(f"nonfinite {label} samples in indices {a}:{b}")
    return np.trapezoid(segment, time_s[a : b + 1], axis=0)


def _finite_window(values: np.ndarray, a: int, b: int, label: str) -> None:
    if not np.isfinite(np.asarray(values, dtype=float)[a : b + 1]).all():
        raise ValueError(f"nonfinite {label} samples in indices {a}:{b}")


def _pelvis_side_lumbar(
    g: pd.DataFrame,
    pelvis_angle: pd.DataFrame,
    hip_kinetics: pd.DataFrame,
    checks: dict[str, pd.Series],
    handedness: str,
    body_mass_kg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return the prior q16 lower-side estimate and exact Batch-V vectors."""
    time_s = g["time"].to_numpy(float)
    _, rotation, omega, cosine = arm.pelvis_frames(
        g.join(pelvis_angle[arm.xyz("pelvis_angle")])
    , handedness)
    if not np.isfinite(cosine) or abs(cosine) < 0.99:
        raise ValueError(f"invalid pelvis long-axis projection cosine: {cosine}")

    hip_points = [_point(g, f"{side}_hip") for side in ("rear", "lead")]
    forces: list[np.ndarray] = []
    moments: list[np.ndarray] = []
    for side in ("rear", "lead"):
        for kind, destination, suffix in (
            ("force", forces, "force_signs"),
            ("moment", moments, "signs"),
        ):
            signs = np.asarray(ast.literal_eval(checks[kind][f"{side}_{handedness}_{suffix}"]), dtype=float)
            local = _point(hip_kinetics, f"{side}_hip_pelvis_{kind}") * signs
            if kind == "moment" and handedness == "L":
                local = local * np.array([-1.0, 1.0, -1.0])
            destination.append(np.einsum("nij,nj->ni", rotation, local))

    velocity = lambda x: np.gradient(x, time_s, axis=0, edge_order=2)
    velocity_batch_v = lambda x: np.gradient(x, arm.DT, axis=0, edge_order=2)
    midpoint = (hip_points[0] + hip_points[1]) / 2.0
    pelvis_com = midpoint + 0.04 * rotation[:, :, 2]
    thorax_joint = _point(g, "thorax_dist")
    gravity = np.array([0.0, 0.0, prior.GRAVITY])
    lumbar_force = 0.14 * body_mass_kg * (velocity(velocity(pelvis_com)) + gravity) - sum(forces)

    half_width = np.median(np.linalg.norm(hip_points[1] - hip_points[0], axis=1)) / 2.0
    semi_axes = np.array([half_width + 0.05, 0.10, 0.09])
    inertia = 0.14 * body_mass_kg / 5.0 * (np.sum(semi_axes**2) - semi_axes**2)
    local_omega = np.einsum("nji,nj->ni", rotation, omega)
    pelvis_h = np.einsum("nij,nj->ni", rotation, local_omega * inertia)
    hip_torques = [m + np.cross(point - pelvis_com, force)
                   for point, force, m in zip(hip_points, forces, moments)]
    lumbar_moment_q16 = (
        sum(hip_torques)
        - np.cross(thorax_joint - pelvis_com, lumbar_force)
        - velocity(pelvis_h)
    )

    # Reproduce Batch V's force and free-moment vectors exactly. Batch V uses
    # the nominal 360 Hz step, and its required free moment acts on the pelvis.
    lumbar_force_batch_v = (
        0.14 * body_mass_kg * (velocity_batch_v(velocity_batch_v(pelvis_com)) + gravity)
        - sum(forces)
    )
    lumbar_lever_batch_v = np.cross(thorax_joint - pelvis_com, lumbar_force_batch_v)
    lumbar_moment_on_pelvis_batch_v = (
        velocity_batch_v(pelvis_h) - sum(hip_torques) - lumbar_lever_batch_v
    )
    hand_sign = 1.0 if handedness == "R" else -1.0
    pelvis_long_axis_signed = rotation[:, :, 2] * hand_sign
    # Match Batch V's reported scalar exactly: endpoint axial momentum change
    # minus hip moments, lumbar force lever, and transport from the rotating
    # pelvis axis. Its row is not simply the trapezoidal integral of M dot z.
    pkh_index = prior.event_index(time_s, float(g[PKH].iloc[0]))
    fp_index = prior.event_index(time_s, float(g[FP].iloc[0]))
    batch_v_slice = slice(pkh_index, fp_index + 1)
    batch_v_integrate = lambda values: np.trapezoid(
        np.asarray(values)[batch_v_slice], time_s[batch_v_slice], axis=0
    )
    axial_change = (
        arm.dot(pelvis_h, pelvis_long_axis_signed)[fp_index]
        - arm.dot(pelvis_h, pelvis_long_axis_signed)[pkh_index]
    )
    rear_impulse, lead_impulse, lever_impulse = [
        batch_v_integrate(arm.dot(moment, pelvis_long_axis_signed))
        for moment in (*hip_torques, lumbar_lever_batch_v)
    ]
    transport_impulse = batch_v_integrate(
        arm.dot(pelvis_h, velocity_batch_v(pelvis_long_axis_signed))
    )
    batch_v_reported_required = float(
        (axial_change - rear_impulse - lead_impulse - lever_impulse - transport_impulse)
        / body_mass_kg
    )
    return (
        lumbar_force,
        lumbar_moment_q16,
        lumbar_force_batch_v,
        lumbar_moment_on_pelvis_batch_v,
        lumbar_lever_batch_v,
        pelvis_long_axis_signed,
        batch_v_reported_required,
    )


def _variant_positions(ctx: dict, cutoff_hz: float | None) -> dict[str, np.ndarray]:
    if cutoff_hz is None:
        return ctx["positions"]
    return {
        name: arm_kin.lowpass_positions(values, cutoff_hz)
        for name, values in ctx["positions"].items()
    }


def _compute_variant(
    ctx: dict,
    *,
    com_fraction: float = Q16_COM_FRACTION,
    arm_mass_scale: float = 1.0,
    extra_filter_cutoff_hz: float | None = None,
    model: str = "point_mass",
) -> tuple[dict, dict]:
    """Compute both shoulder loads and the requested thorax-side budgets."""
    t = ctx["time"]
    p = _variant_positions(ctx, extra_filter_cutoff_hz)
    center = p["thorax_dist"] + com_fraction * (p["thorax_prox"] - p["thorax_dist"])
    basis, omega, h_thorax = _thorax_angular_state(
        t,
        p["thorax_prox"],
        p["thorax_dist"],
        p["thorax_ap"],
        ctx["inertia_diag"],
    )

    loads: dict[str, dict] = {}
    for side, names in ARM_POINTS.items():
        pts = [p[name] for name in names]
        loads[side] = arm_kin.compute_arm_load(
            t,
            *pts,
            center,
            ctx["body_mass_kg"],
            mass_scale=arm_mass_scale,
            model=model,
            segment_lengths_m=ctx["segment_lengths_m"][side],
        )

    reaction_force_sum = sum(loads[s]["force_arm_on_thorax_N"] for s in SHOULDERS)
    shoulder_torque_sum = np.zeros((len(t), 3), dtype=float)
    for side, names in ARM_POINTS.items():
        shoulder = loads[side]["joint_centres_m"]["shoulder"]
        force = loads[side]["force_arm_on_thorax_N"]
        moment = loads[side]["moment_arm_on_thorax_about_shoulder_Nm"]
        shoulder_torque_sum += moment + np.cross(shoulder - center, force)

    thorax_mass = ctx["thorax_mass_kg"]
    gravity = np.array([0.0, 0.0, prior.GRAVITY])
    thorax_lumbar_force = (
        thorax_mass * (arm_kin.gradient(arm_kin.gradient(center, t), t) + gravity)
        - reaction_force_sum
    )
    thorax_force_lever = np.cross(p["thorax_dist"] - center, thorax_lumbar_force)
    required_free_moment_rate = (
        arm_kin.gradient(h_thorax, t) - shoulder_torque_sum - thorax_force_lever
    )

    hand_sign = 1.0 if ctx["p_throws"] == "R" else -1.0
    align = basis[ctx["events"][FP], :, 2] * hand_sign
    row = {
        "session_pitch": ctx["session_pitch"],
        "session": ctx["session"],
        "p_throws": ctx["p_throws"],
        "session_mass_kg": ctx["body_mass_kg"],
        "q16_com_fraction": com_fraction,
        "arm_mass_scale": arm_mass_scale,
        "model": model,
        "extra_filter_cutoff_hz": np.nan if extra_filter_cutoff_hz is None else extra_filter_cutoff_hz,
    }

    q16_ix = ctx["q16_ix"]
    if q16_ix is not None:
        lo, hi = q16_ix
        _finite_window(h_thorax, lo, hi, "thorax angular momentum")
        _finite_window(shoulder_torque_sum + thorax_force_lever, lo, hi, "thorax external shoulder and lumbar-force moments")
        _finite_window(thorax_lumbar_force, lo, hi, "thorax-side lumbar force")
        _finite_window(required_free_moment_rate, lo, hi, "q16 thorax-side lumbar free moment")
        trunk_delta = h_thorax[hi] - h_thorax[lo]
        required = trunk_delta - _integral(
            shoulder_torque_sum + thorax_force_lever, t, lo, hi, "q16 external moment"
        )
        row.update({
            "q16_trunk_delta_axial": float(trunk_delta @ align / ctx["body_mass_kg"]),
            "q16_trunk_delta_norm": float(np.linalg.norm(trunk_delta) / ctx["body_mass_kg"]),
            "q16_required_lumbar_axial": float(required @ align / ctx["body_mass_kg"]),
            "q16_required_lumbar_norm": float(np.linalg.norm(required) / ctx["body_mass_kg"]),
            "q16_required_lumbar_x": float(required[0] / ctx["body_mass_kg"]),
            "q16_required_lumbar_y": float(required[1] / ctx["body_mass_kg"]),
            "q16_required_lumbar_z": float(required[2] / ctx["body_mass_kg"]),
        })
        if ctx.get("pelvis_lumbar_force") is not None:
            found = _integral(ctx["pelvis_lumbar_moment"], t, lo, hi, "q16 pelvis-side lumbar moment")
            pelvis_force = ctx["pelvis_lumbar_force"]
            predicted = _integral(
                shoulder_torque_sum
                + np.cross(p["thorax_dist"] - center, pelvis_force)
                + ctx["pelvis_lumbar_moment"],
                t,
                lo,
                hi,
                "q16 predicted thorax moment",
            )
            residual = predicted - trunk_delta
            row.update({
                "q16_pelvis_found_lumbar_axial": float(found @ align / ctx["body_mass_kg"]),
                "q16_pelvis_found_lumbar_norm": float(np.linalg.norm(found) / ctx["body_mass_kg"]),
                "q16_predicted_thorax_axial": float(predicted @ align / ctx["body_mass_kg"]),
                "q16_predicted_thorax_norm": float(np.linalg.norm(predicted) / ctx["body_mass_kg"]),
                "q16_residual_axial": float(residual @ align / ctx["body_mass_kg"]),
                "q16_residual_norm": float(np.linalg.norm(residual) / ctx["body_mass_kg"]),
                "q16_residual_x": float(residual[0] / ctx["body_mass_kg"]),
                "q16_residual_y": float(residual[1] / ctx["body_mass_kg"]),
                "q16_residual_z": float(residual[2] / ctx["body_mass_kg"]),
            })

    pkh_fp_ix = ctx["pkh_fp_ix"]
    if pkh_fp_ix is not None:
        start, end = pkh_fp_ix
        _finite_window(h_thorax, start, end, "PKH-to-FP thorax angular momentum")
        _finite_window(shoulder_torque_sum + thorax_force_lever, start, end, "PKH-to-FP external moment")
        _finite_window(required_free_moment_rate, start, end, "PKH-to-FP thorax-side lumbar free moment")
        delta = h_thorax[end] - h_thorax[start]
        required_pkh_fp = delta - _integral(
            shoulder_torque_sum + thorax_force_lever,
            t,
            start,
            end,
            "PKH-to-FP thorax external moment",
        )
        row["pkh_fp_thorax_required_lumbar_axial"] = float(
            required_pkh_fp @ align / ctx["body_mass_kg"]
        )
        row["pkh_fp_thorax_required_lumbar_norm"] = float(
            np.linalg.norm(required_pkh_fp) / ctx["body_mass_kg"]
        )
        row["pkh_fp_thorax_required_lumbar_x"] = float(required_pkh_fp[0] / ctx["body_mass_kg"])
        row["pkh_fp_thorax_required_lumbar_y"] = float(required_pkh_fp[1] / ctx["body_mass_kg"])
        row["pkh_fp_thorax_required_lumbar_z"] = float(required_pkh_fp[2] / ctx["body_mass_kg"])

    return row, {
        "loads": loads,
        "basis": basis,
        "omega": omega,
        "center": center,
        "thorax_lumbar_force": thorax_lumbar_force,
        "thorax_force_lever": thorax_force_lever,
        "shoulder_torque_sum": shoulder_torque_sum,
        "required_free_moment_rate": required_free_moment_rate,
    }


def _power_correlations(ctx: dict, variant: dict) -> dict[str, float]:
    t = ctx["time"]
    fp, br = ctx["events"][FP], ctx["events"][BR]
    rows: dict[str, float] = {}
    for side in SHOULDERS:
        load = variant["loads"][side]
        shoulder = load["joint_centres_m"]["shoulder"]
        shoulder_velocity = arm_kin.gradient(shoulder, t)
        reaction_force = load["force_arm_on_thorax_N"]
        jfp = arm.dot(reaction_force, shoulder_velocity)
        force_prediction = -jfp
        force_official = ctx["energy"][JFP_POWER[side]]
        # The load is already the arm-on-thorax reaction moment. Its dot
        # product with thorax angular velocity is the torque power delivered
        # to the thorax, matching the official -M_thorax dot omega convention.
        moment_prediction = arm.dot(
            load["moment_arm_on_thorax_about_shoulder_Nm"], variant["omega"]
        )
        moment_official = ctx["energy"][UPPER_SEGMENT_POWER[side]] + ctx["energy"][JFP_POWER[side]]
        sl = slice(fp, br + 1)
        if not (
            np.isfinite(force_prediction[sl]).all()
            and np.isfinite(force_official[sl]).all()
            and np.isfinite(moment_prediction[sl]).all()
            and np.isfinite(moment_official[sl]).all()
        ):
            rows[f"{side}_force_power_r"] = np.nan
            rows[f"{side}_moment_power_r"] = np.nan
        else:
            rows[f"{side}_force_power_r"] = batch_q.r(force_prediction[sl], force_official[sl])
            rows[f"{side}_moment_power_r"] = batch_q.r(moment_prediction[sl], moment_official[sl])
        if side == "pitching":
            moment_local = np.einsum(
                "nji,nj->ni",
                ctx["pitching_humerus_basis"],
                load["moment_arm_on_thorax_about_shoulder_Nm"],
            )
            omega_local = np.einsum(
                "nji,nj->ni", ctx["pitching_humerus_basis"], variant["omega"]
            )
            model_axis_power = moment_local * omega_local
            official_torque_local = np.einsum(
                "nji,nj->ni",
                ctx["pitching_humerus_basis"],
                ctx["pitching_official_thorax_moment_lab"],
            )
            official_omega_local = np.einsum(
                "nji,nj->ni",
                ctx["pitching_humerus_basis"],
                ctx["pitching_official_torso_omega_lab"],
            )
            official_axis_power = -(official_torque_local * official_omega_local)
            for axis_index, axis in enumerate("xyz"):
                if np.isfinite(model_axis_power[sl, axis_index]).all() and np.isfinite(
                    official_axis_power[sl, axis_index]
                ).all():
                    rows[f"pitching_moment_power_axis_{axis}_r"] = batch_q.r(
                        model_axis_power[sl, axis_index], official_axis_power[sl, axis_index]
                    )
                else:
                    rows[f"pitching_moment_power_axis_{axis}_r"] = np.nan
    return rows


def _pkh_fp_common_axis_metrics(ctx: dict, variant: dict) -> dict[str, float]:
    """Project both lumbar free couples onto the same moving thorax axis."""
    start, end = ctx["pkh_fp_ix"]
    hand_sign = 1.0 if ctx["p_throws"] == "R" else -1.0
    common_axis = variant["basis"][:, :, 2] * hand_sign
    return {
        "thorax_free_moment_common_axis_J_kg": float(_integral(
            arm.dot(variant["required_free_moment_rate"], common_axis),
            ctx["time"], start, end, "thorax free moment on common thorax axis",
        ) / ctx["body_mass_kg"]),
        "minus_batchV_pelvis_free_moment_common_axis_J_kg": float(_integral(
            arm.dot(-ctx["batch_v_lumbar_moment_on_pelvis"], common_axis),
            ctx["time"], start, end, "minus Batch-V pelvis free moment on common thorax axis",
        ) / ctx["body_mass_kg"]),
        "thorax_force_lever_common_axis_J_kg": float(_integral(
            arm.dot(variant["thorax_force_lever"], common_axis),
            ctx["time"], start, end, "thorax lumbar force lever on common thorax axis",
        ) / ctx["body_mass_kg"]),
        "batchV_pelvis_force_lever_common_axis_J_kg": float(_integral(
            arm.dot(ctx["batch_v_lumbar_force_lever"], common_axis),
            ctx["time"], start, end, "Batch-V pelvis lumbar force lever on common thorax axis",
        ) / ctx["body_mass_kg"]),
    }


def _w3_reaction_impulse(ctx: dict, variant: dict, reference: float) -> tuple[float, float, float, float]:
    ix = ctx["w3_ix"]
    if ix is None:
        raise ValueError("missing FP-100ms to FP window")
    a, b = ix
    load = variant["loads"]["pitching"]
    moment = load["moment_arm_on_thorax_about_thorax_Nm"]
    impulse = _integral(moment, ctx["time"], a, b, "pitching-arm thorax reaction moment")
    axis = variant["basis"][ctx["events"][FP], :, 2]
    sign = 1.0 if ctx["p_throws"] == "R" else -1.0
    value = float(impulse @ (axis * sign) / ctx["rta_izz_kg_m2"])
    exact_impulse = arm_kin.momentum_balance_reaction_impulse(
        load, ctx["time"], variant["center"], a, b
    )
    exact_value = float(exact_impulse @ (axis * sign) / ctx["rta_izz_kg_m2"])

    mirror_error = np.nan
    mirror_reference_error = np.nan
    if ctx["p_throws"] == "L":
        points = ctx["positions"]
        m = arm_kin.MIRROR_M
        mirrored = arm_kin.compute_arm_load(
            ctx["time"],
            *[points[name] @ m.T for name in ARM_POINTS["pitching"]],
            variant["center"] @ m.T,
            ctx["body_mass_kg"],
        )
        mirrored_impulse = arm_kin.momentum_balance_reaction_impulse(
            mirrored,
            ctx["time"],
            variant["center"] @ m.T,
            a,
            b,
        )
        mirrored_axis = arm_kin.mirror_polar_vector(axis)
        mirrored_value = float(mirrored_impulse @ mirrored_axis / ctx["rta_izz_kg_m2"])
        mirror_error = abs(exact_value - mirrored_value)
        mirror_reference_error = abs(mirrored_value - reference)
    return value, exact_value, mirror_error, mirror_reference_error


def _bootstrap_rows(
    data: pd.DataFrame,
    columns: list[str],
    metric_fn,
) -> pd.DataFrame:
    result = batch_q.bootstrap(data, columns, metric_fn)
    result["bootstrap_reps"] = BOOT_REPS
    result["bootstrap_seed"] = BOOT_SEED
    return result


def _q16_metric(values: np.ndarray) -> dict[str, float]:
    x = dict(zip(Q16_STAT_COLUMNS, values.T))
    return {
        "r_required_vs_pelvis_found_axial": batch_q.r(x["required"], x["pelvis_found"]),
        "r_predicted_vs_trunk_delta_axial": batch_q.r(x["predicted"], x["trunk_delta"]),
        "mean_3d_residual_norm": float(np.mean(x["residual_norm"])),
    }


Q16_STAT_COLUMNS = ["required", "pelvis_found", "predicted", "trunk_delta", "residual_norm"]


def _pkh_fp_metric(values: np.ndarray) -> dict[str, float]:
    x = dict(zip(PKH_FP_STAT_COLUMNS, values.T))
    return {
        "r_thorax_vs_minus_batchV_pelvis_free_moment_common_axis": batch_q.r(
            x["thorax_free_common_axis"], x["minus_pelvis_free_common_axis"]
        ),
        "mean_difference_thorax_minus_minus_pelvis_free_moment_common_axis": float(np.mean(
            x["thorax_free_common_axis"] - x["minus_pelvis_free_common_axis"]
        )),
    }


PKH_FP_STAT_COLUMNS = ["thorax_free_common_axis", "minus_pelvis_free_common_axis"]


def _changed_conclusion(base: pd.Series, variant: pd.Series) -> bool:
    if not (np.isfinite(base.estimate) and np.isfinite(variant.estimate)):
        return True
    base_sig = bool(base.lo > 0 or base.hi < 0)
    variant_sig = bool(variant.lo > 0 or variant.hi < 0)
    return bool(np.sign(base.estimate) != np.sign(variant.estimate) or base_sig != variant_sig)


def _append_stats(
    destination: list[dict],
    result: pd.DataFrame,
    *,
    analysis: str,
    model: str,
    window: str,
    metrics: set[str],
    variant: str = "primary",
) -> None:
    selected = result[result.metric.isin(metrics)].copy()
    for row in selected.itertuples(index=False):
        if row.metric.startswith("mean_") and row.level != "between":
            continue
        destination.append({
            "analysis": analysis,
            "model": model,
            "variant": variant,
            "window": window,
            "level": row.level,
            "metric": row.metric,
            "estimate": row.estimate,
            "lo": row.lo,
            "hi": row.hi,
            "pitches": row.pitches,
            "pitchers": row.pitchers,
            "bootstrap_reps": BOOT_REPS,
            "bootstrap_seed": BOOT_SEED,
        })


def main() -> None:
    required_paths = [
        DATA_DIR / "full_sig" / "landmarks.csv",
        DATA_DIR / "full_sig" / "energy_flow.csv",
        DATA_DIR / "full_sig" / "forces_moments.csv",
        DATA_DIR / "full_sig" / "joint_velos.csv",
        DATA_DIR / "full_sig" / "joint_angles.csv",
        DATA_DIR / "poi" / "poi_metrics.csv",
        DATA_DIR / "metadata.csv",
        DATA_DIR / "poi" / "thorax_inertia_estimates.csv",
        HERE / "pitching_batch_v_outputs" / "v2_pitches.csv",
        HERE / "pitching_batch_v_outputs" / "v5_pitches.csv",
        HERE / "pitching_batch_v_outputs" / "v5_excluded.csv",
        HERE / "pitching_batch_w2_outputs" / "q16_pitches.csv",
        HERE / "pitching_batch_w2_outputs" / "q16_excluded.csv",
        HERE / "pitching_batch_w2_outputs" / "q16_stats.csv",
        HERE / "arm_torque_handedness_outputs" / "per_pitch.csv",
    ]
    for path in required_paths:
        _require(path.exists(), f"missing required input file: {path}")

    poi_raw = batch_w2.load("poi/poi_metrics.csv", "session", "p_throws", FP, SPEED)
    metadata = batch_w2.load("metadata.csv", MASS)
    _require_columns(poi_raw, [ID, "session", "p_throws", FP, SPEED], "poi_metrics.csv")
    _require_columns(metadata, [ID, MASS], "metadata.csv")
    poi = poi_raw.merge(metadata, on=ID, validate="one_to_one").set_index(ID)
    _require(not poi.index.duplicated().any(), "duplicate session_pitch in POI/metadata join")
    if not poi["p_throws"].isin(["R", "L"]).all():
        raise SystemExit("STOP: p_throws must be R or L for every included pitch")

    props = pd.read_csv(
        DATA_DIR / "poi" / "thorax_inertia_estimates.csv",
        usecols=["session", "body_mass_kg", "rta_mass_kg", "rta_ixx_kg_m2", "rta_iyy_kg_m2", "rta_izz_kg_m2"],
    ).set_index("session")
    _require(not props.index.duplicated().any(), "duplicate session in thorax_inertia_estimates.csv")
    if not np.isfinite(props.to_numpy(float)).all():
        raise SystemExit("STOP: nonfinite thorax inertia or segment mass")

    q16_ref = pd.read_csv(
        HERE / "pitching_batch_w2_outputs" / "q16_pitches.csv",
        usecols=[ID, "session"],
        dtype={ID: str, "session": str},
    )
    q16_ids = set(q16_ref[ID])
    q16_old_stats = pd.read_csv(HERE / "pitching_batch_w2_outputs" / "q16_stats.csv")
    q16_old_excluded = pd.read_csv(
        HERE / "pitching_batch_w2_outputs" / "q16_excluded.csv", dtype={ID: str}
    )
    v5_ref = pd.read_csv(
        HERE / "pitching_batch_v_outputs" / "v5_pitches.csv",
        usecols=[ID, "session", "main_required_lumbar_moment_J"],
        dtype={ID: str, "session": str},
    )
    v5_ids = set(v5_ref[ID])
    v5_excluded = pd.read_csv(
        HERE / "pitching_batch_v_outputs" / "v5_excluded.csv", dtype={ID: str}
    )
    arm_ref = pd.read_csv(
        HERE / "arm_torque_handedness_outputs" / "per_pitch.csv",
        usecols=[ID, "w3_kin_pitch_tot_imp"],
        dtype={ID: str},
    )
    arm_ref = arm_ref.set_index(ID)

    expected_ids = set(poi.index)
    _require(q16_ids <= expected_ids, "q16 output contains pitches absent from POI/metadata")
    _require(v5_ids <= expected_ids, "batch V v5 output contains pitches absent from POI/metadata")
    _require(set(arm_ref.index) == expected_ids, "arm reference pitch coverage differs from POI/metadata")
    _require(not q16_ref[ID].duplicated().any(), "duplicate q16 pitch rows")
    _require(not v5_ref[ID].duplicated().any(), "duplicate v5 pitch rows")

    landmark_points = (*THORAX_POINTS, *(name for points in ARM_POINTS.values() for name in points))
    geometry = groups("landmarks", PKH, FP, BR, *arm.xyz(*landmark_points))
    energy_groups = groups("energy_flow", *ENERGY_COLUMNS)
    moment_groups = groups("forces_moments", *PITCHING_THORAX_MOMENT_COLUMNS)
    official_velocity_groups = groups("joint_velos", *PITCHING_TORSO_VELOCITY_COLUMNS)
    official_angle_groups = groups("joint_angles", *PITCHING_ANGLE_COLUMNS)
    _require(set(geometry) == expected_ids, "landmarks.csv pitch coverage differs from POI/metadata")
    _require(set(energy_groups) == expected_ids, "energy_flow.csv pitch coverage differs from POI/metadata")
    _require(set(moment_groups) == expected_ids, "forces_moments.csv pitch coverage differs from POI/metadata")
    _require(set(official_velocity_groups) == expected_ids,
             "joint_velos.csv pitch coverage differs from POI/metadata")
    _require(set(official_angle_groups) == expected_ids,
             "joint_angles.csv pitch coverage differs from POI/metadata")

    old_timing = pd.read_csv(
        HERE / "pitching_batch_v_outputs" / "v2_pitches.csv",
        usecols=[ID, "torso_advance_ms"],
        dtype={ID: str},
    ).set_index(ID)
    if old_timing.index.duplicated().any():
        raise SystemExit("STOP: duplicate session_pitch in v2_pitches.csv")

    contexts: dict[str, dict] = {}
    for sp in sorted(expected_ids):
        g = geometry[sp].reset_index(drop=True)
        energy = energy_groups[sp].reset_index(drop=True)
        official_moment = moment_groups[sp].reset_index(drop=True)
        official_velocity = official_velocity_groups[sp].reset_index(drop=True)
        official_angles = official_angle_groups[sp].reset_index(drop=True)
        t = g["time"].to_numpy(float)
        np.testing.assert_array_equal(t, energy["time"].to_numpy(float))
        np.testing.assert_array_equal(t, official_moment["time"].to_numpy(float))
        np.testing.assert_array_equal(t, official_velocity["time"].to_numpy(float))
        np.testing.assert_array_equal(t, official_angles["time"].to_numpy(float))
        time_s, events = _event_indices(g)
        fp_value = float(g[FP].iloc[0])
        poi_fp_value = float(poi.at[sp, FP])
        if abs(fp_value - poi_fp_value) > MARKER_TOL_S:
            raise SystemExit(
                f"STOP: full-signal fp_poi_time differs from poi_metrics for {sp}: "
                f"{fp_value:.7f} vs {poi_fp_value:.7f}"
            )
        dt_mean = float(np.mean(np.diff(time_s)))
        if abs(dt_mean - 1.0 / arm_kin.SAMPLE_HZ) > 5e-5:
            raise SystemExit(f"STOP: {sp} marker time step is not 360 Hz: mean dt={dt_mean:.8f}s")
        session_key = poi.at[sp, "session"]
        if session_key not in props.index:
            raise SystemExit(f"STOP: missing thorax inertia estimate for session {session_key}")
        body_mass = float(poi.at[sp, MASS])
        if float(props.at[poi.at[sp, "session"], "body_mass_kg"]) != body_mass:
            raise SystemExit(f"STOP: metadata mass and thorax inertia mass differ for {sp}")
        w3_ix = window_indices(
            time_s,
            fp_value + W3_START_REL_FP_S,
            fp_value + W3_END_REL_FP_S,
            MARKER_TOL_S,
        )
        if w3_ix is None:
            raise SystemExit(f"STOP: missing FP-100ms to FP validation window for {sp}")

        q16_ix = None
        q16_center_time = np.nan
        if sp in old_timing.index:
            fp_ix = events[FP]
            q16_center_time = time_s[fp_ix] - float(old_timing.at[sp, "torso_advance_ms"]) / 1000.0
            lo, hi = np.searchsorted(time_s, [q16_center_time - Q16_HALF_WINDOW_S,
                                              q16_center_time + Q16_HALF_WINDOW_S])
            pkh_ix, br_ix = events[PKH], events[BR]
            if lo >= pkh_ix and hi <= br_ix and lo < hi:
                q16_ix = (int(lo), int(hi))
        inertia_diag = props.loc[poi.at[sp, "session"],
                                 ["rta_ixx_kg_m2", "rta_iyy_kg_m2", "rta_izz_kg_m2"]].to_numpy(float)
        positions = {name: _point(g, name) for name in landmark_points}
        segment_lengths_m: dict[str, dict[str, float]] = {}
        pkh_ix, br_ix = events[PKH], events[BR]
        for side, names in ARM_POINTS.items():
            lengths = {}
            for segment, proximal_name, distal_name in zip(
                ("upper_arm", "forearm", "hand"), names, names[1:]
            ):
                distance = np.linalg.norm(
                    positions[distal_name][pkh_ix : br_ix + 1]
                    - positions[proximal_name][pkh_ix : br_ix + 1],
                    axis=1,
                )
                _require(np.isfinite(distance).all(),
                         f"nonfinite {side} {segment} joint-centre length in PKH-to-BR for {sp}")
                lengths[segment] = float(np.median(distance))
            segment_lengths_m[side] = lengths

        # The official moment columns are local thorax components. Only the q16
        # FP-to-BR validation cohort needs them; transform those frames and the
        # official torso angular velocity into lab vectors using the project's
        # hand-specific angle frame. The humerus basis provides the official
        # shoulder axes (x=horizontal, y=abduction, z=ER/IR).
        pitching_humerus_basis = np.full((len(t), 3, 3), np.nan, dtype=float)
        pitching_official_moment_lab = np.full((len(t), 3), np.nan, dtype=float)
        pitching_official_omega_lab = np.full((len(t), 3), np.nan, dtype=float)
        official_moment_power = np.full(len(t), np.nan, dtype=float)
        energy_arrays = {column: energy[column].to_numpy(float) for column in ENERGY_COLUMNS}
        official_energy_moment_power = np.full(len(t), np.nan, dtype=float)
        if sp in q16_ids:
            analysis_slice = slice(events[FP], events[BR] + 1)
            torso_angles = official_angles.loc[:, arm.xyz("torso_angle")].to_numpy(float)[analysis_slice]
            shoulder_angles = official_angles.loc[:, arm.xyz("shoulder_angle")].to_numpy(float)[analysis_slice]
            torso_omega_local = np.radians(
                official_velocity.loc[:, PITCHING_TORSO_VELOCITY_COLUMNS].to_numpy(float)[analysis_slice]
                * np.asarray(export_signs("torso", str(poi.at[sp, "p_throws"])), dtype=float)
            )
            pitching_moment_local = (
                official_moment.loc[:, PITCHING_THORAX_MOMENT_COLUMNS].to_numpy(float)[analysis_slice]
                * np.asarray(batch_br.MOMENT_SIGNS[str(poi.at[sp, "p_throws"])][1], dtype=float)
            )
            _require(
                np.isfinite(torso_angles).all()
                and np.isfinite(shoulder_angles).all()
                and np.isfinite(torso_omega_local).all()
                and np.isfinite(pitching_moment_local).all(),
                f"missing official pitching-shoulder axes or torso angular velocity in q16 FP-to-BR window for {sp}",
            )
            torso_basis_window = torso_angle_frame(torso_angles, str(poi.at[sp, "p_throws"]))
            humerus_basis_window = torso_basis_window @ batch_br.relative_frame(
                shoulder_angles, str(poi.at[sp, "p_throws"])
            )
            pitching_humerus_basis[analysis_slice] = humerus_basis_window
            pitching_official_moment_lab[analysis_slice] = np.einsum(
                "nij,nj->ni", torso_basis_window, pitching_moment_local
            )
            pitching_official_omega_lab[analysis_slice] = np.einsum(
                "nij,nj->ni", torso_basis_window, torso_omega_local
            )
            official_moment_power[analysis_slice] = -arm.dot(
                pitching_official_moment_lab[analysis_slice], pitching_official_omega_lab[analysis_slice]
            )
            official_energy_moment_power[analysis_slice] = (
                energy_arrays[UPPER_SEGMENT_POWER["pitching"]][analysis_slice]
                + energy_arrays[JFP_POWER["pitching"]][analysis_slice]
            )
            _require(
                np.isfinite(official_energy_moment_power[analysis_slice]).all(),
                f"missing official pitching-shoulder moment-power target in q16 FP-to-BR window for {sp}",
            )
        basis, omega, h_thorax = _thorax_angular_state(
            time_s,
            positions["thorax_prox"],
            positions["thorax_dist"],
            positions["thorax_ap"],
            inertia_diag,
        )
        contexts[sp] = {
            "session_pitch": sp,
            "session": str(poi.at[sp, "session"]),
            "p_throws": str(poi.at[sp, "p_throws"]),
            "body_mass_kg": body_mass,
            "thorax_mass_kg": float(props.at[poi.at[sp, "session"], "rta_mass_kg"]),
            "rta_izz_kg_m2": float(props.at[poi.at[sp, "session"], "rta_izz_kg_m2"]),
            "inertia_diag": inertia_diag,
            "time": time_s,
            "events": events,
            "w3_ix": w3_ix,
            "q16_ix": q16_ix,
            "q16_center_time": q16_center_time,
            "pkh_fp_ix": (events[PKH], events[FP]),
            "positions": positions,
            "segment_lengths_m": segment_lengths_m,
            "energy": energy_arrays,
            "pitching_humerus_basis": pitching_humerus_basis,
            "pitching_official_thorax_moment_lab": pitching_official_moment_lab,
            "pitching_official_torso_omega_lab": pitching_official_omega_lab,
            "pitching_official_moment_power": official_moment_power,
            "pitching_official_energy_moment_power": official_energy_moment_power,
            "basis_native": basis,
            "omega_native": omega,
            "h_native": h_thorax,
        }

    pelvis_info: dict[str, dict[str, np.ndarray]] = {}
    comparison_ids = q16_ids | v5_ids
    for sp, g, pelvis_angle, hip_kinetics, _, checks in batch_v.pelvis_inputs():
        if sp not in comparison_ids:
            continue
        _require(sp in contexts, f"pelvis inputs contain unknown comparison pitch {sp}")
        ctx = contexts[sp]
        np.testing.assert_array_equal(ctx["time"], g["time"].to_numpy(float))
        (
            lumbar_force_q16,
            lumbar_moment_q16,
            lumbar_force_batch_v,
            lumbar_moment_on_pelvis_batch_v,
            lumbar_lever_batch_v,
            pelvis_axis_signed,
            batch_v_reported_required,
        ) = _pelvis_side_lumbar(
            g,
            pelvis_angle,
            hip_kinetics,
            checks,
            ctx["p_throws"],
            ctx["body_mass_kg"],
        )
        if sp in q16_ids:
            lo, hi = ctx["q16_ix"] if ctx["q16_ix"] is not None else (0, 0)
            if lo >= hi:
                raise SystemExit(f"STOP: q16 pitch {sp} has no valid half-peak window")
            _finite_window(lumbar_force_q16, lo, hi, f"{sp} q16 pelvis-side lumbar force")
            _finite_window(lumbar_moment_q16, lo, hi, f"{sp} q16 pelvis-side lumbar moment")
            ctx["pelvis_lumbar_force"] = lumbar_force_q16
            ctx["pelvis_lumbar_moment"] = lumbar_moment_q16
        if sp in v5_ids:
            start, end = ctx["pkh_fp_ix"]
            _finite_window(lumbar_force_batch_v, start, end, f"{sp} Batch-V lumbar force")
            _finite_window(lumbar_moment_on_pelvis_batch_v, start, end,
                           f"{sp} Batch-V lumbar free moment on pelvis")
            _finite_window(lumbar_lever_batch_v, start, end, f"{sp} Batch-V lumbar force lever")
            v5_expected = float(v5_ref.set_index(ID).at[sp, "main_required_lumbar_moment_J"])
            if not np.isclose(batch_v_reported_required, v5_expected, rtol=1e-10, atol=1e-12):
                raise SystemExit(
                    f"STOP: exact Batch-V scalar reconstruction differs for {sp}: "
                    f"{batch_v_reported_required:.10f} vs {v5_expected:.10f} m^2/s"
                )
        pelvis_info[sp] = {
            "force_q16": lumbar_force_q16,
            "moment_q16": lumbar_moment_q16,
            "force_batch_v": lumbar_force_batch_v,
            "moment_on_pelvis_batch_v": lumbar_moment_on_pelvis_batch_v,
            "lever_batch_v": lumbar_lever_batch_v,
            "axis_signed": pelvis_axis_signed,
            "batch_v_reported_required": batch_v_reported_required,
        }
        ctx["batch_v_lumbar_force"] = lumbar_force_batch_v
        ctx["batch_v_lumbar_moment_on_pelvis"] = lumbar_moment_on_pelvis_batch_v
        ctx["batch_v_lumbar_force_lever"] = lumbar_lever_batch_v
        ctx["batch_v_reported_required"] = batch_v_reported_required

    missing_pelvis = comparison_ids - set(pelvis_info)
    _require(not missing_pelvis, f"missing Batch-V pelvis inputs for comparison pitches: {sorted(missing_pelvis)}")

    # The source q16 used same-session leave-one-pitch-out power calibration.
    # Keep its exact 409-pitch cohort for old/new comparisons.  The independent
    # kinematic loads themselves are still calculated for every POI pitch.
    excluded_rows: list[dict] = []
    for sp in q16_old_excluded[ID].astype(str):
        if sp not in old_timing.index:
            reason = "no torso_advance_ms row in v2_pitches.csv, so the original q16 half-peak window is undefined"
        else:
            session = str(poi.at[sp, "session"])
            n_session_timing = int(
                sum(str(poi.at[key, "session"]) == session for key in old_timing.index if key in poi.index)
            )
            if n_session_timing == 1:
                reason = "only pitch in the session with a v2 torso_advance_ms anchor; original q16 required another pitch for leave-one-pitch-out exported-load calibration"
            else:
                reason = "excluded by the existing q16 source cohort; q16_excluded.csv does not retain a more specific reason"
        excluded_rows.append({"analysis": "q16_side_by_side", ID: sp, "reason": reason, "source": "q16_excluded.csv"})
    for row in v5_excluded.itertuples(index=False):
        excluded_rows.append({"analysis": "PKH_to_FP_batchV_comparison", ID: str(getattr(row, ID)),
                              "reason": row.reason, "source": "v5_excluded.csv"})

    pitch_rows: list[dict] = []
    validation_pitch_rows: list[dict] = []
    mirror_errors: list[float] = []
    mirror_reference_errors: list[float] = []
    for sp, ctx in contexts.items():
        try:
            model_results = {}
            model_variants = {}
            for model in ("point_mass", "rigid"):
                model_results[model], model_variants[model] = _compute_variant(ctx, model=model)
        except ValueError as exc:
            raise SystemExit(f"STOP: required point-mass/rigid computation failed for {sp}: {exc}")
        result = model_results["point_mass"]
        rigid_result = model_results["rigid"]
        for key, value in rigid_result.items():
            if key not in {ID, "session", "p_throws", "model", "session_mass_kg",
                           "q16_com_fraction", "arm_mass_scale", "extra_filter_cutoff_hz"}:
                result[f"rigid_{key}"] = value
        result["q16_side_by_side_included"] = sp in q16_ids
        result["pkh_fp_batchV_comparison_included"] = sp in v5_ids
        result["q16_half_peak_center_time"] = ctx["q16_center_time"]

        if sp in v5_ids:
            start, end = ctx["pkh_fp_ix"]
            hand_sign = 1.0 if ctx["p_throws"] == "R" else -1.0
            result["pkh_fp_common_axis"] = "thorax_long_axis_per_frame_signed_to_throwing_hand"
            result["pkh_fp_lumbar_application_point"] = "thorax_dist"
            for model, variant in model_variants.items():
                common_axis = variant["basis"][:, :, 2] * hand_sign
                lumbar_joint = ctx["positions"]["thorax_dist"]
                thorax_free = _integral(
                    arm.dot(variant["required_free_moment_rate"], common_axis),
                    ctx["time"], start, end, f"{sp} {model} thorax free moment on common axis",
                ) / ctx["body_mass_kg"]
                pelvis_free_on_thorax = _integral(
                    arm.dot(-ctx["batch_v_lumbar_moment_on_pelvis"], common_axis),
                    ctx["time"], start, end, f"{sp} minus Batch-V pelvis free moment on common axis",
                ) / ctx["body_mass_kg"]
                thorax_force_lever = _integral(
                    arm.dot(variant["thorax_force_lever"], common_axis),
                    ctx["time"], start, end, f"{sp} {model} thorax force lever on common axis",
                ) / ctx["body_mass_kg"]
                pelvis_force_lever = _integral(
                    arm.dot(ctx["batch_v_lumbar_force_lever"], common_axis),
                    ctx["time"], start, end, f"{sp} Batch-V pelvis force lever on common axis",
                ) / ctx["body_mass_kg"]
                # Both lumbar forces act at thorax_dist. At that shared joint
                # reference, each force lever is exactly zero.
                thorax_force_lever_at_joint = np.cross(
                    lumbar_joint - lumbar_joint, variant["thorax_lumbar_force"]
                )
                pelvis_force_lever_at_joint = np.cross(
                    lumbar_joint - lumbar_joint, ctx["batch_v_lumbar_force"]
                )
                thorax_joint_lever = _integral(
                    arm.dot(thorax_force_lever_at_joint, common_axis),
                    ctx["time"], start, end, f"{sp} thorax force lever at common lumbar joint",
                ) / ctx["body_mass_kg"]
                pelvis_joint_lever = _integral(
                    arm.dot(pelvis_force_lever_at_joint, common_axis),
                    ctx["time"], start, end, f"{sp} pelvis force lever at common lumbar joint",
                ) / ctx["body_mass_kg"]
                result[f"{model}_pkh_fp_thorax_free_moment_common_axis_J_kg"] = float(thorax_free)
                result[f"{model}_pkh_fp_minus_batchV_pelvis_free_moment_common_axis_J_kg"] = float(
                    pelvis_free_on_thorax
                )
                result[f"{model}_pkh_fp_thorax_force_lever_common_axis_J_kg"] = float(
                    thorax_force_lever
                )
                result[f"{model}_pkh_fp_batchV_pelvis_force_lever_common_axis_J_kg"] = float(
                    pelvis_force_lever
                )
                result[f"{model}_pkh_fp_thorax_force_lever_at_common_joint_J_kg"] = float(
                    thorax_joint_lever
                )
                result[f"{model}_pkh_fp_batchV_pelvis_force_lever_at_common_joint_J_kg"] = float(
                    pelvis_joint_lever
                )

        if sp in arm_ref.index:
            reference = float(arm_ref.at[sp, "w3_kin_pitch_tot_imp"])
            w3_value, w3_exact_value, mirror_error, mirror_reference_error = _w3_reaction_impulse(
                ctx, model_variants["point_mass"], reference
            )
            result["w3_pitch_reaction_axial_rad_s"] = w3_value
            result["w3_pitch_momentum_balance_axial_rad_s"] = w3_exact_value
            result["w3_check_arm_reference_rad_s"] = reference
            result["w3_pitch_reference_difference_rad_s"] = w3_value - reference
            result["w3_momentum_balance_reference_difference_rad_s"] = w3_exact_value - reference
            result["w3_left_mirror_difference_rad_s"] = mirror_error
            result["w3_left_mirror_reference_difference_rad_s"] = mirror_reference_error
            if np.isfinite(mirror_error):
                mirror_errors.append(mirror_error)
                mirror_reference_errors.append(mirror_reference_error)
        if sp in v5_ids:
            result["pkh_fp_batchV_pelvis_required_axial"] = float(
                v5_ref.set_index(ID).at[sp, "main_required_lumbar_moment_J"]
            )
            result["pkh_fp_batchV_pelvis_required_reproduced_axial"] = ctx[
                "batch_v_reported_required"
            ]
        if sp in q16_ids:
            for model, variant in model_variants.items():
                power_rows = _power_correlations(ctx, variant)
                validation_pitch_rows.append({
                    ID: sp,
                    "session": ctx["session"],
                    "p_throws": ctx["p_throws"],
                    "model": model,
                    **power_rows,
                })
                if model == "point_mass":
                    result.update(power_rows)
                else:
                    result.update({f"rigid_{key}": value for key, value in power_rows.items()})
        pitch_rows.append(result)

    per_pitch = pd.DataFrame(pitch_rows)
    _require(set(per_pitch[ID]) == expected_ids, "per-pitch output does not cover all POI pitches")
    q16_data = per_pitch.loc[per_pitch[ID].isin(q16_ids)].copy()
    v5_data = per_pitch.loc[per_pitch[ID].isin(v5_ids)].merge(
        v5_ref[[ID, "main_required_lumbar_moment_J"]], on=ID, validate="one_to_one"
    )
    _require(len(q16_data) == len(q16_ids), "q16 common cohort changed during kinematic calculation")
    _require(len(v5_data) == len(v5_ids), "batch-V common cohort changed during kinematic calculation")

    # Re-run the exact 2000-draw session-cluster bootstrap for both arm models.
    q16_stats_by_model: dict[str, pd.DataFrame] = {}
    pkh_fp_stats_by_model: dict[str, pd.DataFrame] = {}
    for model in ("point_mass", "rigid"):
        prefix = "" if model == "point_mass" else "rigid_"
        model_q16 = q16_data.copy()
        model_q16["required"] = model_q16[f"{prefix}q16_required_lumbar_axial"]
        model_q16["pelvis_found"] = model_q16["q16_pelvis_found_lumbar_axial"]
        model_q16["predicted"] = model_q16[f"{prefix}q16_predicted_thorax_axial"]
        model_q16["trunk_delta"] = model_q16[f"{prefix}q16_trunk_delta_axial"]
        model_q16["residual_norm"] = model_q16[f"{prefix}q16_residual_norm"]
        q16_stats_by_model[model] = _bootstrap_rows(
            model_q16, Q16_STAT_COLUMNS, _q16_metric
        )

        model_v5 = v5_data.copy()
        model_v5["thorax_free_common_axis"] = model_v5[
            f"{model}_pkh_fp_thorax_free_moment_common_axis_J_kg"
        ]
        model_v5["minus_pelvis_free_common_axis"] = model_v5[
            f"{model}_pkh_fp_minus_batchV_pelvis_free_moment_common_axis_J_kg"
        ]
        pkh_fp_stats_by_model[model] = _bootstrap_rows(
            model_v5, PKH_FP_STAT_COLUMNS, _pkh_fp_metric
        )

    stats_rows: list[dict] = []
    old_map = {
        "r_main_upper_required_axial__main_lower_found_axial": "r_required_vs_pelvis_found_axial",
        "r_main_predicted_axial__main_trunk_delta_axial": "r_predicted_vs_trunk_delta_axial",
        "main_residual_norm": "mean_3d_residual_norm",
    }
    for row in q16_old_stats.itertuples(index=False):
        if row.metric not in old_map:
            continue
        if row.metric == "main_residual_norm" and row.level != "between":
            continue
        stats_rows.append({
            "analysis": "q16_closure",
            "model": "old_exported_shoulder_loads",
            "variant": "source_q16",
            "window": "thorax half-peak +/-20 ms",
            "level": row.level,
            "metric": old_map[row.metric],
            "estimate": row.estimate,
            "lo": row.lo,
            "hi": row.hi,
            "pitches": row.pitches,
            "pitchers": row.pitchers,
            "bootstrap_reps": BOOT_REPS,
            "bootstrap_seed": BOOT_SEED,
        })
    for model in ("point_mass", "rigid"):
        _append_stats(
            stats_rows,
            q16_stats_by_model[model],
            analysis="q16_closure",
            model=model,
            window="thorax half-peak +/-20 ms",
            metrics={
                "r_required_vs_pelvis_found_axial",
                "r_predicted_vs_trunk_delta_axial",
                "mean_3d_residual_norm",
            },
        )
        _append_stats(
            stats_rows,
            pkh_fp_stats_by_model[model],
            analysis="PKH_to_FP_lumbar_impulse",
            model=model,
            variant="common_thorax_long_axis_lumbar_joint_proxy",
            window="PKH to fp_poi_time",
            metrics={
                "r_thorax_vs_minus_batchV_pelvis_free_moment_common_axis",
                "mean_difference_thorax_minus_minus_pelvis_free_moment_common_axis",
            },
        )

    # Preserve raw pitch mean and SD for the corrected PKH-to-FP free-couple
    # comparison; the corresponding bootstrap correlation rows are B and W.
    for model in ("point_mass", "rigid"):
        thorax_values = v5_data[f"{model}_pkh_fp_thorax_free_moment_common_axis_J_kg"].to_numpy(float)
        pelvis_values = v5_data[
            f"{model}_pkh_fp_minus_batchV_pelvis_free_moment_common_axis_J_kg"
        ].to_numpy(float)
        difference = thorax_values - pelvis_values
        for metric, values in (
            ("thorax_free_moment_mean_common_axis", thorax_values),
            ("minus_batchV_pelvis_free_moment_mean_common_axis", pelvis_values),
            ("mean_difference_thorax_minus_minus_pelvis_common_axis", difference),
            ("thorax_force_lever_mean_common_axis",
             v5_data[f"{model}_pkh_fp_thorax_force_lever_common_axis_J_kg"].to_numpy(float)),
            ("batchV_pelvis_force_lever_mean_common_axis",
             v5_data[f"{model}_pkh_fp_batchV_pelvis_force_lever_common_axis_J_kg"].to_numpy(float)),
            ("thorax_force_lever_at_common_lumbar_joint",
             v5_data[f"{model}_pkh_fp_thorax_force_lever_at_common_joint_J_kg"].to_numpy(float)),
            ("batchV_pelvis_force_lever_at_common_lumbar_joint",
             v5_data[f"{model}_pkh_fp_batchV_pelvis_force_lever_at_common_joint_J_kg"].to_numpy(float)),
        ):
            stats_rows.append({
                "analysis": "PKH_to_FP_lumbar_impulse",
                "model": model,
                "variant": "common_thorax_long_axis_lumbar_joint_proxy",
                "window": "PKH to fp_poi_time",
                "level": "pooled",
                "metric": metric,
                "estimate": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "lo": np.nan,
                "hi": np.nan,
                "pitches": len(values),
                "pitchers": int(v5_data.session.nunique()),
                "bootstrap_reps": BOOT_REPS,
                "bootstrap_seed": BOOT_SEED,
                "comparison_axis": "signed thorax long axis per frame; Batch-V native pelvis axis reprojected",
                "moment_reference_point": "thorax_dist lumbar-joint proxy; both lumbar forces applied here",
            })

        thorax_native_column = (
            "pkh_fp_thorax_required_lumbar_axial"
            if model == "point_mass"
            else "rigid_pkh_fp_thorax_required_lumbar_axial"
        )
        native_axis_rows = (
            ("thorax_free_moment_mean_native_thorax_axis_at_FP",
             v5_data[thorax_native_column].to_numpy(float)),
            ("batchV_pelvis_free_moment_mean_native_pelvis_axis",
             v5_data["main_required_lumbar_moment_J"].to_numpy(float)),
        )
        for metric, values in native_axis_rows:
            stats_rows.append({
                "analysis": "PKH_to_FP_lumbar_impulse",
                "model": model,
                "variant": "native_axis_projection_context",
                "window": "PKH to fp_poi_time",
                "level": "pooled",
                "metric": metric,
                "estimate": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "lo": np.nan,
                "hi": np.nan,
                "pitches": len(values),
                "pitchers": int(v5_data.session.nunique()),
                "bootstrap_reps": BOOT_REPS,
                "bootstrap_seed": BOOT_SEED,
                "comparison_axis": (
                    "thorax side: signed thorax long axis at FP; "
                    "Batch-V side: signed pelvis long axis"
                ),
                "moment_reference_point": (
                    "native body COM proxy; Batch-V scalar uses endpoint/transport identity"
                ),
            })

    # Confirm the existing q16 comparison's polarity from its actual signed
    # pitch values, keeping the old point-mass result as the baseline row.
    for metric, values in (
        ("q16_required_free_moment_mean_axial", q16_data["q16_required_lumbar_axial"].to_numpy(float)),
        ("q16_pelvis_found_free_moment_mean_axial",
         q16_data["q16_pelvis_found_lumbar_axial"].to_numpy(float)),
    ):
        stats_rows.append({
            "analysis": "q16_closure",
            "model": "point_mass",
            "variant": "q16_signed_axis_check",
            "window": "thorax half-peak +/-20 ms",
            "level": "pooled",
            "metric": metric,
            "estimate": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "lo": np.nan,
            "hi": np.nan,
            "pitches": len(values),
            "pitchers": int(q16_data.session.nunique()),
            "bootstrap_reps": BOOT_REPS,
            "bootstrap_seed": BOOT_SEED,
            "comparison_axis": "signed thorax long axis at fp_poi_time",
            "moment_reference_point": "q16 existing pelvis-side lower-load estimate",
        })

    # The sensitivity pass applies independent parameter changes, not factorial
    # combinations.  Filter variants are extra order-4 zero-phase passes at
    # 15/25 Hz over the source landmarks, which already received the native 20 Hz pass.
    sensitivity_variants = [
        ("thorax_com_fraction", value, value, 1.0, None)
        for value in (0.40, 0.50, 0.60)
    ] + [
        ("arm_segment_mass_scale", value, Q16_COM_FRACTION, value, None)
        for value in (0.80, 1.20)
    ] + [
        ("extra_filter_cutoff_hz", value, Q16_COM_FRACTION, 1.0, value)
        for value in FILTER_SENSITIVITY_HZ
    ]
    baseline_stats = pd.DataFrame(stats_rows)
    sensitivity_rows: list[dict] = []
    cohort = sorted(q16_ids | v5_ids)
    for parameter, value, com_fraction, mass_scale, cutoff_hz in sensitivity_variants:
        for model in ("point_mass", "rigid"):
            variant_rows = []
            failures: dict[str, list[str]] = {"q16": [], "pkh_fp": []}
            for sp in cohort:
                ctx = contexts[sp]
                try:
                    row, variant = _compute_variant(
                        ctx,
                        com_fraction=com_fraction,
                        arm_mass_scale=mass_scale,
                        extra_filter_cutoff_hz=cutoff_hz,
                        model=model,
                    )
                    if sp in v5_ids:
                        common = _pkh_fp_common_axis_metrics(ctx, variant)
                        row["thorax_free_common_axis"] = common[
                            "thorax_free_moment_common_axis_J_kg"
                        ]
                        row["minus_pelvis_free_common_axis"] = common[
                            "minus_batchV_pelvis_free_moment_common_axis_J_kg"
                        ]
                    variant_rows.append(row)
                except ValueError as exc:
                    message = str(exc)
                    if sp in q16_ids:
                        failures["q16"].append(f"{sp}: {message}")
                    if sp in v5_ids:
                        failures["pkh_fp"].append(f"{sp}: {message}")
            vdf = pd.DataFrame(variant_rows)
            analyses = (
                ("q16_closure", q16_ids, Q16_STAT_COLUMNS, _q16_metric,
                 "r_required_vs_pelvis_found_axial", "primary"),
                ("PKH_to_FP_lumbar_impulse", v5_ids, PKH_FP_STAT_COLUMNS, _pkh_fp_metric,
                 "r_thorax_vs_minus_batchV_pelvis_free_moment_common_axis",
                 "common_thorax_long_axis_lumbar_joint_proxy"),
            )
            for analysis, ids, columns, metric_fn, metric_name, baseline_variant in analyses:
                failed = failures["q16" if analysis == "q16_closure" else "pkh_fp"]
                if failed:
                    sensitivity_rows.append({
                        "parameter": parameter,
                        "value": value,
                        "analysis": analysis,
                        "model": model,
                        "level": "all",
                        "metric": metric_name,
                        "estimate": np.nan,
                        "lo": np.nan,
                        "hi": np.nan,
                        "pitches": len(ids),
                        "pitchers": np.nan,
                        "conclusion_changed": np.nan,
                        "valid": False,
                        "reason": "; ".join(failed[:3]),
                    })
                    continue
                merged = vdf.loc[vdf[ID].isin(ids)].copy()
                if analysis == "q16_closure":
                    merged["required"] = merged["q16_required_lumbar_axial"]
                    merged["pelvis_found"] = merged["q16_pelvis_found_lumbar_axial"]
                    merged["predicted"] = merged["q16_predicted_thorax_axial"]
                    merged["trunk_delta"] = merged["q16_trunk_delta_axial"]
                    merged["residual_norm"] = merged["q16_residual_norm"]
                baseline_metric_names = {metric_name}
                boot = _bootstrap_rows(merged, columns, metric_fn)
                if analysis == "PKH_to_FP_lumbar_impulse":
                    baseline_metric_names.add(
                        "mean_difference_thorax_minus_minus_pelvis_free_moment_common_axis"
                    )
                for stat in boot[boot.metric.isin(baseline_metric_names)].itertuples(index=False):
                    if stat.metric.startswith("mean_") and stat.level != "between":
                        continue
                    baseline = baseline_stats[
                        baseline_stats.analysis.eq(analysis)
                        & baseline_stats.model.eq(model)
                        & baseline_stats.variant.eq(baseline_variant)
                        & baseline_stats.metric.eq(stat.metric)
                    ]
                    base_row = baseline.loc[baseline.level.eq(stat.level)]
                    changed = _changed_conclusion(base_row.iloc[0], pd.Series({
                        "estimate": stat.estimate, "lo": stat.lo, "hi": stat.hi,
                    })) if len(base_row) else np.nan
                    sensitivity_rows.append({
                        "parameter": parameter,
                        "value": value,
                        "analysis": analysis,
                        "model": model,
                        "level": stat.level,
                        "metric": stat.metric,
                        "estimate": stat.estimate,
                        "lo": stat.lo,
                        "hi": stat.hi,
                        "pitches": stat.pitches,
                        "pitchers": stat.pitchers,
                        "conclusion_changed": changed,
                        "valid": True,
                        "reason": "filter cutoff is an additional pass over native 20 Hz landmarks" if cutoff_hz else "",
                    })

    validation_rows: list[dict] = []
    ref_valid = per_pitch.dropna(subset=["w3_pitch_reaction_axial_rad_s", "w3_check_arm_reference_rad_s"])
    reference_r = batch_q.r(
        ref_valid["w3_pitch_reaction_axial_rad_s"].to_numpy(float),
        ref_valid["w3_check_arm_reference_rad_s"].to_numpy(float),
    )
    abs_diff = np.abs(ref_valid["w3_pitch_reference_difference_rad_s"].to_numpy(float))
    exact_diff = np.abs(ref_valid["w3_momentum_balance_reference_difference_rad_s"].to_numpy(float))
    validation_rows.extend([
        {"gate": "pitching_arm_W3_reference", "group": "all", "metric": "pearson_r_vs_check_arm_per_pitch",
         "estimate": reference_r, "n_pitches": len(ref_valid), "n_sessions": ref_valid.session.nunique(),
         "passed": bool(reference_r > 0.999), "detail": "W3=[fp_poi_time-100ms, fp_poi_time], axial impulse / rta_izz"},
        {"gate": "pitching_arm_W3_reference", "group": "all", "metric": "median_abs_difference_rad_s",
         "estimate": float(np.median(abs_diff)), "n_pitches": len(ref_valid), "n_sessions": ref_valid.session.nunique(),
         "passed": bool(reference_r > 0.999), "detail": "direct integral of framewise point-mass thorax reaction"},
        {"gate": "pitching_arm_W3_reference", "group": "all", "metric": "max_abs_difference_rad_s",
         "estimate": float(np.max(abs_diff)), "n_pitches": len(ref_valid), "n_sessions": ref_valid.session.nunique(),
         "passed": bool(reference_r > 0.999), "detail": "direct integral compared with existing exact moving-centre impulse"},
        {"gate": "pitching_arm_W3_exact_reference", "group": "all", "metric": "pearson_r_vs_check_arm_per_pitch",
         "estimate": batch_q.r(ref_valid["w3_pitch_momentum_balance_axial_rad_s"].to_numpy(float),
                               ref_valid["w3_check_arm_reference_rad_s"].to_numpy(float)),
         "n_pitches": len(ref_valid), "n_sessions": ref_valid.session.nunique(),
         "passed": bool(np.max(exact_diff) <= 1e-12), "detail": "same discrete moving-centre momentum identity as check_arm_torque_handedness.py"},
        {"gate": "pitching_arm_W3_exact_reference", "group": "all", "metric": "max_abs_difference_rad_s",
         "estimate": float(np.max(exact_diff)), "n_pitches": len(ref_valid), "n_sessions": ref_valid.session.nunique(),
         "passed": bool(np.max(exact_diff) <= 1e-12), "detail": "exact moving-centre identity vs check_arm per_pitch"},
        {"gate": "left_hand_mirror", "group": "L", "metric": "max_abs_mirror_impulse_difference_rad_s",
         "estimate": float(np.max(mirror_errors)), "n_pitches": len(mirror_errors),
         "n_sessions": int(poi.loc[poi.p_throws.eq("L"), "session"].nunique()),
         "passed": bool(mirror_errors and max(mirror_errors) <= 1e-12),
         "detail": "M=diag(1,-1,1); exact moving-centre impulse, raw versus reflected landmarks and axis"},
        {"gate": "left_hand_mirror", "group": "L", "metric": "max_abs_mirrored_vs_check_arm_rad_s",
         "estimate": float(np.max(mirror_reference_errors)), "n_pitches": len(mirror_reference_errors),
         "n_sessions": int(poi.loc[poi.p_throws.eq("L"), "session"].nunique()),
         "passed": bool(mirror_reference_errors and max(mirror_reference_errors) <= 1e-12),
         "detail": "mirrored exact moving-centre values compared with check_arm per_pitch"},
    ])
    for row in validation_rows:
        row["model"] = "point_mass"

    # Check the official pitching-shoulder moment axes against the energy-flow
    # definition before using the axes to identify the component-level mismatch.
    for hand in ("R", "L"):
        official_axis_power = []
        official_energy_power = []
        n_axis_pitches = 0
        n_axis_sessions = set()
        for sp in q16_ids:
            ctx = contexts[sp]
            if ctx["p_throws"] != hand:
                continue
            start, end = ctx["events"][FP], ctx["events"][BR]
            m = ctx["pitching_official_moment_power"][start : end + 1]
            e = ctx["pitching_official_energy_moment_power"][start : end + 1]
            if not (np.isfinite(m).all() and np.isfinite(e).all()):
                raise SystemExit(f"STOP: missing official pitching moment-power axis samples in FP-to-BR for {sp}")
            official_axis_power.append(m)
            official_energy_power.append(e)
            n_axis_pitches += 1
            n_axis_sessions.add(ctx["session"])
        official_axis_power = np.concatenate(official_axis_power)
        official_energy_power = np.concatenate(official_energy_power)
        identity_r = batch_q.r(official_axis_power, official_energy_power)
        identity_nrmse = float(
            np.sqrt(np.mean((official_axis_power - official_energy_power) ** 2)
                    / np.mean(official_energy_power ** 2))
        )
        validation_rows.extend([
            {
                "gate": "official_pitching_moment_axes_identity_FP_to_BR",
                "group": hand,
                "shoulder": "pitching",
                "metric": "frame_r_axes_vs_thorax_seg_plus_jfp",
                "estimate": identity_r,
                "n_pitches": n_axis_pitches,
                "n_sessions": len(n_axis_sessions),
                "passed": bool(identity_r >= 0.95 and identity_nrmse <= 0.10),
                "detail": "official shoulder_thorax_moment xyz and torso_velo xyz power vs thorax_dist_seg_pwr + shoulder_energy_transfer_jfp",
                "model": "point_mass",
            },
            {
                "gate": "official_pitching_moment_axes_identity_FP_to_BR",
                "group": hand,
                "shoulder": "pitching",
                "metric": "frame_nrmse_axes_vs_thorax_seg_plus_jfp",
                "estimate": identity_nrmse,
                "n_pitches": n_axis_pitches,
                "n_sessions": len(n_axis_sessions),
                "passed": bool(identity_r >= 0.95 and identity_nrmse <= 0.10),
                "detail": "official shoulder_thorax_moment xyz and torso_velo xyz power vs thorax_dist_seg_pwr + shoulder_energy_transfer_jfp",
                "model": "point_mass",
            },
        ])

    validation_df = pd.DataFrame(validation_pitch_rows)
    for model in ("point_mass", "rigid"):
        for hand in ("R", "L"):
            hand_df = validation_df[
                validation_df.p_throws.eq(hand) & validation_df.model.eq(model)
            ]
            for side in SHOULDERS:
                for metric_name, column in (
                    ("force_power_per_pitch_r_median", f"{side}_force_power_r"),
                    ("moment_power_per_pitch_r_median", f"{side}_moment_power_r"),
                ):
                    values = hand_df[column].dropna().to_numpy(float)
                    validation_rows.append({
                        "gate": "official_power_crosscheck_FP_to_BR_corrected",
                        "group": hand,
                        "shoulder": side,
                        "metric": metric_name,
                        "estimate": float(np.median(values)) if len(values) else np.nan,
                        "n_pitches": len(values),
                        "n_sessions": int(hand_df.loc[hand_df[column].notna(), "session"].nunique()),
                        "passed": np.nan,
                        "detail": (
                            f"model={model}; median per-pitch Pearson r; force target={JFP_POWER[side]}; "
                            f"moment target={UPPER_SEGMENT_POWER[side]} + {JFP_POWER[side]}; "
                            "prediction is negative arm-on-thorax moment dot landmark thorax omega"
                        ),
                        "model": model,
                    })
            for axis in "xyz":
                axis_column = f"pitching_moment_power_axis_{axis}_r"
                values = hand_df[axis_column].dropna().to_numpy(float)
                validation_rows.append({
                    "gate": "official_pitching_moment_power_axis_FP_to_BR",
                    "group": hand,
                    "shoulder": "pitching",
                    "axis": PITCHING_AXIS_LABELS[axis],
                    "metric": "moment_power_axis_per_pitch_r_median",
                    "estimate": float(np.median(values)) if len(values) else np.nan,
                    "n_pitches": len(values),
                    "n_sessions": int(hand_df.loc[hand_df[axis_column].notna(), "session"].nunique()),
                    "passed": np.nan,
                    "detail": f"model={model}; official shoulder moment and torso omega projected into the official pitching humerus x/y/z axes; FP-to-BR",
                    "model": model,
                })

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    excluded_df = pd.DataFrame(excluded_rows, columns=["analysis", ID, "reason", "source"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    stats_path = OUT_DIR / "stats.csv"
    new_stats = pd.DataFrame(stats_rows)
    if stats_path.exists():
        old_stats = pd.read_csv(stats_path)
        if "model" not in old_stats:
            old_stats["model"] = "legacy_existing"
        stats_df = pd.concat([old_stats, new_stats], ignore_index=True, sort=False)
        stats_keys = ["analysis", "model", "variant", "window", "level", "metric"]
        stats_df = stats_df.drop_duplicates(subset=stats_keys, keep="last")
    else:
        stats_df = new_stats
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    validation_path = OUT_DIR / "validation.csv"
    new_validation = pd.DataFrame(validation_rows)
    if validation_path.exists():
        old_validation = pd.read_csv(validation_path)
        if "model" not in old_validation:
            # Existing W3 and power-crosscheck rows are the prior point-mass run.
            old_validation["model"] = "point_mass"
        validation_df_out = pd.concat(
            [old_validation, new_validation], ignore_index=True, sort=False
        )
        validation_keys = ["gate", "group", "shoulder", "axis", "metric", "model"]
        validation_df_out = validation_df_out.drop_duplicates(
            subset=validation_keys, keep="last"
        )
    else:
        validation_df_out = new_validation
    validation_df_out.to_csv(validation_path, index=False, encoding="utf-8-sig")

    sensitivity_path = OUT_DIR / "sensitivity.csv"
    if sensitivity_path.exists():
        old_sensitivity = pd.read_csv(sensitivity_path)
        if "model" not in old_sensitivity:
            old_sensitivity["model"] = "legacy_existing"
        sensitivity_df = pd.concat(
            [old_sensitivity, sensitivity_df], ignore_index=True, sort=False
        )
        sensitivity_keys = ["parameter", "value", "analysis", "model", "level", "metric"]
        sensitivity_df = sensitivity_df.drop_duplicates(
            subset=sensitivity_keys, keep="last"
        )
    sensitivity_df.to_csv(sensitivity_path, index=False, encoding="utf-8-sig")
    excluded_df.to_csv(OUT_DIR / "excluded.csv", index=False, encoding="utf-8-sig")

    current_stats = pd.DataFrame(stats_rows)
    new_between = current_stats[
        current_stats.analysis.eq("q16_closure")
        & current_stats.model.isin(["point_mass", "rigid"])
        & current_stats.level.isin(["between", "within"])
    ]
    old_between = current_stats[
        current_stats.analysis.eq("q16_closure")
        & current_stats.model.eq("old_exported_shoulder_loads")
    ]
    current_sensitivity = sensitivity_df[
        sensitivity_df.model.isin(["point_mass", "rigid"])
    ] if len(sensitivity_df) else sensitivity_df
    sens_changed = int(current_sensitivity.conclusion_changed.fillna(False).sum()) if len(current_sensitivity) else 0
    valid_sens = int(current_sensitivity.valid.fillna(False).sum()) if len(current_sensitivity) else 0
    print(
        f"W3 validation r={reference_r:.6f} (n={len(ref_valid)}), "
        f"left mirror max|d|={max(mirror_errors):.2e}, vs check_arm={max(mirror_reference_errors):.2e} rad/s",
        flush=True,
    )
    for level in ("between", "within"):
        old_r = old_between[(old_between.level == level)
                            & (old_between.metric == "r_required_vs_pelvis_found_axial")]
        if len(old_r):
            print(
                f"q16 {level} r old={old_r.iloc[0].estimate:.3f} "
                f"[{old_r.iloc[0].lo:.3f},{old_r.iloc[0].hi:.3f}]",
                flush=True,
            )
        for model in ("point_mass", "rigid"):
            new_r = new_between[
                (new_between.model == model)
                & (new_between.level == level)
                & (new_between.metric == "r_required_vs_pelvis_found_axial")
            ]
            residual = current_stats[
                (current_stats.analysis == "q16_closure")
                & (current_stats.model == model)
                & (current_stats.metric == "mean_3d_residual_norm")
                & (current_stats.level == "between")
            ]
            if len(new_r):
                print(
                    f"q16 {level} r {model}={new_r.iloc[0].estimate:.3f} "
                    f"[{new_r.iloc[0].lo:.3f},{new_r.iloc[0].hi:.3f}]",
                    flush=True,
                )
            if level == "between" and len(residual):
                print(
                    f"q16 3D residual {model}={residual.iloc[0].estimate:.4f} "
                    f"[{residual.iloc[0].lo:.4f},{residual.iloc[0].hi:.4f}] m^2/s",
                    flush=True,
                )

        for model in ("point_mass", "rigid"):
            pkh_r = current_stats[
                (current_stats.analysis == "PKH_to_FP_lumbar_impulse")
                & (current_stats.model == model)
                & (current_stats.level == level)
                & (current_stats.metric == "r_thorax_vs_minus_batchV_pelvis_free_moment_common_axis")
            ]
            if len(pkh_r):
                rr = pkh_r.iloc[0]
                print(
                    f"PKH->FP {level} r {model}={rr.estimate:.3f} "
                    f"[{rr.lo:.3f},{rr.hi:.3f}]",
                    flush=True,
                )
    for model in ("point_mass", "rigid"):
        for hand in ("R", "L"):
            for side in SHOULDERS:
                selected = validation_df[
                    validation_df.model.eq(model)
                    & validation_df.p_throws.eq(hand)
                ]
                if len(selected):
                    rows = validation_df[
                        validation_df.model.eq(model)
                        & validation_df.p_throws.eq(hand)
                    ]
                    source_column = f"{side}_moment_power_r"
                    median_r = float(np.median(rows[source_column].dropna()))
                    print(
                        f"moment power median per-pitch r {model} {hand} {side}={median_r:.3f}",
                        flush=True,
                    )
            if hand in ("R", "L"):
                axis_rows = [
                    row for row in validation_rows
                    if row.get("gate") == "official_pitching_moment_power_axis_FP_to_BR"
                    and row.get("group") == hand and row.get("model") == model
                ]
                axis_text = ", ".join(
                    f"{row['axis']}={row['estimate']:.3f}" for row in axis_rows
                )
                print(f"pitching moment-power axes median r {model} {hand}: {axis_text}", flush=True)
    print(
        f"Excluded: q16 common cohort={len(q16_old_excluded)}, PKH->FP batch V={len(v5_excluded)}; "
        f"sensitivity conclusions changed={sens_changed}/{valid_sens} valid rows",
        flush=True,
    )
    print(f"Outputs: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
