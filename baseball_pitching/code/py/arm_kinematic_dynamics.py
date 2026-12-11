"""Point-mass and rigid-segment Newton-Euler arm loads from full-signal landmarks.

The ``landmarks.csv`` positions are already passed through the project's
fourth-order, zero-phase 20 Hz Butterworth filter at 360 Hz.  The primary
estimate therefore differentiates those positions directly with second-order
central differences (``numpy.gradient``); it does not apply a second filter.
Optional extra filtering exists only for the cutoff sensitivity analysis.

The point-mass variant retains the de Leva segment masses and COM locations.
The rigid variant adds each segment's Euler moment, I @ alpha + omega x I @
omega, using de Leva (1996) radii of gyration. Segment-frame z points from
proximal to distal joint centre; x is normal to the elbow/wrist flexion plane;
y completes the right-handed frame. The reaction on the thorax has the
opposite sign. The ball is omitted in both variants.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

SAMPLE_HZ = 360.0
INPUT_CUTOFF_HZ = 20.0
FILTER_ORDER = 4
GRAVITY_M_S2 = 9.80665
GRAVITY_VEC = np.array([0.0, 0.0, -GRAVITY_M_S2], dtype=float)
MIRROR_M = np.diag([1.0, -1.0, 1.0])

# de Leva (1996) adult-male fractions and proximal COM fractions.
DE_LEVA_ARM = (
    ("upper_arm", 0.0271, 0.5772),
    ("forearm", 0.0162, 0.4574),
    ("hand", 0.0061, 0.7900),
)

# de Leva (1996), adult male radii of gyration as fractions of segment length.
# The first transverse axis is normal to the flexion plane, the second lies in
# that plane, and the third is the proximal-to-distal long axis.
DE_LEVA_RADIUS_OF_GYRATION = {
    "upper_arm": (0.285, 0.269, 0.158),
    "forearm": (0.276, 0.265, 0.121),
    "hand": (0.628, 0.513, 0.401),
}


def gradient(values: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """Differentiate on the measured time axis with a second-order stencil."""
    return np.gradient(np.asarray(values, dtype=float), time_s, axis=0, edge_order=2)


def _lowpass_finite_runs(points: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Apply the project's order-4 zero-phase filter to finite runs only."""
    if not 0.0 < cutoff_hz < SAMPLE_HZ / 2.0:
        raise ValueError(f"cutoff_hz must be between 0 and {SAMPLE_HZ / 2:g}: {cutoff_hz}")
    filtered = np.asarray(points, dtype=float).copy()
    valid = np.isfinite(filtered).all(axis=1)
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    stops = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1
    sos = butter(FILTER_ORDER, cutoff_hz, fs=SAMPLE_HZ, output="sos")
    for start, stop in zip(starts, stops):
        if stop - start > 15:
            filtered[start:stop] = sosfiltfilt(sos, filtered[start:stop], axis=0)
        else:
            filtered[start:stop] = np.nan
    return filtered


def lowpass_positions(points: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Filter position arrays for the explicit cutoff sensitivity analysis."""
    return _lowpass_finite_runs(points, cutoff_hz)


def _segment_basis(
    proximal: np.ndarray,
    distal: np.ndarray,
    plane_normal: np.ndarray,
    name: str,
) -> np.ndarray:
    """Build right-handed local axes from joint centres and a flexion plane."""
    long_axis = distal - proximal
    long_norm = np.linalg.norm(long_axis, axis=1)
    normal_norm = np.linalg.norm(plane_normal, axis=1)
    finite = np.isfinite(long_axis).all(axis=1) & np.isfinite(plane_normal).all(axis=1)
    degenerate = finite & ((long_norm <= 1e-9) | (normal_norm <= 1e-8))
    if degenerate.any():
        frames = np.flatnonzero(degenerate)
        raise ValueError(f"degenerate {name} segment frame at frames {frames[:5].tolist()}")
    basis = np.full((len(proximal), 3, 3), np.nan, dtype=float)
    valid = finite & np.isfinite(long_norm) & np.isfinite(normal_norm)
    z_axis = long_axis[valid] / long_norm[valid, None]
    x_axis = plane_normal[valid] / normal_norm[valid, None]
    # Remove roundoff along z before forming the third perpendicular direction.
    x_axis -= np.einsum("ij,ij->i", x_axis, z_axis)[:, None] * z_axis
    x_norm = np.linalg.norm(x_axis, axis=1)
    if (x_norm <= 1e-8).any():
        frames = np.flatnonzero(valid)[x_norm <= 1e-8]
        raise ValueError(f"degenerate {name} flexion-plane axis at frames {frames[:5].tolist()}")
    x_axis /= x_norm[:, None]
    y_axis = np.cross(z_axis, x_axis)
    basis[valid] = np.stack((x_axis, y_axis, z_axis), axis=2)
    return basis


def _finite_runs(valid: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    stops = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1
    return list(zip(starts.tolist(), stops.tolist()))


def _rotation_angular_velocity(rotations: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """Second-order central spatial angular velocity on finite frame runs."""
    result = np.full((len(time_s), 3), np.nan, dtype=float)
    valid = np.isfinite(rotations).all(axis=(1, 2))
    for start, stop in _finite_runs(valid):
        if stop - start < 3:
            continue
        r = rotations[start:stop]
        t = time_s[start:stop]
        delta = r[2:] @ r[:-2].transpose(0, 2, 1)
        omega = Rotation.from_matrix(delta).as_rotvec() / (t[2:] - t[:-2])[:, None]
        result[start] = omega[0]
        result[start + 1 : stop - 1] = omega
        result[stop - 1] = omega[-1]
    return result


def _finite_gradient(values: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """Differentiate each finite run without bridging missing source samples."""
    values = np.asarray(values, dtype=float)
    result = np.full_like(values, np.nan)
    valid = np.isfinite(values).all(axis=1)
    for start, stop in _finite_runs(valid):
        if stop - start >= 3:
            result[start:stop] = np.gradient(
                values[start:stop], time_s[start:stop], axis=0, edge_order=2
            )
    return result


def arm_segment_frames(
    shoulder_jc: np.ndarray,
    elbow_jc: np.ndarray,
    wrist_jc: np.ndarray,
    hand_jc: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return upper-arm, forearm, and hand frames built from adjacent segments."""
    upper = np.asarray(elbow_jc, dtype=float) - np.asarray(shoulder_jc, dtype=float)
    forearm = np.asarray(wrist_jc, dtype=float) - np.asarray(elbow_jc, dtype=float)
    hand = np.asarray(hand_jc, dtype=float) - np.asarray(wrist_jc, dtype=float)
    elbow_plane_normal = np.cross(upper, forearm)
    return {
        "upper_arm": _segment_basis(shoulder_jc, elbow_jc, elbow_plane_normal, "upper_arm"),
        "forearm": _segment_basis(elbow_jc, wrist_jc, elbow_plane_normal, "forearm"),
        # The wrist-hand vector sets hand long-axis orientation; the elbow-plane
        # normal supplies the transverse direction without a wrist-collinearity
        # singularity.
        "hand": _segment_basis(wrist_jc, hand_jc, elbow_plane_normal, "hand"),
    }


def compute_arm_load(
    time_s: np.ndarray,
    shoulder_jc: np.ndarray,
    elbow_jc: np.ndarray,
    wrist_jc: np.ndarray,
    hand_jc: np.ndarray,
    thorax_center: np.ndarray,
    body_mass_kg: float,
    *,
    mass_scale: float = 1.0,
    extra_filter_cutoff_hz: float | None = None,
    model: str = "point_mass",
    segment_lengths_m: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Return framewise thorax-on-arm loads and opposite thorax reactions.

    All position inputs are laboratory-frame metres.  ``extra_filter_cutoff_hz``
    is only for sensitivity runs; the source landmarks already have the native
    20 Hz low-pass filter applied.  Missing coordinates remain missing and
    naturally invalidate their derivative neighbourhood.
    """
    t = np.asarray(time_s, dtype=float)
    points = [np.asarray(x, dtype=float) for x in
              (shoulder_jc, elbow_jc, wrist_jc, hand_jc, thorax_center)]
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time_s must be a finite, strictly increasing 1D vector with at least 3 frames")
    if any(p.shape != (len(t), 3) for p in points):
        raise ValueError("each joint-centre and thorax-centre array must have shape (n_frames, 3)")
    if not np.isfinite(body_mass_kg) or body_mass_kg <= 0:
        raise ValueError("body_mass_kg must be finite and positive")
    if not np.isfinite(mass_scale) or mass_scale <= 0:
        raise ValueError("mass_scale must be finite and positive")
    if model not in ("point_mass", "rigid"):
        raise ValueError(f"model must be 'point_mass' or 'rigid': {model}")

    if extra_filter_cutoff_hz is not None:
        points = [_lowpass_finite_runs(p, extra_filter_cutoff_hz) for p in points]
    shoulder, elbow, wrist, hand, center = points
    endpoints = ((shoulder, elbow), (elbow, wrist), (wrist, hand))
    segment_frames = None
    if model == "rigid":
        segment_frames = arm_segment_frames(shoulder, elbow, wrist, hand)
        if segment_lengths_m is None:
            segment_lengths_m = {
                name: float(np.median(np.linalg.norm(distal - proximal, axis=1)))
                for (name, _, _), (proximal, distal) in zip(DE_LEVA_ARM, endpoints)
            }
        missing_lengths = set(DE_LEVA_RADIUS_OF_GYRATION).difference(segment_lengths_m)
        if missing_lengths:
            raise ValueError(f"missing segment lengths for rigid model: {sorted(missing_lengths)}")
        if any(not np.isfinite(segment_lengths_m[name]) or segment_lengths_m[name] <= 0
               for name in DE_LEVA_RADIUS_OF_GYRATION):
            raise ValueError("rigid-model segment lengths must be finite and positive")

    force_on_arm = np.zeros((len(t), 3), dtype=float)
    moment_on_arm_shoulder = np.zeros((len(t), 3), dtype=float)
    moment_on_arm_thorax = np.zeros((len(t), 3), dtype=float)
    segment_coms: dict[str, np.ndarray] = {}
    segment_velocities: dict[str, np.ndarray] = {}
    segment_accelerations: dict[str, np.ndarray] = {}
    segment_forces: dict[str, np.ndarray] = {}
    segment_masses: dict[str, float] = {}
    segment_rotational_torques: dict[str, np.ndarray] = {}
    segment_inertia_tensors: dict[str, np.ndarray] = {}
    segment_angular_velocities: dict[str, np.ndarray] = {}
    segment_angular_accelerations: dict[str, np.ndarray] = {}

    for (name, mass_fraction, com_fraction), (proximal, distal) in zip(DE_LEVA_ARM, endpoints):
        segment_mass = body_mass_kg * mass_fraction * mass_scale
        com = proximal + com_fraction * (distal - proximal)
        velocity = gradient(com, t)
        acceleration = gradient(velocity, t)
        segment_force = segment_mass * (acceleration - GRAVITY_VEC)
        rotational_torque = np.zeros((len(t), 3), dtype=float)
        if model == "rigid":
            basis = segment_frames[name]
            angular_velocity = _rotation_angular_velocity(basis, t)
            angular_acceleration = _finite_gradient(angular_velocity, t)
            radii = np.asarray(DE_LEVA_RADIUS_OF_GYRATION[name], dtype=float)
            inertia_local = segment_mass * (float(segment_lengths_m[name]) * radii) ** 2
            inertia_lab = np.einsum("nij,j,nkj->nik", basis, inertia_local, basis)
            inertia_omega = np.einsum("nij,nj->ni", inertia_lab, angular_velocity)
            rotational_torque = (
                np.einsum("nij,nj->ni", inertia_lab, angular_acceleration)
                + np.cross(angular_velocity, inertia_omega)
            )
            segment_rotational_torques[name] = rotational_torque
            segment_inertia_tensors[name] = inertia_lab
            segment_angular_velocities[name] = angular_velocity
            segment_angular_accelerations[name] = angular_acceleration
        force_on_arm += segment_force
        moment_on_arm_shoulder += np.cross(com - shoulder, segment_force)
        moment_on_arm_thorax += np.cross(com - center, segment_force)
        moment_on_arm_shoulder += rotational_torque
        moment_on_arm_thorax += rotational_torque
        segment_coms[name] = com
        segment_velocities[name] = velocity
        segment_accelerations[name] = acceleration
        segment_forces[name] = segment_force
        segment_masses[name] = segment_mass

    return {
        "force_thorax_on_arm_N": force_on_arm,
        "moment_thorax_on_arm_about_shoulder_Nm": moment_on_arm_shoulder,
        "moment_thorax_on_arm_about_thorax_Nm": moment_on_arm_thorax,
        "force_arm_on_thorax_N": -force_on_arm,
        "moment_arm_on_thorax_about_shoulder_Nm": -moment_on_arm_shoulder,
        "moment_arm_on_thorax_about_thorax_Nm": -moment_on_arm_thorax,
        "segment_com_m": segment_coms,
        "segment_velocity_m_s": segment_velocities,
        "segment_acceleration_m_s2": segment_accelerations,
        "segment_force_thorax_on_arm_N": segment_forces,
        "segment_mass_kg": segment_masses,
        "segment_rotational_inertia_torque_on_arm_Nm": segment_rotational_torques,
        "segment_inertia_tensor_lab_kg_m2": segment_inertia_tensors,
        "segment_angular_velocity_lab_rad_s": segment_angular_velocities,
        "segment_angular_acceleration_lab_rad_s2": segment_angular_accelerations,
        "joint_centres_m": {
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "hand": hand,
            "thorax_center": center,
        },
    }


def momentum_balance_reaction_impulse(
    load: dict[str, np.ndarray],
    time_s: np.ndarray,
    thorax_center: np.ndarray,
    start_index: int,
    end_index: int,
) -> np.ndarray:
    """Exact discrete moving-centre angular-momentum reaction impulse.

    This endpoint identity matches the independent impulse calculation in
    ``check_arm_torque_handedness.py``.  It is reported separately from the
    trapezoidal integral of the framewise acceleration-derived moment because
    those discretizations are close but not identical.
    """
    t = np.asarray(time_s, dtype=float)
    center = np.asarray(thorax_center, dtype=float)
    if not (0 <= start_index < end_index < len(t)):
        raise ValueError("invalid moving-centre impulse indices")
    center_velocity = gradient(center, t)
    momentum = np.zeros((len(t), 3), dtype=float)
    arm_linear_momentum = np.zeros((len(t), 3), dtype=float)
    gravity_torque = np.zeros((len(t), 3), dtype=float)
    for name, mass in load["segment_mass_kg"].items():
        com = load["segment_com_m"][name]
        velocity = load["segment_velocity_m_s"][name]
        relative = com - center
        momentum += mass * np.cross(relative, velocity)
        arm_linear_momentum += mass * velocity
        gravity_torque += mass * np.cross(relative, GRAVITY_VEC)
    a, b = start_index, end_index
    arrays = (momentum[[a, b]], center_velocity[a : b + 1],
              arm_linear_momentum[a : b + 1], gravity_torque[a : b + 1])
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("nonfinite moving-centre momentum samples")
    transport_and_gravity = np.cross(center_velocity[a : b + 1], arm_linear_momentum[a : b + 1]) - gravity_torque[a : b + 1]
    return -(
        momentum[b] - momentum[a]
        + np.trapezoid(transport_and_gravity, t[a : b + 1], axis=0)
    )


def mirror_axial_vector(vector: np.ndarray) -> np.ndarray:
    """Reflect an axial vector under M=diag(1,-1,1): det(M) * M * v."""
    return -np.einsum("ij,...j->...i", MIRROR_M, np.asarray(vector, dtype=float))


def mirror_polar_vector(vector: np.ndarray) -> np.ndarray:
    """Reflect a polar vector under M=diag(1,-1,1): M * v."""
    return np.einsum("ij,...j->...i", MIRROR_M, np.asarray(vector, dtype=float))
