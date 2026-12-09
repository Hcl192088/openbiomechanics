"""BR: audit shoulder joint power in the humerus frame over BR–MIR."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from audit_segment_velocity_frames import export_signs, torso_angle_frame

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "pitching_batch_br_outputs"
ID = "session_pitch"
KEY = [ID, "time"]
OFFICIAL = "shoulder_energy_generated"
JFP = "shoulder_energy_transfer_jfp"
THORAX = "thorax_dist_seg_pwr"
ARM = "upper_arm_prox_seg_pwr"

# These signs describe the public CSV exports in the frames below. They were
# checked against the official arm- and thorax-end torque powers separately.
MOMENT_SIGNS = {"R": ((1, 1, 1), (-1, 1, 1)), "L": ((1, 1, -1), (1, 1, -1))}


def xyz(name):
    return [f"{name}_{axis}" for axis in "xyz"]


def read_signal(name, columns):
    return pd.read_csv(DATA / "full_sig" / f"{name}.csv", usecols=KEY + columns)


def relative_frame(angles, hand):
    """Humerus axes as columns in the native thorax frame."""
    if hand == "R":
        angles = np.array([180, 0, 0]) - angles
    return Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()


def nrmse(reconstructed, official):
    return np.linalg.norm(reconstructed - official) / np.linalg.norm(official)


def reconstruct(frame, hand):
    """Compute three independent power comparisons without fitted gains."""
    rotation = relative_frame(frame[xyz("shoulder_angle")].to_numpy(), hand)
    thorax_lab = torso_angle_frame(frame[xyz("torso_angle")].to_numpy(), hand)
    humerus_z = (thorax_lab @ rotation)[:, :, 2]
    shaft = frame[xyz("shoulder_jc")].to_numpy() - frame[xyz("elbow_jc")].to_numpy()
    shaft /= np.linalg.norm(shaft, axis=1, keepdims=True)

    relative = np.radians(frame[xyz("shoulder_velo")].to_numpy())
    if hand == "L":
        relative = -relative
    torso = np.radians(frame[xyz("torso_velo")].to_numpy()) * export_signs("torso", hand)
    torso_in_arm = np.einsum("nji,nj->ni", rotation, torso)
    arm_sign, thorax_sign = MOMENT_SIGNS[hand]
    arm_moment = frame[xyz("shoulder_upper_arm_moment")].to_numpy() * arm_sign
    thorax_moment = frame[xyz("shoulder_thorax_moment")].to_numpy() * thorax_sign
    thorax_moment_in_arm = np.einsum("nji,nj->ni", rotation, thorax_moment)
    arm_end = arm_moment * (relative + torso_in_arm)
    thorax_end = -thorax_moment_in_arm * torso_in_arm

    adjacent = (frame[ID].to_numpy()[1:] == frame[ID].to_numpy()[:-1])
    start = rotation[:-1][adjacent]
    end = rotation[1:][adjacent]
    dt = np.diff(frame.time.to_numpy())[adjacent]
    rotation_omega = Rotation.from_matrix(start.transpose(0, 2, 1) @ end).as_rotvec()
    rotation_omega /= dt[:, None]
    omega_mid = ((relative[1:] + relative[:-1]) / 2)[adjacent]

    official = frame[OFFICIAL].to_numpy()
    diagnostics = {
        "shaft_cos_mean": np.mean(np.einsum("ni,ni->n", humerus_z, shaft)),
        "relative_omega_nrmse": nrmse(omega_mid, rotation_omega),
        "moment_norm_nrmse": nrmse(
            np.linalg.norm(arm_moment, axis=1), np.linalg.norm(thorax_moment, axis=1)
        ),
        "moment_vector_nrmse": nrmse(arm_moment, thorax_moment_in_arm),
        "thorax_end_nrmse": nrmse(thorax_end.sum(1), frame[THORAX] + frame[JFP]),
        "arm_end_nrmse": nrmse(arm_end.sum(1), frame[ARM] - frame[JFP]),
        "official_identity_max_error_W": np.max(np.abs(official - frame[THORAX] - frame[ARM])),
    }
    return {
        "arm_moment_relative_velocity": arm_moment * relative,
        "thorax_moment_rotated_to_arm": thorax_moment_in_arm * relative,
        "two_segment_end_powers": arm_end + thorax_end,
    }, diagnostics


def main():
    frame = read_signal("energy_flow", [OFFICIAL, THORAX, ARM, JFP, "BR_time", "MIR_time"])
    total = len(frame)
    for file, columns in (
        ("forces_moments", xyz("shoulder_upper_arm_moment") + xyz("shoulder_thorax_moment")),
        ("joint_velos", xyz("shoulder_velo") + xyz("torso_velo")),
        ("joint_angles", xyz("shoulder_angle") + xyz("torso_angle")),
        ("landmarks", xyz("shoulder_jc") + xyz("elbow_jc")),
    ):
        signal = read_signal(file, columns)
        frame = frame.merge(signal, on=KEY, validate="one_to_one")
        if len(frame) != total or len(signal) != total:
            raise ValueError(f"{file} time keys differ from energy_flow")
    poi = pd.read_csv(DATA / "poi" / "poi_metrics.csv", usecols=[ID, "p_throws"])
    frame = frame.merge(poi, on=ID, validate="many_to_one")
    if len(frame) != total or set(frame[ID]) != set(poi[ID]) or set(frame.p_throws) != {"L", "R"}:
        raise ValueError("POI handedness does not cover the complete pitch set")
    phase = frame[frame.time.between(frame.BR_time, frame.MIR_time)].sort_values(KEY)
    if set(phase[ID]) != set(poi[ID]) or not np.isfinite(phase.select_dtypes("number")).all().all():
        raise ValueError("Missing BR–MIR shoulder input")

    rows, diagnostics, pitches = [], [], []
    for hand, group in phase.groupby("p_throws"):
        official = group[OFFICIAL].to_numpy()
        candidates, checks = reconstruct(group, hand)
        diagnostics.append({"hand": hand, **checks})
        for name, axes in candidates.items():
            signal = axes.sum(1)
            error = nrmse(signal, official)
            r = np.corrcoef(signal, official)[0, 1]
            rows.append(dict(hand=hand, candidate=name, pitches=group[ID].nunique(),
                             frames=len(group), nrmse=error, r=r,
                             passed=error <= 0.10 and r >= 0.95))
            comparison = group[[ID, OFFICIAL]].assign(reconstructed=signal)
            for key, pitch in comparison.groupby(ID):
                pitches.append(dict(hand=hand, candidate=name, session_pitch=key, frames=len(pitch),
                                    nrmse=nrmse(pitch.reconstructed, pitch[OFFICIAL]),
                                    r=pitch.reconstructed.corr(pitch[OFFICIAL])))
    summary = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    summary.to_csv(OUT / "validation_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "frame_diagnostics.csv", index=False)
    pd.DataFrame(pitches).to_csv(OUT / "validation_per_pitch.csv", index=False)
    for row in summary.loc[summary.groupby("hand").nrmse.idxmin()].itertuples():
        print(f"{row.hand}: {row.pitches} pitches, {row.frames} frames, {row.candidate}, "
              f"NRMSE {row.nrmse:.4f}, r {row.r:.4f}, passed={row.passed}")


if __name__ == "__main__":
    main()
