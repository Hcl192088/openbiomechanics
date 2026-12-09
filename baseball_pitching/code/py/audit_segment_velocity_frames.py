"""Audit exported segment angular velocity against frame derivatives and landmark velocities."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from analyze_forearm_swing_joint_decomposition import angular_velocity, unit
from analyze_pelvis_rotation_force_lever import frames
from check_torso_velo_x_flexion import FULL_SIG_DIR, POI_PATH, load_grouped, pearson_r, xyz_cols

OUT = Path(__file__).with_name("segment_velocity_frame_audit_outputs")
POINTS = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "glove_shoulder_jc", "rear_hip", "lead_hip")
MIRROR = np.array([1., -1., 1.])


def thorax_frame(prox, dist, ap):
    z = unit(prox - dist)
    offset = ap - dist
    y = unit(offset - np.sum(offset * z, axis=1)[:, None] * z)
    return np.stack((np.cross(y, z), y, z), axis=2)


def compare(row, name, predicted, observed):
    row[f"{name}_r"] = pearson_r(predicted.ravel(), observed.ravel())
    row[f"{name}_rmse"] = np.sqrt(np.mean((predicted - observed) ** 2))
    for i, axis in enumerate("xyz"):
        row[f"{name}_{axis}_r"] = pearson_r(predicted[:, i], observed[:, i])
        row[f"{name}_{axis}_rmse"] = np.sqrt(np.mean((predicted[:, i] - observed[:, i]) ** 2))


def torso_angle_frame(angles, hand):
    frame = Rotation.from_euler("ZYX", angles[:, ::-1], degrees=True).as_matrix()
    return MIRROR[:, None] * frame * MIRROR if hand == "L" else frame


def export_signs(segment, hand):
    """Signs established by comparison to dR/dt in the reconstructed segment frame."""
    if segment == "torso":
        return (1, 1, -1) if hand == "L" else (-1, 1, 1)
    return (-1, 1, -1) if hand == "L" else (1, 1, 1)


def main():
    lm = load_grouped(FULL_SIG_DIR / "landmarks.csv", ["fp_poi_time", "BR_time", *xyz_cols(*POINTS)])
    angles = load_grouped(FULL_SIG_DIR / "joint_angles.csv", xyz_cols("pelvis_angle", "torso_angle"))
    velos = load_grouped(FULL_SIG_DIR / "joint_velos.csv", xyz_cols("torso_velo", "pelvis_velo"))
    hand = pd.read_csv(POI_PATH, usecols=["session_pitch", "p_throws"]).set_index("session_pitch").p_throws
    assert hand.index.is_unique and set(hand) == {"R", "L"}
    assert set(lm) == set(angles) == set(velos) == set(hand.index)
    rows = []
    for key, g in lm.items():
        t = g.time.to_numpy()
        v = velos[key]
        a = angles[key]
        assert np.array_equal(t, a.time) and np.array_equal(t, v.time) and np.all(np.diff(t) > 0)
        fp, br = g[["fp_poi_time", "BR_time"]].iloc[0]
        win = (t >= fp) & (t <= br)
        prox, dist, ap, sh, glove, rear, lead = (g[xyz_cols(p)].to_numpy() for p in POINTS)
        mid = (prox + dist) / 2
        torso = thorax_frame(prox, dist, ap)
        ref_t = angular_velocity(torso.transpose(2, 0, 1), t)
        _, pelvis, ref_p, hip_cos = frames(
            a.join(g[xyz_cols("rear_hip", "lead_hip")]), hand[key]
        )
        row = {"session_pitch": key, "p_throws": hand[key], "n_frames": int(win.sum()), "hip_axis_cos": hip_cos}
        angle_basis = torso_angle_frame(a[xyz_cols("torso_angle")].to_numpy(), hand[key])
        ref_angle = angular_velocity(angle_basis.transpose(2, 0, 1), t)
        # AP landmark offset approximates the RTA X axis, with opposite orientation in R.
        x = torso[:, :, 1] * (1 if hand[key] == "L" else -1)
        z = torso[:, :, 2]
        landmark_basis = np.stack((x, np.cross(z, x), z), axis=2)
        for i, axis in enumerate("xyz"):
            row[f"torso_basis_{axis}_cos"] = np.median(
                np.sum(angle_basis[win, :, i] * landmark_basis[win, :, i], axis=1)
            )
        for segment, basis, ref, r in (
            ("torso", angle_basis, ref_angle, sh - mid),
            ("pelvis", pelvis, ref_p, (lead - rear) / 2),
        ):
            raw = np.radians(v[xyz_cols(f"{segment}_velo")].to_numpy())
            corrected = raw * export_signs(segment, hand[key])
            lab = np.einsum("nij,nj->ni", basis, corrected)
            observed = np.gradient(r, t, axis=0)
            compare(row, segment + "_omega_export", lab[win], ref[win])
            compare(row, segment + "_rigid_raw", np.cross(raw, r)[win], observed[win])
            compare(row, segment + "_rigid_export", np.cross(lab, r)[win], observed[win])
            compare(row, segment + "_rigid_reference", np.cross(ref, r)[win], observed[win])
            if segment == "torso":
                lm_lab = np.einsum("nij,nj->ni", landmark_basis, corrected)
                compare(row, "torso_omega_export_vs_landmark", lab[win], ref_t[win])
                compare(row, "torso_omega_landmarkrot_vs_landmark", lm_lab[win], ref_t[win])
                compare(row, "torso_rigid_landmarkrot", np.cross(lm_lab, r)[win], observed[win])
                compare(row, "torso_rigid_landmark_reference", np.cross(ref_t, r)[win], observed[win])
                across = unit(sh - glove)
                up = unit(prox - dist - np.sum((prox - dist) * across, axis=1)[:, None] * across)
                shoulder_ref = angular_velocity((across, up, np.cross(across, up)), t)
                compare(row, "torso_omega_export_vs_shoulder", lab[win], shoulder_ref[win])
                compare(row, "torso_rigid_shoulder_reference", np.cross(shoulder_ref, r)[win], observed[win])

        rows.append(row)
    result = pd.DataFrame(rows)
    metrics = result.filter(regex="(?<!_[xyz])_(?:r|rmse)$|_cos$").columns
    summary = result.groupby("p_throws")[list(metrics)].median().T
    print(summary.round(4).to_string())

    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "per_pitch.csv", index=False)
    summary.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
