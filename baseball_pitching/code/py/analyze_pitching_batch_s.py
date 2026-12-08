"""Batch S: raw-marker registration, shoulder proxy, hip power and arm dynamics."""
import ast
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from analyze_nonthrowing_shoulder_sjm_c3d_marker import (
    DATA_DIR, c3d_time_vector, decode_label, ezc3d, load_input_table,
)
from analyze_pelvis_rotation_force_lever import frames as pelvis_frames

PY = Path(__file__).resolve().parent
OUT = PY / "pitching_batch_s_outputs"
ID, FP, BR = "session_pitch", "fp_poi_time", "BR_time"
KEY = [ID, "time"]
DT = 1 / 360
FILTER = butter(4, 20, fs=360, output="sos")
KP = ["lead_knee_jc", "rear_knee_jc"]
TH = ["thorax_dist", "thorax_prox", "thorax_ap"]
ARM = ["shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc"]
FORCE = "lead_hip_pelvis_force"
TARGET = "lead_hip_energy_transfer_jfp"
OFFICIAL = ["shoulder_upper_arm_moment", "elbow_moment"]
MOTION = ["shoulder_velo_z", "elbow_velo_x"]


def xyz(*names):
    return [f"{name}_{axis}" for name in names for axis in "xyz"]


def point(frame, name):
    return frame[xyz(name)].to_numpy(float)


def read(name, columns):
    return pd.read_csv(DATA_DIR / "full_sig" / f"{name}.csv", usecols=KEY + columns)


def save(data, name):
    pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def gradient(a):
    return np.gradient(a, DT, axis=0, edge_order=2)


def frame(z, x_hint):
    z = unit(z)
    y = unit(np.cross(z, x_hint))
    return np.stack((np.cross(y, z), y, z), axis=-1)


def raw(path):
    c = ezc3d.c3d(str(path))
    labels = [decode_label(v).removeprefix("Skeleton_001_") for v in c["parameters"]["POINT"]["LABELS"]["value"]]
    assert len(set(labels)) == len(labels), path
    units = decode_label(c["parameters"]["POINT"]["UNITS"]["value"][0])
    fps = c["header"]["points"]["frame_rate"]
    assert units == "m" and fps == 360, (path, units, fps)
    points = c["data"]["points"][:3].transpose(2, 1, 0).copy()
    points[np.all(points == 0, axis=-1)] = np.nan
    # Preserve missing intervals and filter every contiguous observed run independently.
    for j in range(len(labels)):
        valid = np.isfinite(points[:, j]).all(axis=1)
        starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
        stops = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1
        for start, stop in zip(starts, stops):
            if stop-start > 15:
                points[start:stop, j] = sosfiltfilt(FILTER, points[start:stop, j], axis=0)
            else:
                points[start:stop, j] = np.nan
    return c3d_time_vector(c), dict(zip(labels, points.transpose(1, 0, 2)))


def register(t, clock, markers, g, lead):
    """Compare physical knee trajectories on the identical interior frames for each shift."""
    rear = "R" if lead == "L" else "L"
    try:
        knees = np.stack([(markers[s+"KNE"] + markers[s+"MKNE"]) / 2
                          for s in (lead, rear)], axis=1)
    except KeyError:
        return None
    published = np.stack([point(g, name) for name in KP], axis=1)
    indices = np.rint((t-clock[0])/DT).astype(int)
    use = (indices >= 2) & (indices < len(clock)-2)
    shifts = np.arange(-2, 3)
    candidate = knees[indices[use][None, :] - shifts[:, None]]
    valid = np.isfinite(candidate).all(axis=(0, 2, 3)) & np.isfinite(published[use]).all(axis=(1, 2))
    if valid.sum() < 20:
        return None
    # Position and frame-to-frame motion are independent scoring checks.
    pred = candidate[:, valid]
    ref = published[use][valid]
    mse = np.mean(np.sum((pred-ref)**2, axis=-1), axis=(1, 2))
    dif = np.diff(indices[use][valid]) == 1
    vmse = np.mean(np.sum((np.diff(pred, axis=1)[:, dif] -
                           np.diff(ref, axis=0)[dif])**2, axis=-1), axis=(1, 2))
    return mse, vmse, int(valid.sum())


def aligned(t, clock, signals):
    idx = np.rint((t-clock[0])/DT).astype(int)
    covered = (idx >= 0) & (idx < len(clock))
    offset = np.max(abs(t[covered]-clock[idx[covered]]))
    assert offset <= .00005001, offset
    out = {}
    for name, values in signals.items():
        out[name] = np.full((len(t), 3), np.nan)
        out[name][covered] = values[idx[covered]]
    return out, offset


def event_indices(t, fp, br):
    ix = np.flatnonzero((t >= fp-1e-6) & (t <= br+1e-6))
    assert max(abs(t[ix[0]]-fp), abs(t[ix[-1]]-br)) <= DT + 1e-6
    return ix


def shoulder(g, markers, ix, hand):
    origin = (markers["C7"] + markers["CLAV"]) / 2
    lower = (markers["T10"] + markers["STRN"]) / 2
    up = unit(origin-lower)
    front_hint = (markers["CLAV"]+markers["STRN"]-markers["C7"]-markers["T10"]) / 2
    front = unit(front_hint-dot(front_hint, up)[:, None]*up)
    distal, proximal, ap = [point(g, name) for name in TH]
    obp_up = unit(proximal-distal)
    obp_front = unit((ap-distal)-dot(ap-distal, obp_up)[:, None]*obp_up)
    joint = point(g, "shoulder_jc")
    acromion = markers[hand+"SHO"]
    series = {"acromion": dot(acromion-origin, front),
              "joint_same_frame": dot(joint-origin, front),
              "joint_obp_frame": dot(joint-distal, obp_front)}
    result, curves = {}, {}
    for name, values in series.items():
        values = values[ix]
        change = 1000*(values-values[0])
        result[name+"_br_mm"] = change[-1]
        result[name+"_backward_mm"] = -change.min()
        result[name+"_peak_ms"] = 1000*DT*np.argmin(change)
        curves[name+"_mm"] = change
    result["same_frame_delta_rms_mm"] = np.sqrt(np.mean((curves["acromion_mm"]-curves["joint_same_frame_mm"])**2))
    result["curve_r_same_frame"] = pearson(curves["acromion_mm"], curves["joint_same_frame_mm"])
    result["curve_r_obp_frame"] = pearson(curves["acromion_mm"], curves["joint_obp_frame_mm"])
    return result, pd.DataFrame(curves)


def hip(g, markers, ix, hand, signs):
    lead, rear = ("L", "R") if hand == "R" else ("R", "L")
    direction = 1 if lead == "L" else -1
    a = (markers["LASI"] + markers["RASI"]) / 2
    p = (markers["LPSI"] + markers["RPSI"]) / 2
    left = unit(markers["LASI"]-markers["RASI"])
    front = unit((a-p)-dot(a-p, left)[:, None]*left)
    up = np.cross(front, left)
    t, rotation, omega, cosine = pelvis_frames(g, hand)
    assert abs(cosine) >= .99, (g[ID].iloc[0], cosine)
    air = (t >= g.pkh_time.iloc[0]) & (t < min(t[ix[0]], t[ix[0]]+g.contact_ms.iloc[0]/1000))
    calibration = air & np.isfinite(a+p).all(axis=1)
    if not calibration.any():
        raise ValueError("no complete pre-contact pelvis calibration")
    width = np.median(np.linalg.norm(markers["LASI"]-markers["RASI"], axis=1)[calibration])
    depth = np.median(np.linalg.norm(a-p, axis=1)[calibration])
    legs = [np.median(np.linalg.norm(markers[s+"ASI"]-markers[s+"MANK"], axis=1)[calibration])
            for s in (lead, rear)]
    c = .115*np.mean(legs)-.0153
    troc = .1288*legs[0]-.04856
    theta, beta, radius = .5, .314, .007
    davis_ap = c*np.cos(theta)*np.sin(beta)-(troc+radius)*np.cos(beta)
    davis_si = -c*np.cos(theta)*np.cos(beta)-(troc+radius)*np.sin(beta)
    knee = (markers[lead+"KNE"]+markers[lead+"MKNE"])/2
    landmark = point(g, "lead_hip")
    thigh = frame(markers[lead+"THI"]-knee, markers[lead+"MKNE"]-markers[lead+"KNE"])
    local = (thigh.transpose(0, 2, 1) @ (landmark-knee)[..., None])[..., 0]
    candidates = {
        "landmark_hip": landmark,
        "harrington": a-(.24*depth+.0099)*front+direction*(.33*width+.0073)*left-(.30*width+.0109)*up,
        "bell": a-.19*width*front+direction*.36*width*left-.30*width*up,
        "davis_dynamic_leg_proxy": a+davis_ap*front+direction*(width/2-c*np.sin(theta))*left+davis_si*up,
        "thigh_fixed_hip": knee+(thigh @ np.nanmedian(local[calibration], axis=0)),
        "marker_knee_end": knee,
        "landmark_knee_end": point(g, "lead_knee_jc"),
    }
    force = (rotation @ (point(g, FORCE)*signs[hand])[..., None])[..., 0]
    target = g[TARGET].to_numpy()[ix]
    mid = (landmark+point(g, "rear_hip"))/2
    ez = rotation[:, :, 2]
    peak_window = np.flatnonzero((t >= t[ix[0]]-.1) & (t <= t[ix[-1]]+1e-6))
    spin = dot(omega, ez)
    peak = peak_window[np.argmax(abs(spin[peak_window]))]
    power, lever = {"official_w": target}, {}
    for name, pos in candidates.items():
        power[name] = dot(force, gradient(pos))[ix]
        axial = dot(np.cross(pos-mid, force), ez)*spin
        if peak >= ix[0]:
            a0, a1 = ix[ix <= peak], ix[ix >= peak]
            lever[name+"_fp_peak_j"] = np.trapezoid(axial[a0], dx=DT)
            lever[name+"_peak_br_j"] = np.trapezoid(axial[a1], dx=DT)
    df = pd.DataFrame(power)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("nonfinite common FP–BR power window")
    return df, lever


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def compare_stats(df, pairs):
    """Resample session moments. Within uses pitch deviations, between uses means."""
    rows = []
    for x, y in pairs:
        data = df[["session", x, y]].dropna()
        blocks = [g[[x, y]].to_numpy() for _, g in data.groupby("session")]
        n = len(blocks)
        draws = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), 2000)
        for level in ("pitch", "between", "within"):
            arrays = blocks
            if level == "between":
                arrays = [a.mean(axis=0, keepdims=True) for a in blocks]
            if level == "within":
                arrays = [a-a.mean(axis=0) for a in blocks]
            moments = np.array([[len(a), *a.sum(axis=0), *(a*a).sum(axis=0),
                                 np.prod(a, axis=1).sum()] for a in arrays])
            def corr(m):
                count, sx, sy, xx, yy, xy = m.T
                return (xy-sx*sy/count)/np.sqrt((xx-sx*sx/count)*(yy-sy*sy/count))
            lo, hi = np.quantile(corr(draws @ moments), [.025, .975])
            rows.append(dict(x=x, y=y, level=level, r=corr(moments.sum(axis=0)),
                             lo=lo, hi=hi, pitches=len(data), pitchers=n))
    return rows


def cross_matrix(v):
    return np.cross(v[:, None, :], np.eye(3)[None, :, :]).transpose(0, 2, 1)


def angular_velocity(rot):
    delta = rot[2:] @ rot[:-2].transpose(0, 2, 1)
    v = Rotation.from_matrix(delta).as_rotvec() / (2*DT)
    return np.vstack((v[0], v, v[-1]))


def arm_dynamics(g, marker, ix, hand, mass):
    """Prescribed-thorax floating base with three 3-DOF joints in lab-vector form."""
    s, e, w, tip = [point(g, name) for name in ARM]
    origin = (marker["C7"] + marker["CLAV"])/2
    base = frame(origin-(marker["T10"]+marker["STRN"])/2,
                 marker["CLAV"]+marker["STRN"]-marker["C7"]-marker["T10"])
    axes = [marker[hand+"MELB"]-marker[hand+"ELB"],
            marker[hand+"WRB"]-marker[hand+"WRA"],
            marker[hand+"WRB"]-marker[hand+"WRA"]]
    vectors = [e-s, w-e, marker[hand+"FIN"]-w]
    rotations = [frame(v, x) for v, x in zip(vectors, axes)]
    # de Leva adult male: mass fraction, proximal COM fraction, transverse/transverse/longitudinal k/L.
    parameters = [(0.0271, .5772, [.285, .269, .158]),
                  (0.0162, .4574, [.276, .265, .121]),
                  (0.0061, .7900, [.628, .513, .401])]
    lengths = [np.median(np.linalg.norm(v[ix], axis=1)) for v in vectors]
    links = [length*r[:, :, 2] for length, r in zip(lengths, rotations)]
    joints = [s, s+links[0], s+links[0]+links[1]]
    omega = [angular_velocity(r) for r in rotations]
    wb = angular_velocity(base)
    rel = np.stack((omega[0]-wb, omega[1]-omega[0], omega[2]-omega[1]), axis=1)
    qdd = gradient(rel)-np.cross(wb[:, None, :], rel)
    alpha_base = gradient(wb)
    arm_omega = [o-wb for o in omega]
    alpha_transport = [np.cross(wb, o) for o in arm_omega]
    base_accel = gradient(gradient(origin))
    offset = s-origin
    rigid_accel = base_accel + np.cross(alpha_base, offset) + np.cross(wb, np.cross(wb, offset))
    shoulder_residual = gradient(gradient(s))-rigid_accel
    n = len(g)
    inertia = np.zeros((n, 9, 9))
    biases = {k: np.zeros((n, 9)) for k in
              ("trunk_linear", "trunk_angular", "arm_velocity", "shoulder_translation", "gravity")}
    gravity = np.broadcast_to([0, 0, -9.80665], (n, 3))
    for j, (fraction, com_fraction, gyration) in enumerate(parameters):
        m = mass*fraction
        rot = rotations[j]
        tensor = rot @ np.diag(m*(lengths[j]*np.array(gyration))**2) @ rot.transpose(0, 2, 1)
        com = joints[j]+com_fraction*links[j]
        linear = np.zeros((n, 3, 9))
        angular = np.zeros_like(linear)
        for k in range(j+1):
            linear[:, :, 3*k:3*k+3] = -cross_matrix(com-joints[k])
            angular[:, :, 3*k:3*k+3] = np.eye(3)
        lt, at = linear.transpose(0, 2, 1), angular.transpose(0, 2, 1)
        inertia += m*(lt @ linear) + at @ tensor @ angular

        def inertial_load(accel, alpha, ang_vel):
            momentum = (tensor @ ang_vel[..., None])[..., 0]
            moment = (tensor @ alpha[..., None])[..., 0]+np.cross(ang_vel, momentum)
            return (lt @ (m*accel)[..., None] + at @ moment[..., None])[..., 0]

        full_acc = rigid_accel.copy()
        fixed_acc = np.zeros_like(full_acc)
        for k in range(j+1):
            r = links[k]*(com_fraction if k == j else 1)
            full_acc += np.cross(alpha_base+alpha_transport[k], r)+np.cross(omega[k], np.cross(omega[k], r))
            fixed_acc += np.cross(arm_omega[k], np.cross(arm_omega[k], r))
        zero = np.zeros_like(wb)
        fixed = inertial_load(fixed_acc, zero, arm_omega[j])
        full = inertial_load(full_acc, alpha_base+alpha_transport[j], omega[j])
        linear_load = inertial_load(base_accel, zero, zero)
        biases["trunk_linear"] += linear_load
        biases["trunk_angular"] += full-fixed-linear_load
        biases["arm_velocity"] += fixed
        biases["shoulder_translation"] += inertial_load(shoulder_residual, zero, zero)
        biases["gravity"] += inertial_load(-gravity, zero, zero)

    net = (inertia @ qdd.reshape(n, 9, 1))[..., 0]+sum(biases.values())
    sources = {"net": net, **{k: -v for k, v in biases.items()}}
    accelerations = {k: np.linalg.solve(inertia, v[..., None])[..., 0].reshape(n, 3, 3)
                     for k, v in sources.items()}
    closure = float(np.max(abs(sum(accelerations.values())-qdd)))
    assert closure < 1e-7, closure

    ir = rotations[0][:, :, 2]*(-1 if hand == "R" else 1)
    extension = -unit(np.cross(vectors[0], vectors[1]))
    speed = np.linalg.norm(gradient(tip), axis=1)
    peak = ix[np.argmax(speed[ix])]
    sample = ix[ix <= peak]
    per_pitch = {"peak_hand_m_s": speed[peak], "peak_ms": 1000*(peak-ix[0])*DT,
                 "hand_length_proxy_m": lengths[2],
                 "closure_rad_s2": closure, "mass_matrix_condition_max": np.linalg.cond(inertia[ix]).max()}
    validation = {
        "shoulder_magnitude_model_Nm": np.linalg.norm(net[ix, :3], axis=1),
        "elbow_magnitude_model_Nm": np.linalg.norm(net[ix, 3:6], axis=1),
        "shoulder_magnitude_official_Nm": np.linalg.norm(point(g, OFFICIAL[0])[ix], axis=1),
        "elbow_magnitude_official_Nm": np.linalg.norm(point(g, OFFICIAL[1])[ix], axis=1),
    }
    for j, (label, axis, torque, velo) in enumerate(zip(
            ("shoulder_ir", "elbow_extension"), (ir, extension),
            ("shoulder_upper_arm_moment_z", "elbow_moment_x"), MOTION)):
        q = dot(rel[:, j], axis)
        validation[label+"_model_Nm"] = dot(net[:, j*3:j*3+3], axis)[ix]
        validation[label+"_official_Nm"] = g[torque].to_numpy()[ix]*(1 if j == 0 else -1)
        validation[label+"_model_rad_s"] = q[ix]
        validation[label+"_official_rad_s"] = np.deg2rad(g[velo].to_numpy()[ix])
        per_pitch[label+"_initial"] = q[sample[0]]
        per_pitch[label+"_peak"] = q[peak]
        for name, acc in accelerations.items():
            per_pitch[label+"_"+name] = np.trapezoid(dot(acc[:, j], axis)[sample], dx=DT)
        transport = dot(np.cross(wb, rel[:, j]), axis)+dot(rel[:, j], gradient(axis))
        per_pitch[label+"_axis_transport"] = np.trapezoid(transport[sample], dx=DT)
        per_pitch[label+"_trunk"] = (per_pitch[label+"_trunk_linear"] +
                                      per_pitch[label+"_trunk_angular"])
        all_sources = [*accelerations, "axis_transport"]
        per_pitch[label+"_integration_residual"] = q[peak]-q[sample[0]]-sum(
            per_pitch[label+"_"+k] for k in all_sources)
    return per_pitch, pd.DataFrame(validation)


def power_stats(data):
    candidates = [c for c in data if c not in [ID, "session", "hand", "time", "official_w"]]
    rows = []
    for hand, group in [("both", data), *data.groupby("hand")]:
        for candidate in candidates:
            x, y = group[candidate], group.official_w
            rows.append(dict(hand=hand, candidate=candidate, r=pearson(x, y),
                             rmse_w=np.sqrt(np.mean((x-y)**2)),
                             median_abs_ratio=np.median(abs(x))/np.median(abs(y)),
                             pitches=group[ID].nunique(), pitchers=group.session.nunique(),
                             frames=len(group)))
    pitch = data.groupby([ID, "session"])[candidates].apply(
        lambda b: ((b.sub(data.loc[b.index, "official_w"], axis=0))**2).mean())
    per_session = np.sqrt(pitch).groupby("session").mean()
    n = len(per_session)
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), 2000)/n
    contrasts = []
    for candidate in candidates:
        delta = per_session[candidate]-per_session.landmark_hip
        lo, hi = np.quantile(draws @ delta, [.025, .975])
        contrasts.append(dict(candidate=candidate, delta_rmse_w=delta.mean(), lo=lo, hi=hi))
    return rows, contrasts


def moment_stats(data):
    rows = []
    for hand, group in [("both", data), *data.groupby("hand")]:
        for label in ("shoulder_ir", "elbow_extension", "shoulder_magnitude", "elbow_magnitude"):
            for units in (("Nm",) if label.endswith("magnitude") else ("Nm", "rad_s")):
                x = group[label+"_model_"+units].to_numpy()
                y = group[label+"_official_"+units].to_numpy()
                good = np.isfinite(x+y)
                x, y = x[good], y[good]
                rows.append(dict(hand=hand, axis=label, unit=units, r=pearson(x, y),
                                 rmse=np.sqrt(np.mean((x-y)**2)),
                                 rms_ratio=np.sqrt(np.mean(x*x)/np.mean(y*y)), frames=len(x),
                                 median_pitch_r=group.groupby(ID).apply(
                                     lambda b: b[label+"_model_"+units].corr(b[label+"_official_"+units]),
                                     include_groups=False).median()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("0", "S1", "S2", "S3"))
    part = parser.parse_args().part
    OUT.mkdir(exist_ok=True)
    matched = load_input_table().set_index(ID, verify_integrity=True)
    extra = pd.read_csv(DATA_DIR / "poi/poi_metrics.csv", usecols=[ID, "session"]).set_index(ID)
    mass = pd.read_csv(DATA_DIR / "metadata.csv", usecols=[ID, "session_mass_kg"]).set_index(ID)
    matched = matched.join(extra, validate="one_to_one").join(mass, validate="one_to_one")
    contact = pd.read_csv(PY / "pelvis_rotation_sources_outputs/per_pitch.csv",
                          usecols=[ID, "t_contact_ms"]).rename(columns={"t_contact_ms": "contact_ms"})
    signs_file = pd.read_csv(PY / "pelvis_rotation_force_lever_outputs/checks.csv", index_col=0).iloc[:, 0]
    signs = {h: np.asarray(ast.literal_eval(signs_file[f"lead_{h}_force_signs"])) for h in "RL"}
    assert all(int(signs_file[f"lead_{h}_jfp_sign"]) == 1 for h in signs)
    columns = {"0": xyz(*KP), "S1": xyz(*TH, "shoulder_jc"),
               "S2": xyz("lead_hip", "rear_hip", "lead_knee_jc")+["pkh_time"],
               "S3": xyz(*ARM)}
    data = read("landmarks", columns[part]+[FP, BR])
    if part == "S2":
        data = data.merge(read("joint_angles", xyz("pelvis_angle")), on=KEY, validate="one_to_one")
        data = data.merge(read("forces_moments", xyz(FORCE)), on=KEY, validate="one_to_one")
        data = data.merge(read("energy_flow", [TARGET]), on=KEY, validate="one_to_one")
        data = data.merge(contact, on=ID, how="left", validate="many_to_one")
    if part == "S3":
        data = data.merge(read("forces_moments", xyz(OFFICIAL[0], OFFICIAL[1])),
                          on=KEY, validate="one_to_one")
        data = data.merge(read("joint_velos", MOTION), on=KEY, validate="one_to_one")
    assert set(data[ID]) == set(matched.index)
    summaries, signals, exclusions = [], [], []
    counter = Counter()
    shift = None
    mismatches = set()
    if part != "0":
        registration = pd.read_csv(OUT / "0_alignment_summary.csv")
        shift = int(registration.loc[registration.position_rmse_mm.idxmin(), "shift_frames"])
        assert shift == int(registration.loc[registration.motion_rmse_mm_per_frame.idxmin(), "shift_frames"])
        audit = pd.read_csv(OUT / "0_per_pitch.csv")
        by_pitch = audit.groupby(ID)
        position_best = audit.loc[by_pitch.position_mse.idxmin()].set_index(ID).shift_frames
        motion_best = audit.loc[by_pitch.motion_mse.idxmin()].set_index(ID).shift_frames
        mismatches = set(position_best.index[(position_best != shift) & (motion_best != shift)])
    for pitch, group in data.groupby(ID, sort=False):
        g = group.sort_values("time")
        meta = matched.loc[pitch]
        hand = meta.p_throws
        t = g.time.to_numpy()
        ix = event_indices(t, meta[FP], meta[BR])
        base = {ID: pitch, "session": meta.session, "hand": hand,
                "pitch_speed_mph": meta.pitch_speed_mph}
        assert abs(meta[BR]-g[BR].iloc[0]) < 1e-6 and abs(meta[FP]-g[FP].iloc[0]) < 1e-6
        if pitch in mismatches:
            exclusions.append({**base, "reason": "C3D knee position and motion both fail dataset registration"})
            continue
        path = Path(meta.c3d_path)
        if not path.is_file():
            exclusions.append({**base, "reason": "matched C3D missing"})
            continue
        clock, marker = raw(path)
        if part == "0":
            counter.update(marker.keys())
            if not counter.total()-len(marker):
                save([{"file": path.name, "label": label} for label in marker], "0_first_file_labels")
            lead = "L" if hand == "R" else "R"
            fit = register(t, clock, marker, g, lead)
            if fit is None:
                exclusions.append({**base, "reason": "knee alignment comparison unavailable"})
                continue
            mse, vmse, n = fit
            for k, p, v in zip(range(-2, 3), mse, vmse):
                summaries.append({**base, "shift_frames": k, "position_mse": p, "motion_mse": v,
                                  "matched_frames": n, "c3d_first_s": clock[0]+k*DT,
                                  "c3d_last_s": clock[-1]+k*DT, "grid_max_offset_ms": 1000*np.max(abs(t-np.rint(t/DT)*DT))})
            continue
        marker, offset = aligned(t, clock+shift*DT, marker)
        required = {
            "S1": ["C7", "CLAV", "T10", "STRN", hand+"SHO"],
            "S2": ["LASI", "RASI", "LPSI", "RPSI", "LMANK", "RMANK"]+
                  [("L" if hand == "R" else "R")+v for v in ("KNE", "MKNE", "THI")],
            "S3": ["C7", "CLAV", "T10", "STRN"]+
                  [hand+v for v in ("MELB", "ELB", "WRA", "WRB", "FIN")],
        }[part]
        pad = 5 if part == "S3" else 1
        window = slice(max(0, ix[0]-pad), ix[-1]+pad+1)
        missing = [key for key in required if key not in marker or
                   not np.isfinite(marker[key][window]).all()]
        if missing:
            exclusions.append({**base, "reason": "unavailable marker coverage: "+",".join(missing)})
            continue
        try:
            if part == "S1":
                result, signal = shoulder(g, marker, ix, hand)
                if not np.isfinite(signal.to_numpy()).all():
                    raise ValueError("nonfinite shoulder comparison window")
            elif part == "S2":
                if not np.isfinite(g.contact_ms.iloc[0]):
                    raise ValueError("lead contact unavailable")
                signal, result = hip(g, marker, ix, hand, signs)
            else:
                mg = {k: marker[k][window] for k in required}
                gg = g.iloc[window]
                if not np.isfinite(gg[xyz(*ARM)].to_numpy()).all():
                    raise ValueError("nonfinite arm landmarks")
                result, signal = arm_dynamics(gg, mg, ix-window.start, hand, meta.session_mass_kg)
        except ValueError as exc:
            exclusions.append({**base, "reason": str(exc)})
            continue
        summaries.append({**base, "grid_max_offset_ms": offset*1000, **result})
        signals.append(signal.assign(**base, time=t[ix],
                                     phase=(t[ix]-meta[FP])/(meta[BR]-meta[FP])))
    save(pd.DataFrame(exclusions, columns=[ID, "session", "hand", "pitch_speed_mph", "reason"]), part+"_excluded")
    result = pd.DataFrame(summaries)
    save(result, part+"_per_pitch")
    if part == "0":
        save([{"label": k, "matched_files": v} for k, v in counter.items()], "0_label_counts")
        stats = []
        for shift, block in result.groupby("shift_frames"):
            stats.append(dict(shift_frames=shift, pitches=len(block),
                              position_rmse_mm=1000*np.sqrt(np.average(block.position_mse, weights=block.matched_frames)),
                              motion_rmse_mm_per_frame=1000*np.sqrt(np.average(block.motion_mse, weights=block.matched_frames))))
        save(stats, "0_alignment_summary")
        best = min(stats, key=lambda r: r["motion_rmse_mm_per_frame"])
        print("Step 0", len(list((DATA_DIR/"c3d").glob("*/*.c3d"))), "files", best)
        return
    curves = pd.concat(signals, ignore_index=True)
    save(curves, part+"_per_frame")
    if part == "S1":
        pairs = [(f"acromion_{m}", f"joint_{ref}_frame_{m}") for ref in ("same", "obp")
                 for m in ("br_mm", "backward_mm", "peak_ms")]
        save(compare_stats(result, pairs), "S1_correlations")
    elif part == "S2":
        values, contrasts = power_stats(curves.drop(columns=["phase", "pitch_speed_mph"]))
        save(values, "S2_power_validation")
        save(contrasts, "S2_rmse_contrasts")
    else:
        save(moment_stats(curves), "S3_validation")
        contribution_cols = [c for c in result if c.startswith(("shoulder_ir_", "elbow_extension_"))]
        session_means = result.groupby("session")[contribution_cols].mean()
        n = len(session_means)
        draws = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), 2000)/n
        lows, highs = np.quantile(draws @ session_means, [.025, .975], axis=0)
        save(pd.DataFrame({"term": contribution_cols, "mean_rad_s": session_means.mean().to_numpy(),
                           "lo": lows, "hi": highs}), "S3_contribution_summary")
        pairs = [(f"{axis}_{k}", "pitch_speed_mph") for axis in ("shoulder_ir", "elbow_extension")
                 for k in ("peak", "net", "trunk", "arm_velocity", "gravity", "shoulder_translation",
                           "trunk_linear", "trunk_angular", "axis_transport")]
        save(compare_stats(result, pairs), "S3_speed_correlations")
    print(part, len(result), "pitches", result.session.nunique(), "pitchers",
          len(exclusions), "excluded; max grid offset ms", result.grid_max_offset_ms.max())


if __name__ == "__main__":
    main()



