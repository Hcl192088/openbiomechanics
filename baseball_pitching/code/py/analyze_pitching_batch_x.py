"""X batch: ground support through the arm and release, with pitch-level outputs."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_v as v
import analyze_pitching_batch_w2 as w
from analyze_jfp_force_speed_alignment import M0
from analyze_pitching_batch_q import bootstrap, r
from analyze_pitching_batch_t import (
    BR, FP, ID, MER, OUT as T_OUT, PY, SPEED, TRANSFER, groups, load, positive, window,
)

OUT = PY / "pitching_batch_x_outputs"


def report(name, rows, poi, pairs, controls=()):
    x = pd.DataFrame(rows).merge(poi[[SPEED, "session"]], left_on=ID, right_index=True,
                                 validate="one_to_one")
    measures = [k for k in rows[0] if k != ID]
    columns = list(dict.fromkeys([*measures, *(k for pair in pairs for k in pair)]))

    def metric(values):
        y = dict(zip(columns, values.T))
        design = np.column_stack([np.ones(len(values)), *(y[k] for k in controls)])
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        result = {k: y[k].mean() for k in measures}
        result.update({f"r_{a}__{b}": r(residual[:, columns.index(a)], residual[:, columns.index(b)])
                       for a, b in pairs})
        return result

    stats = bootstrap(x, columns, metric)
    stats = stats.loc[stats.level.eq("between") | stats.metric.str.startswith("r_")]
    for label, frame in (("pitches", x), ("stats", stats),
                         ("excluded", pd.DataFrame({ID: poi.index.difference(x[ID])}))):
        assert len(frame) <= 500
        frame.to_csv(OUT / f"{name}_{label}.csv", index=False)
    print(f"{name}: {len(x)} pitches, {x.session.nunique()} sessions", flush=True)


def ground(poi):
    fields = ("lead_force_x",)
    force = groups("force_plate", FP, *fields)
    points = ("lead_ankle_jc", "lead_hip", "rear_hip")
    landmarks = groups("landmarks", *arm.xyz(*points))
    kinetics = groups("joint_velos", FP, "pelvis_velo_z", "torso_velo_z")
    peak = load("poi/poi_metrics.csv", "lead_grf_x_max").set_index(ID)
    rows = []
    for sp, g in force.items():
        np.testing.assert_allclose(g.lead_force_x.max(), peak.at[sp, "lead_grf_x_max"], atol=.001)
        fp = g[FP].iloc[0]
        kin, lm = kinetics[sp], landmarks[sp]
        np.testing.assert_array_equal(kin.time, lm.time)
        assert abs(fp - kin[FP].iloc[0]) < .00015
        if not (g.time.iloc[0] <= fp-.020 and g.time.iloc[-1] >= fp+.060):
            continue
        t, f = window(g, fp-.020, fp+.020, fields)
        ankle, lead, rear = (arm.point(lm, k) for k in points)
        lever = ankle - (lead + rear)/2
        lever = np.column_stack([np.interp(t, lm.time, a) for a in lever.T])
        mass = poi.at[sp, v.MASS]
        sign = 1 if poi.at[sp, "p_throws"] == "R" else -1
        row = {ID: sp}
        for tag, lo, hi in (("pre", fp-.020, fp), ("early", fp, fp+.020)):
            sel = (t >= lo) & (t <= hi)
            tt = np.r_[lo, t[sel & (t > lo) & (t < hi)], hi]
            row[f"{tag}_brake"] = np.trapezoid(np.interp(tt, t, f[:, 0]), tt)/mass
            # Yaw contribution from the braking component alone, with the ankle as a COP proxy.
            moment = sign*lever[:, 1]*f[:, 0]
            row[f"{tag}_yaw_proxy"] = np.trapezoid(np.interp(tt, t, moment), tt)/mass
        for name in ("pelvis", "torso"):
            y = kin[f"{name}_velo_z"]
            a, b, c = np.interp([fp, fp+.020, fp+.060], kin.time, y)
            row[f"{name}_fp"] = a
            row[f"{name}_immediate_gain"] = b-a
            row[f"{name}_later_gain"] = c-b
        rows.append(row)
    inputs = [f"{tag}_{term}" for tag in ("pre", "early") for term in ("brake", "yaw_proxy")]
    targets = ("torso_later_gain", "pelvis_later_gain", "torso_immediate_gain", SPEED)
    report("q22", rows, poi, [(a, b) for a in inputs for b in targets], ("torso_fp", "pelvis_fp"))


def thorax_frame(g):
    prox, dist, ap_point = (arm.point(g, k) for k in ("thorax_prox", "thorax_dist", "thorax_ap"))
    axial = arm.unit(prox-dist)
    ap = ap_point-(prox+dist)/2
    ap = arm.unit(ap-arm.dot(ap, axial)[:, None]*axial)
    return np.stack((np.cross(ap, axial), ap, axial), axis=2)


def shoulder_and_mer(poi, analysis):
    fields = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "hand_jc")
    velos = groups("joint_velos", "torso_velo_z")
    energy = groups("energy_flow", *TRANSFER)
    shoulder_rows, mer_rows = [], []
    for sp, g in groups("landmarks", FP, MER, BR, *arm.xyz(*fields)).items():
        t = g.time.to_numpy()
        a, m, b = [w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        assert a < m < b and 0 < a and b < len(t)-1
        s, hand = (arm.point(g, k) for k in fields[-2:])
        if analysis == "q24":
            basis = thorax_frame(g)
            center = (arm.point(g, fields[0])+arm.point(g, fields[1]))/2
            offs = s-center
            local = np.einsum("nji,nj->ni", basis, offs)
            rigid = np.cross(arm.angular_velocity(basis), offs)
            relative = np.einsum("nij,nj->ni", basis, arm.gradient(local))
            cv = arm.gradient(center)
            observed = arm.gradient(s)
            residual = observed-cv-rigid-relative
            row = {ID: sp}
            for tag, start, end in (("all", a, b), ("pre", a, m), ("post", m, b)):
                for name, y in (("center", cv), ("rigid", rigid), ("relative", relative),
                                ("observed", observed), ("numerical", residual)):
                    row[f"{tag}_{name}"] = y[end, 0]-y[start, 0]
            shoulder_rows.append(row)
        else:
            e, vt = energy[sp], velos[sp]
            np.testing.assert_array_equal(t, vt.time)
            hv = arm.gradient(hand)
            speeds = np.linalg.norm((hv[:-2]+hv[1:-1]+hv[2:])/3, axis=1)
            pre_t, pre = window(e, t[a], t[m], TRANSFER)
            post_t, post = window(e, t[m], t[b], TRANSFER)
            if not np.isfinite(speeds[[a-1,m-1,b-1]]).all():
                continue
            tv = vt.torso_velo_z.to_numpy()
            peak = a+tv[a:b+1].argmax()
            mer_rows.append({ID: sp, "release_ms": 1000*(t[b]-t[a]),
                           "mer_ms": 1000*(t[m]-t[a]),
                           "torso_gain_deg_s": tv[peak]-tv[a],
                           "torso_peak_ms": 1000*(t[peak]-t[a]),
                           "pre_transfer": positive(pre_t, pre.sum(axis=1))/poi.at[sp, v.MASS],
                           "post_transfer": positive(post_t, post.sum(axis=1))/poi.at[sp, v.MASS],
                           "pre_hand_gain": speeds[m-1]-speeds[a-1],
                           "post_hand_gain": speeds[b-1]-speeds[m-1],
                           "br_hand_speed": speeds[b-1]})
    if analysis == "q24":
        report("q24", shoulder_rows, poi, [(f"{tag}_{k}", SPEED)
               for tag in ("all", "pre", "post") for k in ("rigid", "relative", "observed")])
    else:
        report("q25", mer_rows, poi, [(k, target) for k in ("torso_gain_deg_s", "pre_transfer",
                                                          "post_transfer")
               for target in ("pre_hand_gain", "post_hand_gain", "br_hand_speed", SPEED)] +
               [(k, SPEED) for k in ("pre_hand_gain", "post_hand_gain", "br_hand_speed")],
               ("release_ms", "mer_ms"))


def moment_observability(poi):
    old = pd.read_csv(w.OUT / "q16_pitches.csv", dtype={ID: str}).set_index(ID)
    early = pd.read_csv(v.OUT / "v2_pitches.csv", dtype={ID: str}).set_index(ID)
    fields = ("thorax_dist", "thorax_prox", "thorax_ap")
    rows = []
    for sp, g in groups("landmarks", FP, *arm.xyz(*fields)).items():
        if sp not in old.index:
            continue
        t = g.time.to_numpy()
        fp = w.prior.event_index(t, g[FP].iloc[0])
        onset = t[fp]-early.at[sp, "torso_advance_ms"]/1000
        lo, hi = np.searchsorted(t, [onset-.020, onset+.020])
        basis = thorax_frame(g)
        omega = arm.angular_velocity(basis[lo-2:hi+3] @ M0)[2:-2]
        axis = basis[fp, :, 2]
        along = arm.unit(omega)
        # A torque along this orthogonal residual changes axial impulse but leaves M dot omega unchanged.
        invisible = axis - (along @ axis)[:, None]*along
        np.testing.assert_allclose(arm.dot(invisible, omega), 0, atol=1e-10)
        leverage = np.trapezoid(np.linalg.norm(invisible, axis=1), t[lo:hi+1])
        x = old.loc[sp]
        rows.append({ID: sp, "hidden_axial_J_per_Nm": leverage,
                     "required_hidden_Nm_kg": abs(x.main_residual_axial)/leverage,
                     **{k: x[k] for k in ("onset_moment_power_r_0", "onset_moment_power_r_1",
                                          "main_lower_found_axial", "main_upper_required_axial",
                                          "main_predicted_axial", "main_trunk_delta_axial",
                                          "main_residual_axial")}})
    report("q26", rows, poi, [("main_lower_found_axial", "main_upper_required_axial"),
                             ("main_predicted_axial", "main_trunk_delta_axial"),
                             ("hidden_axial_J_per_Nm", "main_residual_axial")])


def glove(poi):
    data = pd.read_csv(OUT / "q25_pitches.csv", dtype={ID: str}).set_index(ID)
    glove_power = pd.read_csv(T_OUT / "glove_pitches.csv", dtype={ID: str}).set_index(ID)
    rows = data[["pre_hand_gain", "post_hand_gain", "br_hand_speed", "torso_gain_deg_s",
                 "release_ms", "mer_ms"]].join(glove_power[["pre_Wkg"]].rename(columns={"pre_Wkg": "glove_pre_Wkg"}), how="inner")
    report("q27", rows.reset_index().to_dict("records"), poi,
           [("glove_pre_Wkg", k) for k in ("pre_hand_gain", "post_hand_gain", "br_hand_speed",
                                           "torso_gain_deg_s", SPEED)], ("release_ms", "mer_ms"))


def release_sources(g, marker, ix, hand, mass, ball, constrained, fin_window):
    """W2 inverse dynamics with projection mapped to the observed FIN endpoint."""
    s, e, w, tip = [arm.point(g, name) for name in arm.ARM]
    origin = (marker["C7"] + marker["CLAV"])/2
    base = arm.frame(origin-(marker["T10"]+marker["STRN"])/2,
                 marker["CLAV"]+marker["STRN"]-marker["C7"]-marker["T10"])
    axes = [marker[hand+"MELB"]-marker[hand+"ELB"],
            marker[hand+"WRB"]-marker[hand+"WRA"],
            marker[hand+"WRB"]-marker[hand+"WRA"]]
    vectors = [e-s, w-e, marker[hand+"FIN"]-w]
    rotations = [arm.frame(v, x) for v, x in zip(vectors, axes)]
    # de Leva adult male: mass fraction, proximal COM fraction, transverse/transverse/longitudinal k/L.
    parameters = [(0.0271, .5772, [.285, .269, .158]),
                  (0.0162, .4574, [.276, .265, .121]),
                  (0.0061, .7900, [.628, .513, .401])]
    lengths = [np.median(np.linalg.norm(v[ix], axis=1)) for v in vectors]
    links = [length*r[:, :, 2] for length, r in zip(lengths, rotations)]
    joints = [s, s+links[0], s+links[0]+links[1]]
    omega = [arm.angular_velocity(r) for r in rotations]
    wb = arm.angular_velocity(base)
    rel = np.stack((omega[0]-wb, omega[1]-omega[0], omega[2]-omega[1]), axis=1)
    qdd = arm.gradient(rel)-np.cross(wb[:, None, :], rel)
    alpha_base = arm.gradient(wb)
    arm_omega = [o-wb for o in omega]
    alpha_transport = [np.cross(wb, o) for o in arm_omega]
    base_accel = arm.gradient(arm.gradient(origin))
    offset = s-origin
    rigid_accel = base_accel + np.cross(alpha_base, offset) + np.cross(wb, np.cross(wb, offset))
    shoulder_residual = arm.gradient(arm.gradient(s))-rigid_accel
    n = len(g)
    inertia = np.zeros((n, 9, 9))
    biases = {k: np.zeros((n, 9)) for k in
              ("trunk_linear", "trunk_angular", "arm_velocity", "shoulder_translation", "gravity")}
    gravity = np.broadcast_to([0, 0, -9.80665], (n, 3))
    segments = [(j, mass*fraction, com, gyr) for j, (fraction, com, gyr) in enumerate(parameters)]
    if ball:
        # Model a solid sphere with its centre 5 cm distal to FIN.
        ball_mass, radius = .145, .037
        segments.append((2, ball_mass, 1+.05/lengths[2], [np.sqrt(.4)*radius/lengths[2]]*3))
    for j, m, com_fraction, gyration in segments:
        rot = rotations[j]
        tensor = rot @ np.diag(m*(lengths[j]*np.array(gyration))**2) @ rot.transpose(0, 2, 1)
        com = joints[j]+com_fraction*links[j]
        linear = np.zeros((n, 3, 9))
        angular = np.zeros_like(linear)
        for k in range(j+1):
            linear[:, :, 3*k:3*k+3] = -arm.cross_matrix(com-joints[k])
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
    sources = {k: -value for k, value in biases.items()}
    for j, name in enumerate(("shoulder_torque", "elbow_torque", "wrist_torque")):
        sources[name] = np.zeros_like(net)
        sources[name][:, 3*j:3*j+3] = net[:, 3*j:3*j+3]
    extension = -arm.unit(np.cross(vectors[0], vectors[1]))

    if constrained:
        # Retain elbow extension/pronation and wrist flexion/deviation.
        basis = np.zeros((n, 9, 7))
        basis[:, :3, :3] = np.eye(3)
        basis[:, 3:6, 3] = extension
        basis[:, 3:6, 4] = rotations[1][:, :, 2]
        basis[:, 6:9, 5:7] = rotations[2][:, :, :2]
        bt = basis.transpose(0, 2, 1)
        acceleration = qdd.reshape(n, 9, 1)
        rejected = acceleration-basis @ (bt @ acceleration)
        # Keep measured motion in suppressed directions as prescribed motion.
        sources["prescribed"] = -(inertia @ rejected)[..., 0]
        reduced = bt @ inertia @ basis
        accelerations = {
            k: (basis @ np.linalg.solve(reduced, bt @ v[..., None])).reshape(n, 3, 3)
            for k, v in sources.items()
        }
        accelerations["prescribed"] += rejected.reshape(n, 3, 3)
    else:
        rejected = np.zeros((n, 9, 1))
        accelerations = {
            k: np.linalg.solve(inertia, v[..., None]).reshape(n, 3, 3)
            for k, v in sources.items()
        }
    closure = float(np.max(abs(sum(accelerations.values())-qdd)))
    assert closure < 1e-7, closure


    # Keep the fixed-length inertial model above. Evaluate its source accelerations
    # with the instantaneous lever arms to the actual FIN marker below.
    hand_jc = tip
    links = vectors
    tip = marker[hand+"FIN"]
    np.testing.assert_allclose(s+sum(links), tip, atol=1e-10)
    observed_vel = arm.gradient(tip)
    smooth = lambda y: (np.roll(y,1,axis=0)+y+np.roll(y,-1,axis=0))/3
    observed_vel = smooth(observed_vel)
    br = ix[-1]
    peak_vel = observed_vel if fin_window else smooth(arm.gradient(hand_jc))
    peak = ix[np.linalg.norm(peak_vel[ix], axis=1).argmax()]
    direction = arm.unit(observed_vel[br])
    endpoints = slice(peak, br+1)
    relative_convection = [np.cross(wb, term) for term in np.cumsum(rel, axis=1).transpose(1,0,2)]
    direct_trunk = rigid_accel+sum(
        np.cross(alpha_base+transport, link)
        for transport, link in zip(relative_convection, links))
    # Split the centripetal acceleration by keeping the same convention as the bias terms.
    arm_centripetal = [np.cross(o,np.cross(o,link)) for o,link in zip(arm_omega,links)]
    absolute_centripetal = [np.cross(o,np.cross(o,link)) for o,link in zip(omega,links)]
    project = lambda a: np.trapezoid(smooth(a)[endpoints] @ direction, dx=arm.DT)
    row = {name: project(sum(np.cross(alpha,link) for alpha,link in
                             zip(np.cumsum(a,axis=1).transpose(1,0,2),links)))
           for name,a in accelerations.items()}
    row["direct_trunk"] = project(direct_trunk+sum(absolute_centripetal)-sum(arm_centripetal))
    row["direct_arm_velocity"] = project(sum(arm_centripetal))
    row["direct_shoulder"] = project(shoulder_residual)
    radial = np.zeros_like(tip)
    for link, o, rot in zip(links, omega, rotations):
        length = np.linalg.norm(link, axis=1)
        length_rate = arm.gradient(length)
        axis = rot[:, :, 2]
        radial += (arm.gradient(length_rate)[:, None]*axis
                   + 2*length_rate[:, None]*np.cross(o, axis))
    row["radial_geometry"] = project(radial)
    row["observed_gain"] = (observed_vel[br]-observed_vel[peak]) @ direction
    row["integration_residual"] = row["observed_gain"]-sum(
        value for key,value in row.items() if key not in ("observed_gain",))
    row["window_ms"] = 1000*(br-peak)*arm.DT
    row["trunk_combined"] = row["direct_trunk"]+row["trunk_linear"]+row["trunk_angular"]
    return row


def dynamic_release(poi, fin_window):
    baseline = pd.read_csv(arm.OUT / "S3_per_pitch.csv").set_index(ID)
    alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment.loc[alignment.position_rmse_mm.idxmin(),"shift_frames"]
    assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(),"shift_frames"]
    matched = arm.load_input_table().set_index(ID, verify_integrity=True)
    data = groups("landmarks", FP, BR, *arm.xyz(*arm.ARM))
    rows = []
    for sp, g in data.items():
        if sp not in baseline.index:
            continue
        meta = matched.loc[sp]
        t = g.time.to_numpy()
        ix = arm.event_indices(t, meta[FP], meta[BR])
        cut = slice(max(0,ix[0]-5),ix[-1]+6)
        hand = poi.at[sp,"p_throws"]
        clock, raw = arm.raw(meta.c3d_path)
        marker, _ = arm.aligned(t, clock+shift*arm.DT, raw)
        keys = ["C7","CLAV","T10","STRN",*(hand+k for k in ("MELB","ELB","WRA","WRB","FIN"))]
        local = {k: marker[k][cut] for k in keys}
        assert all(np.isfinite(x).all() for x in local.values())
        row = {ID: sp}
        for tag, ball, constrained in (("combined", True, True), ("baseline", False, False)):
            values = release_sources(g.iloc[cut], local, ix-cut.start, hand, poi.at[sp, v.MASS],
                                     ball, constrained, fin_window)
            for key in ("window_ms", "shoulder_torque", "elbow_torque", "wrist_torque",
                        "trunk_combined", "observed_gain", "radial_geometry", "integration_residual"):
                row[f"{tag}_{key}"] = values[key]
        if row["combined_window_ms"] > 0:
            rows.append(row)
    for row in rows:
        for key in ("shoulder_torque", "elbow_torque", "trunk_combined"):
            row[f"delta_{key}"] = row[f"combined_{key}"]-row[f"baseline_{key}"]
    report("q23_fin" if fin_window else "q23", rows, poi, [(k, SPEED) for k in
           ("combined_shoulder_torque", "combined_elbow_torque", "combined_trunk_combined",
            "combined_observed_gain", "combined_integration_residual")], ("combined_window_ms",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("q22", "q23", "q23_fin", "q24", "q25", "q26", "q27"))
    selection = parser.parse_args().analysis
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", v.MASS), on=ID, validate="one_to_one").set_index(ID)
    OUT.mkdir(exist_ok=True)
    if selection in ("q24", "q25"):
        shoulder_and_mer(poi, selection)
    elif selection in ("q23", "q23_fin"):
        dynamic_release(poi, selection == "q23_fin")
    else:
        {"q22": ground, "q26": moment_observability, "q27": glove}[selection](poi)


if __name__ == "__main__":
    main()

