"""Batch W2: test the ground-to-release chain. Write only pitch and summary rows."""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_u as prior
import analyze_pitching_batch_v as v
from analyze_jfp_force_speed_alignment import M0, fit_offset, predict, prepare
from analyze_pitching_batch_q import PY, SPEED, bootstrap, r
from analyze_pitching_batch_t import groups, load

ID, FP, BR, PKH, MASS = v.ID, v.FP, v.BR, v.PKH, v.MASS
OUT = PY / "pitching_batch_w2_outputs"
DT = arm.DT


def save(frame, name):
    frame = pd.DataFrame(frame)
    assert len(frame) <= 500
    frame.to_csv(OUT / f"{name}.csv", index=False)


def report(item, rows, poi, pairs, controls=()):
    x = pd.DataFrame(rows).merge(poi[[SPEED, "session"]], left_on=ID, right_index=True,
                                 validate="one_to_one")
    save(x, f"q{item}_pitches")
    save({ID: poi.index.difference(x[ID])}, f"q{item}_excluded")
    measures = [k for k in rows[0] if k != ID]
    columns = list(dict.fromkeys([*measures, *controls, *(k for pair in pairs for k in pair)]))

    def metric(values):
        y = dict(zip(columns, values.T))
        design = np.column_stack([np.ones(len(values)), *(y[k] for k in controls)])
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        result = {k: y[k].mean() for k in measures}
        result.update({f"r_{a}__{b}": r(residual[:, columns.index(a)], residual[:, columns.index(b)])
                       for a, b in pairs})
        return result

    stats = bootstrap(x, columns, metric)
    save(stats.loc[stats.level.eq("between") | stats.metric.str.startswith("r_")], f"q{item}_stats")
    print(f"Q{item}: {len(x)} pitches, {x.session.nunique()} sessions", flush=True)


def half_rise(y, t, start, end):
    peak = start + y[start:end+1].argmax()
    half = y[peak]/2
    crossings = np.flatnonzero((y[start:peak] < half) & (y[start+1:peak+1] >= half))
    if len(crossings):
        j = start+crossings[-1]
        return np.interp(half, y[j:j+2], t[j:j+2])
    return np.nan


def timing(poi):
    previous = pd.read_csv(v.OUT / "v2_pitches.csv").set_index(ID)
    points = ("shoulder_jc", "glove_shoulder_jc", "thorax_dist", "elbow_jc", "wrist_jc", "hand_jc")
    rows = []
    for sp, g in groups("landmarks", PKH, FP, BR, *arm.xyz(*points)).items():
        if sp not in previous.index:
            continue
        early = previous.loc[sp]
        t = g.time.to_numpy()
        a, fp, b = [prior.event_index(t, g[c].iloc[0]) for c in (PKH, FP, BR)]
        s, glove, base, e, w, hand = [arm.point(g, p) for p in points]
        upper = arm.unit(e-s)
        fore = w-e
        normal = arm.unit(np.cross(upper, fore))
        across = arm.unit(s-glove)
        top = (s+glove)/2-base
        up = arm.unit(top-arm.dot(top, across)[:, None]*across)
        thorax = v.angular_velocity((across, up, np.cross(across, up)), t)
        humerus = v.angular_velocity((upper, normal, np.cross(upper, normal)), t)
        spin = arm.dot(humerus-thorax, upper)[:, None]*upper
        swing = np.linalg.norm(np.cross(humerus-thorax, upper), axis=1)
        onset = half_rise(swing, t, fp, b)
        if not np.isfinite(onset):
            continue
        hand_vel = arm.gradient(hand)
        smooth = lambda y: (y[:-2]+y[1:-1]+y[2:])/3
        assert fp > 0 and b < len(t)-1
        smoothed = smooth(hand_vel)
        direction = arm.unit(smoothed[b-1])
        peak = fp + np.linalg.norm(smoothed[fp-1:b], axis=1).argmax()
        projection = smooth(np.cross(spin, fore)) @ direction
        rows.append({ID: sp, "torso_advance_ms": early.torso_advance_ms,
                     "stride_ms": early.stride_ms, "release_ms": early.release_ms,
                     "upper_advance_ms": 1000*(t[fp]-onset),
                     "upper_lag_ms": 1000*(onset-t[fp])+early.torso_advance_ms,
                     "spin_gain_m_s": projection[b-1]-projection[peak-1],
                     "hand_br_m_s": np.linalg.norm(smoothed[b-1])})
    report(19, rows, poi, [("torso_advance_ms", k) for k in
                          ("upper_advance_ms", "spin_gain_m_s", "hand_br_m_s", SPEED)] +
           [(k, SPEED) for k in ("upper_advance_ms", "spin_gain_m_s", "hand_br_m_s")],
           ("stride_ms", "release_ms"))


def ground_link(poi):
    from analyze_pitching_batch_t import OUT as T_OUT
    knee = pd.read_csv(T_OUT / "knee_pitches.csv").set_index(ID)
    early = pd.read_csv(v.OUT / "v2_pitches.csv").set_index(ID)
    force = load("poi/poi_metrics.csv", "lead_grf_mag_max").set_index(ID)
    x = knee[["peak_ms", "net_pre_Jkg"]].join(
        early[["pelvis_advance_ms", "torso_advance_ms", "stride_ms", "release_ms"]], how="inner"
    ).join(force, how="inner")
    x["thorax_to_grf_ms"] = x.peak_ms+x.torso_advance_ms
    pairs = [(k, target) for k in ("peak_ms", "net_pre_Jkg", "lead_grf_mag_max")
             for target in ("pelvis_advance_ms", "torso_advance_ms", SPEED)]
    report(21, x.reset_index().to_dict("records"), poi, pairs, ("stride_ms", "release_ms"))


def map_upper(p, q):
    return np.einsum("nij,jk,nk->ni", p["B"], Rotation.from_rotvec(q).as_matrix() @ M0, p["F"])


def thorax_balance(poi):
    old = pd.read_csv(v.OUT / "v2_pitches.csv").set_index(ID)
    props = pd.read_csv(PY.parents[1] / "data/poi/thorax_inertia_estimates.csv").set_index("session")
    points = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "glove_shoulder_jc")
    shoulders = ("shoulder", "glove_shoulder")
    geometry = groups("landmarks", PKH, FP, BR, *arm.xyz(*points))
    kinetics = groups("forces_moments", *arm.xyz(*(f"{s}_thorax_{k}" for s in shoulders
                                                   for k in ("force", "moment"))))
    powers = ["shoulder_energy_transfer_jfp", "glove_shoulder_energy_transfer_jfp",
              "shoulder_energy_transfer_stp", "thorax_dist_seg_pwr", "thorax_dist_glove_seg_pwr"]
    energy = groups("energy_flow", *powers)
    prepared = {}
    for sp, g in geometry.items():
        if sp not in old.index:
            continue
        for source in (kinetics, energy):
            np.testing.assert_array_equal(g.time, source[sp].time)
        g = g.join(kinetics[sp].drop(columns=[ID, "time"])).join(energy[sp][powers])
        t = g.time.to_numpy()
        pkh, fp, br = [prior.event_index(t, g[c].iloc[0]) for c in (PKH, FP, BR)]
        center = t[fp]-old.at[sp, "torso_advance_ms"]/1000
        lo, hi = np.searchsorted(t, [center-.020, center+.020])
        if lo < pkh or hi > br:
            continue
        fields = kinetics[sp].columns.difference([ID, "time"]).tolist()+powers
        if not np.isfinite(g[fields].iloc[min(lo,fp):br+1]).to_numpy().all():
            continue
        fits, apply = [], []
        for j, s in enumerate(shoulders):
            replacements = {k: g[c] for k, c in zip(
                arm.xyz("shoulder_jc", "shoulder_thorax_force")+[powers[0]],
                arm.xyz(points[3+j], f"{s}_thorax_force")+[powers[j]])}
            side = g.assign(**replacements)
            fits.append(prepare(side.assign(**{FP:t[fp], BR:t[br]})))
            apply.append(prepare(side.assign(**{FP:t[0], BR:t[-1]})))
        prepared[sp] = (g, fits, apply, fp, br, lo, hi)
    rows16, rows18 = [], []
    sessions = poi.loc[list(prepared)].groupby("session").groups
    pelvis = {sp: (g, a, f, checks) for sp, g, a, f, _, checks in v.pelvis_inputs() if sp in prepared}
    for session, keys in sessions.items():
        for sp in keys:
            others = [key for key in keys if key != sp]
            if not others:
                continue
            g, fits, apply, fp, br, lo, hi = prepared[sp]
            pg, angles, hips, checks = pelvis[sp]
            t = g.time.to_numpy()
            np.testing.assert_array_equal(pg.time, t)
            sample = props.loc[session]
            mass = poi.at[sp, MASS]
            np.testing.assert_allclose(sample.body_mass_kg, mass)
            handed = poi.at[sp, "p_throws"]
            pxyz = [arm.point(g, name) for name in points]
            top, base, _, s, glove = pxyz
            basis = apply[0]["B"]
            w = arm.angular_velocity(basis)
            vel = lambda x: np.gradient(x, t, axis=0, edge_order=2)
            ext_f, ext_m, checks_row = [], [], {}
            for j, name in enumerate(shoulders):
                candidates = []
                for sign in ((1,) if j == 0 else (1,-1)):
                    train = [prepared[key][1][j] for key in others]
                    train = [dict(p, F=sign*p["F"]) for p in train]
                    q = fit_offset(train)
                    candidates.append((sum(np.sum((predict(q,p)-p["J"])**2) for p in train), sign, q))
                _, sign, q = min(candidates, key=lambda z: z[0])
                force = -sign*map_upper(apply[j], q)
                moment = map_upper(dict(apply[j], F=arm.point(g, f"{name}_thorax_moment")), q)
                sl = slice(fp, br+1)
                jfp = arm.dot(force, vel(pxyz[3+j]))
                official = g[powers[3+j]].to_numpy()
                rotation_power = official-jfp
                # Select moment polarity on other pitches, then validate this pitch.
                train_dot = 0.
                for key in others:
                    other, _, all_p, aa, bb, _, _ = prepared[key]
                    ix = slice(aa,bb+1)
                    f = -sign*map_upper(all_p[j], q)
                    m = map_upper(dict(all_p[j], F=arm.point(other, f"{name}_thorax_moment")), q)
                    wo = arm.angular_velocity(all_p[j]["B"] @ M0)
                    resid = other[powers[3+j]].to_numpy()-arm.dot(f, arm.gradient(arm.point(other, points[3+j])))
                    train_dot += arm.dot(m, wo)[ix] @ resid[ix]
                moment *= np.sign(train_dot)
                ext_f.append(force)
                ext_m.append(moment)
                checks_row[f"force_power_r_{j}"] = r(-jfp[sl], g[powers[j]].to_numpy()[sl])
                checks_row[f"moment_power_r_{j}"] = r(arm.dot(moment,w)[sl], rotation_power[sl])
                onset = slice(lo,hi+1)
                checks_row[f"onset_force_power_r_{j}"] = r(
                    -jfp[onset],g[powers[j]].to_numpy()[onset])
                checks_row[f"onset_moment_power_r_{j}"] = r(
                    arm.dot(moment,w)[onset],rotation_power[onset])

            _, rot, omega, cosine = arm.pelvis_frames(pg.join(angles[arm.xyz("pelvis_angle")]), handed)
            assert abs(cosine) >= .99
            hip_points = [arm.point(pg, f"{side}_hip") for side in ("rear", "lead")]
            fields = [c for c in hips if c not in (ID,"time")]
            if not np.isfinite(hips[fields].iloc[min(lo,fp):br+1]).to_numpy().all():
                continue
            hip_f, hip_m = [], []
            for side in ("rear", "lead"):
                for kind, dest, suffix in (("force", hip_f, "force_signs"), ("moment", hip_m, "signs")):
                    signs = ast.literal_eval(checks[kind][f"{side}_{handed}_{suffix}"])
                    local = arm.point(hips, f"{side}_hip_pelvis_{kind}")*signs
                    if kind == "moment" and handed == "L":
                        local *= [-1,1,-1]
                    dest.append(np.einsum("nij,nj->ni", rot, local))
            com_p = sum(hip_points)/2+.04*rot[:,:,2]
            joint = arm.point(pg, "thorax_dist")
            gravity = np.array([0,0,prior.GRAVITY])
            lumbar_f = sum(hip_f)-.14*mass*(vel(vel(com_p))+gravity)
            width = np.median(np.linalg.norm(hip_points[1]-hip_points[0], axis=1))/2
            semiaxes = np.array([width+.05,.10,.09])
            inertia = .14*mass/5*(sum(semiaxes**2)-semiaxes**2)
            hp = np.einsum("nij,nj->ni", rot, np.einsum("nji,nj->ni",rot,omega)*inertia)
            lumbar_m = (sum(m+np.cross(p-com_p,f) for p,f,m in zip(hip_points,hip_f,hip_m))
                        - np.cross(joint-com_p,lumbar_f)-vel(hp))
            it = sample[["rta_ixx_kg_m2","rta_iyy_kg_m2","rta_izz_kg_m2"]].to_numpy(float)
            ht = np.einsum("nij,nj->ni",basis,np.einsum("nji,nj->ni",basis,w)*it)
            align = basis[fp,:,2]*(1 if handed == "R" else -1)
            result16 = {ID:sp, **checks_row}
            result18 = {ID:sp}
            segment_mass = sample.rta_mass_kg

            def integrate(y, a, b):
                return np.trapezoid(y[a:b+1], t[a:b+1], axis=0)
            for tag, frac in (("low",.4),("main",.5),("high",.6)):
                center = base+frac*(top-base)
                vc = vel(center)
                upper_lumbar = segment_mass*(vel(vc)+gravity)-sum(ext_f)
                upper_arm_torque = sum(m+np.cross(p-center,f) for p,f,m in zip((s,glove),ext_f,ext_m))
                upper_lever = np.cross(base-center,upper_lumbar)
                mocap_h = ht[hi]-ht[lo]
                upper_required = mocap_h-integrate(upper_arm_torque+upper_lever,lo,hi)
                lower_found = integrate(lumbar_m,lo,hi)
                predicted = integrate(upper_arm_torque+np.cross(base-center,lumbar_f)+lumbar_m,lo,hi)
                for label, vector in (("trunk_delta",mocap_h),("upper_required",upper_required),
                                      ("lower_found",lower_found),("predicted",predicted),
                                      ("residual",predicted-mocap_h)):
                    result16[f"{tag}_{label}_axial"] = vector @ align/mass
                    result16[f"{tag}_{label}_norm"] = np.linalg.norm(vector)/mass
                net = integrate(lumbar_f+sum(ext_f),fp,br)[0]/segment_mass
                change = vc[br,0]-vc[fp,0]
                for label, val in (("lumbar",integrate(lumbar_f,fp,br)[0]/segment_mass),
                                   ("shoulders",integrate(sum(ext_f),fp,br)[0]/segment_mass),
                                   ("com_delta",change),("predicted",net),("residual",net-change),
                                   ("base_relative_delta",vel(base)[br,0]-vel(base)[fp,0]-change),
                                   ("shoulder_relative_delta",vel(s)[br,0]-vel(s)[fp,0]-change)):
                    result18[f"{tag}_{label}"] = val
            result18["shoulder_delta"] = vel(s)[br,0]-vel(s)[fp,0]
            result18["base_delta"] = vel(base)[br,0]-vel(base)[fp,0]
            rows16.append(result16)
            rows18.append(result18)
    report(16, rows16, poi, [("main_upper_required_axial","main_lower_found_axial"),
                             ("main_predicted_axial","main_trunk_delta_axial")])
    report(18, rows18, poi, [("main_predicted","main_com_delta"), ("main_lumbar","base_delta"),
                             ("main_lumbar","shoulder_delta"), ("shoulder_delta",SPEED)])



def release_sources(g, marker, ix, hand, mass, ball, constrained):
    """Batch U arm_variant equations, with joint-wise torque inputs and endpoint output."""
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


    # Fixed-length FIN model. Absolute endpoint acceleration consists of
    # shoulder acceleration, convective terms and induced angular acceleration.
    tip_model = s+sum(links)
    tip_vel = arm.gradient(tip_model)
    observed_vel = arm.gradient(tip)
    smooth = lambda y: (np.roll(y,1,axis=0)+y+np.roll(y,-1,axis=0))/3
    observed_vel = smooth(observed_vel)
    br = ix[-1]
    peak = ix[np.linalg.norm(observed_vel[ix],axis=1).argmax()]
    direction = arm.unit(observed_vel[br])
    endpoints = slice(peak, br+1)
    relative_convection = [np.cross(wb, term) for term in np.cumsum(rel, axis=1).transpose(1,0,2)]
    direct_trunk = rigid_accel+sum(
        np.cross(alpha_base+transport, link)
        for transport, link in zip(relative_convection, links))
    # Split the centripetal acceleration by keeping the same convention as the bias terms.
    arm_centripetal = [np.cross(o,np.cross(o,link)) for o,link in zip(arm_omega,links)]
    absolute_centripetal = [np.cross(o,np.cross(o,link)) for o,link in zip(omega,links)]
    project = lambda a: np.trapezoid(smooth(a)[endpoints] @ direction, dx=DT)
    row = {name: project(sum(np.cross(alpha,link) for alpha,link in
                             zip(np.cumsum(a,axis=1).transpose(1,0,2),links)))
           for name,a in accelerations.items()}
    row["direct_trunk"] = project(direct_trunk+sum(absolute_centripetal)-sum(arm_centripetal))
    row["direct_arm_velocity"] = project(sum(arm_centripetal))
    row["direct_shoulder"] = project(shoulder_residual)
    row["observed_gain"] = (observed_vel[br]-observed_vel[peak]) @ direction
    model_vel = smooth(tip_vel)
    row["model_gain"] = (model_vel[br]-model_vel[peak]) @ direction
    row["integration_residual"] = row["model_gain"]-sum(
        value for key,value in row.items() if key not in ("observed_gain","model_gain"))
    row["geometry_residual"] = row["observed_gain"]-row["model_gain"]
    row["window_ms"] = 1000*(br-peak)*DT
    row["trunk_combined"] = row["direct_trunk"]+row["trunk_linear"]+row["trunk_angular"]
    return row


def dynamic_release(poi):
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
        marker, _ = arm.aligned(t, clock+shift*DT, raw)
        keys = ["C7","CLAV","T10","STRN",*(hand+k for k in ("MELB","ELB","WRA","WRB","FIN"))]
        local = {k: marker[k][cut] for k in keys}
        assert all(np.isfinite(x).all() for x in local.values())
        row = {ID:sp}
        for tag, ball, constrained in (("combined",True,True),("baseline",False,False)):
            values = release_sources(g.iloc[cut],local,ix-cut.start,hand,poi.at[sp,MASS],ball,constrained)
            if tag == "combined":
                row.update(values)
            else:
                row.update({f"baseline_{k}":values[k] for k in
                            ("shoulder_torque","elbow_torque","trunk_combined","integration_residual")})
        if row["window_ms"] > 0:
            rows.append(row)
    report(17, rows, poi, [(k,SPEED) for k in ("shoulder_torque","elbow_torque",
                                               "trunk_combined","observed_gain")], ("window_ms",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("balance", "release", "timing", "ground"))
    selection = parser.parse_args().analysis
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", MASS), on=ID, validate="one_to_one").set_index(ID)
    OUT.mkdir(exist_ok=True)
    {"balance": thorax_balance, "release": dynamic_release,
     "timing": timing, "ground": ground_link}[selection](poi)


if __name__ == "__main__":
    main()

