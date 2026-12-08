"""Gap-map analyses. Run with one item number to reproduce its CSVs."""
import argparse
from functools import partial

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

import analyze_pitching_batch_s as arm
from analyze_jfp_force_speed_alignment import M0, fit_offset, predict, prepare
from analyze_pitching_batch_q import EVENTS, PY, SPEED, bootstrap, r
from analyze_pitching_batch_t import groups, load, window

OUT = PY / "pitching_batch_u_outputs"
ID, FP, BR, DT = arm.ID, arm.FP, arm.BR, arm.DT
PKH = EVENTS[0]
MASS = "session_mass_kg"
GRAVITY = 9.80665


def save(frame, name):
    pd.DataFrame(frame).to_csv(OUT / f"{name}.csv", index=False)


def report(item, rows, poi, metric, excluded=()):
    data = pd.DataFrame(rows).merge(poi.reset_index(), on=ID, validate="one_to_one")
    assert set(data[ID]).isdisjoint(row[ID] for row in excluded)
    assert set(data[ID]) | {row[ID] for row in excluded} == set(poi.index)
    cols = [key for key in rows[0] if key != ID] + [SPEED]
    save(data, f"u{item}_pitches")
    save(pd.DataFrame(excluded, columns=[ID, "reason"]), f"u{item}_excluded")
    save(bootstrap(data, cols, partial(metric, columns=cols)), f"u{item}_stats")
    print(f"U{item}: {len(data)} pitches / {data.session.nunique()} pitchers, {len(excluded)} excluded")
    return data


def describes(x, columns, means=(), pairs=()):
    cols = dict(zip(columns, x.T))
    return {**{v: cols[v].mean() for v in means},
            **{f"r_{a}__{b}": r(cols[a], cols[b]) for a, b in pairs}}


def event_index(t, event):
    i = abs(t - event).argmin()
    assert abs(t[i] - event) <= .00015
    return i


def rhythm(poi):
    col = "pelvis_velo_z"
    v = groups("joint_velos", *EVENTS, col)
    rows, excluded = [], []
    for sp in poi.index:
        g = v[sp]
        pkh, fp, br = g[EVENTS].iloc[0]
        t, y = g.time.to_numpy(), g[col].to_numpy()
        i, b = [event_index(t, e) for e in (pkh, br)]
        peak_i = i + y[i:b + 1].argmax()
        peak = y[peak_i]
        sample_time = fp - 20*DT
        if sample_time < t[i]:
            excluded.append({ID: sp, "reason": "FP minus 20 frames is before PKH"})
            continue
        crossings = []
        for threshold in peak * np.array([.3, .5, .7]):
            rising = np.flatnonzero((y[i:peak_i] < threshold) & (y[i+1:peak_i+1] >= threshold))
            if not len(rising):
                break
            j = i + rising[-1]
            crossings.append(t[j] + (t[j+1]-t[j]) * (threshold-y[j])/(y[j+1]-y[j]))
        if len(crossings) != 3 or not np.all(np.diff(crossings) > 0):
            excluded.append({ID: sp, "reason": "no ordered 30/50/70 percent crossings"})
            continue
        lo, mid, hi = crossings
        rows.append({ID: sp, "early": np.interp(sample_time,t,y), "duration_ms": 1000*(fp-pkh),
                     "advance_ms": 1000*(fp-mid), "slope_deg_s2": .4*peak/(hi-lo),
                     "rise_inverse_s": 1/(hi-lo), "peak_deg_s": peak})
    def metric(x, columns):
        early, duration, advance, slope, rise, peak, speed = x.T
        z = lambda a: (a-a.mean(axis=0))/a.std(axis=0)
        fit = lambda design, y: np.linalg.lstsq(
            np.column_stack((np.ones(len(y)), design)), y, rcond=None)[0]
        betas = fit(z(np.c_[duration, advance, slope, peak]), z(early))
        residual = lambda a: a - np.c_[np.ones(len(a)), duration] @ fit(duration, a)
        em, am, sm, vm = map(residual, (early, advance, slope, speed))
        return {"beta_duration": betas[1], "beta_advance": betas[2],
                "beta_slope": betas[3], "beta_peak": betas[4],
                "beta_advance_minus_slope": betas[2]-betas[3],
                "beta_advance_normalized": fit(z(np.c_[duration, advance, rise, peak]), z(early))[2],
                "beta_rise_normalized": fit(z(np.c_[duration, advance, rise, peak]), z(early))[3],
                "partial_r_early_speed": r(em, vm), "partial_r_advance_speed": r(am, vm),
                "partial_r_slope_speed": r(sm, vm)}
    report(7, rows, poi, metric, excluded)


def lumbar(poi):
    landmarks = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "glove_shoulder_jc")
    forces = ("shoulder_thorax_force", "glove_shoulder_thorax_force")
    powers = ["pelvis_thorax_seg_pwr", "thorax_prox_seg_pwr",
              "shoulder_energy_transfer_jfp", "shoulder_energy_transfer_stp",
              "glove_shoulder_energy_transfer_jfp"]
    lm = arm.read("landmarks", arm.xyz(*landmarks) + [FP, BR])
    f = arm.read("forces_moments", arm.xyz(*forces))
    e = arm.read("energy_flow", powers)
    signals = lm.merge(f, on=arm.KEY, validate="one_to_one").merge(e, on=arm.KEY, validate="one_to_one")
    assert len(signals) == len(lm) == len(f) == len(e)
    data, excluded = {}, []
    for sp, g in signals.groupby(ID):
        g = g.sort_values("time")
        t = g.time.to_numpy()
        a, b = [event_index(t, g[col].iloc[0]) for col in (FP, BR)]
        w = g.iloc[a:b+1]
        fields = [*powers, *arm.xyz(*forces)]
        if not np.isfinite(w[fields]).to_numpy().all():
            excluded.append({ID: sp, "reason": "missing FP to BR force/power"})
            continue
        # prepare() uses strict event masks. Match its samples exactly.
        g = g.copy()
        g[FP], g[BR] = t[a], t[b]
        pitching = prepare(g)
        glove = prepare(g.assign(**dict(zip(
            arm.xyz("shoulder_jc", forces[0]) + [powers[2]],
            [g[c] for c in (*arm.xyz("glove_shoulder_jc", forces[1]), powers[4])]))))
        data[sp] = (g, slice(a,b+1), pitching, glove)
    inertia = pd.read_csv(PY.parents[1] / "data/poi/thorax_inertia_estimates.csv").set_index("session")
    sessions = poi.loc[list(data)].groupby("session").groups
    rows, diagnostics = [], []
    for session, keys in sessions.items():
        for sp in keys:
            g, w, p, glove_p = data[sp]
            others = [data[key][2] for key in keys if key != sp]
            if not others:
                excluded.append({ID: sp, "reason": "no other kinetic pitch for session force calibration"})
                continue
            q = fit_offset(others)
            glove_train = [data[key][3] for key in keys if key != sp]
            candidates = []
            for sign in (1, -1):
                training = [dict(k, F=sign*k["F"]) for k in glove_train]
                offset = fit_offset(training)
                rss = sum(np.sum((predict(offset, k)-k["J"])**2) for k in training)
                candidates.append((rss, sign, offset))
            _, sign, offset = min(candidates, key=lambda k: k[0])
            t = g.time.to_numpy()
            d, top = (arm.point(g, name) for name in ("thorax_dist", "thorax_prox"))
            velocity = lambda y: np.gradient(y, t, axis=0, edge_order=2)
            shoulder, glove = [velocity(arm.point(g, name))[w] for name in landmarks[-2:]]
            def mapped(prepared, offset):
                return np.einsum("nij,jk,nk->ni", prepared["B"],
                                 Rotation.from_rotvec(offset).as_matrix() @ M0, prepared["F"])
            force_r, force_g = mapped(p, q), sign*mapped(glove_p, offset)
            # The shoulder exports describe force on the arms; the thorax sees the reaction.
            diagnostics.append(np.column_stack((arm.dot(force_r, shoulder), g[powers[2]].to_numpy()[w],
                                               arm.dot(force_g, glove), g[powers[4]].to_numpy()[w])))
            sample = inertia.loc[session]
            mass = sample.rta_mass_kg
            assert np.isclose(sample.body_mass_kg, poi.at[sp, MASS])
            # A thorax force balance with no separately modelled neck load.
            # The thorax distal landmark is the lumbar joint velocity proxy.
            p_in = g[powers[1]].to_numpy()[w]
            p_out = -g[powers[0]].to_numpy()[w]
            ts = t[w]
            row = {ID: sp, "duration_ms": 1000*(ts[-1]-ts[0]), "glove_force_polarity": sign,
                   "shoulder_peak_ms": 1000*(ts[shoulder[:,0].argmax()]-ts[0])}
            models = (("main", .5, 0), ("low_com", .4, 0), ("high_com", .6, 0),
                      ("head_proxy", .5, .081))
            for label, fraction, head_fraction in models:
                com_vel = velocity(d + fraction*(top-d))
                head = top + .10*arm.unit(top-d)
                lumbar_force = (mass*(velocity(com_vel)[w] + [0,0,GRAVITY]) + force_r + force_g
                                + head_fraction*sample.body_mass_kg*
                                (velocity(velocity(head))[w] + [0,0,GRAVITY]))
                jfp = arm.dot(lumbar_force, velocity(d)[w])
                # Rotational power is signed power into thorax after subtracting JFP.
                rot = p_in - jfp
                for term, power in (("jfp", jfp), ("rotation", rot)):
                    if power.max() <= 0:
                        continue
                    area = cumulative_trapezoid(np.maximum(power, 0), ts, initial=0)
                    half_ms = 1000*(np.interp(area[-1]/2, area, ts)-ts[0])
                    row[f"{label}_{term}_peak_ms"] = 1000*(ts[power.argmax()]-ts[0])
                    row[f"{label}_{term}_half_ms"] = half_ms
                    row[f"{label}_{term}_j_kg"] = area[-1]/sample.body_mass_kg
                for timing in ("peak", "half"):
                    j, rr = (f"{label}_{term}_{timing}_ms" for term in ("jfp", "rotation"))
                    if j in row and rr in row:
                        row[f"{label}_{timing}_gap_ms"] = row[rr] - row[j]
            if not all(f"{label}_peak_gap_ms" in row for label, _, _ in models):
                excluded.append({ID: sp, "reason": "no positive power in one or more centre-of-mass models"})
                continue
            row["official_out_peak_ms"] = 1000*(ts[p_out.argmax()]-ts[0])
            rows.append(row)
    val = np.concatenate(diagnostics)
    save([{"arm": side, "r": r(x,y), "rmse_w": np.sqrt(np.mean((x-y)**2))}
          for side, x, y in (("throwing", *val[:, :2].T), ("glove", *val[:, 2:].T))], "u8_force_validation")
    def metric(x, columns):
        out = describes(x, columns, means=[v for v in columns if v.endswith(("_ms", "_j_kg"))])
        cols = dict(zip(columns,x.T))
        dur = np.c_[np.ones(len(x)), cols["duration_ms"]]
        resid = lambda name: cols[name] - dur @ np.linalg.lstsq(dur, cols[name], rcond=None)[0]
        for timing in ("peak", "half"):
            shoulder = resid("shoulder_peak_ms")
            a, b = [r(resid(f"main_{term}_{timing}_ms"), shoulder) for term in ("jfp","rotation")]
            out.update({f"partial_r_jfp_{timing}_shoulder": a,
                        f"partial_r_rotation_{timing}_shoulder": b, f"partial_r_diff_{timing}": a-b})
        return out
    report(8, rows, poi, metric, excluded)


def impulse(poi):
    lm = groups("landmarks", PKH, FP, "centerofmass_z")
    force_cols = ("rear_force_z", "lead_force_z")
    force = groups("force_plate", PKH, FP, *force_cols)
    rows, excluded = [], []
    for sp in poi.index:
        if sp not in force:
            excluded.append({ID: sp, "reason": "no force-plate record"})
            continue
        g, f = lm[sp], force[sp]
        pkh, fp = g[[PKH, FP]].iloc[0]
        np.testing.assert_allclose(f[[PKH, FP]].iloc[0], [pkh, fp], atol=.00015, rtol=0)
        t = g.time.to_numpy()
        a, b = [event_index(t,e) for e in (pkh,fp)]
        tf, z = window(f, pkh, fp, force_cols)
        assert abs(np.median(np.diff(tf)) - 1/1080) < .00006
        rear, lead = np.trapezoid(z, tf, axis=0) / poi.at[sp,MASS]
        gravity = -GRAVITY*(fp-pkh)
        net = rear + lead + gravity
        pos = g.centerofmass_z.to_numpy()
        vel = np.gradient(pos, DT, edge_order=2)
        observed = vel[b] - vel[a]
        v7 = []
        for i in (a,b):
            first = int(np.clip(i-3, 0, len(t)-7))
            indices = np.arange(first, first+7)
            offsets = (indices-i)*DT
            design = np.column_stack((np.ones(7), offsets, offsets**2))
            v7.append(np.linalg.lstsq(design, pos[indices], rcond=None)[0][1])
        rows.append({ID:sp, "initial":vel[a], "final":vel[b], "rear":rear, "lead":lead,
                     "gravity":gravity, "net":net, "observed":observed,
                     "error":net-observed, "error_v7":net-(v7[1]-v7[0]),
                     "asymmetric_window":float(a < 3 or b+3 >= len(t))})
    def metric(x, columns):
        out = describes(x, columns, means=columns[:-1],
                        pairs=(("net","observed"),("observed",SPEED),("net",SPEED)))
        out.update({f"rmse_{k}": np.sqrt(np.mean(x[:, columns.index(k)]**2))
                    for k in ("error", "error_v7")})
        return out
    report(9, rows, poi, metric, excluded)


def raw_impulse_audit():
    """Independently compare the published two-foot signal with all raw plates."""
    public = pd.read_csv(OUT / "u9_pitches.csv").set_index(ID)
    calibration = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = calibration.loc[calibration.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    assert shift == calibration.loc[calibration.position_rmse_mm.idxmin(), "shift_frames"]
    rejected = set(pd.read_csv(arm.OUT / "S3_excluded.csv")[ID])
    matched = arm.load_input_table().set_index(ID, verify_integrity=True)
    force = groups("force_plate", PKH, FP, "rear_force_z", "lead_force_z")
    rows, exclusions = [], []
    for sp, row in public.iterrows():
        if sp in rejected:
            exclusions.append({ID:sp, "reason":"C3D registration excluded by batch S"})
            continue
        c = arm.ezc3d.c3d(str(matched.at[sp,"c3d_path"]), extract_forceplat_data=True)
        plates = c["data"]["platform"]
        if len(plates) != 3:
            exclusions.append({ID:sp, "reason":f"expected three configured plates, found {len(plates)}"})
            continue
        header = c["header"]["analogs"]
        assert header["frame_rate"] == 1080 and all(p["unit_force"] == "N" for p in plates)
        fz = np.stack([p["force"][2] for p in plates],axis=1)
        g = force[sp]
        expect = arm.c3d_time_vector(c)[0] + shift*DT + np.arange(len(fz))/1080
        if len(expect) != len(g) or np.max(abs(expect-g.time)) > .000051:
            exclusions.append({ID:sp, "reason":"raw and published analog time grids do not align"})
            continue
        pkh, fp = g[[PKH,FP]].iloc[0]
        mass = row[MASS]
        plate = pd.DataFrame(fz, columns=["plate1","plate2","plate3"]).assign(time=expect)
        traw, values = window(plate,pkh,fp,["plate1","plate2","plate3"])
        per_plate = np.trapezoid(values,traw,axis=0)/mass
        delta = per_plate.sum() + row.gravity
        zpublic = g.rear_force_z + g.lead_force_z
        frames = g.time.between(pkh,fp)
        pulse_corr = r(fz[frames].sum(axis=1), zpublic[frames])
        rows.append({ID:sp, "session":row.session, "raw_net":delta, "published_net":row.net,
                     "raw_error":delta-row.observed, "published_error":row.error,
                     "raw_minus_published":delta-row.net, "raw_published_waveform_r":pulse_corr,
                     **dict(zip(("plate1","plate2","plate3"),per_plate))})
    data = pd.DataFrame(rows)
    assert len(data)+len(exclusions)==len(public)
    save(data, "u9_raw_audit_pitches")
    save(pd.DataFrame(exclusions, columns=[ID,"reason"]), "u9_raw_audit_excluded")
    cols = ["raw_net","published_net","raw_error","published_error",
            "raw_minus_published","raw_published_waveform_r"]
    def metric(x):
        return {**dict(zip(cols,x.mean(axis=0))),
                "raw_rmse":np.sqrt(np.mean(x[:,2]**2)),
                "published_rmse":np.sqrt(np.mean(x[:,3]**2))}
    save(bootstrap(data,cols,metric), "u9_raw_audit_stats")
    print(f"U9 raw audit: {len(data)} paired pitches, {len(exclusions)} excluded")


def hand_loss(poi):
    points = ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc")
    lm = groups("landmarks", FP, BR, *arm.xyz(*points))
    rows = []
    for sp in poi.index:
        g = lm[sp]
        t = g.time.to_numpy()
        a,b = [event_index(t,g[c].iloc[0]) for c in (FP,BR)]
        vel = np.stack([np.gradient(arm.point(g,p),t,axis=0) for p in points],axis=1)
        row = {ID:sp}
        for width in (1,3):
            smooth = vel if width == 1 else (np.roll(vel,1,axis=0)+vel+np.roll(vel,-1,axis=0))/3
            assert a > 0 and b < len(t)-1
            speed = np.linalg.norm(smooth[:, -1],axis=1)
            peak = a+speed[a:b+1].argmax()
            v = smooth[[peak,b]]
            direction = v[:,-1]/speed[[peak,b],None]
            terms = np.concatenate((v[:,0:1], np.diff(v,axis=1)),axis=1)
            loss = -(np.diff(np.einsum("nkj,nj->nk",terms,direction),axis=0)[0])
            assert np.isclose(loss.sum(), speed[peak]-speed[b], atol=1e-10)
            tag = f"w{width}_"
            row.update({tag+"total":loss.sum(), tag+"forearm":loss[2], tag+"hand":loss[3],
                        tag+"proximal":loss[:2].sum(), tag+"peak_lead_ms":1000*(t[b]-t[peak]),
                        tag+"same_frame":float(peak==b)})
        rows.append(row)
    def metric(x,columns):
        cols = dict(zip(columns, x.T))
        out = describes(x,columns,means=columns[:-1],
                        pairs=[(k,SPEED) for k in columns if k.endswith(("total","proximal","forearm","hand"))])
        for width in (1,3):
            tag = f"w{width}_"
            for other in ("proximal","forearm"):
                out[f"{tag}hand_minus_{other}"] = (cols[tag+"hand"]-cols[tag+other]).mean()
        return out
    data = report(10, rows, poi, metric)
    # Same sample within each comparison: a measurable loss requires a pre-BR peak.
    save([{"width": width, "pre_br_count": len(part),
           **{f"{term}_median_m_s": part[f"w{width}_{term}"].median()
              for term in ("total","proximal","forearm","hand")}}
          for width in (1,3)
          for part in [data.loc[data[f"w{width}_same_frame"] == 0]]], "u10_pre_br_summary")


def pkh_variability(poi):
    v = groups("joint_velos", PKH, FP, "pelvis_velo_z")
    rows, excluded = [], []
    grid = np.arange(0,101,5)
    for sp in poi.index:
        g = v[sp]
        pkh, fp = g[[PKH,FP]].iloc[0]
        t = g.time.to_numpy()
        a,b = [event_index(t,e) for e in (pkh,fp)]
        if not np.isfinite(g.pelvis_velo_z.iloc[a:b+1]).all():
            excluded.append({ID:sp, "reason":"missing PKH to FP pelvis rotational velocity"})
            continue
        vals = np.interp(np.linspace(t[a],t[b],len(grid)),t,g.pelvis_velo_z)
        rows.append({ID:sp, **dict(zip([f"pct_{k}" for k in grid], vals))})
    def metric(x, columns):
        sd_early = np.sqrt(np.mean(np.var(x[:,1:10],axis=0)))
        sd_late = np.sqrt(np.mean(np.var(x[:,11:-1],axis=0)))
        return {"late_minus_early_spread": sd_late-sd_early,
                **{f"sd_{k}": x[:,j].std() for j,k in enumerate(columns[:-1])},
                **{f"r_pkh_{k}": r(x[:,0],x[:,j]) for j,k in enumerate(columns[1:-1],1)},
                **{f"r_speed_{k}": r(x[:,j],x[:,-1]) for j,k in enumerate(columns[:-1])}}
    report(12, rows, poi, metric, excluded)


def arm_variant(g, marker, ix, hand, mass, ball, constrained):
    """Batch S geometry with ball loading and restricted induced accelerations."""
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
    sources = {"net": net, **{k: -v for k, v in biases.items()}}
    extension = -arm.unit(np.cross(vectors[0], vectors[1]))
    ir = rotations[0][:, :, 2]*(-1 if hand == "R" else 1)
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

    speed = np.linalg.norm(arm.gradient(tip), axis=1)
    peak = ix[np.argmax(speed[ix])]
    sample = ix[ix <= peak]
    per_pitch = {"peak_hand_m_s": speed[peak], "peak_ms": 1000*(peak-ix[0])*DT,
                 "hand_length_proxy_m": lengths[2],
                 "closure_rad_s2": closure, "rejected_rms_rad_s2": np.sqrt(np.mean(rejected[ix]**2)), "mass_matrix_condition_max": np.linalg.cond(inertia[ix]).max()}
    validation = {
        "shoulder_magnitude_model_Nm": np.linalg.norm(net[ix, :3], axis=1),
        "elbow_magnitude_model_Nm": np.linalg.norm(net[ix, 3:6], axis=1),
        "shoulder_magnitude_official_Nm": np.linalg.norm(arm.point(g, arm.OFFICIAL[0])[ix], axis=1),
        "elbow_magnitude_official_Nm": np.linalg.norm(arm.point(g, arm.OFFICIAL[1])[ix], axis=1),
    }
    for j, (label, axis, torque, velo) in enumerate(zip(
            ("shoulder_ir", "elbow_extension"), (ir, extension),
            ("shoulder_upper_arm_moment_z", "elbow_moment_x"), arm.MOTION)):
        q = arm.dot(rel[:, j], axis)
        validation[label+"_model_Nm"] = arm.dot(net[:, j*3:j*3+3], axis)[ix]
        validation[label+"_official_Nm"] = g[torque].to_numpy()[ix]*(1 if j == 0 else -1)
        validation[label+"_model_rad_s"] = q[ix]
        validation[label+"_official_rad_s"] = np.deg2rad(g[velo].to_numpy()[ix])
        per_pitch[label+"_initial"] = q[sample[0]]
        per_pitch[label+"_peak"] = q[peak]
        for name, acc in accelerations.items():
            per_pitch[label+"_"+name] = np.trapezoid(arm.dot(acc[:, j], axis)[sample], dx=DT)
        transport = arm.dot(np.cross(wb, rel[:, j]), axis)+arm.dot(rel[:, j], arm.gradient(axis))
        per_pitch[label+"_axis_transport"] = np.trapezoid(transport[sample], dx=DT)
        per_pitch[label+"_trunk"] = (per_pitch[label+"_trunk_linear"] +
                                      per_pitch[label+"_trunk_angular"])
        all_sources = [*accelerations, "axis_transport"]
        per_pitch[label+"_integration_residual"] = q[peak]-q[sample[0]]-sum(
            per_pitch[label+"_"+k] for k in all_sources)
    return per_pitch, pd.DataFrame(validation)


def loaded_arm(poi):
    baseline = pd.read_csv(arm.OUT / "S3_per_pitch.csv").set_index(ID)
    prior_excluded = pd.read_csv(arm.OUT / "S3_excluded.csv")
    excluded = prior_excluded[[ID, "reason"]].to_dict("records")
    alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment.loc[alignment.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    matched = arm.load_input_table().set_index(ID, verify_integrity=True)
    data = arm.read("landmarks", arm.xyz(*arm.ARM) + [FP, BR])
    data = data.merge(arm.read("forces_moments", arm.xyz(*arm.OFFICIAL)), on=arm.KEY, validate="one_to_one")
    data = data.merge(arm.read("joint_velos", arm.MOTION), on=arm.KEY, validate="one_to_one")
    assert set(data[ID]) == set(poi.index)
    variants = {"baseline": (False, False), "ball": (True, False),
                "restricted": (False, True), "combined": (True, True)}
    labels = [f"{axis}_{term}" for axis in ("shoulder_ir", "elbow_extension")
              for term in ("net", "trunk", "integration_residual")]
    rows, curves = [], {name: [] for name in variants}
    for sp, g in data.groupby(ID):
        if sp not in baseline.index:
            continue
        g = g.sort_values("time")
        t = g.time.to_numpy()
        meta = matched.loc[sp]
        ix = arm.event_indices(t, meta[FP], meta[BR])
        cut = slice(max(0, ix[0]-5), ix[-1]+6)
        hand = poi.at[sp, "p_throws"]
        clock, raw = arm.raw(meta.c3d_path)
        marker, _ = arm.aligned(t, clock+shift*DT, raw)
        keys = ["C7", "CLAV", "T10", "STRN", *(hand+k for k in ("MELB", "ELB", "WRA", "WRB", "FIN"))]
        local = {k: marker[k][cut] for k in keys}
        assert all(np.isfinite(v).all() for v in local.values())
        row = {ID: sp}
        for tag, model in variants.items():
            result, validation = arm_variant(g.iloc[cut], local, ix-cut.start, hand,
                                             poi.at[sp, MASS], *model)
            if tag == "baseline":
                np.testing.assert_allclose([result[c] for c in labels], baseline.loc[sp, labels].astype(float),
                                           rtol=1e-8, atol=1e-8)
            row.update({f"{tag}_{key}": value for key, value in result.items()
                        if key in labels or key in ("closure_rad_s2", "rejected_rms_rad_s2")})
            curves[tag].append(validation.assign(**{ID:sp, "hand":hand}))
        for axis in ("shoulder_ir_net", "elbow_extension_trunk"):
            row[f"delta_{axis}"] = row[f"combined_{axis}"] - row[f"baseline_{axis}"]
        rows.append(row)
    for tag, chunks in curves.items():
        save(arm.moment_stats(pd.concat(chunks, ignore_index=True)), f"u6_{tag}_validation")
    def metric(x, columns):
        names = [f"{tag}_{label}" for tag in variants for label in labels]
        return describes(x, columns, means=names + ["delta_shoulder_ir_net", "delta_elbow_extension_trunk"],
                         pairs=[(f"{tag}_{label}", SPEED) for tag in ("baseline", "combined")
                                for label in ("shoulder_ir_net", "elbow_extension_trunk")])
    report(6, rows, poi, metric, excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item", type=int, choices=(6,7,8,9,10,12))
    parser.add_argument("--raw-impulse-audit", action="store_true")
    args = parser.parse_args()
    if args.raw_impulse_audit and args.item != 9:
        parser.error("--raw-impulse-audit applies to item 9")
    item = args.item
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", MASS), on=ID, validate="one_to_one").set_index(ID)
    {6: loaded_arm, 7: rhythm, 8: lumbar, 9: impulse, 10: hand_loss, 12: pkh_variability}[item](poi)
    if args.raw_impulse_audit:
        raw_impulse_audit()


if __name__ == "__main__":
    main()

