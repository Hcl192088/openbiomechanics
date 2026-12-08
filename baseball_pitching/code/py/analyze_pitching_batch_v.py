"""Batch V. Pass a question number (1 through 7) to reproduce its CSVs."""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_u as prior
from analyze_forearm_swing_joint_decomposition import angular_velocity
from analyze_pitching_batch_q import PY, SPEED, bootstrap, r
from analyze_pitching_batch_t import groups, load, window

ID, FP, BR, PKH, MASS = prior.ID, prior.FP, prior.BR, prior.PKH, prior.MASS
OUT = PY / "pitching_batch_v_outputs"


def save(frame, name):
    pd.DataFrame(frame).to_csv(OUT / f"{name}.csv", index=False)


def summarize(item, rows, poi, pairs, controls=()):
    data = pd.DataFrame(rows).merge(poi.reset_index(), on=ID, validate="one_to_one")
    missing = poi.index.difference(data[ID])
    save(data, f"v{item}_pitches")
    save(pd.DataFrame({ID: missing}), f"v{item}_excluded")
    measures = list(rows[0])[1:]
    columns = list(dict.fromkeys([*measures, *controls, *(c for pair in pairs for c in pair)]))

    def metric(x):
        values = dict(zip(columns, x.T))
        design = np.column_stack([np.ones(len(x)), *(values[k] for k in controls)])
        def residual(key):
            y = values[key]
            return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        return {**{k: values[k].mean() for k in measures},
                **{f"r_{a}__{b}": r(residual(a), residual(b)) for a, b in pairs}}

    save(bootstrap(data, columns, metric), f"v{item}_stats")
    print(f"V{item}: {len(data)} pitches, {data.session.nunique()} sessions, {len(missing)} excluded")
    return data


def foot_coverage(foot, corners):
    # Test heel, toe and their midpoint against the actual surveyed quadrilateral.
    edges = np.roll(corners, -1, axis=0) - corners
    offsets = foot[:, :, None, :] - corners
    cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    inside = ((cross >= 0).all(axis=2) | (cross <= 0).all(axis=2))
    return inside.any(axis=1)


def plate_audit(poi):
    matched = arm.load_input_table().set_index(ID, verify_integrity=True)
    public = pd.read_csv(prior.OUT / "u9_pitches.csv").set_index(ID)
    paired = pd.read_csv(prior.OUT / "u9_raw_audit_pitches.csv").set_index(ID)
    registration = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = registration.loc[registration.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    assert shift == registration.loc[registration.position_rmse_mm.idxmin(), "shift_frames"]
    exported = groups("force_plate", PKH, FP, "rear_force_z", "lead_force_z")
    com = groups("landmarks", PKH, FP, "centerofmass_z")
    rows, focal = [], []
    for sp, base in paired.iterrows():
        c = arm.ezc3d.c3d(str(matched.at[sp, "c3d_path"]), extract_forceplat_data=True)
        plates = c["data"]["platform"]
        assert len(plates) == 3 and c["header"]["analogs"]["frame_rate"] == 1080
        assert c["parameters"]["POINT"]["UNITS"]["value"][0] == "m"
        g = exported[sp]
        pkh, fp = g[[PKH, FP]].iloc[0]
        marker_time = arm.c3d_time_vector(c) + shift * arm.DT
        raw = np.stack([p["force"][2] for p in plates], axis=1)
        time = marker_time[0] + np.arange(len(raw)) / 1080
        np.testing.assert_allclose(time, g.time, rtol=0, atol=.000051)
        labels = [arm.decode_label(k).removeprefix("Skeleton_001_")
                  for k in c["parameters"]["POINT"]["LABELS"]["value"]]
        points = c["data"]["points"][:3].transpose(2, 1, 0)
        feet = []
        for side in ("R", "L"):
            endpoint = points[:, [labels.index(side+k) for k in ("HEE", "TOE")]]
            endpoint[(endpoint == 0).all(axis=-1)] = np.nan
            feet.append(np.concatenate((endpoint, endpoint.mean(axis=1)[:, None]), axis=1))
        mx = np.minimum(np.arange(len(time)) // 3, len(marker_time)-1)
        feet = np.stack(feet)[:, mx]
        mass = poi.at[sp, MASS]
        combined = np.column_stack((raw, g[["rear_force_z", "lead_force_z"]]))
        ts, signals = window(pd.DataFrame(combined).assign(time=time), pkh, fp, range(5))
        impulses = np.trapezoid(signals, ts, axis=0)/mass
        np.testing.assert_allclose(impulses[:3], base[["plate1", "plate2", "plate3"]].astype(float),
                                   atol=1e-9, rtol=0)
        use = (time >= pkh) & (time <= fp)
        row = {ID: sp, "observed": public.at[sp, "observed"], "raw_net": base.raw_net,
               "export_net": base.published_net, "raw_error": base.raw_error,
               "export_error": base.published_error, "raw_minus_export": base.raw_minus_published}
        for foot_name, value in zip(("rear", "lead"), impulses[3:]):
            row[f"export_{foot_name}"] = value
        for j, plate in enumerate(plates):
            assert plate["unit_position"] == "m" and plate["unit_force"] == "N"
            corners = plate["corners"].T
            coverage = []
            for foot in feet:
                # Approximate contact from horizontal footprint and height above plate.
                near = foot.copy()
                near[np.abs(foot[..., 2] - corners[:, 2].mean()) > .12] = np.nan
                coverage.append(foot_coverage(near[..., :2], corners[:, :2]))
            right, left = coverage
            rear, lead = (right, left) if poi.at[sp, "p_throws"] == "R" else (left, right)
            labels_plate = {"rear_only": rear & ~lead, "lead_only": lead & ~rear,
                            "both": rear & lead, "neither": ~(rear | lead)}
            row[f"plate{j+1}"] = impulses[j]
            positive = np.maximum(raw[:, j], 0)
            for name, mask in labels_plate.items():
                row[f"plate{j+1}_{name}"] = np.trapezoid((positive*mask)[use], time[use])/mass
            if sp == "2742_5":
                focal.append(pd.DataFrame({"time": time[use], "plate": j+1, "Fz_N": raw[use, j],
                                           "rear_foot_near": rear[use], "lead_foot_near": lead[use]}))
        rows.append(row)
    result = summarize(1, rows, poi, [("raw_net", "observed"), ("export_net", "observed")])
    save(pd.concat(focal), "v1_2742_5_plates")
    g = com["2742_5"]
    save(g.assign(vz=np.gradient(g.centerofmass_z, arm.DT, edge_order=2)), "v1_2742_5_com")
    save(result.nlargest(10, "raw_error", keep="all")[[ID, "raw_error"]], "v1_largest_positive")
    save(result.nsmallest(10, "raw_error", keep="all")[[ID, "raw_error"]], "v1_largest_negative")


def carry_over(poi):
    early = pd.read_csv(prior.OUT / "u7_pitches.csv").set_index(ID)
    torso = groups("joint_velos", PKH, FP, BR, "torso_velo_z")
    lm = groups("landmarks", *arm.xyz("thorax_dist", "centerofmass"))
    rows = []
    for sp, row in early.iterrows():
        g = torso[sp]
        t = g.time.to_numpy()
        np.testing.assert_array_equal(t, lm[sp].time)
        start, fp, br = [prior.event_index(t, g[c].iloc[0]) for c in (PKH, FP, BR)]
        angular = g.torso_velo_z.to_numpy()
        relative = (lm[sp].thorax_dist_x - lm[sp].centerofmass_x).to_numpy()
        forward = np.gradient(relative, arm.DT, edge_order=2)
        rec = {ID: sp, "pelvis_advance_ms": row.advance_ms, "stride_ms": row.duration_ms,
               "release_ms": 1000*(t[br]-t[fp])}
        for label, curve in (("torso", angular), ("base", forward)):
            peak = start + curve[start:br+1].argmax()
            half = .5*curve[peak]
            rising = np.flatnonzero((curve[start:peak] < half) & (curve[start+1:peak+1] >= half))
            if not len(rising):
                break
            j = start+rising[-1]
            crossing = t[j]+(t[j+1]-t[j])*(half-curve[j])/(curve[j+1]-curve[j])
            rec[f"{label}_advance_ms"] = 1000*(t[fp]-crossing)
            rec[f"{label}_peak_ms"] = 1000*(t[peak]-t[fp])
            rec[f"{label}_lag_ms"] = row.advance_ms-rec[f"{label}_advance_ms"]
        if "base_lag_ms" in rec:
            rows.append(rec)
    summarize(2, rows, poi,
              [("pelvis_advance_ms", k) for k in ("torso_advance_ms", "base_advance_ms",
                                                   "torso_peak_ms", "base_peak_ms", SPEED)]
              + [(k, SPEED) for k in ("torso_advance_ms", "base_advance_ms")],
              ("stride_ms", "release_ms"))


def pelvis_inputs():
    sides = ("rear", "lead")
    fields = [f"{side}_hip_pelvis_{kind}" for side in sides for kind in ("force", "moment")]
    powers = ["pelvis_thorax_seg_pwr", "thorax_prox_seg_pwr", *(
        f"{side}_hip_energy_transfer_jfp" for side in sides), *(
        f"pelvis_{side}hip_seg_pwr" for side in sides)]
    lm = groups("landmarks", PKH, FP, BR, *arm.xyz("rear_hip", "lead_hip", "thorax_dist"))
    angle = groups("joint_angles", *arm.xyz("pelvis_angle"))
    force = groups("forces_moments", *arm.xyz(*fields))
    energy = groups("energy_flow", *powers)
    checks = {}
    for kind, folder in (("force", "pelvis_rotation_force_lever_outputs"),
                         ("moment", "pelvis_rotation_sources_outputs")):
        checks[kind] = pd.read_csv(PY / folder / "checks.csv", index_col=0).value
    for sp, g in lm.items():
        for source in (angle, force, energy):
            np.testing.assert_array_equal(g.time, source[sp].time)
        yield sp, g, angle[sp], force[sp], energy[sp], checks


def pelvis_balance(poi, item):
    rows, curves, excluded, moment_checks = [], [], [], []
    old = pd.read_csv(prior.OUT / "u8_pitches.csv").set_index(ID)
    timing = pd.read_csv(OUT / "v2_pitches.csv").set_index(ID) if item == 7 else None
    for sp, g, angle, kinetics, energy, checks in pelvis_inputs():
        t = g.time.to_numpy()
        pkh, fp, br = [prior.event_index(t, g[c].iloc[0]) for c in (PKH, FP, BR)]
        a, b = (fp, br) if item == 3 else (pkh, fp)
        sl = slice(a, b+1)
        if not np.isfinite(kinetics.iloc[sl, 2:]).to_numpy().all():
            excluded.append({ID: sp, "reason": "missing hip force or moment samples"})
            continue
        if item in (5, 7) and not np.isfinite(energy.pelvis_thorax_seg_pwr.to_numpy()[sl]).all():
            excluded.append({ID: sp, "reason": "missing official lumbar power in PKH to FP"})
            continue
        hand = poi.at[sp, "p_throws"]
        _, rot, omega, cosine = arm.pelvis_frames(g.join(angle[arm.xyz("pelvis_angle")]), hand)
        assert abs(cosine) >= .99
        hips = [arm.point(g, f"{side}_hip") for side in ("rear", "lead")]
        mid = (hips[0]+hips[1])/2
        joint = arm.point(g, "thorax_dist")
        velocity = lambda x: np.gradient(x, arm.DT, axis=0, edge_order=2)
        mass = poi.at[sp, MASS]
        sign = 1 if hand == "R" else -1
        z = rot[:, :, 2] * sign
        forces, moments = [], []
        for side in ("rear", "lead"):
            for kind, dest, suffix in (("force", forces, "force_signs"), ("moment", moments, "signs")):
                signs = ast.literal_eval(checks[kind][f"{side}_{hand}_{suffix}"])
                local = arm.point(kinetics, f"{side}_hip_pelvis_{kind}")*signs
                if kind == "moment" and hand == "L":
                    # Power-based moment signs used mirrored omega. Restore the axial vector.
                    local = local * [-1, 1, -1]
                dest.append(np.einsum("nij,nj->ni", rot, local))
            if item == 5:
                official = energy[f"pelvis_{side}hip_seg_pwr"]-energy[f"{side}_hip_energy_transfer_jfp"]
                reconstructed = arm.dot(moments[-1], omega)
                moment_checks.append({ID: sp, "hand": hand, "side": side,
                                      "r": r(official.to_numpy()[sl], reconstructed[sl])})
        row = {ID: sp, "duration_ms": 1000*(t[b]-t[a])}
        time = t[sl]-t[a]
        integrate = lambda values: np.trapezoid(values[sl], t[sl], axis=0)
        for tag, fraction, com_offset, shape in (("low", .10, -.03, .8), ("main", .14, 0, 1),
                                                 ("high", .18, .03, 1.2)):
            com = mid + com_offset*rot[:, :, 1] + .04*rot[:, :, 2]
            # Newton balance on pelvis. Negate reaction to obtain load on thorax.
            lumbar_on_pelvis = fraction*mass*(velocity(velocity(com))+[0,0,prior.GRAVITY])-sum(forces)
            jfp_pelvis = arm.dot(lumbar_on_pelvis, velocity(joint))
            if item == 3:
                jfp = -jfp_pelvis[sl]
                rotation = energy.thorax_prox_seg_pwr.to_numpy()[sl]-jfp
                base_acc = velocity(velocity(joint))[:, 0][sl]
                for name, y in (("jfp", jfp), ("rot", rotation), ("base_acc", base_acc)):
                    row[f"{tag}_{name}_peak_ms"] = 1000*time[y.argmax()]
                row[f"{tag}_rot_lag_ms"] = row[f"{tag}_rot_peak_ms"]-row[f"{tag}_jfp_peak_ms"]
                row[f"{tag}_acc_lag_ms"] = row[f"{tag}_base_acc_peak_ms"]-row[f"{tag}_jfp_peak_ms"]
                row[f"{tag}_jfp_net_J_kg"] = np.trapezoid(jfp, time)/mass
                row[f"{tag}_jfp_peak_W_kg"] = jfp.max()/mass
                row[f"{tag}_rot_peak_W_kg"] = rotation.max()/mass
            else:
                # Elliptical solid dimensions are sensitivity assumptions, not official inertia.
                half_width = np.median(np.linalg.norm(hips[1]-hips[0], axis=1))/2
                semiaxes = shape*np.array([half_width + .05, .10, .09])
                inertia = fraction*mass/5*(sum(semiaxes**2)-semiaxes**2)
                local_w = np.einsum("nji,nj->ni", rot, omega)
                h = np.einsum("nij,nj->ni", rot, local_w*inertia)
                hip_torques = [m + np.cross(p-com, f) for p, f, m in zip(hips, forces, moments)]
                lumbar_lever = np.cross(joint-com, lumbar_on_pelvis)
                implied_moment = velocity(h)-sum(hip_torques)-lumbar_lever
                axial_change = arm.dot(h, z)[b]-arm.dot(h, z)[a]
                rear, lead, lever = [integrate(arm.dot(m, z)) for m in (*hip_torques, lumbar_lever)]
                transport = integrate(arm.dot(h, velocity(z)))
                implied = axial_change-rear-lead-lever-transport
                power = arm.dot(implied_moment, omega)+jfp_pelvis
                official = energy.pelvis_thorax_seg_pwr.to_numpy()
                row.update({f"{tag}_{name}": value/mass for name, value in
                            (("delta_H", axial_change), ("rear_J", rear), ("lead_J", lead),
                             ("lumbar_force_J", lever), ("transport_J", transport),
                             ("required_lumbar_moment_J", implied),
                             ("predicted_lumbar_work", integrate(power)),
                             ("official_lumbar_work", integrate(official)),
                             ("lumbar_work_error", integrate(power-official)))})
                if item == 7:
                    # Positive reaction torque on thorax, about the signed pelvis axis.
                    rate = np.maximum(-arm.dot(implied_moment, z)[sl], 0)
                    cumulative = cumulative_trapezoid(rate, time, initial=0)
                    if cumulative[-1] > 0:
                        half = np.interp(cumulative[-1]/2, cumulative, time)
                        row[f"{tag}_lumbar_advance_ms"] = 1000*(time[-1]-half)
                        row[f"{tag}_positive_impulse"] = cumulative[-1]/mass
                if item == 5 and tag == "main":
                    curves.append(pd.DataFrame({ID: sp, "time": t[sl], "predicted_W": power[sl],
                                                "official_W": official[sl]}))
        if item == 3:
            if sp not in old.index:
                excluded.append({ID: sp, "reason": "no matched prior thorax-side estimate"})
                continue
            if any(row[f"{tag}_{term}_peak_W_kg"] <= 0
                   for tag in ("low", "main", "high") for term in ("jfp", "rot")):
                excluded.append({ID: sp, "reason": "no positive JFP or rotation peak in one or more models"})
                continue
            row["thorax_side_jfp_peak_ms"] = old.at[sp, "main_jfp_peak_ms"]
            row["shoulder_peak_ms"] = old.at[sp, "shoulder_peak_ms"]
            row["prior_minus_new_jfp_ms"] = row["thorax_side_jfp_peak_ms"]-row["main_jfp_peak_ms"]
        if item == 7:
            if sp not in timing.index or any(f"{tag}_lumbar_advance_ms" not in row
                                            for tag in ("low", "main", "high")):
                excluded.append({ID: sp, "reason": "missing half-peak timing or positive lumbar impulse"})
                continue
            for field in ("pelvis_advance_ms", "torso_advance_ms", "stride_ms", "release_ms"):
                row[field] = timing.at[sp, field]
            row["torso_lag_ms"] = row["main_lumbar_advance_ms"]-row["torso_advance_ms"]
            row["lumbar_lag_ms"] = row["pelvis_advance_ms"]-row["main_lumbar_advance_ms"]
        rows.append(row)
    if item == 3:
        summarize(3, rows, poi, [("main_jfp_peak_ms", k) for k in
                  ("main_base_acc_peak_ms", "thorax_side_jfp_peak_ms", "shoulder_peak_ms", SPEED)],
                  ("duration_ms",))
    elif item == 5:
        summarize(5, rows, poi, [("main_delta_H", "main_rear_J"), ("main_delta_H", "main_lead_J"),
                  ("main_predicted_lumbar_work", "main_official_lumbar_work"),
                  ("main_delta_H", SPEED)])
        save(pd.concat(curves), "v5_lumbar_power")
        save(moment_checks, "v5_hip_moment_validation")
    else:
        summarize(7, rows, poi, [("pelvis_advance_ms", "main_lumbar_advance_ms"),
                  ("main_lumbar_advance_ms", "torso_advance_ms"),
                  ("low_lumbar_advance_ms", "torso_advance_ms"),
                  ("high_lumbar_advance_ms", "torso_advance_ms"),
                  ("main_positive_impulse", "torso_advance_ms"),
                  ("main_lumbar_advance_ms", SPEED)], ("stride_ms", "release_ms"))
    save(excluded, f"v{item}_excluded")


def forearm_turn(poi):
    points = ("shoulder_jc", "glove_shoulder_jc", "thorax_dist", "elbow_jc", "wrist_jc", "hand_jc")
    lm = groups("landmarks", FP, BR, *arm.xyz(*points))
    rows = []
    for sp, g in lm.items():
        t = g.time.to_numpy()
        a, b = [prior.event_index(t, g[c].iloc[0]) for c in (FP, BR)]
        shoulder, glove, base, elbow, wrist, hand = [arm.point(g, p) for p in points]
        velocity = lambda x: np.gradient(x, t, axis=0, edge_order=2)
        smooth = lambda x: (np.roll(x, -1, axis=0)+x+np.roll(x, 1, axis=0))/3
        assert a > 0 and b < len(t)-1
        vh = smooth(velocity(hand))
        speed = np.linalg.norm(vh, axis=1)
        peak = a+speed[a:b+1].argmax()
        if peak == b:
            continue
        u = vh[b]/speed[b]
        relative = wrist-elbow
        vf = smooth(velocity(relative))
        mag = np.linalg.norm(vf[[peak,b]], axis=1)
        cos = vf[[peak,b]] @ u / mag
        slowdown = -np.diff(mag)[0]*cos.mean()
        turn = -np.diff(cos)[0]*mag.mean()
        fixed_loss = (vf[peak]-vf[b]) @ u
        np.testing.assert_allclose(slowdown+turn, fixed_loss, atol=1e-10)
        across = arm.unit(shoulder-glove)
        top = (shoulder+glove)/2-base
        up = arm.unit(top-arm.dot(top, across)[:, None]*across)
        trunk = angular_velocity((across, up, np.cross(across, up)), t)
        humerus = arm.unit(elbow-shoulder)
        normal = arm.unit(np.cross(humerus, relative))
        upper = angular_velocity((humerus, normal, np.cross(normal, humerus)), t)
        spin = arm.dot(upper-trunk, humerus)[:, None]*humerus
        contributions = [np.cross(trunk, relative), np.cross(spin, relative),
                         np.cross(upper-trunk-spin, relative),
                         velocity(relative)-np.cross(upper, relative)]
        losses = np.array([(smooth(v)[peak]-smooth(v)[b]) @ u for v in contributions])
        np.testing.assert_allclose(losses.sum(), fixed_loss, atol=1e-10)
        rotating_loss = vf[peak] @ (vh[peak]/speed[peak])-vf[b] @ u
        rows.append({ID: sp, "ms_to_BR": 1000*(t[b]-t[peak]), "slowdown": slowdown,
                     "turn": turn, "slowdown_minus_turn": slowdown-turn, "fixed_loss": fixed_loss,
                     "rotating_loss": rotating_loss, "reference_difference": rotating_loss-fixed_loss,
                     "trunk": losses[0], "shoulder_spin": losses[1], "shoulder_swing": losses[2],
                     "elbow_residual": losses[3]})
    summarize(4, rows, poi, [("turn", "shoulder_spin"), ("turn", "elbow_residual"),
              ("slowdown", "shoulder_spin"), ("slowdown", "elbow_residual"),
              ("turn", SPEED), ("slowdown", SPEED)])


def level_overlap(poi):
    meta = load("metadata.csv", "session_height_m", "playing_level").set_index(ID)
    joined = poi.join(meta)
    public = pd.read_csv(prior.OUT / "u9_pitches.csv").set_index(ID)
    force = groups("force_plate", FP, BR, "lead_force_x")
    rows = []
    for sp in public.index:
        g = force[sp]
        ts, fx = window(g, g[FP].iloc[0], g[BR].iloc[0], ["lead_force_x"])
        rows.append({ID: sp, "stride_ms": -1000*public.at[sp, "gravity"]/prior.GRAVITY,
                     "brake_m_s": np.trapezoid(np.maximum(0, fx[:,0]), ts)/poi.at[sp, MASS]})
    data = pd.DataFrame(rows).set_index(ID).join(joined)
    save(data.reset_index(), "v6_pitches")
    save(pd.DataFrame({ID: poi.index.difference(data.index)}), "v6_excluded")
    factors = ["session_height_m", MASS, SPEED]
    y = ["stride_ms", "brake_m_s"]
    means = data.groupby("session")[[*factors, *y]].mean().join(
        data.groupby("session").playing_level.first())
    assert data.groupby("session").playing_level.nunique().eq(1).all()
    bounds = means.groupby("playing_level")[factors].agg(["min","max"])
    low, high = bounds.xs("min", axis=1, level=1).max(), bounds.xs("max", axis=1, level=1).min()
    keep = means[factors].ge(low).all(axis=1) & means[factors].le(high).all(axis=1)
    means["common_support"] = keep
    save(means.reset_index(), "v6_overlap")
    subset = means[keep]
    save(pd.DataFrame({"variable": factors, "common_low": low[factors].to_numpy(),
                       "common_high": high[factors].to_numpy()}), "v6_bounds")
    # A joint four-level comparison is unidentified when the common range is empty.
    assert subset.empty, "Dataset changed: recheck common-support model before estimating level effects"

    # Playing level is fixed within a pitcher. Only within-pitcher speed links are identifiable.
    save(bootstrap(data.reset_index(), [*y, SPEED],
                   lambda x: {f"r_{k}_speed": r(x[:, i], x[:, -1]) for i, k in enumerate(y)},
                   levels=("between", "within")), "v6_speed_stats")
    print(f"V6: {len(data)} pitches, {len(means)} pitchers, {len(subset)} in common support")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item", type=int, choices=range(1, 8))
    item = parser.parse_args().item
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", MASS), on=ID, validate="one_to_one").set_index(ID)
    tasks = {1: plate_audit, 2: carry_over, 3: lambda p: pelvis_balance(p, 3),
             4: forearm_turn, 5: lambda p: pelvis_balance(p, 5), 6: level_overlap, 7: lambda p: pelvis_balance(p, 7)}
    tasks[item](poi)


if __name__ == "__main__":
    main()

