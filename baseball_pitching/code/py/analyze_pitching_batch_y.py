"""Nonoverlapping links from braking through shoulder transfer and release."""
import argparse

import numpy as np
import pandas as pd

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_v as v
import analyze_pitching_batch_w2 as w
import analyze_pitching_batch_x as x
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, TRANSFER, groups, load, positive, window

OUT = PY / "pitching_batch_y_outputs"


def report(name, data, poi, inputs, targets, controls=()):
    x.OUT = OUT
    x.report(name, data.reset_index().to_dict("records"), poi,
             [(a, b) for a in inputs for b in targets], controls)


def hand_links(poi):
    points = ("thorax_prox", "thorax_dist", "thorax_ap", *arm.ARM)
    powers = groups("energy_flow", *TRANSFER)
    glove = load_glove()
    rows = []
    for key, g in groups("landmarks", FP, MER, BR, *arm.xyz(*points)).items():
        t = g.time.to_numpy()
        a, m, b = [w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        assert 1 < a < m < b < len(t)-2
        mid = (a+m)//2
        s, e, wrist, h = [arm.point(g, p) for p in arm.ARM]
        center = (arm.point(g, points[0])+arm.point(g, points[1]))/2
        rigid = np.cross(arm.angular_velocity(x.thorax_frame(g)), s-center)

        def velocity(p):
            raw = arm.gradient(p)
            return (raw[:-2]+raw[1:-1]+raw[2:])/3

        vectors = {name: velocity(p) for name, p in
                   (("shoulder", s), ("upper", e-s), ("forearm", wrist-e), ("hand_link", h-wrist))}
        hv = velocity(h)
        assert np.allclose(sum(vectors.values()), hv, atol=1e-10, equal_nan=True)
        idx = np.array([a, mid, m, b])-1
        if not np.isfinite(np.r_[hv[idx].flatten(), rigid[[a,m]].flatten()]).all():
            continue
        # Fixed within each pitch for the segment budget. BR vector defines this direction retrospectively.
        u = arm.unit(hv[b-1])
        row = {ID: key, "mer_ms": 1000*(t[m]-t[a]), "post_ms": 1000*(t[b]-t[m]),
               "mid_projection": hv[mid-1] @ u, "mer_projection": hv[m-1] @ u,
               "mer_speed": np.linalg.norm(hv[m-1]), "br_speed": np.linalg.norm(hv[b-1]),
               "br_forward": hv[b-1,0], "br_forward_cos": u[0],
               "br_forward_angle": np.degrees(np.arccos(np.clip(u[0], -1, 1))),
               "rigid_mer_x": rigid[m,0], "rigid_pre_x_gain": rigid[m,0]-rigid[a,0]}
        for label, lo, hi in (("early", a, mid), ("late", mid, m), ("post", m, b)):
            tt, p = window(powers[key], t[lo], t[hi], TRANSFER)
            row[f"{label}_transfer"] = positive(tt, p.sum(axis=1))/poi.at[key, v.MASS]
            row[f"{label}_projection_gain"] = (hv[hi-1]-hv[lo-1]) @ u
        for name, vector in vectors.items():
            row[f"post_{name}_gain"] = (vector[b-1]-vector[m-1]) @ u
        assert np.isclose(sum(row[f"post_{n}_gain"] for n in vectors), row["post_projection_gain"])
        rows.append(row)
    data = pd.DataFrame(rows).set_index(ID)
    duration = ("mer_ms", "post_ms")
    report("q28", data, poi, ("early_transfer", "late_transfer"),
           ("early_projection_gain", "late_projection_gain", "post_projection_gain",
            "post_shoulder_gain", "post_upper_gain", "post_forearm_gain", "post_hand_link_gain",
            "br_speed", SPEED), duration)
    report("q29", data, poi, ("rigid_pre_x_gain", "rigid_mer_x"),
           ("post_projection_gain", "post_shoulder_gain", "post_upper_gain",
            "post_forearm_gain", "br_speed", SPEED), (*duration, "mer_projection"))
    release = data.join(glove, how="inner")
    report("q31", release, poi, ("glove_pre_Wkg",),
           ("br_speed", "br_forward", "br_forward_cos", "br_forward_angle", SPEED), duration)


def load_glove():
    return pd.read_csv(x.T_OUT / "glove_pitches.csv", dtype={ID: str}).set_index(ID)[
        ["pre_Wkg"]].rename(columns={"pre_Wkg": "glove_pre_Wkg"})


def ground(poi):
    forces = groups("force_plate", FP, "lead_force_x")
    kine = groups("joint_velos", FP, BR, w.PKH, "pelvis_velo_z", "torso_velo_z")
    recorded = load("poi/poi_metrics.csv", "lead_grf_x_max").set_index(ID)
    rows = []
    for key, g in forces.items():
        k = kine[key]
        t = g.time.to_numpy()
        fp, br, pkh = k[[FP, BR, w.PKH]].iloc[0]
        assert abs(fp-g[FP].iloc[0]) < .00015
        # Force export pads its observed interval with missing values.
        g = g.loc[g.lead_force_x.first_valid_index():g.lead_force_x.last_valid_index()]
        t = g.time.to_numpy()
        y = g.lead_force_x.to_numpy()
        assert np.isfinite(y).all()
        np.testing.assert_allclose(y.max(), recorded.at[key, "lead_grf_x_max"], atol=.001)
        mass = poi.at[key, v.MASS]
        row = {ID: key, "release_ms": 1000*(br-fp)}
        for pct in (2, 5):
            threshold = mass*9.80665*pct/100
            high = y >= threshold
            starts = np.flatnonzero(high[1:] & ~high[:-1])+1
            starts = [i for i in starts if pkh <= t[i] < br and t[i]+.010 <= t[-1]
                      and high[i:np.searchsorted(t, t[i]+.010)+1].all()]
            if not starts:
                break
            i = starts[0]
            onset = t[i-1]+(t[i]-t[i-1])*(threshold-y[i-1])/(y[i]-y[i-1])
            if onset+.020 > min(t[-1], br):
                break
            tt, values = window(g, onset, onset+.020, ["lead_force_x"])
            row[f"onset_{pct}_ms"] = 1000*(onset-fp)
            row[f"brake_{pct}"] = positive(tt, values[:,0])/mass
            for name in ("torso", "pelvis"):
                ts, speeds = window(k, onset, br, [f"{name}_velo_z"])
                peak = speeds[:,0].argmax()
                row[f"{name}_peak_{pct}"] = speeds[peak,0]
                row[f"{name}_onset_velo_{pct}"] = speeds[0,0]
                row[f"{name}_peak_fp_{pct}_ms"] = 1000*(ts[peak]-fp)
                row[f"{name}_peak_onset_{pct}_ms"] = 1000*(ts[peak]-onset)
        else:
            rows.append(row)
    data = pd.DataFrame(rows).set_index(ID)
    for pct in (2, 5):
        targets = [f"{name}_{tag.format(p=pct)}" for name in ("torso", "pelvis") for tag in
                   ("peak_{p}", "peak_fp_{p}_ms", "peak_onset_{p}_ms")]
        name = "q30" if pct == 2 else "q30_threshold"
        report(name, data, poi, (f"brake_{pct}",), (*targets, SPEED),
               ("release_ms", f"torso_onset_velo_{pct}", f"pelvis_onset_velo_{pct}"))


def shoulder_moment_reference(geometry, energy, eligible):
    """Recreate W2's held-pitch shoulder moment convention."""
    names = ("shoulder", "glove_shoulder")
    forces = groups("forces_moments", *arm.xyz(
        *(f"{name}_thorax_{kind}" for name in names for kind in ("force", "moment"))))
    prepared = {}
    for key, g in geometry.items():
        if key not in eligible:
            continue
        k, e = forces[key], energy[key]
        np.testing.assert_array_equal(g.time, k.time)
        np.testing.assert_array_equal(g.time, e.time)
        t = g.time.to_numpy()
        a, b = [w.prior.event_index(t, g[c].iloc[0]) for c in (FP, BR)]
        sides = []
        for j, name in enumerate(names):
            pos = "shoulder_jc" if j == 0 else "glove_shoulder_jc"
            thorax_power = "thorax_dist_seg_pwr" if j == 0 else "thorax_dist_glove_seg_pwr"
            replacements = dict(zip(arm.xyz("shoulder_jc"), arm.point(g,pos).T))
            replacements.update(dict(zip(arm.xyz("shoulder_thorax_force"),
                                         arm.point(k,f"{name}_thorax_force").T)))
            replacements["shoulder_energy_transfer_jfp"] = e[f"{name}_energy_transfer_jfp"].to_numpy()
            replacements["shoulder_energy_transfer_stp"] = e["shoulder_energy_transfer_stp"].to_numpy()
            view = g.assign(**replacements, **{FP:t[0], BR:t[-1]})
            whole = w.prepare(view)
            windowed = {col: a_[a:b+1] for col, a_ in whole.items()}
            moment = arm.point(k, f"{name}_thorax_moment")
            sides.append((windowed, whole, moment, e[thorax_power].to_numpy(), a, b))
        prepared[key] = sides
    return prepared


def held_pitch_moment(data, key, other_keys, j, sl):
    train = [data[other][j][0] for other in other_keys]
    fits = []
    for sign in ((1,) if j == 0 else (1, -1)):
        signed = [dict(p, F=sign*p["F"]) for p in train]
        q = w.fit_offset(signed)
        fits.append((sum(np.sum((w.predict(q,p)-p["J"])**2) for p in signed), sign, q))
    _, sign, q = min(fits, key=lambda fit: fit[0])
    dot = 0.
    for other in other_keys:
        _, p, moment, official, a, b = data[other][j]
        ix = slice(a,b+1)
        force = -sign*w.map_upper(p,q)
        mapped = w.map_upper(dict(p,F=moment),q)
        omega = arm.angular_velocity(p["B"] @ x.M0)
        rotation = official-arm.dot(force,p["V"])
        dot += arm.dot(mapped,omega)[ix] @ rotation[ix]
    _, p, moment, _, _, _ = data[key][j]
    return np.sign(dot)*w.map_upper(dict(B=p["B"][sl],F=moment[sl]),q)


def moment_projection(poi):
    baseline = pd.read_csv(w.OUT / "q16_pitches.csv", dtype={ID: str}).set_index(ID)
    early = pd.read_csv(v.OUT / "v2_pitches.csv", dtype={ID: str}).set_index(ID)
    names = ("shoulder", "glove_shoulder")
    fields = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "elbow_jc",
              "glove_shoulder_jc", "glove_elbow_jc")
    thorax_p = ("thorax_dist_seg_pwr", "thorax_dist_glove_seg_pwr")
    upper_p = ("upper_arm_prox_seg_pwr", "glove_upper_arm_prox_seg_pwr")
    jfp = tuple(f"{name}_energy_transfer_jfp" for name in names)
    generated = tuple(f"{name}_energy_generated" for name in names)
    energy = groups("energy_flow", *thorax_p, *upper_p, *jfp, *generated, "shoulder_energy_transfer_stp")
    geometry = groups("landmarks", FP, BR, *arm.xyz(*fields))
    references = shoulder_moment_reference(geometry, energy, baseline.index)
    by_session = poi.loc[list(references)].groupby("session").groups
    matched = arm.load_input_table().set_index(ID, verify_integrity=True)
    alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment.loc[alignment.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    rows = []
    for key, g in geometry.items():
        if key not in baseline.index:
            continue
        t = g.time.to_numpy()
        fp = w.prior.event_index(t, g[FP].iloc[0])
        onset = t[fp]-early.at[key, "torso_advance_ms"]/1000
        lo, hi = np.searchsorted(t, [onset-.020, onset+.020])
        sl = slice(lo-2, hi+3)
        cut = g.iloc[sl]
        e = energy[key]
        np.testing.assert_array_equal(t, e.time)
        clock, raw = arm.raw(matched.at[key, "c3d_path"])
        sides = [poi.at[key, "p_throws"]]
        sides.append("L" if sides[0] == "R" else "R")
        assert all(k+s in raw for k in sides for s in ("MELB", "ELB"))
        markers, _ = arm.aligned(t[sl], clock+shift*arm.DT, raw)
        basis = x.thorax_frame(cut)
        omega = arm.angular_velocity(basis @ x.M0)[2:-2]
        axis = x.thorax_frame(g.iloc[fp:fp+1])[0,:,2]*(1 if sides[0] == "R" else -1)
        ts = t[lo:hi+1]
        row = {ID: key, "old_residual": baseline.at[key, "main_residual_axial"]}
        mass = poi.at[key,v.MASS]
        other_keys = by_session[poi.at[key,"session"]].difference([key])
        assert len(other_keys)
        valid = True
        for j, (name, side) in enumerate(zip(names, sides)):
            point_names = fields[3+2*j:5+2*j]
            humerus = arm.point(cut, point_names[1])-arm.point(cut, point_names[0])
            hint = markers[side+"MELB"]-markers[side+"ELB"]
            if not np.isfinite(np.column_stack((humerus, hint))).all():
                valid = False
                break
            upper = arm.angular_velocity(arm.frame(humerus, hint))[2:-2]
            p = e.iloc[lo:hi+1]
            # Equal and opposite joint force at the same shoulder point, using exported JFP.
            power = np.column_stack((p[thorax_p[j]]+p[jfp[j]], p[jfp[j]]-p[upper_p[j]]))
            mat = np.stack((omega, upper), axis=1)
            if not np.isfinite(np.column_stack((power, p[generated[j]]))).all():
                valid = False
                break
            prior_moment = held_pitch_moment(references, key, other_keys, j, slice(lo,hi+1))
            projected = np.einsum("nij,nj->ni", mat, prior_moment)
            inv = np.linalg.pinv(mat)
            adjustment = np.einsum("nij,nj->ni", inv, power-projected)
            first_adjustment = arm.unit(omega)*( (power[:,0]-projected[:,0])/np.linalg.norm(omega,axis=1))[:,None]
            fitted = prior_moment+adjustment
            np.testing.assert_allclose(np.einsum("nij,nj->ni", mat, fitted), power, atol=1e-7)
            along = arm.unit(omega)
            normal = arm.unit(np.cross(omega, upper))
            single = axis-(along @ axis)[:,None]*along
            one = np.trapezoid(np.linalg.norm(single, axis=1), ts)
            two = np.trapezoid(abs(normal @ axis), ts)
            assert 0 <= two <= one+1e-10
            row[f"{name}_hidden_one"] = one
            row[f"{name}_hidden_two"] = two
            row[f"{name}_lever_reduction"] = 1-two/one
            row[f"{name}_power_identity_rmse_W"] = np.sqrt(np.mean(
                (power[:,0]-power[:,1]-p[generated[j]])**2))
            row[f"{name}_one_adjustment_Jkg"] = np.trapezoid(first_adjustment @ axis, ts)/mass
            row[f"{name}_two_adjustment_Jkg"] = np.trapezoid(adjustment @ axis, ts)/mass
        if valid:
            row["old_abs_residual"] = abs(row["old_residual"])
            for k in ("one", "two"):
                total = sum(row[f"{name}_hidden_{k}"] for name in names)
                adjusted = row["old_residual"] + sum(row[f"{name}_{k}_adjustment_Jkg"] for name in names)
                row[f"{k}_residual"] = adjusted
                row[f"{k}_abs_residual"] = abs(adjusted)
                row[f"{k}_abs_change"] = abs(adjusted)-row["old_abs_residual"]
                row[f"required_hidden_{k}_Nmkg"] = abs(adjusted)/total
            row["two_vs_one_abs_change"] = row["two_abs_residual"]-row["one_abs_residual"]
            rows.append(row)
    report("q32", pd.DataFrame(rows).set_index(ID), poi,
           ("shoulder_lever_reduction", "glove_shoulder_lever_reduction"), ("old_residual", SPEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("all", "hand", "ground", "moment"), nargs="?", default="all")
    section = parser.parse_args().section
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", v.MASS), on=ID, validate="one_to_one").set_index(ID)
    OUT.mkdir(exist_ok=True)
    for name, analysis in (("hand", hand_links), ("ground", ground), ("moment", moment_projection)):
        if section in ("all", name):
            analysis(poi)


if __name__ == "__main__":
    main()

