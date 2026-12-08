"""Batch AD: five gap-map checks from pelvis deceleration to release."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import analyze_pitching_batch_ac as ac
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, TRANSFER, groups, load

OUT = PY / "pitching_batch_ad_outputs"
ab, aa, z, arm, alignment = ac.ab, ac.aa, ac.z, ac.arm, ac.alignment
AXES = ("home", "side", "vertical")
RIGID = ("rigid_flex", "rigid_side", "rigid_axial")


def extract(poi, base, eligible):
    energy = groups("energy_flow", *TRANSFER)
    forces = groups("forces_moments", *ab.FORCE)
    rotation = groups("joint_velos", "torso_velo_z")
    markers = groups("landmarks", FP, MER, BR,
                     *arm.xyz(*aa.THORAX, *arm.ARM, "lead_hip", "rear_hip"))
    calibration = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = calibration.loc[calibration.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == calibration.loc[calibration.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    raw_pitches = arm.load_input_table().set_index(ID, verify_integrity=True)
    prepared, events, hand_rows, motion_rows = {}, {}, {}, {}
    for key, g in markers.items():
        t = g.time.to_numpy()
        fp, mer, br = [z.w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        cut, mid = (fp+mer)//2, (mer+br)//2
        lo = (fp+cut)//2
        np.testing.assert_allclose(t[cut], base.at[key, "cut_s"], atol=1e-10, rtol=0)
        signal = g.copy()
        for source, columns in ((energy[key], TRANSFER), (forces[key], ab.FORCE)):
            np.testing.assert_array_equal(t, source.time)
            signal[list(columns)] = source[list(columns)].to_numpy()
        prepared[key] = alignment.prepare(signal)
        events[key] = (t[cut], t[mer])

        prox, dist, _ = (arm.point(g, name) for name in aa.THORAX)
        center = (prox+dist)/2
        basis = aa.x.thorax_frame(g)
        omega = arm.angular_velocity(basis)[cut]
        components = basis[cut] * (basis[cut].T @ omega)
        offset = arm.point(g, "shoulder_jc")[cut] - center[cut]
        rigid = np.cross(components.T, offset)[:, 0]
        np.testing.assert_allclose(rigid.sum(), np.cross(omega, offset)[0], atol=1e-10)
        row = dict(zip(RIGID, rigid))

        pelvis = (g.lead_hip_x.to_numpy()+g.rear_hip_x.to_numpy())/2
        knee = fp + (lo-fp)//2
        # Keep the middle pair disjoint from the final three-sample AC slope.
        if fp+1 < knee <= lo-3 and lo+3 < cut:
            entry = ac.slope(t[fp-3:fp], pelvis[fp-3:fp])
            mid_speed = ac.slope(t[knee-2:knee], pelvis[knee-2:knee])
            last_speed = ac.slope(t[lo-3:lo], pelvis[lo-3:lo])
            thorax = center[:, 0]
            spin = rotation[key].torso_velo_z.to_numpy()
            np.testing.assert_array_equal(t, rotation[key].time)
            row.update(entry=entry, early_slow=entry-mid_speed, late_slow=mid_speed-last_speed,
                       early_ms=1000*(t[knee-1]-t[fp]), ground_ms=1000*(t[lo-1]-t[fp]),
                       thorax_x=ac.slope(t[lo:cut], thorax[lo:cut]),
                       thorax_spin_gain=spin[cut-1]-spin[lo])
        motion_rows[key] = row

        if key not in eligible or mid-mer < 4 or br-mid < 4:
            continue
        clock, raw = arm.raw(raw_pitches.at[key, "c3d_path"])
        fin = poi.at[key, "p_throws"]+"FIN"
        aligned, _ = arm.aligned(t, clock+shift*arm.DT, {fin: raw[fin]})
        row = {}
        for name, p in (("wrist", g.wrist_jc_x.to_numpy()), ("fin", aligned[fin][:, 0])):
            start, early, late, end = ac.local_gains(t, p, mer, mid, br, 2)
            series = np.diff(p[mer+1:br+1])/np.diff(t[mer+1:br+1])
            assert np.isfinite(series).all()
            peak = int(series.argmax())
            peak_t = (t[mer+1+peak]+t[mer+2+peak])/2
            row.update({f"{name}_{label}": value for label, value in
                        zip(("start", "early", "peak", "peak_ms", "peak_phase", "loss", "br"),
                            (start, early, series[peak], 1000*(peak_t-t[mer]),
                             (peak_t-t[mer])/(t[br]-t[mer]), series[peak]-end, end))})
        hand_rows[key] = row
    return (pd.DataFrame.from_dict(hand_rows, orient="index").rename_axis(ID),
            pd.DataFrame.from_dict(motion_rows, orient="index").rename_axis(ID), prepared, events)


def force_products(poi, prepared, events):
    rows = {}
    for _, roster in poi.groupby("session"):
        for key in roster.index:
            p = prepared[key]
            q = alignment.fit_offset([prepared[other] for other in roster.index if other != key])
            force = np.einsum("nij,jk,nk->ni", p["B"],
                              Rotation.from_rotvec(q).as_matrix() @ alignment.M0, p["F"])
            t = p["t"]
            cut, mer = events[key]
            ii = np.flatnonzero((t >= cut-1e-9) & (t <= mer+1e-9))
            first, last = ii[0], ii[-1]
            np.testing.assert_allclose(t[[first, last]], [cut, mer], atol=1e-9, rtol=0)
            sl = slice((first+last)//2+1, last+1)
            product = force[sl]*p["V"][sl]
            scale = np.sum(np.linalg.norm(force[sl], axis=1)*np.linalg.norm(p["V"][sl], axis=1))
            terms = product.sum(axis=0)/scale
            np.testing.assert_allclose(terms.sum(), product.sum()/scale, atol=1e-12)
            row = {f"align_{label}": value for label, value in zip(AXES, terms)}
            row.update({f"power_{label}": value for label, value in
                        zip(AXES, product.mean(axis=0)/poi.at[key, aa.x.v.MASS])})
            row["official_align"] = p["J"][sl].sum()/scale
            row["recon_align"] = terms.sum()
            rows[key] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(ID)


def main():
    OUT.mkdir(exist_ok=True)
    z.OUT = OUT
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", aa.x.v.MASS), on=ID, validate="one_to_one").set_index(ID, verify_integrity=True)
    base = z.read(ab.OUT, "q45", (*ab.PRE, "post_ms", "cut_s", "signed_jfp"))
    eligible = z.read(ab.OUT, "q49_fin_x_carry", ("fin_x_first",)).index
    hands, motion, prepared, events = extract(poi, base, eligible)
    assert len(base) == len(motion) == len(poi) == 411 and len(hands) == len(eligible) == 410
    prior = z.read(ac.OUT, "q50_wrist", ("power", "late_ms", "wrist_main_start", "wrist_main_early"))
    start = prior[["power", "late_ms"]].join(base[["post_ms"]]).join(hands)
    for name in ("wrist", "fin"):
        old = z.read(ac.OUT, f"q50_{name}", (f"{name}_main_start", f"{name}_main_early"))
        for part in ("start", "early"):
            np.testing.assert_allclose(start[f"{name}_{part}"], old.loc[start.index, f"{name}_main_{part}"],
                                       atol=1e-10, rtol=0)
        cols = [f"{name}_{p}" for p in ("start", "early", "peak", "peak_ms", "peak_phase", "loss", "br")]
        initial, early, peak, peak_ms, phase, loss, release = cols
        z.report(f"q56_{name}", start[["power", "late_ms", "post_ms", initial]], poi,
                 [("power", initial), (initial, SPEED)], ("late_ms", "post_ms"))
        z.report(f"q58_{name}", start[["late_ms", "post_ms", *cols]], poi,
                 z.pairs((early,), (peak, peak_ms, phase, loss, release, SPEED)) +
                 z.pairs((peak, peak_ms, loss), (SPEED,)), ("late_ms", "post_ms", initial))
    products = force_products(poi, prepared, events)
    old = z.read(ac.OUT, "q51_late", ("recon_cos_late", "official_cos_late"))
    np.testing.assert_allclose(products[["recon_align", "official_align"]],
                               old.loc[products.index, ["recon_cos_late", "official_cos_late"]], atol=1e-10)
    controls = ("axial", "shoulder_x", "mer_ms")
    z.report("q57", base[["flexion", *controls]].join(products), poi,
             z.pairs(("flexion",), products.columns), controls)

    glove = z.read(ac.OUT, "q53_rigid_at_cut_x", ("glove_force", "glove_rotation", "flex_at_cut",
                                                 "rigid_at_cut_x", "power", "late_ms"))
    glove = glove.join(motion[list(RIGID)])
    np.testing.assert_allclose(glove[list(RIGID)].sum(axis=1), glove.rigid_at_cut_x, atol=1e-10)
    controls = ("glove_force", "glove_rotation", "flex_at_cut", "late_ms")
    z.report("q59_components", glove, poi, z.pairs(RIGID, ("power", SPEED)), controls)
    for term in RIGID:
        z.report(f"q59_{term}", glove.drop(columns="rigid_at_cut_x"), poi,
                 [(term, "power"), (term, SPEED)], (*controls, *(r for r in RIGID if r != term)))

    old = z.read(ac.OUT, "q54_slowing", ("pelvis_entry", "pelvis_slowing", "post_pelvis_end_ms"))
    ground = motion.drop(columns=list(RIGID)).dropna().join(base[["mer_ms"]])
    np.testing.assert_allclose(ground[["entry", "ground_ms"]],
                               old.loc[ground.index, ["pelvis_entry", "post_pelvis_end_ms"]], atol=1e-10)
    np.testing.assert_allclose(ground.early_slow+ground.late_slow,
                               old.loc[ground.index, "pelvis_slowing"], atol=1e-10)
    controls = ("entry", "early_ms", "ground_ms", "mer_ms")
    for part, other in (("early_slow", "late_slow"), ("late_slow", "early_slow")):
        z.report(f"q60_{part}", ground, poi, z.pairs((part,), ("thorax_x", "thorax_spin_gain", SPEED)),
                 (*controls, other))
    z.report("q60_thorax", ground, poi, z.pairs(("thorax_x", "thorax_spin_gain"), (SPEED,)), controls)


if __name__ == "__main__":
    main()
