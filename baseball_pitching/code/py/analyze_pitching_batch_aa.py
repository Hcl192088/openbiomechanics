"""Test five nonoverlapping links from braking to release."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_z as z
from analyze_pitching_batch_t import BR, FP, GLOVE, ID, MER, PY, SPEED, TRANSFER, groups, load, positive, window

arm, x, y = z.arm, z.x, z.y
OUT = PY / "pitching_batch_aa_outputs"
ROTATION = ("pelvis_velo_z", "torso_velo_z")
THORAX = ("thorax_prox", "thorax_dist", "thorax_ap")
PRE = ("axial", "flexion", "shoulder_x")
PARTS = ("stp", "jfp")


def gated_parts(time, power):
    """Allocate work over exactly the intervals with positive total power."""
    net = power.sum(axis=1)
    crossing = np.flatnonzero(net[:-1] * net[1:] < 0)
    zeros = time[crossing] - net[crossing] * np.diff(time)[crossing] / np.diff(net)[crossing]
    grid = np.sort(np.r_[time, zeros])
    samples = np.column_stack([np.interp(grid, time, component) for component in power.T])
    active = np.interp((grid[1:] + grid[:-1]) / 2, time, net) > 0
    work = ((samples[:-1] + samples[1:]) / 2 * (np.diff(grid) * active)[:, None]).sum(axis=0)
    np.testing.assert_allclose(work.sum(), positive(time, net), atol=1e-9)
    return work


def velocity(point):
    raw = arm.gradient(point)
    return (raw[:-2] + raw[1:-1] + raw[2:]) / 3


def extract(poi, hand):
    kin = groups("joint_velos", FP, "torso_velo_x", *ROTATION)
    energy = groups("energy_flow", *TRANSFER, GLOVE)
    alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment.loc[alignment.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    raw_pitches = arm.load_input_table().set_index(ID, verify_integrity=True)
    fin_eligible = pd.read_csv(arm.OUT / "S3_per_pitch.csv", dtype={ID: str})[ID]
    assert set(fin_eligible) <= set(raw_pitches.index)
    set_fin = set(fin_eligible)
    glove_eligible = y.load_glove().index
    base, endpoints, gloves = [], [], []
    for key, g in groups("landmarks", FP, MER, BR, *arm.xyz(*THORAX, *arm.ARM)).items():
        t = g.time.to_numpy()
        fp, mer, br = [z.w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        cut, mid = (fp + mer) // 2, (mer + br) // 2
        assert fp < cut - 1 < cut < mer - 2 < mer < mid < br
        k, e = kin[key], energy[key]
        np.testing.assert_array_equal(t, k.time)
        shoulder, elbow, wrist, hand_point = (arm.point(g, p) for p in arm.ARM)
        hv = velocity(hand_point)
        axis = arm.unit(hv[br - 1])
        hand_gain = (hv[mid - 1] - hv[mer - 1]) @ axis
        np.testing.assert_allclose(hv[mer - 1] @ axis, hand.at[key, "mer_projection"], atol=1e-10)
        ts, pw = window(e, t[cut], t[mer], TRANSFER)
        mass = poi.at[key, x.v.MASS]
        work = gated_parts(ts, pw) / mass
        np.testing.assert_allclose(work.sum(), hand.at[key, "late_transfer"], atol=1e-10)
        lo = (fp + cut) // 2
        # Central-difference support for the last shoulder sample ends at the cut.
        sl = slice(lo, cut)
        row = {ID: key, "axial": k.torso_velo_z.iloc[sl].mean(),
               "flexion": k.torso_velo_x.iloc[sl].mean(),
               "shoulder_x": arm.gradient(shoulder)[sl, 0].mean(),
               "cut_s": t[cut], "first_hand": hand_gain}
        row.update(zip(PARTS, work))
        base.append(row)

        forearm = velocity(wrist - elbow)
        fore_gain = forearm[mid - 1] - forearm[mer - 1]
        if key in glove_eligible:
            center = (arm.point(g, THORAX[0]) + arm.point(g, THORAX[1])) / 2
            rigid = np.cross(arm.angular_velocity(x.thorax_frame(g)), shoulder - center)
            tg, pg = window(e, t[fp], t[cut], [GLOVE])
            gloves.append({ID: key, "glove_Jkg": np.trapezoid(pg[:, 0], tg) / mass,
                           "early_ms": 1000 * (t[cut] - t[fp]),
                           "rigid_x": rigid[cut + 1:mer].mean(axis=0)[0],
                           "rigid_at_cut_x": rigid[cut, 0]})
        if key in set_fin:
            clock, raw = arm.raw(raw_pitches.at[key, "c3d_path"])
            markers, _ = arm.aligned(t, clock + shift * arm.DT, raw)
            points = {"hand": hand_point, "wrist": wrist, "fin": markers[poi.at[key, "p_throws"] + "FIN"]}
            results = {ID: key}
            for name, point in points.items():
                local = point[mer - 2:mid + 3]
                assert np.isfinite(local).all(), (key, name)
                v = velocity(local)
                gain = v[-2] - v[1]
                link = velocity(local - wrist[mer - 2:mid + 3])
                link_gain = link[-2] - link[1]
                proximal = velocity(elbow)[mid - 1] - velocity(elbow)[mer - 1]
                np.testing.assert_allclose(gain, proximal + fore_gain + link_gain, atol=1e-10)
                for tag, u in (("br", axis), ("x", np.array([1., 0., 0.]))):
                    results.update({f"{name}_{tag}": gain @ u, f"{name}_link_{tag}": link_gain @ u})
            results["forearm_br"] = fore_gain @ axis
            results["forearm_x"] = fore_gain[0]
            results["fin_minus_hand_br"] = results["fin_br"] - results["hand_br"]
            np.testing.assert_allclose(results["hand_br"], hand_gain, atol=1e-10)
            endpoints.append(results)
    return tuple(pd.DataFrame(rows).set_index(ID) for rows in (base, endpoints, gloves)), kin


def ground(poi, data, kin):
    for pct, source in ((2, "q30"), (5, "q30_threshold")):
        onset, brake = f"onset_{pct}_ms", f"brake_{pct}"
        g = data.join(z.read(y.OUT, source, (onset, brake)), how="inner")
        fit = []
        for key, row in g.iterrows():
            k = kin[key]
            end = k[FP].iloc[0] + row[onset] / 1000 + .020
            cut = row.cut_s
            if end >= cut:
                continue
            _, speeds = window(k, end, cut, ROTATION)
            fit.append({ID: key, "gap_ms": 1000 * (cut - end),
                        "pelvis_start": speeds[0, 0], "torso_start": speeds[0, 1],
                        "pelvis_gain": speeds[-1, 0] - speeds[0, 0],
                        "torso_gain": speeds[-1, 1] - speeds[0, 1]})
        model = g.join(pd.DataFrame(fit).set_index(ID), how="inner")
        z.report(f"q42_{pct}", model, poi, z.pairs((brake,), ("pelvis_gain", "torso_gain", SPEED)),
                 (*z.DURATION, onset, "gap_ms", "pelvis_start", "torso_start"))


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", x.v.MASS), on=ID, validate="one_to_one").set_index(ID)
    hand = z.read(y.OUT, "q28", (*z.DURATION, "early_transfer", "late_transfer", "mer_projection"))
    OUT.mkdir(exist_ok=True)
    z.OUT = OUT
    (base, endpoints, gloves), kin = extract(poi, hand)
    data = base.join(hand, how="inner", validate="one_to_one")
    assert len(data) == len(poi) == len(hand)
    for name in PRE:
        z.report(f"q39_{name}", data, poi, z.pairs((name,), ("late_transfer", SPEED)),
                 ("mer_ms", *(other for other in PRE if other != name)))
    controls = (*z.DURATION, "early_transfer", "mer_projection")
    for name in PARTS:
        z.report(f"q40_{name}", data, poi, z.pairs((name,), ("first_hand", SPEED)),
                 (*controls, *(other for other in PARTS if other != name)))
    comparable = hand.join(endpoints, how="inner")
    for axis in ("br", "x"):
        targets = tuple(f"{n}_{axis}" for n in ("hand", "wrist", "fin", "forearm", "hand_link", "fin_link"))
        if axis == "br":
            targets += ("fin_minus_hand_br",)
        z.report(f"q41_{axis}", comparable, poi, z.pairs(("late_transfer",), targets), controls)
    for name in PARTS:
        other = next(part for part in PARTS if part != name)
        z.report(f"q44_{name}", data, poi, z.pairs(("flexion",), (name,)),
                 ("mer_ms", "axial", "shoulder_x", other))
    ground(poi, data, kin)
    glove = data.join(gloves, how="inner")
    z.report("q43", glove, poi, z.pairs(("glove_Jkg",), ("rigid_x", "late_transfer", SPEED)), z.DURATION)
    z.report("q43_conditional", glove, poi, z.pairs(("glove_Jkg",), ("rigid_x", "late_transfer", SPEED)),
             (*z.DURATION, "rigid_at_cut_x"))


if __name__ == "__main__":
    main()
