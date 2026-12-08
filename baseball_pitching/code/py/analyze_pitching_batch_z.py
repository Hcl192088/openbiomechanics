"""Test five links from lead-foot braking to release, then connect ground to shoulder."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_w2 as w
import analyze_pitching_batch_x as x
import analyze_pitching_batch_y as y
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load, groups

OUT = PY / "pitching_batch_z_outputs"
DURATION = ("mer_ms", "post_ms")
LINKS = ("shoulder", "upper", "forearm", "hand_link")


def read(folder, name, columns):
    return pd.read_csv(folder / f"{name}_pitches.csv", usecols=[ID, *columns],
                       dtype={ID: str}).set_index(ID, verify_integrity=True)


def report(name, data, poi, pairs, controls=()):
    assert data.index.is_unique and np.isfinite(data.to_numpy()).all(), name
    x.OUT = OUT
    x.report(name, data.reset_index().to_dict("records"), poi, pairs, controls)


def pairs(inputs, targets):
    return [(a, b) for a in inputs for b in targets]


def hand_geometry(baseline):
    thorax = ("thorax_prox", "thorax_dist", "thorax_ap")
    rows = []
    for key, g in groups("landmarks", FP, MER, BR, *arm.xyz(*thorax, *arm.ARM)).items():
        if key not in baseline.index:
            continue
        t = g.time.to_numpy()
        m, b = [w.prior.event_index(t, g[event].iloc[0]) for event in (MER, BR)]
        mid = (m+b)//2
        s, e, wrist, h = [arm.point(g, name) for name in arm.ARM]
        center = (arm.point(g, thorax[0])+arm.point(g, thorax[1]))/2
        basis = x.thorax_frame(g)
        rigid = np.cross(arm.angular_velocity(basis), s-center)
        local = np.einsum("nji,nj->ni", basis, s-center)
        relative = np.einsum("nij,nj->ni", basis, arm.gradient(local))
        cv = arm.gradient(center)
        residual = arm.gradient(s)-cv-rigid-relative

        def smooth(v):
            return (v[:-2]+v[1:-1]+v[2:])/3

        hv = smooth(arm.gradient(h))
        direction = arm.unit(hv[b-1])
        np.testing.assert_allclose(hv[[m-1, b-1]] @ direction,
                                   baseline.loc[key, ["mer_projection", "br_speed"]])
        row = {ID: key, "first_ms": 1000*(t[mid]-t[m])}
        for name, v in (("rigid", rigid), ("relative", relative), ("center", cv),
                        ("numerical", residual)):
            row[f"mer_{name}"] = smooth(v)[m-1] @ direction
        np.testing.assert_allclose(sum(row[f"mer_{n}"] for n in
                                      ("rigid", "relative", "center", "numerical")),
                                   smooth(arm.gradient(s))[m-1] @ direction, atol=1e-10)
        velocities = {n: smooth(arm.gradient(p)) for n, p in
                      zip(LINKS, (s, e-s, wrist-e, h-wrist))}
        for label, lo, hi in (("first", m, mid), ("last", mid, b)):
            for n, v in velocities.items():
                row[f"{label}_{n}"] = (v[hi-1]-v[lo-1]) @ direction
            row[f"{label}_hand"] = (hv[hi-1]-hv[lo-1]) @ direction
            row[f"{label}_forward"] = hv[hi-1, 0]-hv[lo-1, 0]
            np.testing.assert_allclose(sum(row[f"{label}_{n}"] for n in LINKS),
                                       row[f"{label}_hand"], atol=1e-10)
        np.testing.assert_allclose(row["first_hand"]+row["last_hand"],
                                   baseline.at[key, "post_projection_gain"], atol=1e-10)
        rows.append(row)
    return pd.DataFrame(rows).set_index(ID)


def ground(poi):
    data = {}
    for pct, source in ((2, "q30"), (5, "q30_threshold")):
        onset, brake = f"onset_{pct}_ms", f"brake_{pct}"
        targets = tuple(f"{n}_peak_fp_{pct}_ms" for n in ("pelvis", "torso"))
        controls = ("release_ms", *(f"{n}_onset_velo_{pct}" for n in ("pelvis", "torso")))
        g = read(y.OUT, source, (onset, brake, *targets, *controls))
        suffix = "" if pct == 2 else "_threshold"
        report(f"q35{suffix}_onset", g, poi, pairs((onset,), targets), (*controls, brake))
        report(f"q35{suffix}_impulse", g, poi, pairs((brake,), (*targets, SPEED)),
               (*controls, onset))
        data[pct] = g
    return data[2]


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED).set_index(ID, verify_integrity=True)
    OUT.mkdir(exist_ok=True)
    hand = read(y.OUT, "q28", (*DURATION, "mer_projection", "post_projection_gain",
                             "early_transfer", "late_transfer", "br_speed"))
    report("q33", hand, poi, pairs(("late_transfer",), ("post_projection_gain", SPEED)),
           (*DURATION, "early_transfer", "mer_projection"))
    geometry = hand_geometry(hand)
    h = hand.join(geometry, how="inner")
    np.testing.assert_equal(len(h), len(hand))
    for component, other in (("rigid", "relative"), ("relative", "rigid")):
        report(f"q34_{component}", h, poi,
               pairs((f"mer_{component}",), ("mer_projection", "post_projection_gain", SPEED)),
               (*DURATION, "mer_center", f"mer_{other}"))
        report(f"q34_{component}_carry", h, poi,
               pairs((f"mer_{component}",), ("post_projection_gain", SPEED)),
               (*DURATION, "mer_center", f"mer_{other}", "mer_projection"))
    g = ground(poi)

    glove = read(x.T_OUT, "glove", ("pre_Wkg", "peak_ms")).rename(
        columns={"pre_Wkg": "glove_pre_Wkg", "peak_ms": "glove_window_end_ms"})
    joint = hand.join(glove, how="inner")
    joint["late_start_ms"] = (
        np.rint(joint.mer_ms / (arm.DT*1000)).astype(int) // 2 * arm.DT*1000)
    joint["gap_ms"] = joint.late_start_ms-joint.glove_window_end_ms
    # Require one marker frame between windows, allowing for exported time rounding.
    clean = joint.loc[joint.gap_ms > arm.DT*500]
    print(f"q36 disjoint windows {len(clean)}/{len(joint)}; median gap {joint.gap_ms.median():.2f} ms")
    for label, sample in (("q36", joint), ("q36_disjoint", clean)):
        report(label, sample, poi, pairs(("glove_pre_Wkg",), ("late_transfer",)), DURATION)
        report(label+"_glove", sample, poi, pairs(("glove_pre_Wkg",), (SPEED,)),
               (*DURATION, "late_transfer"))
        report(label+"_shoulder", sample, poi, pairs(("late_transfer",), (SPEED,)),
               (*DURATION, "glove_pre_Wkg"))

    targets = tuple(f"{label}_{n}" for label in ("first", "last")
                    for n in (*LINKS, "hand", "forward"))
    h["hand_halves_difference"] = h.first_hand-h.last_hand
    h["first_forearm_minus_hand_link"] = h.first_forearm-h.first_hand_link
    h["last_forearm_minus_hand_link"] = h.last_forearm-h.last_hand_link
    report("q37", h, poi, pairs(("late_transfer",), (*targets, "hand_halves_difference",
           "first_forearm_minus_hand_link", "last_forearm_minus_hand_link")),
           (*DURATION, "early_transfer", "mer_projection"))

    chain = hand.join(g.drop(columns="release_ms"), how="inner")
    controls = (*DURATION, "onset_2_ms", "pelvis_onset_velo_2", "torso_onset_velo_2")
    report("q38", chain, poi,
           pairs(("brake_2",), ("late_transfer", "mer_projection", SPEED)), controls)
    report("q38_torso", chain, poi,
           pairs(("torso_peak_fp_2_ms",), ("late_transfer", "mer_projection", SPEED)),
           (*controls, "brake_2"))


if __name__ == "__main__":
    main()

