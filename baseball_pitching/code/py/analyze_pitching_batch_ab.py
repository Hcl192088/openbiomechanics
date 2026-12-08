"""Batch AB: five prespecified checks from the AA gap map."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_aa as aa
import analyze_pitching_batch_z as z
from analyze_pitching_batch_q import bootstrap
from analyze_pitching_batch_t import BR, FP, GLOVE, ID, MER, PY, SPEED, TRANSFER, groups, load, window

OUT = PY / "pitching_batch_ab_outputs"
FLEX = "torso_velo_x"
GLOVE_JFP = "glove_shoulder_energy_transfer_jfp"
FORCE = aa.arm.xyz("shoulder_thorax_force")
PRE = ("flexion", "axial", "shoulder_x", "mer_ms")
CHAIN = ("flexion", "signed_jfp", "first_hand")


def extract(base, poi, glove, eligible):
    kin = groups("joint_velos", FP, FLEX)
    forces = groups("forces_moments", *FORCE)
    energy = groups("energy_flow", *TRANSFER, GLOVE, GLOVE_JFP)
    angles = groups("joint_angles", "pelvis_angle_x", "torso_angle_x", "pelvis_angle_z", "torso_angle_z")
    arm = aa.arm
    alignment = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment.loc[alignment.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == alignment.loc[alignment.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    raw_pitches = arm.load_input_table().set_index(ID, verify_integrity=True)
    rows, gloves, endpoints = [], [], []
    for key, g in groups("landmarks", FP, MER, BR, *arm.xyz(*arm.ARM)).items():
        t = g.time.to_numpy()
        fp, mer, br = [z.w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        cut, mid = (fp + mer) // 2, (mer + br) // 2
        assert t[cut] == base.at[key, "cut_s"] or abs(t[cut] - base.at[key, "cut_s"]) < 1e-10
        e, f, k = energy[key], forces[key], kin[key]
        for signal in (e, f, k, angles[key]):
            np.testing.assert_array_equal(t, signal.time)
        mass = poi.at[key, aa.x.v.MASS]
        shoulder, _, wrist, hand = (arm.point(g, p) for p in arm.ARM)
        axis = arm.unit(aa.velocity(hand)[br - 1])
        sl = slice(cut, mer + 1)
        p = e[TRANSFER[1]].to_numpy()[sl]
        force = np.linalg.norm(f[list(FORCE)].to_numpy()[sl], axis=1) / mass
        speed = np.linalg.norm(np.gradient(shoulder, t, axis=0)[sl], axis=1)
        ts = t[sl]
        scale = np.trapezoid(force * speed, ts)
        work = np.trapezoid(p, ts) / mass
        rows.append({ID: key, "signed_jfp": work, "force_Nkg": np.trapezoid(force, ts) / (ts[-1]-ts[0]),
                     "shoulder_speed": np.trapezoid(speed, ts) / (ts[-1]-ts[0]),
                     "power_scale": scale, "signed_alignment": work / scale})
        if key in glove.index:
            # The exported transfer is positive toward the arm, hence the opposite on thorax.
            tg, pg = window(e, t[fp], t[cut], (GLOVE, GLOVE_JFP))
            net, arm_jfp = np.trapezoid(pg, tg, axis=0) / mass
            np.testing.assert_allclose(net, glove.at[key, "glove_Jkg"], atol=1e-10)
            gloves.append({ID: key, "glove_force": -arm_jfp, "glove_rotation": net + arm_jfp,
                           "flex_at_cut": k[FLEX].iloc[cut],
                           "late_flexion": k[FLEX].iloc[cut+1:mer].mean()})
        if key in eligible.index:
            clock, raw = arm.raw(raw_pitches.at[key, "c3d_path"])
            name = poi.at[key, "p_throws"] + "FIN"
            markers, _ = arm.aligned(t, clock + shift * arm.DT, {name: raw[name]})
            row = {ID: key}
            for label, point in (("wrist", wrist), ("fin", markers[name])):
                local = point[mer-2:br+3]
                assert np.isfinite(local).all()
                v = aa.velocity(local)[np.array([mer, mid, br]) - mer + 1]
                for tag, u in (("br", axis), ("x", np.array([1., 0., 0.]))):
                    a, b, c = v @ u
                    np.testing.assert_allclose(b-a, eligible.at[key, f"{label}_{tag}"], atol=1e-10)
                    row.update({f"{label}_{tag}_mer": a, f"{label}_{tag}_first": b-a,
                                f"{label}_{tag}_last": c-b, f"{label}_{tag}_release": c})
            endpoints.append(row)
    return tuple(pd.DataFrame(v).set_index(ID) for v in (rows, gloves, endpoints)), kin, angles


def joint(data, poi):
    cols = [*z.DURATION, *CHAIN, SPEED]
    frame = data[cols[:-1]].join(poi[[SPEED, "session"]], validate="one_to_one")

    def betas(values):
        std = (values - values.mean(axis=0)) / values.std(axis=0)
        beta = np.linalg.lstsq(std[:, :-1], std[:, -1], rcond=None)[0]
        return dict(zip(cols[:-1], beta))

    stats = bootstrap(frame, cols, betas)
    cv = []
    for level in ("between", "within"):
        values = frame.groupby("session")[cols].mean() if level == "between" else (
            frame[cols] - frame.groupby("session")[cols].transform("mean"))
        sessions = values.index.to_numpy() if level == "between" else frame.session.to_numpy()
        models = dict(duration=z.DURATION, flexion=(*z.DURATION, CHAIN[0]),
                      plus_jfp=(*z.DURATION, *CHAIN[:2]), full=tuple(cols[:-1]))
        models.update({f"drop_{v}": tuple(c for c in cols[:-1] if c != v) for v in CHAIN})
        predictions = pd.DataFrame({"session": sessions, SPEED: values[SPEED].to_numpy()})
        folds = np.array_split(np.random.default_rng(0).permutation(np.unique(sessions)), 5)
        for name, variables in models.items():
            x = np.column_stack([np.ones(len(values)), values[list(variables)].to_numpy()])
            y = predictions[SPEED].to_numpy()
            fitted = np.empty(len(values))
            for fold in folds:
                test = np.isin(sessions, fold)
                fitted[test] = x[test] @ np.linalg.lstsq(x[~test], y[~test], rcond=None)[0]
            predictions[name] = fitted

        def score(array):
            y = array[:, 0]
            denominator = np.sum((y - y.mean()) ** 2)
            scores = {name: 1 - np.sum((y - fitted) ** 2) / denominator
                      for name, fitted in zip(models, array[:, 1:].T)}
            for name in CHAIN:
                scores[f"gain_{name}"] = scores["full"] - scores[f"drop_{name}"]
            scores["gain_full"] = scores["full"] - scores["duration"]
            return scores

        blocks = [g[[SPEED, *models]].to_numpy() for _, g in predictions.groupby("session")]
        draws = np.random.default_rng(0).integers(len(blocks), size=(2000, len(blocks)))
        point = score(np.concatenate(blocks))
        lo, hi = np.quantile([list(score(np.concatenate([blocks[i] for i in d])).values())
                              for d in draws], [.025, .975], axis=0)
        intervals = pd.DataFrame(dict(level=level, metric=list(point), estimate=list(point.values()),
                                      lo=lo, hi=hi, pitches=len(frame), pitchers=len(blocks)))
        cv.append(intervals)
        x = values[cols[:-1]].to_numpy()
        vif = np.diag(np.linalg.inv(np.corrcoef(x, rowvar=False)))
        for name, score_vif in zip(cols[:-1], vif):
            stats.loc[(stats.level == level) & (stats.metric == name), "vif"] = score_vif
    stats.to_csv(OUT / "q46_coefficients.csv", index=False)
    pd.concat(cv, ignore_index=True).to_csv(OUT / "q46_cv.csv", index=False)
    frame.to_csv(OUT / "q46_pitches.csv")


def ground(data, poi, kin, angles):
    pose = ("pelvis_angle_x", "torso_angle_x", "pelvis_angle_z", "torso_angle_z")
    for pct in (2, 5):
        onset, brake = f"onset_{pct}_ms", f"brake_{pct}"
        g = z.read(aa.OUT, f"q42_{pct}", (onset, brake)).join(data[[*PRE, "cut_s"]])
        rows = []
        for key, row in g.iterrows():
            k, a = kin[key], angles[key]
            t0 = k[FP].iloc[0] + row[onset] / 1000
            before = t0 - .006
            start = k.time.iloc[(k.time.searchsorted(row.cut_s - 1e-9) +
                                 z.w.prior.event_index(k.time.to_numpy(), k[FP].iloc[0])) // 2]
            if t0 + .020 >= start:
                continue
            assert a.time.iloc[0] <= before
            rows.append({ID: key, **{c: np.interp(before, a.time, a[c]) for c in pose},
                         "flex_before": np.interp(before, k.time, k[FLEX])})
        m = g.join(pd.DataFrame(rows).set_index(ID), how="inner")
        z.report(f"q47_{pct}_basic", m, poi, z.pairs((brake,), ("flexion", SPEED)), (onset, "mer_ms"))
        z.report(f"q47_{pct}_pose", m, poi, z.pairs((brake,), ("flexion", SPEED)),
                 (onset, "mer_ms", *pose, "flex_before"))


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").merge(
        load("metadata.csv", aa.x.v.MASS), on=ID, validate="one_to_one").set_index(ID)
    base = z.read(aa.OUT, "q40_jfp", (*PRE, "post_ms", "cut_s", "first_hand", "jfp", "mer_projection"))
    glove = z.read(aa.OUT, "q43", ("glove_Jkg", "rigid_x", "rigid_at_cut_x"))
    eligible = z.read(aa.OUT, "q41_br", tuple(f"{p}_{a}" for p in ("wrist", "fin") for a in ("br", "x")))
    z.OUT = OUT
    OUT.mkdir(exist_ok=True)
    (work, glove_parts, endpoints), kin, angles = extract(base, poi, glove, eligible)
    assert set(base.index) == set(work.index) == set(poi.index)
    assert set(glove_parts.index) == set(glove.index)
    assert set(endpoints.index) == set(eligible.index)
    data = base.join(work)
    z.report("q45", data, poi, z.pairs(("flexion",), ("signed_jfp", "jfp", "force_Nkg", "shoulder_speed",
             "power_scale", "signed_alignment")), ("axial", "shoulder_x", "mer_ms"))
    joint(data, poi)
    ground(data, poi, kin, angles)
    g = glove.join(glove_parts).join(base[list(z.DURATION)])
    parts = ("glove_force", "glove_rotation")
    np.testing.assert_allclose(g[list(parts)].sum(axis=1), g.glove_Jkg, atol=1e-10)
    for part, other in (parts, parts[::-1]):
        for target, start in (("rigid_x", "rigid_at_cut_x"), ("late_flexion", "flex_at_cut")):
            for suffix, extra in (("basic", ()), ("start", (start,))):
                z.report(f"q48_{part}_{target}_{suffix}", g, poi, [(part, target)], (*z.DURATION, other, *extra))
    for label in ("wrist", "fin"):
        for tag in ("br", "x"):
            prefix = f"{label}_{tag}"
            mer, first, last, release = (f"{prefix}_{v}" for v in ("mer", "first", "last", "release"))
            g = base[list(z.DURATION)].join(endpoints[[mer, first, last, release]], how="inner")
            controls = (*z.DURATION, mer)
            z.report(f"q49_{prefix}_carry", g, poi, [(first, last), (first, release), (first, SPEED)], controls)
            for name, others in (("first", (mer, last)), ("last", (mer, first)), ("release", ())):
                z.report(f"q49_{prefix}_{name}", g, poi, [(f"{prefix}_{name}", SPEED)], (*z.DURATION, *others))


if __name__ == "__main__":
    main()
