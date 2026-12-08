"""Batch AC: time-separated checks from ground support to release."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import analyze_jfp_force_speed_alignment as alignment
import analyze_pitching_batch_aa as aa
import analyze_pitching_batch_ab as ab
import analyze_pitching_batch_z as z
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, TRANSFER, groups, load


OUT = PY / "pitching_batch_ac_outputs"
arm = aa.arm


def slope(t, p):
    centered = t - t.mean()
    return float(centered @ p / (centered @ centered))


def local_gains(t, p, mer, mid, br, width):
    windows = (slice(mer+1, mer+1+width), slice(mid+1-width, mid+1),
               slice(mid+1, mid+1+width), slice(br+1-width, br+1))
    start, first_end, last_start, end = (slope(t[w], p[w]) for w in windows)
    return start, first_end-start, end-last_start, end


def prepare(poi, base, eligible):
    energy = groups("energy_flow", *TRANSFER)
    forces = groups("forces_moments", *ab.FORCE)
    markers = groups("landmarks", FP, MER, BR,
                     *arm.xyz(*aa.THORAX, *arm.ARM, "lead_hip", "rear_hip"))
    alignment_table = pd.read_csv(arm.OUT / "0_alignment_summary.csv")
    shift = alignment_table.loc[alignment_table.position_rmse_mm.idxmin(), "shift_frames"]
    assert shift == alignment_table.loc[alignment_table.motion_rmse_mm_per_frame.idxmin(), "shift_frames"]
    raw_pitches = arm.load_input_table().set_index(ID, verify_integrity=True)
    extra_filter = butter(4, 20, fs=360, output="sos")
    kinematics, hands, prepared, events = {}, {}, {}, {}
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
        pelvis = (g.lead_hip_x.to_numpy() + g.rear_hip_x.to_numpy()) / 2
        pre = slice(fp-3, fp)
        post = slice(lo-3, lo)
        assert fp >= 3 and post.start >= fp and t[post.stop-1] < t[lo], key
        entry = slope(t[pre], pelvis[pre])
        kinematics[key] = dict(late_ms=1000*(t[mer]-t[cut]), pelvis_entry=entry,
                               pelvis_slowing=entry-slope(t[post], pelvis[post]),
                               post_pelvis_end_ms=1000*(t[lo-1]-t[fp]))
        # All four slope windows must have disjoint position samples.
        if key not in eligible or mid-mer < 4 or br-mid < 4:
            continue
        clock, raw = arm.raw(raw_pitches.at[key, "c3d_path"])
        fin_name = poi.at[key, "p_throws"] + "FIN"
        aligned, _ = arm.aligned(t, clock + shift*arm.DT, {fin_name: raw[fin_name]})
        row = {}
        for name, position in (("wrist", g.wrist_jc_x.to_numpy()), ("fin", aligned[fin_name][:, 0])):
            # Filter only the finite contiguous run covering MER..BR.
            finite = np.flatnonzero(~np.isfinite(position))
            start = max([0, *(finite[finite < mer]+1)])
            stop = min([len(t), *finite[finite >= mer]])
            assert stop > br, (key, name)
            smooth = position.copy()
            smooth[start:stop] = sosfiltfilt(extra_filter, position[start:stop])
            for tag, values in (("main", position), ("smooth", smooth)):
                result = local_gains(t, values, mer, mid, br, 2)
                row.update({f"{name}_{tag}_{label}": value for label, value in
                            zip(("start", "early", "late", "end"), result)})
        hands[key] = row
    assert set(kinematics) == set(poi.index) == set(base.index)
    return (pd.DataFrame.from_dict(kinematics, orient="index").rename_axis(ID),
            pd.DataFrame.from_dict(hands, orient="index").rename_axis(ID), prepared, events)


def directions(poi, prepared, events):
    rows = {}
    for _, roster in poi.groupby("session"):
        for key in roster.index:
            p = prepared[key]
            q = alignment.fit_offset([prepared[other] for other in roster.index if other != key])
            force = np.einsum("nij,jk,nk->ni", p["B"],
                              Rotation.from_rotvec(q).as_matrix() @ alignment.M0, p["F"])
            velocity = p["V"]
            t = p["t"]
            tf, tm = events[key]
            ii = np.flatnonzero((t >= tf-1e-9) & (t <= tm+1e-9))
            first, last = ii[0], ii[-1]
            np.testing.assert_allclose(t[[first, last]], [tf, tm], atol=1e-9, rtol=0)
            split = (first+last)//2
            scale = np.linalg.norm(force, axis=1)*np.linalg.norm(velocity, axis=1)
            reconstructed = np.einsum("ij,ij->i", force, velocity)
            row = {}
            for label, sl in (("early", slice(first, split+1)), ("late", slice(split+1, last+1))):
                row.update({f"force_home_{label}": arm.unit(force[sl])[:, 0].mean(),
                            f"velocity_home_{label}": arm.unit(velocity[sl])[:, 0].mean(),
                            f"recon_cos_{label}": reconstructed[sl].sum()/scale[sl].sum(),
                            f"official_cos_{label}": p["J"][sl].sum()/scale[sl].sum()})
            sl = slice(first, last+1)
            row["reconstruction_r"] = np.corrcoef(reconstructed[sl], p["J"][sl])[0, 1]
            rows[key] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(ID)


def shoulder_to_hand(data, hands, poi):
    for name in ("wrist", "fin"):
        start, early = (f"{name}_main_{part}" for part in ("start", "early"))
        variables = ["power", "late_ms", "post_ms"]
        sample = data[variables].join(hands[[start, early]], how="inner")
        z.report(f"q50_{name}", sample, poi, [("power", early), ("power", SPEED)],
                 ("late_ms", "post_ms", start))
        z.report(f"q50_{name}_duration", sample, poi, [("late_ms", early)],
                 ("power", "post_ms", start))
        for tag in ("main", "smooth"):
            start, early, late, end = (f"{name}_{tag}_{part}" for part in ("start", "early", "late", "end"))
            sample = data[list(z.DURATION)].join(hands[[start, early, late, end]], how="inner")
            z.report(f"q52_{name}_{tag}", sample, poi,
                     [(early, late), (early, end), (early, SPEED)], (*z.DURATION, start))


def upstream(data, poi):
    glove = z.read(ab.OUT, "q48_glove_force_late_flexion_start",
                   ("glove_force", "glove_rotation", "rigid_at_cut_x", "flex_at_cut"))
    glove = glove.join(data[["power", "signed_jfp", "late_ms"]])
    controls = ("late_ms",)
    terms = ("glove_force", "flex_at_cut", "rigid_at_cut_x", "glove_rotation")
    z.report("q53_basic", glove, poi, z.pairs(("glove_force",), ("signed_jfp", "power")),
             (*controls, "glove_rotation"))
    for term in terms[:3]:
        z.report(f"q53_{term}", glove, poi, z.pairs((term,), ("signed_jfp", "power")),
                 (*controls, *(other for other in terms if other != term)))
    ground = data[["pelvis_entry", "pelvis_slowing", "flexion", "mer_ms", "late_ms", "power",
                   "post_pelvis_end_ms"]]
    for pct in (2, 5):
        onset, impulse = f"onset_{pct}_ms", f"brake_{pct}"
        source = z.read(aa.OUT, f"q42_{pct}", (onset, impulse)).join(ground)
        # Require the brake window to finish before the final pelvis velocity window ends.
        subset = source.loc[source[onset]+20 < source.post_pelvis_end_ms]
        z.report(f"q54_{pct}_ground", subset, poi, [(impulse, "pelvis_slowing")],
                 (onset, "pelvis_entry", "mer_ms"))
    z.report("q54_kinematics", ground, poi, [("pelvis_slowing", "flexion"), ("pelvis_entry", "flexion")],
             ("mer_ms",))
    z.report("q54_slowing", ground, poi, [("pelvis_slowing", "flexion")],
             ("mer_ms", "pelvis_entry"))
    z.report("q55", ground, poi, [("pelvis_slowing", "power"), ("pelvis_slowing", SPEED)],
             ("late_ms", "pelvis_entry"))


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED, "p_throws").set_index(ID, verify_integrity=True)
    base = z.read(ab.OUT, "q45", (*ab.PRE, "post_ms", "cut_s", "signed_jfp", "first_hand"))
    eligible = z.read(ab.OUT, "q49_fin_x_carry", ("fin_x_first",))
    kin, hands, prepared, events = prepare(poi, base, eligible.index)
    data = base.join(kin)
    data["power"] = data.signed_jfp / (data.late_ms / 1000)
    z.OUT = OUT
    OUT.mkdir(exist_ok=True)
    shoulder_to_hand(data, hands, poi)
    angles = directions(poi, prepared, events)
    sources = ("force_home", "velocity_home", "recon_cos", "official_cos")
    for half in ("early", "late"):
        cols = [f"{label}_{half}" for label in sources]
        g = data[list(ab.PRE)].join(angles[[*cols, "reconstruction_r"]])
        z.report(f"q51_{half}", g, poi, z.pairs(("flexion",), cols), ("axial", "shoulder_x", "mer_ms"))
    calibration = angles[["reconstruction_r"]].describe().T
    calibration.to_csv(OUT / "q51_calibration_summary.csv")
    upstream(data, poi)
    for path in sorted(OUT.glob("*.csv")):
        assert sum(1 for _ in path.open(encoding="utf-8")) <= 501, path
    print(f"Validated {len(data)} pitches; {len(hands)} have disjoint wrist/FIN windows.")
    print(f"Median held-pitch late-window JFP reconstruction r: {angles.reconstruction_r.median():.3f}")


if __name__ == "__main__":
    main()
