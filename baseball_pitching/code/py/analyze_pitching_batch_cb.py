"""Audit thorax work-energy closure in CA's two fixed windows."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_ca import ENDS, integrate
from analyze_pitching_batch_by import BR, FP, ID, INERTIA, MASS, MER, OMEGA, ROOT, read_signal

OUT = Path(__file__).with_name("pitching_batch_cb_outputs")
POINTS = [[f"thorax_{end}_{axis}" for axis in "xyz"] for end in ("prox", "dist")]
CHECKS = [
    "upper_arm_prox_seg_pwr", "shoulder_energy_generated",
    "glove_upper_arm_prox_seg_pwr", "glove_shoulder_energy_generated",
    "pelvis_thorax_seg_pwr",
]
SPEED = "thorax_linear_velocity"
EXPORT = "thorax_distal_transfer_fp_br"


def reference():
    data = ROOT / "data"
    poi = pd.read_csv(data / "poi/poi_metrics.csv", usecols=[ID, "session", "p_throws", EXPORT])
    mass = pd.read_csv(data / "metadata.csv", usecols=[ID, MASS])
    props = pd.read_csv(data / "poi/thorax_inertia_estimates.csv")
    ref = poi.merge(mass, validate="one_to_one").merge(props, on="session", validate="many_to_one")
    np.testing.assert_allclose(ref[MASS], ref.body_mass_kg)
    np.testing.assert_allclose(ref.rta_mass_kg / ref[MASS], .355)
    length, depth, shoulder = (ref[f"rta_{name}_m"] for name in
                               ("length", "depth_radius", "shoulder_radius"))
    inertia = np.column_stack(((3*depth**2 + length**2)/12,
                               (3*shoulder**2 + length**2)/12,
                               (depth**2 + shoulder**2)/4))
    np.testing.assert_allclose(ref[INERTIA], inertia * ref.rta_mass_kg.to_numpy()[:, None])
    return ref.set_index(ID)


def signals():
    inputs = [
        read_signal("joint_velos", [FP, MER, BR, *OMEGA]),
        read_signal("landmarks", [*sum(POINTS, []), "thorax_ap_x"]),
        read_signal("energy_flow", [*ENDS, *CHECKS]),
        read_signal("linear_kinematics", [SPEED]),
    ]
    signal = inputs[0]
    for extra in inputs[1:]:
        signal = signal.merge(extra, on=[ID, "time"], validate="one_to_one")
    assert all(len(signal) == len(frame) for frame in inputs)
    return signal


def per_pitch(ref, signal):
    rows, audits = [], []
    for key, g in signal.groupby(ID):
        g = g.sort_values("time")
        t = g.time.to_numpy()
        assert np.all(np.diff(t) > 0)
        fp, mer, br = g[[FP, MER, BR]].iloc[0]
        assert fp in t and t[0] <= fp < mer < br <= t[-1], key
        meta = ref.loc[key]
        mass = meta[MASS]
        ratio = meta.rta_mass_kg / mass
        prox, dist = (g[p].to_numpy() for p in POINTS)
        com = (prox + dist) / 2
        v = np.gradient(com, t, axis=0, edge_order=2)
        w = np.deg2rad(g[OMEGA].to_numpy())
        speed = g[SPEED].to_numpy()
        powers = g[ENDS].to_numpy()
        win = (t >= fp) & (t <= br)
        assert np.isfinite(np.column_stack((v, w, speed, powers))[win]).all(), key
        audit = {ID: key, "p_throws": meta.p_throws, "poi_arm_j": meta[EXPORT]}
        audit["arm_fp_br_j"] = -integrate(t, powers[:, 0], fp, br)
        ap_vx = np.diff(g.thorax_ap_x, prepend=np.nan) / np.mean(np.diff(t))
        audit["linear_export_max_diff_m_s"] = np.max(np.abs(speed[win] - ap_vx[win]))
        for i, prefix in enumerate(("", "glove_")):
            error = powers[:, i] + g[prefix + "upper_arm_prox_seg_pwr"] - g[prefix + "shoulder_energy_generated"]
            audit[prefix + "power_identity_max_w"] = error[win].abs().max()
        audits.append(audit)

        cut = fp + .080
        for window, start, end in ((1, fp, cut), (2, cut, br)):
            if start >= end:
                continue
            a, b = np.array([np.interp([start, end], t, axis) for axis in v.T]).T
            loss = .5 * ratio * (a @ a - b @ b)
            ww = np.array([np.interp([start, end], t, axis) for axis in w.T])
            rot = .5 * meta[INERTIA].to_numpy(float) @ np.diff(ww**2, axis=1)[:, 0] / mass
            pe = 9.80665 * ratio * np.diff(np.interp([start, end], t, com[:, 2]))[0]
            arm, glove, lumbar = [integrate(t, power, start, end) / mass for power in powers.T]
            pelvis = integrate(t, g[CHECKS[-1]].to_numpy(), start, end) / mass
            rows.append({ID: key, "p_throws": meta.p_throws, "window": window,
                         "translation_loss": loss, "rotation_change": rot, "potential_change": pe,
                         "delta_mechanical": rot - loss + pe, "pitching_shoulder": arm,
                         "glove_shoulder": glove, "lumbar": lumbar, "pelvis_side": pelvis})
    return pd.DataFrame(rows), pd.DataFrame(audits)


def summarize(data):
    rows = []
    shoulder = data.pitching_shoulder + data.glove_shoulder
    for recipe, work in {
        "exported": shoulder + data.lumbar,
        "diagnostic_lumbar_sign": shoulder - data.lumbar,
        "diagnostic_omit_lumbar": shoulder,
    }.items():
        residual = data.delta_mechanical - work
        error = residual.abs() / work.abs()
        for (hand, window), g in data.assign(work=work, residual=residual, error=error).groupby(
            ["p_throws", "window"]
        ):
            rows.append({"recipe": recipe, "hand": hand, "window": window, "pitches": len(g),
                         "mean_work_j_kg": g.work.mean(), "mean_residual_j_kg": g.residual.mean(),
                         "median_abs_residual_j_kg": g.residual.abs().median(),
                         "median_abs_relative_error_pct": 100*g.error.median()})
    return pd.DataFrame(rows)


def main():
    ref, signal = reference(), signals()
    assert ref.index.is_unique and len(ref) == 411 and set(signal[ID]) == set(ref.index)
    data, audit = per_pitch(ref, signal)
    ca = pd.read_csv(OUT.parent / "pitching_batch_ca_outputs/per_pitch.csv")
    comparison = data.merge(ca[[ID, "window", "closure_residual"]], on=[ID, "window"], validate="one_to_one")
    assert len(comparison) == len(ca) == len(data) == 820
    np.testing.assert_allclose(comparison.closure_residual,
                               comparison.delta_mechanical - comparison[
                                   ["pitching_shoulder", "glove_shoulder", "lumbar"]].sum(axis=1),
                               atol=1e-9)
    budget = summarize(data)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "per_pitch.csv", index=False)
    budget.to_csv(OUT / "closure.csv", index=False)
    audit.to_csv(OUT / "export_audit.csv", index=False)
    print(budget[["recipe", "hand", "window", "mean_residual_j_kg",
                  "median_abs_relative_error_pct"]].round(2).to_string(index=False))
    for hand, g in audit.groupby("p_throws"):
        print(hand, "power identity max W", g.filter(like="power_identity").max().to_dict(),
              "linear export max m/s", g.linear_export_max_diff_m_s.max(),
              "POI arm work r", round(g.poi_arm_j.corr(g.arm_fp_br_j), 3))


if __name__ == "__main__":
    main()

