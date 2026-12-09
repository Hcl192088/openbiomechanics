"""CC: event-aligned thorax translation loss and shoulder-end outflow."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_by import AXES, BR, FP, ID, MASS, MER, OMEGA, corr, estimate, pitches, read_signal
from analyze_pitching_batch_ca import ENDS, LOSS, integrate

OUT = Path(__file__).with_name("pitching_batch_cc_outputs")
ARM = "arm_end_out"
WINDOWS = ("fp_to_peak", "peak_to_mer", "mer_to_br", "fp_to_br")
CONTROLS = ["duration_s", "fp_to_mer_s"]


def per_pitch(reference):
    points = [[f"thorax_{end}_{axis}" for axis in AXES] for end in ("prox", "dist")]
    vel = read_signal("joint_velos", [FP, BR, OMEGA[-1]])
    angles = read_signal("joint_angles", [MER])
    markers = read_signal("landmarks", sum(points, []))
    energy = read_signal("energy_flow", [ENDS[0], FP, BR])
    signal = vel.merge(angles, on=[ID, "time"], validate="one_to_one")
    signal = signal.merge(markers, on=[ID, "time"], validate="one_to_one")
    signal = signal.merge(energy, on=[ID, "time"], validate="one_to_one", suffixes=("", "_energy"))
    assert len(signal) == len(vel) == len(angles) == len(markers) == len(energy)
    np.testing.assert_allclose(signal[[FP, BR]], signal[[FP+"_energy", BR+"_energy"]])
    assert set(signal[ID]) == set(reference.index)
    ca = pd.read_csv(OUT.parent / "pitching_batch_ca_outputs/per_pitch.csv")
    ca = ca.loc[ca.window.eq(1)].set_index(ID)
    rows = []
    for key, pitch in signal.groupby(ID):
        g = pitch.sort_values("time")
        meta = reference.loc[key]
        t = g.time.to_numpy()
        assert g[[FP, MER, BR]].nunique(dropna=False).eq(1).all(), key
        fp, mer, br = g[[FP, MER, BR]].iloc[0]
        assert fp == meta.fp_s and fp in t and np.all(np.diff(t) > 0), key
        spin = g.loc[g.time.between(fp, br), OMEGA[-1]]
        assert np.isfinite(spin).all(), key
        peak = g.loc[spin.idxmax(), "time"]
        assert t[0] <= fp < peak < mer < br <= t[-1], key
        assert peak == meta.peak_s, key
        midpoint = (g[points[0]].to_numpy() + g[points[1]].to_numpy()) / 2
        velocity = np.gradient(midpoint, t, axis=0, edge_order=2)
        power = g[ENDS[0]].to_numpy()

        def budget(start, end):
            v = np.array([np.interp([start, end], t, axis) for axis in velocity.T])
            loss = .5 * (meta.rta_mass_kg / meta[MASS]) * (v[:, 0]**2 - v[:, 1]**2).sum()
            return loss, -integrate(t, power, start, end) / meta[MASS]

        np.testing.assert_allclose(budget(fp, fp + .080), ca.loc[key, [LOSS, ARM]].to_numpy(float),
                                   atol=1e-9, rtol=0)
        bounds = ((fp, peak), (peak, mer), (mer, br), (fp, br))
        values = [budget(start, end) for start, end in bounds]
        np.testing.assert_allclose(np.sum(values[:3], axis=0), values[3], atol=1e-9, rtol=0)
        for window, (start, end), (loss, outflow) in zip(WINDOWS, bounds, values):
            rows.append({
                ID: key, "session": meta.session, "window": window,
                "start_s": start, "end_s": end, "duration_s": end - start,
                "fp_to_mer_s": mer - fp, LOSS: loss, "translation_ke_change_j_kg": -loss,
                ARM: outflow,
            })
    return pd.DataFrame(rows)


def partial_corr(values):
    pair = values[:, :2]
    design = np.column_stack((np.ones(len(values)), values[:, 2:]))
    return corr(pair - design @ np.linalg.lstsq(design, pair, rcond=None)[0])


def summarize(window, sample, level, controls):
    stat = partial_corr if controls else corr
    r, low, high, n, groups = estimate(sample, [LOSS, ARM, *controls], level, stat)
    return dict(window=window, level=level, controls="+".join(controls), r=r, low=low, high=high,
                pitches=n, pitchers=groups)


def main():
    data = per_pitch(pitches())
    assert data.groupby("window").size().eq(411).all()
    assert np.isfinite(data[[LOSS, ARM, *CONTROLS]]).all().all()
    halves = np.array_split(np.random.default_rng(15).permutation(sorted(data.session.unique())), 2)
    membership = {session: i for i, half in enumerate(halves, 1) for session in half}
    data["half"] = data.session.map(membership)
    summary, split = [], []
    for window, sample in data.groupby("window", sort=False):
        for controls in ([], CONTROLS) if window != "fp_to_br" else ([],):
            for level in ("between", "within"):
                summary.append(summarize(window, sample, level, controls))
            for half, subset in sample.groupby("half"):
                split.append(dict(half=half, **summarize(window, subset, "within", controls)))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(split).to_csv(OUT / "split_half.csv", index=False)
    print(f"{len(data)} windows, {len(membership)} pitchers; CA early-window parity and additivity passed")


if __name__ == "__main__":
    main()
