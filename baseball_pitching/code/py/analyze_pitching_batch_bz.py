"""BZ: fixed-window braking impulse and thorax kinetic energy."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_by import (
    AXES, BR, BRAKES, FP, ID, INERTIA, MASS, OMEGA, corr, estimate,
    phase_signal, pitches, read_signal,
)

OUT = Path(__file__).with_name("pitching_batch_bz_outputs")
IMPULSE = BRAKES[0]
GAIN, LOSS = "axial_ke_gain_j_kg", "translation_ke_loss_j_kg"
WINDOWS_MS = (50, 80)
LINKS = ((IMPULSE, GAIN), (IMPULSE, LOSS), (LOSS, GAIN))


def fixed_windows(original):
    points = [[f"thorax_{end}_{axis}" for axis in AXES] for end in ("prox", "dist")]
    markers = read_signal("landmarks", sum(points, []))
    vel = read_signal("joint_velos", [FP, BR, OMEGA[-1]])
    signal = vel.merge(markers, on=[ID, "time"], validate="one_to_one")
    assert len(signal) == len(vel) == len(markers)
    force = dict(tuple(read_signal("force_plate", [FP, "lead_force_x"]).groupby(ID)))
    rows = []
    for key, g in signal.groupby(ID):
        g = g.sort_values("time")
        meta = original.loc[key]
        t = g.time.to_numpy()
        fp = meta.fp_s
        assert fp in t and np.all(np.diff(t) > 0), key
        midpoint = (g[points[0]].to_numpy() + g[points[1]].to_numpy()) / 2
        velocity = np.gradient(midpoint, t, axis=0, edge_order=2)
        omega = np.deg2rad(g[OMEGA[-1]].to_numpy())
        if key in force:
            f = force[key].sort_values("time")
            np.testing.assert_allclose(f[FP], g[FP].iloc[0], atol=1e-10, rtol=0)
            ft, fx = f.time.to_numpy(), f.lead_force_x.to_numpy()
            assert np.all(np.diff(ft) > 0), key
        for ms in WINDOWS_MS:
            end = fp + ms / 1000
            assert t[0] <= fp < end <= t[-1], (key, ms)
            endpoints = [fp, end]
            spin = np.interp(endpoints, t, omega)
            com = np.array([np.interp(endpoints, t, component) for component in velocity.T])
            mass = meta[MASS]
            gain = .5 * meta[INERTIA[-1]] * (spin[1]**2 - spin[0]**2) / mass
            loss = .5 * meta.rta_mass_kg * ((com[:, 0]**2).sum() - (com[:, 1]**2).sum()) / mass
            impulse = np.nan
            if key in force:
                ts, fs = phase_signal(ft, fx, fp, end)
                impulse = np.trapezoid(fs, ts) / mass
            rows.append({ID: key, "session": meta.session, "window_ms": ms,
                         "fp_s": fp, "end_s": end, "br_s": g[BR].iloc[0],
                         "peak_s": meta.peak_s, MASS: mass, IMPULSE: impulse,
                         GAIN: gain, LOSS: loss})
    return pd.DataFrame(rows)


def partial_corr(values):
    control = np.column_stack((np.ones(len(values)), values[:, 2]))
    pair = values[:, :2]
    return corr(pair - control @ np.linalg.lstsq(control, pair, rcond=None)[0])


def summarize(window, sample, level, x, y, control=None):
    columns = [x, y] if control is None else [x, y, control]
    stat = corr if control is None else partial_corr
    r, low, high, n, groups = estimate(sample, columns, level, stat)
    return dict(window=window, level=level, x=x, y=y, control=control,
                r=r, low=low, high=high, pitches=n, pitchers=groups)


def main():
    original = pitches()
    original[GAIN] = original.ke_z_j / original[MASS]
    fixed = fixed_windows(original)
    assert len(fixed) == 822 and np.isfinite(fixed[[GAIN, LOSS]]).all().all()
    joint = fixed.dropna(subset=[IMPULSE])
    original_joint = original.dropna(subset=[IMPULSE])
    pitchers = np.random.default_rng(8).permutation(sorted(original_joint.session.unique()))
    halves = np.array_split(pitchers, 2)
    split = pd.DataFrame({"session": np.concatenate(halves),
                          "half": np.repeat((1, 2), [len(half) for half in halves])})
    summary, split_summary = [], []
    for y in ("ke_z_j", GAIN):
        for control in (None, "window_ms"):
            for level in ("between", "within"):
                summary.append(summarize("fp_to_peak", original_joint, level, IMPULSE, y, control))
            for i, half in enumerate(halves, 1):
                subset = original_joint[original_joint.session.isin(half)]
                split_summary.append(dict(half=i, **summarize("fp_to_peak", subset, "within",
                                                             IMPULSE, y, control)))
    for ms, sample in joint.groupby("window_ms"):
        assert len(sample) == 403 and set(sample[ID]) == set(original_joint.index)
        for x, y in LINKS:
            for level in ("between", "within"):
                summary.append(summarize(ms, sample, level, x, y))
            for i, half in enumerate(halves, 1):
                subset = sample[sample.session.isin(half)]
                split_summary.append(dict(half=i, **summarize(ms, subset, "within", x, y)))
    OUT.mkdir(exist_ok=True)
    fixed.merge(split, on="session", validate="many_to_one").to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(split_summary).to_csv(OUT / "split_half.csv", index=False)
    print(f"{len(original_joint)} pitches / {len(pitchers)} pitchers, halves "
          f"{[len(half) for half in halves]}; endpoints beyond BR by window "
          f"{joint.assign(after_br=joint.end_s > joint.br_s).groupby('window_ms').after_br.sum().to_dict()}")


if __name__ == "__main__":
    main()
