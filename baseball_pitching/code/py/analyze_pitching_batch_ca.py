"""CA: fixed-window thorax energy budget and throwing shoulder links."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_by import (
    AXES, BR, FP, ID, INERTIA, MASS, OMEGA, PEAK, phase_signal, pitches, read_signal,
)
from analyze_pitching_batch_bz import IMPULSE, LOSS, summarize

OUT = Path(__file__).with_name("pitching_batch_ca_outputs")
ENDS = ["thorax_dist_seg_pwr", "thorax_dist_glove_seg_pwr", "thorax_prox_seg_pwr"]
TRANSFER = ["shoulder_energy_transfer_jfp", "shoulder_energy_transfer_stp"]
WORK = ["arm_end_out", "glove_end_in", "lumbar_end_in", "shoulder_jfp", "shoulder_stp"]
METRICS = [
    LOSS, "forward_ke_loss", "rotation_ke_change", "gravity_work",
    *WORK, "shoulder_net_transfer", "end_work", "delta_ke", "delta_mechanical",
    "end_only_residual", "closure_residual",
]


def integrate(t, values, start, end):
    ts, vs = phase_signal(t, values, start, end)
    return np.trapezoid(vs, ts)


def per_pitch(reference):
    points = [[f"thorax_{end}_{a}" for a in AXES] for end in ("prox", "dist")]
    markers = read_signal("landmarks", sum(points, []))
    vel = read_signal("joint_velos", [FP, BR, *OMEGA])
    energy = read_signal("energy_flow", [*ENDS, *TRANSFER, FP, BR])
    signal = vel.merge(markers, on=[ID, "time"], validate="one_to_one")
    signal = signal.merge(energy, on=[ID, "time"], validate="one_to_one", suffixes=("", "_energy"))
    assert len(signal) == len(vel) == len(markers) == len(energy)
    np.testing.assert_allclose(signal[[FP, BR]], signal[[FP+"_energy", BR+"_energy"]])
    force = dict(tuple(read_signal("force_plate", [FP, "lead_force_x"]).groupby(ID)))
    rows = []
    for key, pitch in signal.groupby(ID):
        g = pitch.sort_values("time")
        meta = reference.loc[key]
        t = g.time.to_numpy()
        fp, br = meta.fp_s, g[BR].iloc[0]
        cut = fp + .080
        assert t[0] <= fp < br <= t[-1] and fp in t and np.all(np.diff(t) > 0), key
        midpoint = (g[points[0]].to_numpy() + g[points[1]].to_numpy()) / 2
        velocity = np.gradient(midpoint, t, axis=0, edge_order=2)
        omega = np.deg2rad(g[OMEGA].to_numpy())
        mass = meta[MASS]
        ratio = meta.rta_mass_kg / mass
        impulse = np.nan
        if key in force:
            f = force[key].sort_values("time")
            np.testing.assert_allclose(f[FP], fp, atol=1e-10, rtol=0)
            assert np.all(np.diff(f.time) > 0), key
            impulse = integrate(f.time.to_numpy(), f.lead_force_x.to_numpy(), fp, cut) / mass
        for window, start, end in ((1, fp, cut), (2, cut, br)):
            if window == 2 and end <= start:
                continue
            endpoints = [start, end]
            v = np.array([np.interp(endpoints, t, axis) for axis in velocity.T])
            w = np.array([np.interp(endpoints, t, axis) for axis in omega.T])
            axis_loss = .5 * ratio * (v[:, 0]**2 - v[:, 1]**2)
            loss = axis_loss.sum()
            rotation = .5 * (meta[INERTIA].to_numpy(float) @ (w[:, 1]**2 - w[:, 0]**2)) / mass
            gravity = -9.80665 * ratio * np.diff(np.interp(endpoints, t, midpoint[:, 2]))[0]
            arm, glove, lumbar, jfp, stp = [
                integrate(t, g[column].to_numpy(), start, end) / mass
                for column in (*ENDS, *TRANSFER)
            ]
            end_work = arm + glove + lumbar
            delta_ke = rotation - loss
            mechanical = delta_ke - gravity
            rows.append({
                ID: key, "session": meta.session, "window": window, "start_s": start,
                "end_s": end, "br_s": br, IMPULSE: impulse, PEAK: meta[PEAK],
                LOSS: loss, "forward_ke_loss": axis_loss[0], "rotation_ke_change": rotation,
                "gravity_work": gravity, **dict(zip(WORK, (-arm, glove, lumbar, jfp, stp))),
                "shoulder_net_transfer": jfp + stp, "end_work": end_work, "delta_ke": delta_ke,
                "delta_mechanical": mechanical, "end_only_residual": delta_ke - end_work,
                "closure_residual": mechanical - end_work,
            })
    return pd.DataFrame(rows)


def main():
    ref = pitches()
    data = per_pitch(ref)
    early, late = (group.set_index(ID) for _, group in data.groupby("window"))
    assert len(early) == 411 and early[IMPULSE].count() == 403
    assert set(early.index.difference(late.index)) == set(early.index[early.end_s >= early.br_s])
    assert np.isfinite(data[METRICS]).all().all()
    previous = pd.read_csv(OUT.parent / "pitching_batch_bz_outputs/per_pitch.csv")
    previous = previous.loc[previous.window_ms.eq(80)].set_index(ID).loc[early.index]
    np.testing.assert_allclose(early[[LOSS, IMPULSE]], previous[[LOSS, IMPULSE]], atol=1e-9)
    np.testing.assert_allclose(data.end_work, -data.arm_end_out + data.glove_end_in + data.lumbar_end_in)
    wide = early[["session", LOSS, IMPULSE, PEAK, "arm_end_out"]].rename(
        columns={"arm_end_out": "arm_end_w1"}
    ).join(late.arm_end_out.rename("arm_end_w2"))
    halves = np.array_split(np.random.default_rng(11).permutation(sorted(wide.session.unique())), 2)
    links = [(LOSS, "arm_end_w1"), (LOSS, "arm_end_w2"), (IMPULSE, "arm_end_w2")]
    correlations, split = [], []
    for x, y in links:
        for control in (None, PEAK):
            for level in ("between", "within"):
                correlations.append(summarize("fixed", wide, level, x, y, control))
            for i, half in enumerate(halves, 1):
                split.append(dict(half=i, **summarize(
                    "fixed", wide[wide.session.isin(half)], "within", x, y, control
                )))
    budget = data.groupby("window")[METRICS].mean()
    budget["pitches"] = data.groupby("window").size()
    budget["pitchers"] = data.groupby("window").session.nunique()
    budget["closure_rmse"] = data.groupby("window").closure_residual.agg(
        lambda values: np.sqrt(np.mean(values**2))
    )
    budget["closure_mae"] = data.groupby("window").closure_residual.apply(lambda values: values.abs().mean())
    budget["mechanical_vs_end_r"] = [
        group.delta_mechanical.corr(group.end_work) for _, group in data.groupby("window")
    ]
    membership = {session: i for i, half in enumerate(halves, 1) for session in half}
    OUT.mkdir(exist_ok=True)
    data.assign(half=data.session.map(membership)).to_csv(OUT / "per_pitch.csv", index=False)
    budget.to_csv(OUT / "budget.csv")
    pd.DataFrame(correlations).to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(split).to_csv(OUT / "split_half.csv", index=False)
    print(f"Windows {len(early)}/{len(late)}, late with force {late[IMPULSE].count()}; BZ parity passed")
    print(budget[["closure_residual", "closure_rmse"]].round(3).to_string())


if __name__ == "__main__":
    main()
