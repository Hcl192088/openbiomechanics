"""CG: pre-stated CF power grid, with a single pitcher-held-out evaluation."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter

from analyze_pitching_batch_br import DATA, ID, KEY, MOMENT_SIGNS, OFFICIAL, read_signal, xyz
from analyze_pitching_batch_cf import filtered

OUT = Path(__file__).with_name("pitching_batch_cg_outputs")
GRID = tuple(product((10, 15, 20, 25), (False, True), (-1, 0, 1)))
RECIPE = ["cutoff_hz", "filter_velocity", "velocity_offset_frames"]


def load():
    moment = xyz("shoulder_upper_arm_moment")
    velocity = xyz("shoulder_velo")
    frame = read_signal("energy_flow", [OFFICIAL, "BR_time", "MIR_time"])
    for name, columns in (("forces_moments", moment), ("joint_velos", velocity)):
        signal = read_signal(name, columns)
        count = len(frame)
        frame = frame.merge(signal, on=KEY, validate="one_to_one")
        if len(frame) != count or len(signal) != count:
            raise ValueError(f"{name} time keys differ from energy_flow")
    poi = pd.read_csv(DATA / "poi" / "poi_metrics.csv", usecols=[ID, "session", "p_throws"])
    frame = frame.merge(poi, on=ID, how="left", validate="many_to_one").sort_values(KEY)
    if frame[["session", "p_throws", "BR_time", "MIR_time"]].isna().any().any():
        raise ValueError("Missing pitcher metadata or BR–MIR events")
    if set(frame.p_throws) != {"R", "L"}:
        raise ValueError("Expected R and L hands")
    return frame


def halves(sessions, seed):
    shuffled = np.random.default_rng(seed).permutation(np.unique(sessions))
    return shuffled[:len(shuffled) // 2], shuffled[len(shuffled) // 2:]


def reconstruct(frame, recipe):
    cutoff, filter_velocity, offset = recipe
    sos = butter(4, cutoff, fs=360, output="sos")
    indices = frame.groupby(ID, sort=False).indices.values()
    left = frame.p_throws.eq("L").to_numpy()[:, None]
    moment = frame[xyz("shoulder_upper_arm_moment")].to_numpy()
    moment *= np.where(left, MOMENT_SIGNS["L"][0], MOMENT_SIGNS["R"][0])
    velocity = np.radians(frame[xyz("shoulder_velo")].to_numpy()) * np.where(left, -1, 1)
    if filter_velocity:
        velocity = filtered(velocity, indices, sos)
    # Offset +1 pairs moment at t with velocity at t+1; never cross pitches.
    if offset:
        shifted = np.full_like(velocity, np.nan)
        for index in indices:
            if offset == 1:
                shifted[index[:-1]] = velocity[index[1:]]
            else:
                shifted[index[1:]] = velocity[index[:-1]]
        velocity = shifted
    return filtered(moment * velocity, indices, sos)


def validate(frame, recipe, split):
    axes = reconstruct(frame, recipe)
    phase = frame.time.between(frame.BR_time, frame.MIR_time).to_numpy()
    wave = frame.loc[phase, [ID, "session", "p_throws", OFFICIAL]].copy()
    wave["prediction"] = axes[phase].sum(axis=1)
    if not np.isfinite(wave[[OFFICIAL, "prediction"]]).all().all():
        raise ValueError(f"Missing BR–MIR power for {recipe}")
    if wave[ID].nunique() != frame[ID].nunique():
        raise ValueError("Missing BR–MIR coverage")
    rows = []
    for hand, group in wave.groupby("p_throws"):
        reference, predicted = group[OFFICIAL], group.prediction
        rows.append(dict(zip(RECIPE, recipe), split=split, hand=hand,
                         pitchers=group.session.nunique(), pitches=group[ID].nunique(),
                         frames=len(group),
                         nrmse=np.linalg.norm(predicted - reference) / np.linalg.norm(reference),
                         r=predicted.corr(reference)))
    return rows


def main():
    frame = load()
    tune, holdout = halves(frame.session, 20)
    training = frame[frame.session.isin(tune)]
    candidates = [validate(training, recipe, "selection") for recipe in GRID]
    best_index = min(range(len(GRID)), key=lambda i: np.mean([r["nrmse"] for r in candidates[i]]))
    best = GRID[best_index]
    held = validate(frame[frame.session.isin(holdout)], best, "held_out")
    passed = len(held) == 2 and all(row["nrmse"] <= 0.10 for row in held)
    OUT.mkdir(exist_ok=True)
    grid = pd.DataFrame(row for pair in candidates for row in pair)
    grid["mean_nrmse"] = grid.groupby(RECIPE).nrmse.transform("mean")
    grid["selected"] = np.repeat(np.arange(len(GRID)) == best_index, 2)
    grid.to_csv(OUT / "selection_grid.csv", index=False)
    pd.DataFrame(held).assign(passed=passed).to_csv(OUT / "held_out.csv", index=False)
    print(f"Best {best}; selection mean NRMSE {grid.loc[grid.selected, 'mean_nrmse'].iloc[0]:.6f}")
    for row in held:
        print(f"Held-out {row['hand']}: NRMSE {row['nrmse']:.6f}, r {row['r']:.6f}, "
              f"{row['pitchers']} pitchers, {row['pitches']} pitches, {row['frames']} frames")
    print(f"Gate passed: {passed}")


if __name__ == "__main__":
    main()
