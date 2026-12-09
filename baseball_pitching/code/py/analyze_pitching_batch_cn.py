"""CN: three preregistered impulse and energy-transfer models."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ghi import DATA, HERE, ID, MASS, SPEED, fit, load, read_signal
from analyze_pitching_batch_cj import BASE as CJ_BASE


SESSION = "session"
PKH, FP, MER, BR = "pkh_time", "fp_poi_time", "MER_time", "BR_time"
DURATION = "pkh_fp_s"
REAR_PEAK = "rear_grf_x_max_per_kg"
LEAD_PEAK = "lead_grf_x_max_per_kg"
OUT = HERE / "pitching_batch_cn_outputs"


def integrate_windows(signal, columns, start, end, positive):
    rows = []
    for pitch, group in signal.groupby(ID):
        group = group.sort_values("time")
        assert group[[start, end]].nunique(dropna=False).eq(1).all(), pitch
        t = group.time.to_numpy()
        a, b = group[[start, end]].iloc[0]
        assert np.all(np.diff(t) > 0) and np.isfinite([a, b]).all() and a < b, pitch
        if not t[0] <= a < b <= t[-1]:
            rows.append((pitch, a, b, np.nan, "window_outside_signal"))
            continue
        y = group[columns].to_numpy().sum(axis=1)
        interior = (a < t) & (t < b)
        knots = np.r_[a, t[interior], b]
        values = np.r_[np.interp(a, t, y), y[interior], np.interp(b, t, y)]
        if not np.isfinite(values).all():
            rows.append((pitch, a, b, np.nan, "missing_window_values"))
            continue
        if positive:
            # Preserve the area of the positive triangle at each zero crossing.
            cross = np.flatnonzero(values[:-1] * values[1:] < 0)
            zeros = knots[cross] - values[cross] * np.diff(knots)[cross] / np.diff(values)[cross]
            knots = np.insert(knots, cross + 1, zeros)
            values = np.maximum(np.insert(values, cross + 1, 0), 0)
        integral = np.sum(np.diff(knots) * (values[:-1] + values[1:]) / 2)
        rows.append((pitch, a, b, integral, "included"))
    return pd.DataFrame(rows, columns=[ID, start, end, "integral", "status"]).set_index(ID)


def estimates(frame, predictors, target, nested):
    scale = [target, LEAD_PEAK] if nested else [target]
    x = frame[predictors].to_numpy(copy=True)
    for name in scale:
        index = predictors.index(name)
        x[:, index] /= x[:, index].std()
    y = frame[SPEED].to_numpy()
    full = fit(x, y)
    if not nested:
        return np.array([full[-1]])
    base_peak = fit(x[:, :-1], y)[0]
    return np.array([full[-1], base_peak, full[0], base_peak - full[0],
                     100 * (1 - full[0] / base_peak)])


def summarize(frame, controls, target, nested):
    predictors = [*controls, target]
    columns = [SPEED, *predictors]
    complete = frame.loc[frame.status.eq("included")]
    assert np.isfinite(complete[columns]).all().all()
    terms = ["added"]
    if nested:
        terms += ["peak_base", "peak_augmented", "peak_reduction", "peak_reduction_pct"]
    rows = []
    for level in ("B", "W"):
        groups = complete.groupby(SESSION)
        means = groups[columns].mean()
        sample = means if level == "B" else (complete[columns] - groups[columns].transform("mean"))
        if level == "W":
            eligible = groups[ID].transform("size").gt(1)
            sample = sample.loc[eligible].set_axis(complete.loc[eligible, SESSION])
        blocks = [group for _, group in sample.groupby(level=0)]
        draws = np.random.default_rng(0).integers(len(blocks), size=(2000, len(blocks)))
        point = estimates(sample, predictors, target, nested)
        bootstrap = np.array([
            estimates(pd.concat([blocks[i] for i in draw]), predictors, target, nested)
            for draw in draws
        ])
        low, high = np.percentile(bootstrap, [2.5, 97.5], axis=0)
        sessions = np.array(sorted(sample.index.unique()))
        halves = np.array_split(np.random.default_rng(28).permutation(sessions), 2)
        half_values = [estimates(sample.loc[sample.index.isin(half)], predictors, target, nested)
                       for half in halves]
        pitches = complete.loc[complete[SESSION].isin(sessions)]
        for index, term in enumerate(terms):
            rows.append(dict(level=level, term=term, estimate=point[index], low=low[index],
                             high=high[index], pitchers=len(sessions), pitches=len(pitches),
                             half1=half_values[0][index], half2=half_values[1][index],
                             half1_pitches=int(pitches[SESSION].isin(halves[0]).sum()),
                             half2_pitches=int(pitches[SESSION].isin(halves[1]).sum()),
                             half1_pitchers=len(halves[0]), half2_pitchers=len(halves[1])))
    return pd.DataFrame(rows)


def main():
    poi = load(DATA / "poi/poi_metrics.csv", [SESSION, SPEED, FP, "rear_grf_x_max"])
    poi = poi.join(load(DATA / "metadata.csv", [MASS]))
    assert np.isfinite(poi[[FP, MASS, SPEED]]).all().all() and poi[MASS].gt(0).all()
    poi[REAR_PEAK] = poi["rear_grf_x_max"] / poi[MASS]
    force = read_signal("force_plate", ["rear_force_x", "lead_force_x", PKH, FP, MER, BR])
    transfer = ["rear_knee_energy_transfer_stp", "rear_knee_energy_transfer_jfp"]
    energy = read_signal("energy_flow", [*transfer, PKH, FP])
    cj = load(HERE / "pitching_batch_cj_outputs/per_pitch.csv", CJ_BASE)
    assert set(cj.index) == set(force[ID])
    np.testing.assert_allclose(cj[MASS], poi.loc[cj.index, MASS], rtol=0, atol=1e-10)
    cj[LEAD_PEAK] = cj[CJ_BASE[0]] / cj[MASS]
    questions = [
        (1, force, ["rear_force_x"], PKH, FP, True, "rear_impulse_per_kg",
         [REAR_PEAK, DURATION]),
        (6, energy, transfer, PKH, FP, False, "rear_knee_net_transfer_j_kg", [DURATION]),
        (3, force, ["lead_force_x"], MER, BR, True, "lead_braking_impulse_per_kg",
         [LEAD_PEAK, *CJ_BASE[1:]]),
    ]
    OUT.mkdir(exist_ok=True)
    for number, signal, columns, start, end, positive, target, controls in questions:
        windows = integrate_windows(signal, columns, start, end, positive)
        if end == FP:
            np.testing.assert_allclose(windows[FP], poi.loc[windows.index, FP], rtol=0, atol=1e-10)
        frame = poi.join(windows.drop(columns=FP) if end == FP else windows)
        frame["status"] = frame.status.fillna("no_signal_pitch")
        frame[target] = frame.integral / frame[MASS]
        if end == FP:
            frame[DURATION] = frame[FP] - frame[PKH]
        if number == 3:
            frame = frame.join(cj.drop(columns=MASS))
        summary = summarize(frame.reset_index(), controls, target, number == 3)
        frame[[SESSION, SPEED, MASS, start, end, *dict.fromkeys(
            name for name in controls if name != MASS), target, "status"]].to_csv(
                OUT / f"q{number}_pitches.csv")
        summary.to_csv(OUT / f"q{number}_summary.csv", index=False)
        print(f"Q{number}: {frame.status.value_counts().to_dict()}")
        for row in summary.itertuples():
            print(f"{row.level} {row.term}: {row.estimate:+.3f} [{row.low:+.3f}, "
                  f"{row.high:+.3f}], halves {row.half1:+.3f}/{row.half2:+.3f}, "
                  f"{row.pitches} pitches/{row.pitchers} pitchers")


if __name__ == "__main__":
    main()
