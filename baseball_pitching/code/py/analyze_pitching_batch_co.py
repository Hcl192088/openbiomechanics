"""CO: the fixed models for gap-map questions 5, 7 and 9."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ghi import DATA, HERE, ID, MASS, SPEED, fit, load, read_signal

SESSION = "session"
BR, MIR = "BR_time", "MIR_time"
DURATION = "br_mir_s"
OUT = HERE / "pitching_batch_co_outputs"


def signal_groups(name, columns, events):
    signal = read_signal(name, [*events, *columns])
    for pitch, group in signal.groupby(ID):
        group = group.sort_values("time")
        assert group[events].nunique(dropna=False).eq(1).all(), pitch
        times = group.time.to_numpy()
        assert np.all(np.diff(times) > 0), pitch
        yield pitch, times, group[events].iloc[0], group[columns].to_numpy().T


def window(times, values, start, end):
    if not times[0] <= start < end <= times[-1]:
        return None, None, "window_outside_signal"
    inside = (start < times) & (times < end)
    knots = np.r_[start, times[inside], end]
    values = np.r_[np.interp(start, times, values), values[inside],
                   np.interp(end, times, values)]
    if not np.isfinite(values).all():
        return None, None, "missing_window_values"
    return knots, values, "included"


def half_absorption(knots, power):
    crossing = np.flatnonzero(power[:-1] * power[1:] < 0)
    zeros = (knots[crossing] - power[crossing] * np.diff(knots)[crossing]
             / np.diff(power)[crossing])
    knots = np.insert(knots, crossing + 1, zeros)
    rates = np.maximum(-np.insert(power, crossing + 1, 0), 0)
    areas = np.diff(knots) * (rates[:-1] + rates[1:]) / 2
    cumulative = np.r_[0, np.cumsum(areas)]
    total = cumulative[-1]
    if total == 0:
        return total, np.nan
    i = np.searchsorted(cumulative, total / 2) - 1
    remaining = total / 2 - cumulative[i]
    slope = (rates[i + 1] - rates[i]) / (knots[i + 1] - knots[i])
    # Invert the area under the linear rate within the crossing interval.
    elapsed = 2 * remaining / (rates[i] + np.sqrt(max(0, rates[i] ** 2 + 2 * slope * remaining)))
    fraction = (knots[i] + elapsed - knots[0]) / (knots[-1] - knots[0])
    assert 0 <= fraction <= 1
    return total, fraction


def shoulder():
    rows = []
    for pitch, t, events, (power,) in signal_groups(
            "energy_flow", ["shoulder_energy_generated"], [BR, MIR]):
        br, mir = events
        knots, values, status = window(t, power, br, mir)
        total = fraction = np.nan
        if status == "included":
            total, fraction = half_absorption(knots, values)
            if total == 0:
                status = "zero_absorption"
        rows.append((pitch, br, mir, total, 100 * fraction, status))
    return pd.DataFrame(rows, columns=[
        ID, BR, MIR, "absorption_j", "half_absorption_pct", "status"]).set_index(ID)


def braking():
    rows = []
    for pitch, t, events, (lead, rear) in signal_groups(
            "force_plate", ["lead_force_x", "rear_force_x"], [BR, MIR]):
        br, mir = events
        knots, values, status = window(t, lead - rear, br, mir)
        impulse = np.nan
        if status == "included":
            impulse = np.sum(np.diff(knots) * (values[:-1] + values[1:]) / 2)
        rows.append((pitch, br, mir, impulse, status))
    return pd.DataFrame(rows, columns=[ID, BR, MIR, "net_braking_ns", "status"]).set_index(ID)


def release():
    rows = []
    columns = ["centerofmass_x", "wrist_jc_x", "shoulder_jc_y", "wrist_jc_y"]
    for pitch, t, events, (com, wrist_x, shoulder_y, wrist_y) in signal_groups(
            "landmarks", columns, [BR]):
        br = events[BR]
        i = np.argmin(np.abs(t - br))
        assert 0 < i < len(t) - 1 and abs(t[i] - br) <= 0.5 / 360 + 0.0001, pitch
        dt = t[i + 1] - t[i - 1]
        assert abs(dt - 2 / 360) <= 0.0002, pitch
        rows.append((pitch, br, (com[i + 1] - com[i - 1]) / dt,
                     (wrist_x[i + 1] - wrist_x[i - 1]) / dt,
                     shoulder_y[i], wrist_y[i] - shoulder_y[i]))
    return pd.DataFrame(rows, columns=[ID, BR, "com_br_m_s", "wrist_br_m_s",
                                       "shoulder_y_m", "relative_y_m"]).set_index(ID)


def compensation(poi, landmarks):
    frame = poi.join(landmarks[[BR, "wrist_br_m_s", "shoulder_y_m", "relative_y_m"]])
    side = frame.p_throws.map({"R": 1, "L": -1})
    columns = ["shoulder_y_m", "relative_y_m"]
    frame[columns] = frame[columns].mul(side, axis=0)
    valid = frame[[*columns, "wrist_br_m_s"]].notna().all(axis=1)
    release_y = frame.loc[valid, columns]
    groups = release_y.groupby(frame[SESSION])
    peers = groups.transform("size") - 1
    deviations = (release_y - (groups.transform("sum") - release_y).div(
        peers.where(peers.gt(0)), axis=0))
    frame[["shoulder_dev_m", "relative_dev_m"]] = deviations
    frame["shoulder_dev_sq"] = frame.shoulder_dev_m ** 2
    frame["relative_dev_sq"] = frame.relative_dev_m ** 2
    frame["compensation_m2"] = -frame.shoulder_dev_m * frame.relative_dev_m
    frame["status"] = "missing_release_values"
    frame.loc[valid, "status"] = "no_other_pitch"
    frame.loc[deviations.dropna().index, "status"] = "included"
    return frame


def summarize(frame, outcome, predictor, controls):
    complete = frame.loc[frame.status.eq("included")]
    columns = [outcome, predictor, *controls]
    assert np.isfinite(complete[columns]).all().all()
    rows = []
    for level in ("B", "W"):
        sample = complete
        if level == "W":
            sample = complete.loc[complete.groupby(SESSION)[outcome].transform("size").gt(1)]
        groups = sample.groupby(SESSION)[columns]
        if level == "B":
            blocks = {key: group.to_numpy().mean(axis=0, keepdims=True) for key, group in groups}
        else:
            blocks = {key: group.to_numpy() - group.to_numpy().mean(axis=0) for key, group in groups}

        def coefficient(sessions):
            values = np.concatenate([blocks[key] for key in sessions])
            x = values[:, 1:].copy()
            x[:, 0] /= x[:, 0].std()
            return fit(x, values[:, 0])[0]

        keys = np.array(list(blocks))
        draws = np.random.default_rng(0).choice(keys, size=(2000, len(keys)))
        low, high = np.percentile([coefficient(draw) for draw in draws], [2.5, 97.5])
        halves = np.array_split(np.random.default_rng(30).permutation(keys), 2)
        rows.append(dict(level=level, outcome=outcome, predictor=predictor,
                         estimate=coefficient(keys), low=low, high=high,
                         pitches=len(sample), pitchers=len(keys),
                         half1=coefficient(halves[0]), half2=coefficient(halves[1]),
                         half1_pitchers=len(halves[0]), half2_pitchers=len(halves[1]),
                         half1_pitches=sample[SESSION].isin(halves[0]).sum(),
                         half2_pitches=sample[SESSION].isin(halves[1]).sum()))
    return pd.DataFrame(rows)


def save(question, frame, outcome, predictor, controls):
    result = summarize(frame, outcome, predictor, controls)
    frame.to_csv(OUT / f"q{question}_pitches.csv")
    result.to_csv(OUT / f"q{question}_summary.csv", index=False)
    print(f"Q{question}: {frame.status.value_counts().to_dict()}")
    for row in result.itertuples():
        print(f"{row.level}: {row.estimate:+.4f} [{row.low:+.4f}, {row.high:+.4f}], "
              f"halves {row.half1:+.4f}/{row.half2:+.4f}, {row.pitches}/{row.pitchers}")


def main():
    poi = load(DATA / "poi/poi_metrics.csv", [SESSION, SPEED, "p_throws"])
    assert poi.p_throws.isin(["R", "L"]).all()
    mass = load(DATA / "metadata.csv", [MASS])
    assert np.isfinite(mass.loc[poi.index, MASS]).all() and mass.loc[poi.index, MASS].gt(0).all()
    OUT.mkdir(exist_ok=True)

    energy = shoulder()
    frame = poi.join(mass).join(energy)
    frame["status"] = frame.status.fillna("no_energy_signal")
    frame[DURATION] = frame[MIR] - frame[BR]
    frame["absorption_j_kg"] = frame.absorption_j / frame[MASS]
    save(5, frame, "half_absorption_pct", SPEED, [DURATION, "absorption_j_kg"])

    markers = release()
    force = braking()
    np.testing.assert_allclose(force[BR], markers.loc[force.index, BR], atol=1e-10, rtol=0)
    frame = poi.join(mass).join(force).join(markers[["com_br_m_s"]])
    frame["status"] = frame.status.fillna("no_force_plate")
    frame.loc[frame.status.eq("included") & frame.com_br_m_s.isna(), "status"] = "missing_com_velocity"
    frame[DURATION] = frame[MIR] - frame[BR]
    frame["net_braking_m_s"] = frame.net_braking_ns / frame[MASS]
    save(7, frame, "net_braking_m_s", SPEED, [DURATION, "com_br_m_s"])

    frame = compensation(poi, markers)
    save(9, frame, SPEED, "compensation_m2",
         ["shoulder_dev_sq", "relative_dev_sq", "wrist_br_m_s"])


if __name__ == "__main__":
    main()
