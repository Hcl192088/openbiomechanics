"""Measure lead-force timing and fit pitcher-level and centered GRF models."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("lead_grf_sources_outputs")
ID = "session_pitch"
MASS = "session_mass_kg"
GRF = "lead_grf_mag_max"
VEL = {
    "pelvis_velo_z": "max_pelvis_rotational_velo",
    "torso_velo_z": "max_torso_rotational_velo",
    "lead_knee_velo_x": "lead_knee_extension_angular_velo_max",
}
PREDICTORS = ["com_at_fp", "com_drop", *VEL]
EVENTS = ["fp_poi_time", "BR_time"]


def read_signal(name, cols):
    return pd.read_csv(ROOT / f"data/full_sig/{name}.csv", usecols=[ID, "time", *cols])


def per_pitch():
    lm = read_signal("landmarks", ["centerofmass_x", *EVENTS])
    vel = read_signal("joint_velos", list(VEL))
    force_cols = [f"lead_force_{axis}" for axis in "xyz"]
    force = read_signal("force_plate", force_cols + EVENTS)
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", usecols=[ID, "session", GRF, *VEL.values()])
    meta = pd.read_csv(ROOT / "data/metadata.csv", usecols=[ID, "session", MASS])
    poi = poi.merge(meta, on=[ID, "session"], validate="one_to_one").set_index(ID)
    if set(lm[ID]) != set(vel[ID]) or set(lm[ID]) != set(poi.index) or not set(force[ID]) <= set(lm[ID]):
        raise ValueError("Unexpected signal or POI pitch coverage")
    lost = sorted(set(lm[ID]) - set(force[ID]))
    pd.DataFrame({ID: lost}).to_csv(OUT / "missing_force_pitches.csv", index=False)
    forces = {pitch: g.sort_values("time") for pitch, g in force.groupby(ID)}
    velos = {pitch: g.sort_values("time") for pitch, g in vel.groupby(ID)}
    rows = []
    for pitch, g in lm.groupby(ID):
        if pitch not in forces:
            continue
        g = g.sort_values("time")
        f = forces[pitch]
        v = velos[pitch]
        t, tf, tv = g.time.to_numpy(), f.time.to_numpy(), v.time.to_numpy()
        np.testing.assert_array_equal(t, tv)
        fp, br = g[EVENTS].iloc[0]
        np.testing.assert_allclose(f[EVENTS].iloc[0], [fp, br], atol=1e-10, rtol=0)
        if not (np.diff(t) > 0).all() or not (np.diff(tf) > 0).all():
            raise ValueError(f"{pitch}: repeated or reversed time")
        raw = f[force_cols].to_numpy()
        magnitude = np.linalg.norm(raw, axis=1)
        valid = (t >= tf[0]) & (t <= tf[-1])
        marker_t = t[valid]
        nearest = np.searchsorted(tf, marker_t).clip(1, len(tf)-1)
        mismatch = np.minimum(abs(marker_t - tf[nearest]), abs(marker_t - tf[nearest-1]))
        on_marker = np.linalg.norm(np.column_stack(
            [np.interp(marker_t, tf, axis) for axis in raw.T]), axis=1)
        global_peak = tf[magnitude.argmax()]
        force_phase = (tf >= fp) & (tf <= br)
        marker_phase = (marker_t >= fp) & (marker_t <= br)
        native_peak = tf[force_phase][magnitude[force_phase].argmax()]
        marker_peak = marker_t[marker_phase][on_marker[marker_phase].argmax()]
        row = {ID: pitch, "force_peak_n": magnitude[force_phase].max(), "marker_peak_n": on_marker[marker_phase].max(), "global_peak_time": global_peak, "global_peak_n": magnitude.max(),
               "native_peak_time": native_peak, "marker_peak_time": marker_peak,
               "fp_to_peak_ms": 1000*(native_peak-fp), "peak_pct": 100*(native_peak-fp)/(br-fp),
               "phase_peak_match": fp <= global_peak <= br, "global_peak_before_fp": global_peak < fp,
               "global_peak_ms": 1000*(global_peak-fp), "global_peak_pct": 100*(global_peak-fp)/(br-fp),
               "nearest_force_time_ms": 1000*mismatch.max(),
               "max_interpolation_bracket_ms": 1000*np.diff(tf)[nearest-1].max(),
               "excluded_marker_frames": (~valid).sum()}
        com = np.gradient(g.centerofmass_x.to_numpy(), t)
        if not (t[0] <= fp <= t[-1] and t[0] <= native_peak <= t[-1]):
            raise ValueError(f"{pitch}: COM evaluation outside marker coverage")
        row["com_at_fp"] = np.interp(fp, t, com)
        row["com_drop"] = row["com_at_fp"] - np.interp(native_peak, t, com)
        window = (t >= fp) & (t <= native_peak)
        phase = (t >= fp) & (t <= br)
        for column in VEL:
            signal = v[column].to_numpy()
            row[column+"_phase_plus"] = signal[phase].max()
            row[column+"_phase_minus"] = -signal[phase].min()
            if window.any():
                in_window = np.r_[np.interp([fp, native_peak], t, signal), signal[window]]
                row[column+"_window_plus"] = in_window.max()
                row[column+"_window_minus"] = -in_window.min()
        rows.append(row)
    df = pd.DataFrame(rows).join(poi, on=ID, validate="one_to_one")
    df["native_minus_poi_n"] = df.force_peak_n - df[GRF]
    df["marker_minus_native_ms"] = 1000*(df.marker_peak_time-df.native_peak_time)
    return df


def fit(data, standardized):
    x, y = data[:, :-1], data[:, -1]
    if standardized:
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        y = (y - y.mean()) / y.std()
    return np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]


def regression(df, filename):
    rows = []
    rng = np.random.default_rng(0)
    for target in [GRF, GRF+"_per_kg"]:
        for level in ["between", "within"]:
            cols = [*PREDICTORS, *([MASS] if level == "between" else []), target]
            grouped = df.groupby("session")[cols]
            values = grouped.mean() if level == "between" else df[cols] - grouped.transform("mean")
            sessions = values.index if level == "between" else df.session
            data = values.to_numpy()
            predictions = np.empty(len(data))
            for train, test in GroupKFold(n_splits=5).split(data, groups=sessions):
                coef = fit(data[train], standardized=False)
                predictions[test] = coef[0] + data[test, :-1] @ coef[1:]
            y = data[:, -1]
            cv_r2 = 1 - np.sum((y - predictions)**2) / np.sum((y - y.mean())**2)
            blocks = [g.to_numpy() for _, g in values.groupby(sessions)]
            draws = rng.integers(len(blocks), size=(2000, len(blocks)))
            boot = np.array([fit(np.concatenate([blocks[i] for i in draw]), True)[1:] for draw in draws])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            beta = fit(data, True)[1:]
            for j, name in enumerate(cols[:-1]):
                rows.append(dict(target=target, level=level, feature=name, beta=beta[j],
                                 low=lo[j], high=hi[j], cv_r2=cv_r2,
                                 pitches=len(df), pitchers=len(blocks)))
            print(f"{target} {level}: grouped CV R2={cv_r2:.3f}")
    pd.DataFrame(rows).to_csv(OUT / filename, index=False)


def main():
    OUT.mkdir(exist_ok=True)
    df = per_pitch()
    timing = ["global_peak_ms", "global_peak_pct", "fp_to_peak_ms", "peak_pct", "marker_minus_native_ms", "native_minus_poi_n"]
    summary = df[timing].quantile([0, .05, .25, .5, .75, .95, 1])
    summary.to_csv(OUT / "timing_quantiles.csv")
    print(f"{len(df)} force pitches; {df.phase_peak_match.sum()} global peaks in FP–BR; "
          f"nearest force max {df.nearest_force_time_ms.max():.3f} ms")
    print(f"Peak median {df.fp_to_peak_ms.median():.2f} ms, {df.peak_pct.median():.1f}% FP–BR")
    sign_rows = []
    for column, ref in VEL.items():
        r = {sign: df[f"{column}_phase_{sign}"].corr(df[ref]) for sign in ("plus", "minus")}
        sign_rows.append(dict(column=column, poi=ref, **r))
    pd.DataFrame(sign_rows).to_csv(OUT / "axis_checks.csv", index=False)
    signs = pd.DataFrame(sign_rows)
    if not ((signs.plus > .9) & (signs.plus > signs.minus)).all():
        raise ValueError("Angular velocity signs do not reproduce POI")
    for column in VEL:
        df[column] = df[column + "_window_plus"]
    if df[[*PREDICTORS, GRF, MASS]].isna().any().any():
        raise ValueError("Missing regression measurements")
    if (df.groupby("session")[MASS].nunique() != 1).any():
        raise ValueError("Mass is not constant within pitcher")
    df[GRF+"_per_kg"] = df[GRF] / df[MASS]
    df.to_csv(OUT / "per_pitch.csv", index=False)
    print(f"Global peaks before FP={df.global_peak_before_fp.sum()}, "
          f"after BR={(df.global_peak_pct > 100+1e-9).sum()}; "
          f"POI matches global within 1 N={(abs(df.global_peak_n-df[GRF]) <= 1).sum()}, "
          f"phase within 1 N={(abs(df.native_minus_poi_n) <= 1).sum()}; "
          f"max force bracket={df.max_interpolation_bracket_ms.max():.3f} ms, "
          f"out-of-range marker frames={df.excluded_marker_frames.sum()}")
    regression(df, "regression.csv")
    matched = df.loc[abs(df.native_minus_poi_n) <= 1]
    regression(matched, "regression_phase_peak_matches_poi.csv")


if __name__ == "__main__":
    main()

