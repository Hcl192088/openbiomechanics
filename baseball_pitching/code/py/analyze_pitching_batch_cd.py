"""Batch CD: level ANCOVA in the shared pitcher-height and speed range."""
import os

import numpy as np
import pandas as pd
from scipy.stats import f, false_discovery_control

from analyze_pitching_batch_t import FP, ID, PY, SPEED, load

OUT = PY / "pitching_batch_cd_outputs"
LEVEL = "playing_level"
HEIGHT, MASS = "session_height_m", "session_mass_kg"
CONTROLS = [HEIGHT, MASS, SPEED]
SUPPORT = [HEIGHT, SPEED]
METRICS = [
    "stride_pct_height", "braking_Ns_kg", "braking_peak_N_kg",
    "knee_flexion_change_deg", "pelvis_slowing",
]


def prior(batch, filename, *columns):
    return pd.read_csv(
        PY / f"pitching_batch_{batch}_outputs" / filename,
        usecols=[ID, "session", *columns], dtype={ID: str},
    ).set_index(ID, verify_integrity=True)


def pitches():
    poi = load("poi/poi_metrics.csv", "session", FP, SPEED, "stride_length", "lead_grf_x_max")
    poi = poi.set_index(ID, verify_integrity=True)
    meta = load("metadata.csv", "session", LEVEL, HEIGHT, MASS).set_index(ID, verify_integrity=True)
    assert poi.session.eq(meta.session.reindex(poi.index)).all()
    frame = poi.join(meta[[LEVEL, HEIGHT, MASS]])
    assert frame[[LEVEL, FP, *CONTROLS]].notna().all().all()
    assert frame.groupby("session")[[LEVEL, HEIGHT, MASS]].nunique().eq(1).all().all()
    impulse = prior("af", "q66_braking_pitches.csv", "braking_Ns_kg")
    knee = prior("bj", "q212_br_lead_knee_speed_pitches.csv", FP, "br_lead_knee_deg", "fp_lead_knee_deg")
    pelvis = prior("ac", "q54_slowing_pitches.csv", "pelvis_slowing")
    for source in (impulse, knee, pelvis):
        assert len(source) == len(frame) and frame.session.eq(source.session.reindex(frame.index)).all()
    np.testing.assert_allclose(frame[FP], knee[FP].reindex(frame.index), rtol=0, atol=1e-10)
    frame["stride_pct_height"] = 100 * frame.stride_length
    frame["braking_Ns_kg"] = impulse.braking_Ns_kg
    frame["braking_peak_N_kg"] = frame.lead_grf_x_max / frame[MASS]
    frame["knee_flexion_change_deg"] = knee.br_lead_knee_deg - knee.fp_lead_knee_deg
    frame["pelvis_slowing"] = pelvis.pelvis_slowing
    force_ids = set(load("full_sig/force_plate.csv", "time")[ID])
    assert set(frame.index[frame.braking_Ns_kg.notna()]) == force_ids
    assert set(frame.index[frame.braking_peak_N_kg.notna()]) == force_ids
    assert frame[[METRICS[0], *METRICS[3:]]].notna().all().all()
    return frame[["session", LEVEL, *CONTROLS, *METRICS]]


def fit(x, y, indices):
    full = x[indices]
    reduced = full[:, :4]
    response = y[indices]
    coef, _, rank, _ = np.linalg.lstsq(full, response, rcond=None)
    assert rank == full.shape[1]
    reduced_coef = np.linalg.lstsq(reduced, response, rcond=None)[0]
    rss_full = np.sum((response - full @ coef) ** 2)
    rss_reduced = np.sum((response - reduced @ reduced_coef) ** 2)
    return (rss_reduced - rss_full) / rss_reduced, coef[4:]


def ancova(roster, metric, levels):
    sample = roster.dropna(subset=[metric])
    controls = sample[CONTROLS]
    controls = (controls - controls.mean()) / controls.std()
    indicators = pd.get_dummies(sample[LEVEL]).reindex(columns=levels).iloc[:, 1:]
    x = np.column_stack([np.ones(len(sample)), controls, indicators]).astype(float)
    y = sample[metric].to_numpy()
    eta, differences = fit(x, y, np.arange(len(sample)))
    df_level = len(levels) - 1
    df_error = len(y) - x.shape[1]
    statistic = eta / (1 - eta) * df_error / df_level
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(sample[LEVEL].eq(level)) for level in levels]
    draws = np.concatenate([rng.choice(g, size=(2000, len(g))) for g in groups], axis=1)
    boot = np.array([np.r_[effect, contrasts] for effect, contrasts in
                     (fit(x, y, indices) for indices in draws)])
    low, high = np.quantile(boot, [.025, .975], axis=0)
    result = dict(metric=metric, pitchers=len(y), pitches=sample[f"{metric}_n"].sum(),
                  eta2=eta, eta2_low=low[0], eta2_high=high[0], f=statistic,
                  df_level=df_level, df_error=df_error, p=f.sf(statistic, df_level, df_error))
    for i, level in enumerate(levels[1:], start=1):
        name = f"{level}_minus_{levels[0]}"
        result.update({name: differences[i-1], f"{name}_low": low[i], f"{name}_high": high[i]})
    return result


def main():
    frame = pitches()
    grouped = frame.groupby(["session", LEVEL])
    means = grouped[CONTROLS + METRICS].mean().join(grouped[METRICS].count().add_suffix("_n"))
    means = means.reset_index()
    counts = means.groupby(LEVEL).size().rename("pitchers_total").to_frame()
    counts["eligible"] = counts.pitchers_total.ge(8)
    levels = counts.index[counts.eligible].tolist()
    assert len(levels) >= 2
    ranges = means.groupby(LEVEL)[SUPPORT]
    mins, maxes = ranges.min(), ranges.max()
    lower, upper = mins.loc[levels].max(), maxes.loc[levels].min()
    assert lower.le(upper).all()
    means["in_support"] = (means[LEVEL].isin(levels)
                           & means[SUPPORT].ge(lower).all(axis=1)
                           & means[SUPPORT].le(upper).all(axis=1))
    roster = means.loc[means.in_support]
    counts = counts.join(mins.add_suffix("_min")).join(maxes.add_suffix("_max"))
    for column in SUPPORT:
        counts[f"common_{column}_min"] = lower[column]
        counts[f"common_{column}_max"] = upper[column]
    counts["pitchers_in_support"] = means.groupby(LEVEL).in_support.sum()
    summary = pd.DataFrame([ancova(roster, metric, levels) for metric in METRICS])
    summary["q_bh"] = false_discovery_control(summary.p.to_numpy())
    frame["in_support"] = frame.session.map(means.set_index("session").in_support)
    OUT.mkdir(exist_ok=True)
    counts.to_csv(OUT / "level_counts.csv")
    means.to_csv(OUT / "pitcher_means.csv", index=False)
    frame.to_csv(OUT / "pitches.csv")
    summary.to_csv(OUT / "ancova.csv", index=False)
    print(counts[["pitchers_total", "pitchers_in_support"]].to_string())
    print(f"Support: {lower.to_dict()} to {upper.to_dict()}")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
