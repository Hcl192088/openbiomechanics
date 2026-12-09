"""CJ: paired pitcher-bootstrap attenuation of the original H braking coefficient."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ghi import (
    DATA, GRF, HEIGHT, HERE, ID, MASS, SPEED, fit, load, output, part_h, read_signal,
)

TORSO = "max_torso_rotational_velo"
KNEE = "lead_knee_angle_x"
CHANGE = "lead_knee_flexion_change_fp_br_deg"
LAYBACK = "layback_lab_deg"
KE = "translation_ke_loss_j_kg"
STRIDE = "stride_length"
BASE = [GRF, MASS, "jfp_pelvis_tilt", "com_drop", TORSO, "hand_vx"]
CANDIDATES = {
    "mer_lab_layback": LAYBACK,
    "thorax_ke_loss": KE,
    "lead_knee_flexion_change": CHANGE,
    "stride_height_ratio": STRIDE,
    "height_mass": HEIGHT,  # Mass already enters the original model.
}


def knee_change():
    events = ["fp_poi_time", "BR_time"]
    angles = read_signal("joint_angles", [KNEE, *events])
    changes = {}
    for pitch, group in angles.groupby(ID):
        group = group.sort_values("time")
        t = group.time.to_numpy()
        fp, br = group[events].iloc[0]
        assert group[events].nunique(dropna=False).eq(1).all(), pitch
        assert np.all(np.diff(t) > 0) and t[0] <= fp < br <= t[-1], pitch
        start, end = np.interp([fp, br], t, group[KNEE])
        changes[pitch] = end - start
    return pd.Series(changes, name=CHANGE).rename_axis(ID)


def coefficients(sample):
    y = sample[SPEED].to_numpy()
    base = sample[BASE].to_numpy(copy=True)
    base[:, 0] /= base[:, 0].std()
    coefficients = [fit(base, y)[0]]
    for candidate in CANDIDATES.values():
        coefficients.append(fit(np.column_stack([base, sample[candidate]]), y)[0])
    coefficients.append(fit(np.column_stack([base, sample[list(CANDIDATES.values())]]), y)[0])
    return np.array(coefficients)


def main():
    poi = load(DATA / "poi/poi_metrics.csv", ["session", SPEED, GRF, TORSO, STRIDE])
    poi = poi.join(load(DATA / "metadata.csv", [MASS, HEIGHT]))
    original, paths = part_h(poi)
    geometry = output("mer_geometry", "per_pitch_mer_geometry", [LAYBACK])
    cc = pd.read_csv(HERE / "pitching_batch_cc_outputs/per_pitch.csv",
                     usecols=[ID, "window", KE])
    loss = cc.loc[cc.window.eq("fp_to_peak")].set_index(ID, verify_integrity=True)[KE]
    frame = original.join([geometry, loss, knee_change()])
    columns = [SPEED, *BASE, *CANDIDATES.values()]
    assert np.isfinite(frame[columns]).all().all(), frame[columns].isna().sum()
    means = frame.groupby("session")[columns].mean()
    assert (len(frame), len(means)) == (403, 100)
    reference = next(row for row in paths if row["model"] == f"{GRF}/jfp_pelvis_tilt"
                     and row["level"] == "between" and row["term"] == "direct")
    saved = pd.read_csv(HERE / "pitching_batch_h_outputs/estimates.csv")
    saved = saved.loc[(saved.model == reference["model"]) & (saved.level == "between")
                      & (saved.term == "direct")].iloc[0]
    endpoints = ["estimate", "low", "high"]
    np.testing.assert_allclose([reference[key] for key in endpoints],
                               saved[endpoints].to_numpy(float), atol=1e-10, rtol=0)

    point = coefficients(means)
    draws = np.random.default_rng(0).integers(len(means), size=(2000, len(means)))
    boot = np.array([coefficients(means.iloc[draw]) for draw in draws])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    np.testing.assert_allclose([point[0], low[0], high[0]],
                               saved[endpoints].to_numpy(float), atol=1e-10, rtol=0)
    shrink = 100 * (1 - point / point[0])
    shrink_low, shrink_high = np.percentile(100 * (1 - boot / boot[:, :1]),
                                            [2.5, 97.5], axis=0)
    summary = pd.DataFrame(dict(
        model=["baseline", *CANDIDATES, "all"], braking_mph_per_sd=point,
        braking_low=low, braking_high=high, shrink_pct=shrink,
        shrink_low=shrink_low, shrink_high=shrink_high,
        pitchers=len(means), pitches=len(frame),
    ))

    split = []
    groups = np.array_split(np.random.default_rng(25).permutation(means.index.to_numpy()), 2)
    for number, group in enumerate(groups, 1):
        sample = means.loc[group]
        split.append(dict(half=number, pitchers=len(sample),
                          pitches=int(frame.session.isin(group).sum()),
                          braking_mph_per_sd=coefficients(sample)[-1]))
    out = HERE / "pitching_batch_cj_outputs"
    out.mkdir(exist_ok=True)
    frame[["session", *columns]].to_csv(out / "per_pitch.csv")
    summary.to_csv(out / "shrink.csv", index=False)
    pd.DataFrame(split).to_csv(out / "split_half.csv", index=False)
    print("Original H estimate and 95% CI reproduced; 403 pitches, 100 pitchers.")
    for row in summary.itertuples():
        print(f"{row.model}: {row.braking_mph_per_sd:+.3f}, "
              f"{row.shrink_pct:+.1f}% [{row.shrink_low:+.1f}, {row.shrink_high:+.1f}]")
    for row in split:
        print(f"Half {row['half']}: {row['braking_mph_per_sd']:+.3f} mph/SD")


if __name__ == "__main__":
    main()
