"""Round bx: pitcher-level tests of height moderation in separation and speed."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ghi import DATA, HERE, HEIGHT, MASS, SPEED, fit, load, output

OUT = HERE / "pitching_batch_bx_outputs"
SEP = "sep_max"
GRF = "lead_grf_mag_max"
TORSO = "max_torso_rotational_velo"


def summarize(frame, label, statistic):
    values = frame.to_numpy()
    n = len(values)
    rng = np.random.default_rng(0)
    boot = [statistic(values[draw]) for draw in rng.integers(n, size=(2000, n))]
    low, high = np.percentile(boot, [2.5, 97.5])
    loo = np.array([statistic(np.delete(values, i, axis=0)) for i in range(n)])
    estimate = statistic(values)
    assert np.isfinite([estimate, low, high, *loo]).all()
    return dict(model=label, pitchers=n, estimate=estimate, low=low, high=high,
                loo_min=loo.min(), loo_max=loo.max(),
                loo_min_omitted=frame.index[loo.argmin()],
                loo_max_omitted=frame.index[loo.argmax()])


def interaction(frame, label, predictor, outcome, scale):
    def statistic(values):
        x, y, height, mass, age = values.T
        x = x / scale
        return fit(np.column_stack([x, x * height, height, mass, age]), y)[1]

    return summarize(frame[[predictor, outcome, "height_in_centered", MASS, "age_yrs"]],
                     label, statistic)


def main():
    pitches = load(DATA / "poi/poi_metrics.csv", [
        "session", SPEED, "max_rotation_hip_shoulder_separation",
        TORSO, "stride_length", GRF,
    ]).join(load(DATA / "metadata.csv", [MASS, HEIGHT, "age_yrs"]))
    sep = output("external_hss_claims", "item3_per_pitch", [SEP, "avg_close", "peak_close"])
    assert pitches.index.difference(sep.index).empty
    pitches = pitches.join(sep)
    np.testing.assert_allclose(pitches[SEP], pitches.max_rotation_hip_shoulder_separation,
                               atol=.001)
    assert np.isfinite(pitches.drop(columns=["session", GRF])).all().all()
    assert pitches.session.notna().all()
    assert (pitches.groupby("session")[HEIGHT].nunique() == 1).all()
    pitches["height_in_centered"] = pitches[HEIGHT] / .0254 - 73
    # POI stride_length is already expressed as a fraction of body height.
    pitches["stride_per_height"] = pitches.stride_length
    pitches["grf_n_per_kg"] = pitches[GRF] / pitches[MASS]
    groups = pitches.groupby("session")
    pitchers = groups.mean()
    pitchers["pitches"] = groups.size()
    pitchers["grf_pitches"] = groups[GRF].count()
    below = pitchers.loc[pitchers[SEP] <= 37]
    grf = pitchers.loc[pitchers.grf_pitches > 0]
    rows = [
        interaction(pitchers, "speed_full", SEP, SPEED, 10),
        interaction(below, "speed_sep_le_37", SEP, SPEED, 10),
        interaction(pitchers, "average_closing", SEP, "avg_close", 10),
        interaction(pitchers, "peak_closing", SEP, "peak_close", 10),
        interaction(pitchers, "torso_peak", SEP, TORSO, 10),
        interaction(pitchers, "stride_speed", "stride_per_height", SPEED, .1),
        interaction(grf, "grf_speed", "grf_n_per_kg", SPEED, 1),
    ]

    def height_slope(values):
        height, separation = values.T
        return fit(height[:, None], separation)[0]

    rows.append(summarize(pitchers[["height_in_centered", SEP]],
                          "separation_per_inch_unadjusted", height_slope))
    height = pitchers[HEIGHT]
    bins = [("<72", height < 1.8288), ("72–74", height.between(1.8288, 1.8796)),
            (">74", height > 1.8796)]
    distribution = []
    for label, mask in bins:
        values = pitchers.loc[mask, SEP]
        q1, median, q3 = values.quantile([.25, .5, .75])
        distribution.append(dict(height_group=label, pitchers=len(values),
                                 q1=q1, median=median, q3=q3,
                                 above_37=int((values > 37).sum())))

    OUT.mkdir(exist_ok=True)
    estimates = pd.DataFrame(rows)
    estimates.to_csv(OUT / "estimates.csv", index=False)
    pd.DataFrame(distribution).to_csv(OUT / "height_distribution.csv", index=False)
    pitchers.to_csv(OUT / "pitcher_summary.csv")
    print(f"{len(pitches)} pitches / {len(pitchers)} pitchers; GRF "
          f"{pitchers.grf_pitches.sum()} pitches / {len(grf)} pitchers")
    for row in rows:
        print("{model} n={pitchers}: {estimate:+.3f} [{low:+.3f}, {high:+.3f}] "
              "LOO [{loo_min:+.3f}, {loo_max:+.3f}]".format(**row))
    for row in distribution:
        print("{height_group}: median {median:.2f} [{q1:.2f}, {q3:.2f}], "
              ">37: {above_37}/{pitchers}".format(**row))


if __name__ == "__main__":
    main()

