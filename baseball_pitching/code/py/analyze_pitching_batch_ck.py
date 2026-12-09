"""CK: stride and lead force links, and attenuation of the AD late-slowing association."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_by import estimate
from analyze_pitching_batch_cc import LOSS as KE, partial_corr
from analyze_pitching_batch_ghi import HERE, ID, SPEED, fit, load, output

OUT = HERE / "pitching_batch_ck_outputs"
STRIDE, FORCE, TORSO = "stride_length", "lead_Nkg", "max_torso_rotational_velo"
LEAN, LOSS = "vx_sagittal_lean", "trunk_base_vx_loss_fp_br"
LATE, LAYBACK = "late_slow", "layback_lab_deg"
AD_CONTROLS = ["entry", "early_ms", "ground_ms", "mer_ms", "early_slow"]
METRICS = ["partial_r", "mph_per_m_s", "attenuation_pct", "candidate_vs_late_r",
           "candidate_vs_speed_given_late_r"]


def eligible(frame):
    return frame.loc[frame.groupby("session").session.transform("size").ge(2)]


def attenuation_stat(values):
    base = values[:, :-1]
    candidate = values[:, -1:]
    added = np.column_stack([base[:, 2:], candidate])
    b0 = fit(base[:, [0, *range(2, base.shape[1])]], base[:, 1])[0]
    b1 = fit(np.column_stack([base[:, 0], added]), base[:, 1])[0]
    return [partial_corr(values), b1, 100 * (1 - b1 / b0),
            partial_corr(np.column_stack([base[:, 0], candidate, base[:, 2:]])),
            partial_corr(np.column_stack([candidate, base[:, 1], base[:, 0], base[:, 2:]]))]


def baseline_stat(values):
    return [partial_corr(values), fit(np.delete(values, 1, axis=1), values[:, 1])[0]]


def summarize(frame, columns, level, stat, names, model):
    point, low, high, pitches, pitchers = estimate(frame, columns, level, stat)
    return pd.DataFrame(dict(model=model, level=level, metric=names, estimate=point, low=low,
                             high=high, pitches=pitches, pitchers=pitchers))


def halves(frame):
    sessions = np.random.default_rng(26).permutation(sorted(frame.session.unique()))
    for number, group in enumerate(np.array_split(sessions, 2), 1):
        yield number, frame.loc[frame.session.isin(group)]


def main():
    predictors = [STRIDE, FORCE, TORSO]
    ao = output("pitching_batch_ao", "q108_stride_trunk_pitches",
                ["session", *predictors, LEAN, LOSS, "included", "within_included"])
    upstream = ao.loc[ao.included]
    within = eligible(upstream)
    assert (len(upstream), upstream.session.nunique(), len(within)) == (403, 100, 402)
    assert within.index.equals(ao.index[ao.within_included])

    base_cols = [LATE, SPEED, *AD_CONTROLS]
    ad = output("pitching_batch_ad", "q60_late_slow_pitches", ["session", *base_cols])
    cc = pd.read_csv(HERE / "pitching_batch_cc_outputs/per_pitch.csv",
                     usecols=[ID, "window", KE])
    loss = cc.loc[cc.window.eq("fp_to_peak")].set_index(ID, verify_integrity=True)[KE]
    geometry = output("mer_geometry", "per_pitch_mer_geometry", [LAYBACK])
    assert len(loss) == len(geometry) == 411
    assert np.isclose(estimate(ad, base_cols, "within", partial_corr)[0], .14325534724105465)
    joined = ad.join([loss, geometry])
    late = eligible(joined.dropna(subset=[KE, LAYBACK]))
    assert np.isfinite(late[[*base_cols, KE, LAYBACK]]).all().all()

    upstream_results, split = [], []
    for target in [LEAN, LOSS]:
        for x in [STRIDE, FORCE]:
            columns = [x, target, *[term for term in predictors if term != x]]
            model = f"{x} / {target}"
            for level, sample in [("between", upstream), ("within", within)]:
                upstream_results.append(summarize(sample, columns, level, partial_corr,
                                                  ["partial_r"], model))
            for half, sample in halves(within):
                split.append(summarize(sample, columns, "within", partial_corr,
                                       ["partial_r"], model).assign(half=half))

    attenuation = [summarize(late, base_cols, "within", baseline_stat, METRICS[:2], "AD baseline")]
    for candidate in [LAYBACK, KE]:
        attenuation.append(summarize(late, [*base_cols, candidate], "within", attenuation_stat,
                                     METRICS, candidate))
    for half, sample in halves(late):
        split.append(summarize(sample, base_cols, "within", baseline_stat,
                               METRICS[:2], "AD baseline").assign(half=half))

    OUT.mkdir(exist_ok=True)
    pd.concat(upstream_results).to_csv(OUT / "upstream.csv", index=False)
    pd.concat(attenuation).to_csv(OUT / "attenuation.csv", index=False)
    pd.concat(split).to_csv(OUT / "split_half.csv", index=False)
    audit = ao.join(joined.drop(columns="session"), how="outer")
    audit["attenuation_included"] = audit.index.isin(late.index)
    audit.to_csv(OUT / "per_pitch.csv")
    print(f"AO membership and AD baseline verified; common AD sample {len(late)} pitches / "
          f"{late.session.nunique()} pitchers.")


if __name__ == "__main__":
    main()
