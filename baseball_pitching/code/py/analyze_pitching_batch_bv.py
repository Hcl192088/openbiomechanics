"""BV: fixed predictors of between-pitcher shoulder transfer per kg."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

from analyze_pitching_batch_bt import DATA, ID, PY, SPEED, loo, r2
from analyze_pitching_batch_bu import bootstrap_indices
from analyze_pitching_batch_t import BR, FP, groups, window

OUT = PY / "pitching_batch_bv_outputs"
MASS = "session_mass_kg"
HEIGHT = "session_height_m"
PEAK = "max_torso_rotational_velo"
SHOULDER = "shoulder_transfer_Jkg"
ELBOW = "elbow_transfer_Jkg"
HAND = "peak_hand_m_s"
POWER = "thorax_shoulder_out_Wkg"
THORAX = "thorax_dist_seg_pwr"
SOURCES = {
    "thorax_rot_ke_gain_Jkg": ("pitching_batch_glove_outputs/per_pitch.csv", "thorax_rot_ke_gain_Jkg"),
    "front_hip_work_Jkg": ("pitching_batch_q_outputs/airborne_per_pitch.csv", "work_j_kg"),
    "peak_close_deg_s": ("external_hss_claims_outputs/item3_per_pitch.csv", "peak_close"),
    "glove_work_Jkg": ("pitching_batch_t_outputs/glove_pitches.csv", "pre_Jkg"),
    HAND: ("hand_velocity_link_chain_outputs/link_terms_at_br.csv", "hand_vx"),
}
UPSTREAM = [PEAK, "thorax_rot_ke_gain_Jkg", "lead_grf_Nkg", "stride_length",
            "front_hip_work_Jkg", "peak_close_deg_s", "glove_work_Jkg", POWER, HEIGHT, MASS]


def read(path, *columns):
    return pd.read_csv(path, usecols=[ID, *columns], dtype={ID: str}).set_index(
        ID, verify_integrity=True)


def assemble():
    pitches = read(DATA / "poi/poi_metrics.csv", "session", SPEED, PEAK, FP,
                   "lead_grf_mag_max", "stride_length", "shoulder_transfer_fp_br",
                   "elbow_transfer_fp_br")
    assert len(pitches) == 411 and pitches.session.nunique() == 100
    meta = read(DATA / "metadata.csv", "session", MASS, HEIGHT).reindex(pitches.index)
    assert pitches.session.equals(meta.pop("session"))
    assert np.isfinite(meta).all().all() and meta[MASS].gt(0).all()
    pitches = pitches.join(meta)
    for new, raw in [(SHOULDER, "shoulder_transfer_fp_br"), (ELBOW, "elbow_transfer_fp_br"),
                     ("lead_grf_Nkg", "lead_grf_mag_max")]:
        pitches[new] = pitches[raw] / pitches[MASS]
    for name, (file, column) in SOURCES.items():
        source = read(PY / file, column)[column]
        assert source.index.isin(pitches.index).all()
        pitches[name] = source
    power_signal = groups("energy_flow", FP, BR, THORAX)
    assert set(power_signal) == set(pitches.index)
    power = {}
    for pitch, signal in power_signal.items():
        fp, br = signal[[FP, BR]].iloc[0]
        np.testing.assert_allclose(fp, pitches.at[pitch, FP], atol=1e-9, rtol=0)
        t, values = window(signal, fp, br, [THORAX])
        power[pitch] = -np.trapezoid(values[:, 0], t) / (br - fp) / pitches.at[pitch, MASS]
    pitches[POWER] = pd.Series(power)
    assert np.isfinite(pitches[[SPEED, HAND, SHOULDER, ELBOW, POWER]]).all().all()
    return pitches


def correlation(frame, x, y):
    pair = frame[[x, y]].dropna().to_numpy()
    r, p = pearsonr(*pair.T)
    sampled = pair[bootstrap_indices(len(pair))]
    centered = sampled - sampled.mean(axis=1, keepdims=True)
    a, b = centered.transpose(2, 0, 1)
    draws = np.sum(a * b, axis=1) / np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    assert np.isfinite(draws).all()
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(n=len(pair), r=r, lo=lo, hi=hi, p=p)


def pair_stats(pitches, means, x, y):
    pair = pitches[["session", x, y]].dropna()
    by_pitcher = pair.groupby("session")
    repeated = pair.loc[by_pitcher[x].transform("size").ge(2)]
    values = repeated[[x, y]]
    centered = values - repeated.groupby("session")[[x, y]].transform("mean")
    within = centered[x].corr(centered[y]) if centered[x].std() > 1e-12 else np.nan
    return dict(x=x, y=y, **correlation(means, x, y), pitches=len(pair),
                within_r=within, within_n=repeated.session.nunique(), within_pitches=len(repeated))


def main():
    pitches = assemble()
    numeric = [SPEED, HAND, SHOULDER, ELBOW, *UPSTREAM]
    means = pitches.groupby("session")[numeric].mean()
    outcomes = pd.DataFrame([pair_stats(pitches, means, x, y)
                             for x in [ELBOW, SHOULDER] for y in [HAND, SPEED]])
    screen = pd.DataFrame([pair_stats(pitches, means, x, SHOULDER) for x in UPSTREAM])
    screen["q_bh"] = multipletests(screen.p, method="fdr_bh")[1]
    screen = screen.sort_values("r", key=abs, ascending=False, kind="stable")

    order = np.random.default_rng(2).permutation(len(means))
    first, second = (means.iloc[half] for half in np.array_split(order, 2))
    selection = pd.DataFrame({x: correlation(first, x, SHOULDER) for x in UPSTREAM}).T
    top = selection.sort_values("r", key=abs, ascending=False, kind="stable").head(3)
    check = pd.DataFrame({x: correlation(second, x, SHOULDER) for x in top.index}).T
    split = top.add_suffix("_first").join(check.add_suffix("_second"))
    split["confirmed"] = (split.r_first * split.r_second > 0) & (split.lo_second * split.hi_second > 0)

    matched = means.dropna(subset=[*UPSTREAM, SHOULDER]).copy()
    y = matched[SHOULDER].to_numpy()
    models = {"all": UPSTREAM, "without_shoulder_interface": [x for x in UPSTREAM if x != POWER]}
    cv_rows = []
    for name, columns in models.items():
        pred, base = loo(matched[columns].to_numpy(), y)
        cv_rows.append(dict(model=name, n=len(y), predictors=len(columns),
                            cv_r2=r2(y, pred, base, np.arange(len(y))),
                            rmse_Jkg=np.sqrt(np.mean((y - pred) ** 2))))
        means[f"oof_{name}"] = pd.Series(pred, index=matched.index)
    cv = pd.DataFrame(cv_rows)
    means["half"] = np.where(means.index.isin(first.index), 1, 2)
    OUT.mkdir(exist_ok=True)
    outcomes.to_csv(OUT / "outcome_proximity.csv", index=False)
    screen.to_csv(OUT / "upstream_screen.csv", index=False)
    split.to_csv(OUT / "split_half_top3.csv", index_label="x")
    cv.to_csv(OUT / "lopo_cv.csv", index=False)
    means.to_csv(OUT / "pitcher_means.csv")
    print(outcomes[["x", "y", "n", "pitches", "r"]].round(4).to_string(index=False))
    print(screen[["x", "r", "lo", "hi", "q_bh"]].head(3).round(5).to_string(index=False))
    print(split[["r_first", "r_second", "confirmed"]].round(4).to_string())
    print(cv.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
