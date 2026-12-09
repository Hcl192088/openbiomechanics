"""Separate early glove work from late pitching-shoulder transfer."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_t import (
    BR, DATA, FP, GLOVE, ID, PY, TRANSFER, groups, positive, window,
)

OUT = PY / "pitching_batch_bw2_outputs"
SESSION = "session"
MASS, HEIGHT = "session_mass_kg", "session_height_m"
X, Y = "glove_early_Jkg", "throwing_late_Jkg"
EARLY = "throwing_early_Jkg"
VELO = "torso_velo_z"


def assemble():
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[ID, SESSION, FP, "shoulder_transfer_fp_br"],
                      dtype={ID: str, SESSION: str}).set_index(ID, verify_integrity=True)
    meta = pd.read_csv(DATA / "metadata.csv", usecols=[ID, SESSION, MASS, HEIGHT],
                       dtype={ID: str, SESSION: str}).set_index(ID, verify_integrity=True)
    reference = pd.read_csv(PY / "pitching_batch_t_outputs/glove_pitches.csv",
                            usecols=[ID, "pre_Jkg", "peak_ms"], dtype={ID: str}).set_index(
                                ID, verify_integrity=True)
    energy = groups("energy_flow", FP, BR, GLOVE, *TRANSFER)
    velocity = groups("joint_velos", VELO)
    assert len(poi) == 411 and poi.session.nunique() == 100
    assert set(energy) == set(velocity) == set(poi.index)
    assert poi.session.equals(meta.loc[poi.index, SESSION])
    assert np.isfinite(meta.loc[poi.index, [MASS, HEIGHT]]).all().all()
    assert meta.loc[poi.index, MASS].gt(0).all()

    rows, excluded, full_transfer = [], [], {}
    for pitch, signal in energy.items():
        fp, br = signal[[FP, BR]].iloc[0]
        np.testing.assert_allclose(fp, poi.at[pitch, FP], rtol=0, atol=1e-9)
        t, values = window(signal, fp, br, TRANSFER)
        throwing = values.sum(axis=1)
        full_transfer[pitch] = positive(t, throwing)
        vt, vv = window(velocity[pitch], fp, br, [VELO])
        peak_i = vv[:, 0].argmax()
        peak = vt[peak_i]
        if not fp < peak < br:
            excluded.append({ID: pitch, "reason": "torso peak at FP or BR"})
            continue

        mass = meta.at[pitch, MASS]
        early_t, early = window(signal, fp, peak, [GLOVE, *TRANSFER])
        late_t, late = window(signal, peak, br, TRANSFER)
        gt, glove = window(signal, fp, br, [GLOVE])
        glove_peak = gt[glove[:, 0].argmax()]
        throwing_peak = t[throwing.argmax()]
        early_j = positive(early_t, early[:, 1:].sum(axis=1))
        late_j = positive(late_t, late.sum(axis=1))
        np.testing.assert_allclose(early_j + late_j, full_transfer[pitch], atol=1e-8)
        rows.append({
            ID: pitch, SESSION: poi.at[pitch, SESSION], MASS: mass, HEIGHT: meta.at[pitch, HEIGHT],
            FP: fp, BR: br, "torso_peak_time": peak, "torso_peak_deg_s": vv[peak_i, 0],
            X: np.trapezoid(early[:, 0], early_t) / mass, EARLY: early_j / mass, Y: late_j / mass,
            "glove_peak_time": glove_peak, "throwing_peak_time": throwing_peak,
            "lag_ms": 1000 * (throwing_peak - glove_peak),
        })

    pitches = pd.DataFrame(rows).set_index(ID, verify_integrity=True)
    assert set(reference.index).issubset(pitches.index)
    matched = pitches.loc[reference.index]
    np.testing.assert_allclose(matched[X], reference.pre_Jkg, atol=1e-9)
    np.testing.assert_allclose(1000 * (matched.torso_peak_time - matched[FP]),
                               reference.peak_ms, atol=1e-9)
    official = poi.shoulder_transfer_fp_br
    reconstructed = pd.Series(full_transfer).loc[official.index]
    agreement = reconstructed.corr(official)
    mae = (reconstructed - official).abs().mean()
    assert agreement > .998 and mae < 1
    return pitches, pd.DataFrame(excluded, columns=[ID, "reason"]), agreement, mae, len(matched)


def correlation(values):
    pair = values[:, :2]
    if values.shape[1] > 2:
        design = np.column_stack([np.ones(len(values)), values[:, 2:]])
        pair = pair - design @ np.linalg.lstsq(design, pair, rcond=None)[0]
    return np.corrcoef(pair.T)[0, 1]


def estimate(label, clusters):
    rng = np.random.default_rng(0)
    n = len(clusters)
    draws = [correlation(np.concatenate([clusters[i] for i in rng.integers(n, size=n)]))
             for _ in range(2000)]
    assert np.isfinite(draws).all()
    lo, hi = np.quantile(draws, [.025, .975])
    values = np.concatenate(clusters)
    return dict(model=label, pitchers=n, pitches=len(values), r=correlation(values), lo=lo, hi=hi)


def main():
    pitches, excluded, agreement, mae, matched_n = assemble()
    means = pitches.groupby(SESSION)[[X, Y, HEIGHT, MASS, "torso_peak_deg_s", EARLY]].mean()
    confounds = [HEIGHT, MASS, "torso_peak_deg_s"]
    models = [
        ("between", []),
        ("between_size_and_speed", confounds),
        ("between_early_throwing", [EARLY]),
        ("between_all_controls", [*confounds, EARLY]),
    ]
    stats = []
    for label, controls in models:
        row = estimate(label, list(means[[X, Y, *controls]].to_numpy()[:, None, :]))
        row["pitches"] = len(pitches)
        stats.append(row)

    repeated = pitches.groupby(SESSION).filter(lambda group: len(group) >= 2)
    groups_xy = repeated.groupby(SESSION)[[X, Y]]
    centered = {key: (group - group.mean()).to_numpy() for key, group in groups_xy}
    order = np.random.default_rng(3).permutation(list(centered))
    stats.append(estimate("within", list(centered.values())))
    for half, sessions in enumerate(np.array_split(order, 2), start=1):
        stats.append(estimate(f"within_half_{half}", [centered[key] for key in sessions]))
        means.loc[sessions, "within_half"] = half

    lag = pitches.lag_ms
    timing = pd.DataFrame([{
        "pitches": len(lag), "median_ms": lag.median(), "q1_ms": lag.quantile(.25),
        "q3_ms": lag.quantile(.75), "glove_leads": lag.gt(1e-7).sum(),
        "ties": lag.abs().le(1e-7).sum(), "throwing_leads": lag.lt(-1e-7).sum(),
        "fp_br_transfer_validation_r": agreement, "fp_br_transfer_validation_mae_J": mae,
        "prior_glove_work_matches": matched_n,
        "glove_peak_at_fp": pitches.glove_peak_time.eq(pitches[FP]).sum(),
        "glove_peak_at_br": pitches.glove_peak_time.eq(pitches[BR]).sum(),
        "throwing_peak_at_fp": pitches.throwing_peak_time.eq(pitches[FP]).sum(),
        "throwing_peak_at_br": pitches.throwing_peak_time.eq(pitches[BR]).sum(),
    }])
    stats = pd.DataFrame(stats)
    OUT.mkdir(exist_ok=True)
    pitches.to_csv(OUT / "per_pitch.csv")
    excluded.to_csv(OUT / "excluded.csv", index=False)
    means.to_csv(OUT / "pitcher_means.csv")
    stats.to_csv(OUT / "correlations.csv", index=False)
    timing.to_csv(OUT / "timing.csv", index=False)
    print(stats.round(4).to_string(index=False))
    print(timing.round(4).to_dict("records")[0])
    print(f"Boundary exclusions: {len(excluded)}")


if __name__ == "__main__":
    main()
