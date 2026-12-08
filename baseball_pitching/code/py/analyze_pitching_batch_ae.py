"""Locked shoulder-chain analysis and four broader OBP questions."""
import argparse

import numpy as np
import pandas as pd

from analyze_pitching_batch_t import (
    BR, FP, GLOVE, ID, MER, OUT as PRIOR, PY, SHOULDER, SPEED,
    groups, load, positive, window,
)
from analyze_pitching_batch_z import read, w

OUT = PY / "pitching_batch_ae_outputs"
MASS = "session_mass_kg"
HEIGHT = "session_height_m"
STRIDE = "stride_length"
GRF = "lead_grf_mag_max"
TORSO = "max_torso_rotational_velo"
PELVIS = "max_pelvis_rotational_velo"
PREDICTORS = [HEIGHT, MASS, STRIDE, "grf_Nkg", PELVIS, TORSO]
WRIST = [f"wrist_jc_{axis}" for axis in "xyz"]


def save(data, name):
    data.to_csv(OUT / f"{name}.csv", index=False)


def fit(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def partial(data, source, target, controls=()):
    x = data[[source, target]].to_numpy()
    if controls:
        z = data[list(controls)].to_numpy()
        x -= z @ fit(z, x)
    return np.corrcoef(x.T)[0, 1]


def estimates(frame, mode, metric):
    columns = frame.columns.drop("session")
    grouped = frame.groupby("session", sort=True)[list(columns)]
    if mode == "between":
        blocks = [row[None, :] for row in grouped.mean(numeric_only=True).to_numpy()]
    else:
        blocks = [g.to_numpy() - g.to_numpy().mean(axis=0)
                  for _, g in grouped if len(g) >= 2]

    def compute(indices):
        values = np.concatenate([blocks[i] for i in indices])
        return metric(pd.DataFrame(values - values.mean(axis=0), columns=columns))

    n = len(blocks)
    point = compute(range(n))
    rng = np.random.default_rng(0)
    draws = [compute(rng.integers(n, size=n)) for _ in range(2000)]
    ci = np.quantile(pd.DataFrame(draws)[list(point)], [.025, .975], axis=0)
    return pd.DataFrame(dict(term=list(point), estimate=list(point.values()),
                             low=ci[0], high=ci[1], mode=mode, pitchers=n,
                             pitches=sum(len(g) for _, g in grouped
                                         if mode == "between" or len(g) >= 2)))


def path(frame):
    equations = [
        ("flexion", "alignment", ("late_ms",)),
        ("flexion", "work", ("late_ms",)),
        ("work", "gain", ("flexion", "start", "late_ms", "post_ms")),
        ("gain", SPEED, ("flexion", "work", "start", "late_ms", "post_ms")),
    ]
    result = {}
    betas = []
    standardized = frame / frame.std(ddof=0)
    for source, target, controls in equations:
        result[f"{source}->{target}"] = partial(frame, source, target, controls)
        betas.append(fit(standardized[[source, *controls]], standardized[target])[0])
    result["chain_product"] = np.prod(betas[1:])
    return result


def confirm(poi):
    base = read(PY / "pitching_batch_ab_outputs", "q45",
                ("flexion", "signed_jfp", "signed_alignment", "cut_s", "power_scale"))
    frames = groups("landmarks", FP, MER, BR, *WRIST)
    assert set(base.index) == set(frames) == set(poi.index)
    rows = []
    for key, g in frames.items():
        t = g.time.to_numpy()
        fp, mer, br = [w.prior.event_index(t, g[event].iloc[0]) for event in (FP, MER, BR)]
        cut = (fp + mer) // 2
        np.testing.assert_allclose(base.at[key, "cut_s"], t[cut], atol=1e-10, rtol=0)
        assert mer + 2 < br - 1 and base.at[key, "power_scale"] > 0
        wrist = g[WRIST].to_numpy()
        initial = np.linalg.norm(wrist[mer+2] - wrist[mer+1]) / (t[mer+2] - t[mer+1])
        release = np.linalg.norm(wrist[br] - wrist[br-1]) / (t[br] - t[br-1])
        rows.append({ID: key, "start": initial, "gain": release-initial,
                     "late_ms": 1000*(t[mer]-t[cut]), "post_ms": 1000*(t[br]-t[mer])})
    data = (pd.DataFrame(rows).set_index(ID).join(base[["flexion", "signed_jfp", "signed_alignment"]])
            .rename(columns={"signed_jfp": "work", "signed_alignment": "alignment"})
            .join(poi[["session", SPEED]]))
    assert np.isfinite(data.select_dtypes("number")).all().all()
    data = data.loc[data.session.map(data.session.value_counts()) >= 2].copy()
    sessions = np.random.default_rng(0).permutation(sorted(data.session.unique()))
    data["split"] = np.where(data.session.isin(sessions[:len(sessions)//2]), "estimate", "check")
    save(data.reset_index(), "chain_pitches")
    analyses = [estimates(data.drop(columns="split"), mode, path).assign(split="all")
                for mode in ("within", "between")]
    for half in ("estimate", "check"):
        subset = data.loc[data.split == half].drop(columns="split")
        analyses.append(estimates(subset, "within", path).assign(split=half))
    results = pd.concat(analyses, ignore_index=True)
    save(results, "chain_summary")
    print(results.loc[results["mode"] == "within",
                      ["split", "term", "estimate", "low", "high"]].round(3).to_string(index=False))


def relation(name, data, pairs):
    save(data.reset_index(), f"{name}_pitches")

    def metric(frame):
        return {f"{source}->{target}": partial(frame, source, target)
                for source, target in pairs}

    summaries = pd.concat([estimates(data, mode, metric) for mode in ("between", "within")])
    save(summaries, f"{name}_summary")
    print(name, summaries[["mode", "estimate", "low", "high", "pitches", "pitchers"]]
          .round(3).to_dict("records"))


def between_model(data):
    save(data.reset_index(), "model_pitches")
    means = data.groupby("session")[[*PREDICTORS, SPEED]].mean()
    x, y = means[PREDICTORS].to_numpy(), means[SPEED].to_numpy()
    prediction = np.empty_like(y)
    baseline = np.empty_like(y)
    fold_id = np.full(len(y), -1)
    for i, test in enumerate(np.array_split(np.random.default_rng(0).permutation(len(y)), 5)):
        train = np.setdiff1d(np.arange(len(y)), test)
        center, scale = x[train].mean(axis=0), x[train].std(axis=0)
        baseline[test] = y[train].mean()
        beta = fit((x[train]-center)/scale, y[train]-baseline[test][0])
        prediction[test] = baseline[test] + (x[test]-center)/scale @ beta
        fold_id[test] = i
    save(means.assign(prediction=prediction, baseline=baseline, fold=fold_id).reset_index(),
         "model_cv_summary")

    def metric(frame):
        predictors = frame.columns.drop(SPEED)
        standardized = frame / frame.std(ddof=0)
        coefficients = fit(standardized[predictors], standardized[SPEED])
        return dict(zip(predictors, coefficients))

    for column in (HEIGHT, MASS):
        assert data.groupby("session")[column].nunique().eq(1).all()
    result = pd.concat([estimates(data, "between", metric),
                        estimates(data.drop(columns=[HEIGHT, MASS]), "within", metric)])
    save(result, "model_summary")
    print(result.round(3).to_string(index=False))

    def scores(indices):
        error = y[indices] - prediction[indices]
        null = y[indices] - baseline[indices]
        return np.array([1-(error@error)/(null@null), np.sqrt(np.mean(error**2))])

    rng = np.random.default_rng(0)
    values = scores(np.arange(len(y)))
    limits = np.quantile([scores(rng.integers(len(y), size=len(y))) for _ in range(2000)],
                         [.025, .975], axis=0)
    save(pd.DataFrame(dict(term=["cv_r2", "cv_rmse_mph"], estimate=values,
                           low=limits[0], high=limits[1])), "model_cv_metrics_summary")
    print("model CV R2/RMSE", values.round(3), limits.round(3))


def broaden(poi):
    metrics = load("poi/poi_metrics.csv", STRIDE, GRF, PELVIS, TORSO).set_index(ID, verify_integrity=True)
    meta = load("metadata.csv", MASS, HEIGHT).set_index(ID, verify_integrity=True)
    assert set(poi.index) == set(metrics.index) == set(meta.index)
    common = poi.join(metrics).join(meta)
    assert common[MASS].gt(0).all()
    common["grf_Nkg"] = common[GRF] / common[MASS]
    relation("stride", common[["session", STRIDE, "grf_Nkg"]].dropna(), [(STRIDE, "grf_Nkg")])

    glove = read(PRIOR, "glove", ("pre_Jkg", "post_Jkg"))
    glove["glove_work"] = glove.pre_Jkg + glove.post_Jkg
    relation("glove", glove[["glove_work"]].join(poi), [("glove_work", SPEED)])

    decel = read(PRIOR, "decel", ("shoulder_abs_Jkg",))
    events = groups("landmarks", FP, BR)
    energy = groups("energy_flow", SHOULDER)
    assert set(events) == set(energy) == set(poi.index)
    rows = []
    for key in decel.index:
        t, p = window(energy[key], events[key][FP].iloc[0], events[key][BR].iloc[0], [SHOULDER])
        rows.append({ID: key, "pre_abs": positive(t, -p[:, 0])/common.at[key, MASS]})
    decel = decel.join(pd.DataFrame(rows).set_index(ID)).join(poi)
    relation("followthrough", decel, [("pre_abs", "shoulder_abs_Jkg")])

    between_model(common[["session", SPEED, *PREDICTORS]].dropna())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("confirm", "broaden"))
    part = parser.parse_args().part
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", SPEED).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    {"confirm": confirm, "broaden": broaden}[part](poi)


if __name__ == "__main__":
    main()
