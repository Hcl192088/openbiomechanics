"""Batch ci: MER lab layback in the original within-pitcher speed model."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_w as w
from analyze_pitching_batch_bl import oof_cv

LAYBACK = "layback_lab_deg"
TILT = "torso_forward_tilt_mer"
GLOVE = "glove_pre_Wkg"
MER = "mer_deg"
OUT = w.HERE / "pitching_batch_ci_outputs"


def cluster_indices(sessions):
    blocks = [np.flatnonzero(sessions == s) for s in np.unique(sessions)]
    draws = np.random.default_rng(0).integers(len(blocks), size=(2000, len(blocks)))
    return [np.concatenate([blocks[k] for k in draw]) for draw in draws]


def interval(draws):
    return dict(zip(("lo", "hi"), np.percentile(draws, [2.5, 97.5])))


def r2(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def overlap(values):
    pair = values[:, :2]
    controls = np.column_stack([np.ones(len(values)), values[:, 2:]])
    residuals = pair - controls @ np.linalg.lstsq(controls, pair, rcond=None)[0]
    return np.corrcoef(residuals, rowvar=False)[0, 1]


def layback_slope(values):
    x, y = values[:, :-1], values[:, -1]
    sd = x.std(axis=0)
    design = np.column_stack([np.ones(len(x)), (x - x.mean(axis=0)) / sd])
    return np.linalg.lstsq(design, y, rcond=None)[0][-1] / sd[-1]


def main():
    base, _ = w.check_and_load()
    geom = pd.read_csv(
        w.HERE / "mer_geometry_outputs/per_pitch_mer_geometry.csv",
        usecols=[w.ID, w.SESSION, "max_shoulder_external_rotation", LAYBACK, TILT],
        dtype={w.ID: str, w.SESSION: str},
    )
    df = base.merge(geom, on=[w.ID, w.SESSION], how="inner", validate="one_to_one")
    assert len(df) == len(base), "MER geometry is missing original model pitches"
    assert np.isfinite(df[[LAYBACK, TILT]].to_numpy()).all(), "Missing MER geometry values"
    np.testing.assert_allclose(df[MER], df["max_shoulder_external_rotation"], atol=1e-9, rtol=0)

    sessions = df[w.SESSION].to_numpy()
    roster = np.unique(sessions)
    cols = [*w.PREDICTORS, LAYBACK, TILT, w.OUTCOME]
    centered = df[cols] - df.groupby(w.SESSION)[cols].transform("mean")
    y = centered[w.OUTCOME].to_numpy()
    draws = cluster_indices(sessions)
    models = {
        "W11": w.PREDICTORS,
        "add_layback": [*w.PREDICTORS, LAYBACK],
        "replace_mer": [c for c in w.PREDICTORS if c != MER] + [LAYBACK, TILT],
    }

    predictions = {name: oof_cv(sessions, centered[x].to_numpy(), y) for name, x in models.items()}
    cv_rows = []
    for name, pred in predictions.items():
        cv = r2(y, pred)
        boot = np.array([r2(y[i], pred[i]) for i in draws])
        if name == "W11":
            reference, reference_boot = cv, boot
            original, _ = w.pitcher_grouped_cv(sessions, centered[w.PREDICTORS].to_numpy(), y, [
                d for d in np.random.default_rng(w.SEED).integers(len(roster), size=(w.N_BOOT, len(roster)))
            ])
            np.testing.assert_allclose(
                [cv, *interval(boot).values()],
                [original[key] for key in ("cv5_r2", "cv5_r2_lo", "cv5_r2_hi")],
                atol=1e-12, rtol=0,
            )
        ci, delta_ci = interval(boot), interval(boot - reference_boot)
        cv_rows.append(dict(model=name, n_predictors=len(models[name]), n_pitches=len(y),
                            n_pitchers=len(roster), cv_r2=cv, cv_lo=ci["lo"], cv_hi=ci["hi"],
                            delta=cv-reference, delta_lo=delta_ci["lo"], delta_hi=delta_ci["hi"]))

    controls = [c for c in w.PREDICTORS if c != GLOVE]
    pair = centered[[LAYBACK, GLOVE, *controls]].to_numpy()
    overlap_row = dict(
        within_r=np.corrcoef(pair[:, :2], rowvar=False)[0, 1],
        within_partial_r=overlap(pair), **interval([overlap(pair[i]) for i in draws]),
        controls=";".join(controls),
    )
    coeff_data = centered[[*models["add_layback"], w.OUTCOME]].to_numpy()
    halves = np.array_split(np.random.default_rng(23).permutation(roster), 2)
    coefficient_rows = []
    for label, group in zip(("all", "half1", "half2"), [roster, *halves]):
        mask = np.isin(sessions, group)
        values = coeff_data[mask]
        coefficients = [layback_slope(values[i]) for i in cluster_indices(sessions[mask])]
        coefficient_rows.append(dict(sample=label, n_pitches=len(values), n_pitchers=len(group),
                                     mph_per_deg=layback_slope(values), **interval(coefficients)))

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(OUT / "model_cv.csv", index=False)
    pd.DataFrame([overlap_row]).to_csv(OUT / "glove_overlap.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(OUT / "layback_split.csv", index=False)
    print(f"Matched {len(y)} of {len(base)} original pitches / {len(roster)} pitchers; W CV verified.")
    for row in cv_rows:
        print("{model}: CV R2 {cv_r2:+.6f} [{cv_lo:+.6f}, {cv_hi:+.6f}]; "
              "delta {delta:+.6f} [{delta_lo:+.6f}, {delta_hi:+.6f}]".format(**row))
    print("Glove overlap: marginal {within_r:+.4f}; partial {within_partial_r:+.4f} "
          "[{lo:+.4f}, {hi:+.4f}]".format(**overlap_row))
    for row in coefficient_rows:
        print("{sample}: {n_pitches}/{n_pitchers}, {mph_per_deg:+.4f} mph/deg "
              "[{lo:+.4f}, {hi:+.4f}]".format(**row))


if __name__ == "__main__":
    main()
