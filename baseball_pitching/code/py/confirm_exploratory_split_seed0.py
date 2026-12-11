"""Fixed seed-0 split-half confirmation for selected exploratory OBP claims."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

import analyze_pitching_batch_ae as ae
import analyze_pitching_batch_ao as ao
import analyze_pitching_batch_ghi as ghi
import analyze_pitching_batch_q as q


PY_DIR = Path(__file__).resolve().parent
PROJECT = PY_DIR.parents[1]
OUT = PY_DIR / "confirm_exploratory_split_seed0_outputs"
ID = "session_pitch"
SPEED = "pitch_speed_mph"
MASS = "session_mass_kg"

RESULT_COLUMNS = [
    "claim_id", "note", "level", "original_estimate_note",
    "original_estimate_reproduced", "half1_est", "half1_ci_lo",
    "half1_ci_hi", "half2_est", "half2_ci_lo", "half2_ci_hi",
    "verdict", "n_pitches", "n_pitchers", "script_source", "notes",
]
RESULTS = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_source(relative, columns):
    path = PY_DIR / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing required source: {path}")
    header = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(columns) - set(header))
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    frame = pd.read_csv(
        path, usecols=columns,
        dtype={ID: str, "session": str},
    )
    if "session" not in frame:
        raise ValueError(f"{path.name}: session column is required")
    if frame.session.isna().any():
        raise ValueError(f"{path.name}: missing session identifiers")
    return frame


def validate_sample(frame, pitches, pitchers, label):
    require(len(frame) == pitches,
            f"{label}: expected {pitches} pitches, found {len(frame)}")
    require(frame.session.nunique() == pitchers,
            f"{label}: expected {pitchers} pitchers, found {frame.session.nunique()}")


def numeric_values(frame, columns, label):
    values = frame[list(columns)].to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"{label}: required values are not all finite")


def splits():
    path = PROJECT / "data" / "poi" / "poi_metrics.csv"
    roster = pd.read_csv(path, usecols=["session"], dtype={"session": str}).session
    roster = np.sort(roster.dropna().unique())
    require(len(roster) == 100, f"Expected the 100-session project roster, found {len(roster)}")
    order = np.random.default_rng(0).permutation(roster)
    half1, half2 = np.array_split(order, 2)
    return half1, half2, pd.DataFrame({
        "session": np.r_[half1, half2],
        "half": ["half1"] * len(half1) + ["half2"] * len(half2),
    })


def sign(value):
    return int(np.sign(float(value)))


def same_rounded(value, expected, digits):
    return round(float(value), digits) == float(expected)


def result_row(claim_id, note, level, original_note, reproduced,
               full_n, full_pitchers, source, verdict, notes,
               h1=None, h2=None):
    return {
        "claim_id": str(claim_id),
        "note": note,
        "level": level,
        "original_estimate_note": original_note,
        "original_estimate_reproduced": bool(reproduced),
        "half1_est": np.nan if h1 is None else h1["estimate"],
        "half1_ci_lo": np.nan if h1 is None else h1["low"],
        "half1_ci_hi": np.nan if h1 is None else h1["high"],
        "half2_est": np.nan if h2 is None else h2["estimate"],
        "half2_ci_lo": np.nan if h2 is None else h2["low"],
        "half2_ci_hi": np.nan if h2 is None else h2["high"],
        "verdict": verdict,
        "n_pitches": int(full_n),
        "n_pitchers": int(full_pitchers),
        "script_source": source,
        "notes": notes,
    }


def add_not_reproduced(claim_id, note, level, original_note, n, pitchers,
                       source, reason):
    RESULTS.append(result_row(
        claim_id, note, level, original_note, False, n, pitchers, source,
        "NOT_REPRODUCED", reason,
    ))


def add_confirmed_metric(
    claim_id, note, level, original_note, source, frame, mode, term,
    full_estimator, half_estimator, expected=None, digits=None,
    source_estimate=None, extra_notes="",
):
    """Reproduce the original full-sample point before estimating either half."""
    n, pitchers = len(frame), frame.session.nunique()
    try:
        full = full_estimator(frame)
    except (FileNotFoundError, KeyError, ValueError, AssertionError) as error:
        add_not_reproduced(
            claim_id, note, level, original_note, n, pitchers, source,
            f"Full-sample original definition could not be reproduced: {error}",
        )
        return

    reproduced = True
    reason = ""
    if expected is not None:
        reproduced = same_rounded(full["estimate"], expected, digits)
        if not reproduced:
            reason = (
                f"Full-sample estimate {full['estimate']:.9g} does not match "
                f"the note value {expected} to {digits} decimals."
            )
    if source_estimate is not None:
        reproduced = reproduced and np.isclose(
            full["estimate"], float(source_estimate), atol=1e-10, rtol=0,
        )
        if not reproduced:
            reason = (
                f"Recomputed full-sample estimate {full['estimate']:.9g} "
                f"does not match the linked source output {source_estimate}."
            )
    if not reproduced:
        add_not_reproduced(
            claim_id, note, level, original_note, n, pitchers, source, reason,
        )
        return

    half1_sessions, half2_sessions = SPLIT1, SPLIT2
    d1 = frame.loc[frame.session.isin(half1_sessions)].copy()
    d2 = frame.loc[frame.session.isin(half2_sessions)].copy()
    try:
        h1 = half_estimator(d1)
        h2 = half_estimator(d2)
    except (FileNotFoundError, KeyError, ValueError, AssertionError) as error:
        add_not_reproduced(
            claim_id, note, level, original_note, n, pitchers, source,
            f"Split estimate could not be reproduced from the fixed model: {error}",
        )
        return

    passed = (
        sign(h1["estimate"]) == sign(full["estimate"])
        and sign(h2["estimate"]) == sign(full["estimate"])
        and (h2["low"] > 0 or h2["high"] < 0)
    )
    detail = (
        f"Original full estimate={full['estimate']:+.6f}; "
        f"half1={h1['estimate']:+.6f} [{h1['low']:+.6f}, {h1['high']:+.6f}]; "
        f"half2={h2['estimate']:+.6f} [{h2['low']:+.6f}, {h2['high']:+.6f}]."
    )
    if extra_notes:
        detail += " " + extra_notes
    RESULTS.append(result_row(
        claim_id, note, level, original_note, True, n, pitchers, source,
        "PASS" if passed else "FAIL", detail, h1, h2,
    ))


def ae_stat(frame, mode, metric, term):
    stats = ae.estimates(frame, mode, metric)
    found = stats.loc[stats.term.eq(term)]
    require(len(found) == 1, f"Expected one {term} estimate, found {len(found)}")
    row = found.iloc[0]
    return {
        "estimate": float(row.estimate), "low": float(row.low),
        "high": float(row.high),
    }


def q_stat(frame, columns, metric, mode, term):
    stats = q.bootstrap(frame, columns, metric, levels=(mode,))
    found = stats.loc[stats.level.eq(mode) & stats.metric.eq(term)]
    require(len(found) == 1, f"Expected one {mode}/{term} estimate, found {len(found)}")
    row = found.iloc[0]
    return {
        "estimate": float(row.estimate), "low": float(row.lo),
        "high": float(row.hi),
    }


def add_q_metric(claim_id, note, level, original_note, source, frame,
                 columns, metric, mode, term, expected, digits,
                 extra_notes="", source_estimate=None):
    full_fn = lambda data: q_stat(data, columns, metric, mode, term)
    half_fn = lambda data: q_stat(data, columns, metric, mode, term)
    add_confirmed_metric(
        claim_id, note, level, original_note, source, frame, mode, term,
        full_fn, half_fn, expected=expected, digits=digits,
        source_estimate=source_estimate,
        extra_notes=extra_notes,
    )


def add_ae_metric(claim_id, note, level, original_note, source, frame,
                  metric, mode, term, expected, digits, extra_notes=""):
    full_fn = lambda data: ae_stat(data, mode, metric, term)
    half_fn = lambda data: ae_stat(data, mode, metric, term)
    add_confirmed_metric(
        claim_id, note, level, original_note, source, frame, mode, term,
        full_fn, half_fn, expected=expected, digits=digits,
        extra_notes=extra_notes,
    )


def beta_metric(target, predictors):
    def metric(frame):
        x = frame[list(predictors)].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        sx, sy = x.std(axis=0), y.std()
        require((sx > 0).all() and sy > 0, "A standardized model variable has zero SD")
        zx, zy = (x - x.mean(axis=0)) / sx, (y - y.mean()) / sy
        beta = np.linalg.lstsq(
            np.column_stack([np.ones(len(zx)), zx]), zy, rcond=None,
        )[0][1:]
        return dict(zip(predictors, beta))
    return metric


def grf_cluster_stat(frame, columns, mode, metric):
    groups = [g[columns].to_numpy(dtype=float) for _, g in frame.groupby("session")]
    means = [g.mean(axis=0) for g in groups]
    if mode == "between":
        blocks = [mean[None, :] for mean in means]
    else:
        blocks = [g - mean for g, mean in zip(groups, means)]

    def evaluate(indices):
        return metric(np.concatenate([blocks[i] for i in indices], axis=0))

    point = evaluate(np.arange(len(blocks)))
    draws = np.random.default_rng(0).integers(
        len(blocks), size=(2000, len(blocks)),
    )
    sampled = np.asarray([list(evaluate(draw).values()) for draw in draws])
    low, high = np.quantile(sampled, [.025, .975], axis=0)
    terms = list(point)
    i = terms.index("lead_knee_velo_x")
    return {
        "estimate": float(point[terms[i]]),
        "low": float(low[i]), "high": float(high[i]),
    }


def q7_metric(values):
    early, duration, advance, slope, _rise, peak, _speed = values.T

    def z(a):
        return (a - a.mean(axis=0)) / a.std(axis=0)

    design = z(np.column_stack([duration, advance, slope, peak]))
    outcome = z(early)
    beta = np.linalg.lstsq(
        np.column_stack([np.ones(len(outcome)), design]), outcome, rcond=None,
    )[0]
    return {"beta_advance": beta[2]}


def grf_metric(values, predictors):
    x, y = values[:, :-1], values[:, -1]
    sx, sy = x.std(axis=0), y.std()
    require((sx > 0).all() and sy > 0, "GRF model variable has zero SD")
    x, y = (x - x.mean(axis=0)) / sx, (y - y.mean()) / sy
    beta = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), x]), y, rcond=None,
    )[0][1:]
    return dict(zip(predictors, beta))


def q8a_metric(values):
    degree, pre, post, dt_pre, dt_post, speed = values.T
    design = np.column_stack([np.ones(len(values)), dt_pre, dt_post])
    residual = values[:, :3] - design @ np.linalg.lstsq(
        design, values[:, :3], rcond=None,
    )[0]
    return {
        "r_pre": q.r(degree, pre),
        "r_post": q.r(degree, post),
        "r_pre_minus_post": q.r(degree, pre) - q.r(degree, post),
        "r_pre_adjust_time": q.r(residual[:, 0], residual[:, 1]),
        "r_post_adjust_time": q.r(residual[:, 0], residual[:, 2]),
        "r_diff_adjust_time": (
            q.r(residual[:, 0], residual[:, 1])
            - q.r(residual[:, 0], residual[:, 2])
        ),
        "r_mer_speed": q.r(degree, speed),
    }


def q8b_metric(values):
    release, mer, gain, speed = values.T
    design = np.column_stack([np.ones(len(values)), release, mer])
    residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    return {"r_pre_hand_gain__pitch_speed_mph": q.r(residual[:, 2], residual[:, 3])}


def ghi_stat(frame):
    rows = ghi.mediation(
        frame, "w_m20f",
        ["torso_peak", "peak_gap_ms", "lumbar_to_thorax_J", "hand_vx"],
        "parallel", scale=100,
    )
    found = [
        row for row in rows
        if row["level"] == "between" and row["term"] == "ab:hand_vx"
    ]
    require(len(found) == 1, f"Expected one between/ab:hand_vx estimate, found {len(found)}")
    row = found[0]
    return {
        "estimate": float(row["estimate"]), "low": float(row["low"]),
        "high": float(row["high"]),
    }


def model_metric(frame):
    predictors = [
        "session_height_m", "session_mass_kg", "stride_length", "grf_Nkg",
        "max_pelvis_rotational_velo", "max_torso_rotational_velo",
    ]
    standardized = frame / frame.std(ddof=0)
    beta = np.linalg.lstsq(
        standardized[predictors].to_numpy(),
        standardized[SPEED].to_numpy(), rcond=None,
    )[0]
    return dict(zip(predictors, beta))


def five_fold_r2(frame, predictors):
    means = frame.groupby("session", sort=True)[[*predictors, SPEED]].mean()
    x, y = means[list(predictors)].to_numpy(), means[SPEED].to_numpy()
    prediction, baseline = np.empty_like(y), np.empty_like(y)
    for test in np.array_split(np.random.default_rng(0).permutation(len(y)), 5):
        train = np.setdiff1d(np.arange(len(y)), test)
        center, scale = x[train].mean(axis=0), x[train].std(axis=0)
        require((scale > 0).all(), "A full-sample CV predictor has zero training SD")
        baseline[test] = y[train].mean()
        beta = np.linalg.lstsq(
            (x[train] - center) / scale,
            y[train] - baseline[test][0], rcond=None,
        )[0]
        prediction[test] = baseline[test] + (x[test] - center) / scale @ beta
    denominator = np.sum((y - baseline) ** 2)
    require(denominator > 0, "Full-sample CV baseline has zero variance")
    return float(1 - np.sum((y - prediction) ** 2) / denominator)


def fit_oos(train, test, predictors):
    x_train = train[list(predictors)].to_numpy(dtype=float)
    y_train = train[SPEED].to_numpy(dtype=float)
    x_test = test[list(predictors)].to_numpy(dtype=float)
    y_test = test[SPEED].to_numpy(dtype=float)
    center, scale = x_train.mean(axis=0), x_train.std(axis=0)
    require((scale > 0).all(), "A half-model predictor has zero training SD")
    baseline = y_train.mean()
    beta = np.linalg.lstsq(
        (x_train - center) / scale, y_train - baseline, rcond=None,
    )[0]
    prediction = baseline + (x_test - center) / scale @ beta
    denominator = np.sum((y_test - baseline) ** 2)
    require(denominator > 0, "Out-of-sample baseline has zero variance")
    r2 = 1 - np.sum((y_test - prediction) ** 2) / denominator
    return float(r2), beta


def boot_oos(train, test, predictors):
    rng = np.random.default_rng(0)
    train_values = train.reset_index(drop=True)
    test_values = test.reset_index(drop=True)
    samples = []
    for _ in range(2000):
        train_ix = rng.integers(len(train_values), size=len(train_values))
        test_ix = rng.integers(len(test_values), size=len(test_values))
        score, _ = fit_oos(
            train_values.iloc[train_ix], test_values.iloc[test_ix], predictors,
        )
        samples.append(score)
    return np.quantile(samples, [.025, .975])


def claim1():
    # The linked R script predicts work from stride/body-size variables; it has
    # no fixed work -> speed model to split. The Q helper's separate r_speed is
    # not substituted for the linked note definition.
    add_not_reproduced(
        "1", "前腳空中前髖旋轉功的跨步動作與體型.md", "B",
        "筆記未列空中前髖功→球速估計；連結 R 腳本以功為結果",
        403, 100, "analyze_pitching_batch_r.py; air_work_j_kg_stats.csv",
        "NOT_REPRODUCED: linked analyze_pitching_batch_r.py models work_j_kg "
        "as the outcome using stride/action/early-rotation/body-size predictors; "
        "it does not define work_j_kg -> pitch_speed_mph. A separate Q helper "
        "contains an r_speed statistic, but it is not the linked model/output "
        "and is not used as a fallback. No split estimate was made.",
    )


def main():
    global SPLIT1, SPLIT2
    OUT.mkdir(parents=True, exist_ok=True)
    SPLIT1, SPLIT2, roster = splits()
    roster.to_csv(OUT / "halves.csv", index=False)

    # 1. The linked script does not define the requested work -> speed model.
    claim1()

    # 2. Peak-half-rise advance predicts the early pelvis rotation value.
    note = "骨盆早轉的時間位移與上升斜率.md"
    columns = ["session", "early", "duration_ms", "advance_ms",
               "slope_deg_s2", "rise_inverse_s", "peak_deg_s", SPEED]
    data = read_source("pitching_batch_u_outputs/u7_pitches.csv", columns)
    validate_sample(data, 410, 100, "Claim 2 u7")
    numeric_values(data, columns[1:], "Claim 2 u7")
    for mode, level, expected, note_value in (
        ("between", "B", 0.99, "+0.99"),
        ("within", "W", 0.86, "+0.86"),
    ):
        add_q_metric(
            "2", note, level, note_value, "analyze_pitching_batch_u.py / u7_pitches.csv",
            data, columns[1:], q7_metric, mode, "beta_advance", expected, 2,
            "early = pelvis_velo_z at fp_poi_time - 20/360 s; PKH-to-BR peak "
            "and rising 30-50-70% crossings; model adjusts for PKH-to-FP duration, "
            "rise slope, and peak speed.",
        )

    # 3. Knee extension speed at the FP-to-force-peak interval predicts POI GRF peak.
    note = "前腳地面反作用力的來源.md"
    predictors = [
        "com_at_fp", "com_drop", "pelvis_velo_z", "torso_velo_z",
        "lead_knee_velo_x",
    ]
    grf = "lead_grf_mag_max"
    source_columns = ["session", *predictors, MASS, grf]
    data = read_source("lead_grf_sources_outputs/per_pitch.csv", source_columns)
    validate_sample(data, 403, 100, "Claim 3 GRF")
    numeric_values(data, source_columns[1:], "Claim 3 GRF")
    for mode, level, expected, note_value, model_columns in (
        ("between", "B", 0.32, "+0.32", [*predictors, MASS, grf]),
        ("within", "W", 0.44, "+0.44", [*predictors, grf]),
    ):
        metric = lambda values, names=predictors: grf_metric(values, names)
        full_fn = lambda frame, cols=model_columns, m=metric: grf_cluster_stat(
            frame, cols, mode, m,
        )
        half_fn = lambda frame, cols=model_columns, m=metric: grf_cluster_stat(
            frame, cols, mode, m,
        )
        add_confirmed_metric(
            "3", note, level, note_value,
            "analyze_lead_grf_sources.py / per_pitch.csv",
            data[["session", *model_columns]], mode, "lead_knee_velo_x",
            full_fn, half_fn, expected=expected, digits=2,
            extra_notes=(
                "Outcome=POI lead_grf_mag_max; knee extension-speed predictor is "
                "the max positive lead_knee_velo_x from fp_poi_time to the native "
                "FP-to-BR force-magnitude peak. Between controls also include "
                "COM-at-FP speed, COM speed drop, pelvis and torso speeds, and mass."
                if mode == "between" else
                "Outcome=POI lead_grf_mag_max; knee extension-speed predictor is "
                "the max positive lead_knee_velo_x from fp_poi_time to the native "
                "FP-to-BR force-magnitude peak; other movement predictors are "
                "included in the same within-pitcher regression."
            ),
        )

    # 4. Horizontal braking peak, adjusted for size, release wrist speed, and elbow transfer.
    note = "水平煞車球速關聯與體型及放球腕速.md"
    columns = ["session", "brake_Nkg", SPEED, MASS, "session_height_m",
               "br_wrist_m_s", "elbow_transfer_fp_br", "included"]
    data = read_source("pitching_batch_ao_outputs/q107_braking_pitches.csv", columns)
    if data.included.isna().any():
        raise ValueError("Claim 4: included filter contains missing values")
    if data.included.dtype != bool:
        mapped = data.included.map({"True": True, "False": False, True: True, False: False})
        require(mapped.notna().all(), "Claim 4: included filter is not an exact boolean")
        data["included"] = mapped
    data = data.loc[data.included].drop(columns="included").copy()
    validate_sample(data, 403, 100, "Claim 4 q107")
    numeric_values(data, columns[1:-1], "Claim 4 q107")
    model = ao.model(
        SPEED, "brake_Nkg", MASS, "session_height_m",
        "br_wrist_m_s", "elbow_transfer_fp_br",
    )
    add_ae_metric(
        "4", note, "B", "+1.074", "analyze_pitching_batch_ao.py / q107_braking_pitches.csv",
        data, model, "between", "brake_Nkg", 1.074, 3,
        "Pitcher-mean brake_Nkg coefficient; controls are session mass, height, "
        "BR wrist speed, and FP-to-BR elbow transfer.",
    )

    # 5. MER thorax lateral tilt, controlled for FP tilt and peak torso rotation.
    note = "最大外旋胸廓側傾與球速.md"
    columns = ["session", SPEED, "mer_torso_tilt_deg", "fp_torso_tilt_deg",
               "max_torso_rotational_velo"]
    data = read_source(
        "pitching_batch_ay_outputs/q158_mer_torso_lateral_tilt_speed_pitches.csv",
        columns,
    )
    data = data.dropna(subset=columns[1:]).copy()
    validate_sample(data, 411, 100, "Claim 5 q158")
    numeric_values(data, columns[1:], "Claim 5 q158")
    model = ao.model(
        SPEED, "mer_torso_tilt_deg", "fp_torso_tilt_deg",
        "max_torso_rotational_velo",
    )
    add_ae_metric(
        "5", note, "B", "-0.915",
        "analyze_pitching_batch_ay.py / q158_mer_torso_lateral_tilt_speed_pitches.csv",
        data, model, "between", "mer_torso_tilt_deg", -0.915, 3,
        "MER torso_angle_y sampled at MER_time; controls are same-axis angle at "
        "fp_poi_time and POI max_torso_rotational_velo.",
    )

    # 6. Full FP-to-BR glove-shoulder work on the thorax against speed, between pitchers.
    note = "落地至放球的手套肩胸廓端淨功.md"
    data = read_source(
        "pitching_batch_ae_outputs/glove_pitches.csv",
        ["session", "glove_work", SPEED],
    ).dropna().copy()
    validate_sample(data, 403, 100, "Claim 6 glove work")
    numeric_values(data, ["glove_work", SPEED], "Claim 6 glove work")

    def glove_metric(frame):
        return {"glove_work->pitch_speed_mph": q.r(
            frame.glove_work.to_numpy(), frame[SPEED].to_numpy(),
        )}

    add_ae_metric(
        "6", note, "B", "+0.398",
        "analyze_pitching_batch_ae.py / glove_pitches.csv",
        data, glove_metric, "between", "glove_work->pitch_speed_mph",
        0.398, 3,
        "Net signed work is pre_Jkg + post_Jkg over fp_poi_time to BR_time.",
    )

    # 7. MER shoulder external rotation adjusted for FP shoulder rotation.
    note = "投球肩最大外旋與球速.md"
    columns = ["session", SPEED, "max_shoulder_external_rotation",
               "shoulder_external_rotation_fp"]
    data = read_source(
        "pitching_batch_bc_outputs/q180_max_external_rotation_speed_pitches.csv",
        columns,
    )
    validate_sample(data, 411, 100, "Claim 7 q180")
    numeric_values(data, columns[1:], "Claim 7 q180")
    model = ao.model(
        SPEED, "max_shoulder_external_rotation", "shoulder_external_rotation_fp",
    )
    add_ae_metric(
        "7", note, "B", "+1.704",
        "analyze_pitching_batch_bc.py / q180_max_external_rotation_speed_pitches.csv",
        data, model, "between", "max_shoulder_external_rotation", 1.704, 3,
        "POI maximum external rotation adjusted for shoulder_external_rotation_fp "
        "sampled at fp_poi_time.",
    )

    # 8a. Positive shoulder transfer before MER versus MER angle, within pitchers.
    note = "最大肩外旋前後的肩部能量轉移.md"
    columns = ["session", "mer_deg", "pre_Jkg", "post_Jkg",
               "pre_duration_ms", "post_duration_ms", SPEED]
    data = read_source("pitching_batch_t_outputs/mer_pitches.csv", columns)
    validate_sample(data, 403, 100, "Claim 8a MER transfer")
    numeric_values(data, columns[1:], "Claim 8a MER transfer")
    add_q_metric(
        "8", note, "W", "+0.27", "analyze_pitching_batch_t.py / mer_pitches.csv",
        data, columns[1:], q8a_metric, "within", "r_pre", 0.27, 2,
        "Positive STP+JFP transfer integrated over fp_poi_time-to-MER_time, "
        "per kg; MER angle is POI max_shoulder_external_rotation. This requested "
        "pair is the raw within-pitcher correlation; duration-residualized rows "
        "remain separate in the original analysis.",
    )

    # 8b. Pre-MER hand-speed increment versus pitch speed, partialled for event durations.
    note = "最大肩外旋前後的手速增量與胸廓加速.md"
    columns = ["session", "release_ms", "mer_ms", "pre_hand_gain", SPEED]
    data = read_source("pitching_batch_x_outputs/q25_pitches.csv", columns)
    validate_sample(data, 411, 100, "Claim 8b q25")
    numeric_values(data, columns[1:], "Claim 8b q25")
    reference = pd.read_csv(
        PY_DIR / "pitching_batch_x_outputs/q25_stats.csv",
        usecols=["level", "metric", "estimate"],
    )
    for mode, level, source_value, note_value in (
        ("between", "B", 0.38437667746355575,
         "not tabulated; linked q25_stats B +0.384"),
        ("within", "W", -0.019218366122117376,
         "not tabulated; linked q25_stats W -0.019"),
    ):
        source_rows = reference.loc[
            reference.level.eq(mode)
            & reference.metric.eq("r_pre_hand_gain__pitch_speed_mph")
        ]
        require(len(source_rows) == 1, f"Claim 8b: missing {mode} source estimate")
        source_value = float(source_rows.estimate.iloc[0])
        add_q_metric(
            "8", note, level, note_value,
            "analyze_pitching_batch_x.py / q25_pitches.csv / q25_stats.csv",
            data, columns[1:], q8b_metric, mode,
            "r_pre_hand_gain__pitch_speed_mph", None, None,
            source_estimate=source_value,
            extra_notes=(
                "pre_hand_gain=speed(MER_time)-speed(fp_poi_time), controlling "
                "release_ms and fp_poi_time-to-MER_time. The linked output contains "
                "the estimate; the prose note does not tabulate this pair."
            ),
        )

    # 9. Parallel mediation of early pelvis rotation through peak hand speed, between pitchers.
    note = "骨盆早轉與峰值手速的路徑.md"
    needed = ["session", "w_m20f", SPEED, MASS, "torso_peak",
              "peak_gap_ms", "lumbar_to_thorax_J", "hand_vx"]
    data = read_source("pitching_batch_g_outputs/per_pitch.csv", needed)
    data = data.dropna(subset=needed[1:]).copy()
    validate_sample(data, 403, 100, "Claim 9 parallel mediation")
    numeric_values(data, needed[1:], "Claim 9 parallel mediation")
    full_fn = ghi_stat
    half_fn = ghi_stat
    add_confirmed_metric(
        "9", note, "B", "+0.618",
        "analyze_pitching_batch_ghi.py / pitching_batch_g_outputs/estimates.csv",
        data, "between", "ab:hand_vx", full_fn, half_fn,
        expected=0.618, digits=3,
        extra_notes=(
            "Parallel mediation includes torso_peak, peak_gap_ms, "
            "lumbar_to_thorax_J, and hand_vx; between-pitcher model controls mass. "
            "Exposure w_m20f is scaled per 100 units; hand_vx is measured at BR. "
            "FP reference is fp_poi_time."
        ),
    )

    # 10. Six-metric between-pitcher joint model: original estimate, then bidirectional half OOS R2.
    note = "投手間球速的聯合模型.md"
    predictors = [
        "session_height_m", "session_mass_kg", "stride_length", "grf_Nkg",
        "max_pelvis_rotational_velo", "max_torso_rotational_velo",
    ]
    columns = ["session", SPEED, *predictors]
    data = read_source("pitching_batch_ae_outputs/model_pitches.csv", columns)
    validate_sample(data, 403, 100, "Claim 10 six-metric model")
    numeric_values(data, columns[1:], "Claim 10 six-metric model")
    expected_betas = {
        "session_height_m": 0.246, "session_mass_kg": 0.257,
        "stride_length": 0.145, "grf_Nkg": 0.296,
        "max_pelvis_rotational_velo": -0.099,
        "max_torso_rotational_velo": 0.421,
    }
    beta_full = ae_stat(data, "between", model_metric, predictors[0])
    reproduced = all(
        same_rounded(float(ae.estimates(data, "between", model_metric)
                          .loc[lambda d: d.term.eq(name), "estimate"].iloc[0]),
                     expected, 3)
        for name, expected in expected_betas.items()
    )
    full_cv = five_fold_r2(data, predictors)
    reproduced = reproduced and same_rounded(full_cv, 0.234, 3)
    original_note = "five-fold CV R² +0.234; standardized β values match the note"
    source = "analyze_pitching_batch_ae.py / model_pitches.csv / model_summary.csv"
    if not reproduced:
        add_not_reproduced(
            "10", note, "B: OOS R² (half1→half2 / half2→half1)",
            original_note, len(data), data.session.nunique(), source,
            f"Original model reproduction failed: full five-fold CV R²={full_cv:.9g}; "
            "one or more full-sample standardized coefficients did not match "
            "the note to three decimals. No split model was fit.",
        )
    else:
        means = data.groupby("session", sort=True)[[*predictors, SPEED]].mean()
        mean1 = means.loc[means.index.isin(SPLIT1)]
        mean2 = means.loc[means.index.isin(SPLIT2)]
        h1_score, h1_beta = fit_oos(mean1, mean2, predictors)
        h2_score, h2_beta = fit_oos(mean2, mean1, predictors)
        h1_ci = boot_oos(mean1, mean2, predictors)
        h2_ci = boot_oos(mean2, mean1, predictors)
        full_coef = ae.estimates(data, "between", model_metric)
        full_coef = full_coef.set_index("term").estimate
        labels = [
            "height", "mass", "stride", "lead_GRF_Nkg", "pelvis_rotation_speed",
            "thorax_rotation_speed",
        ]
        fmt_signs = lambda beta: ",".join(
            "+" if value > 0 else "-" if value < 0 else "0" for value in beta
        )
        sign_text = (
            "Half-model standardized coefficient signs in predictor order "
            f"[height,mass,stride,lead_GRF_Nkg,pelvis_rotation_speed,"
            f"thorax_rotation_speed]: half1 [{fmt_signs(h1_beta)}], "
            f"half2 [{fmt_signs(h2_beta)}]. Full-model signs "
            f"[{fmt_signs(full_coef[predictors].to_numpy())}]."
        )
        passed = (
            sign(h1_score) == sign(full_cv)
            and sign(h2_score) == sign(full_cv)
            and (h2_ci[0] > 0 or h2_ci[1] < 0)
        )
        RESULTS.append(result_row(
            "10", note, "B: OOS R² (half1→half2 / half2→half1)",
            original_note, True, len(data), data.session.nunique(), source,
            "PASS" if passed else "FAIL",
            (
                f"Original five-fold CV R²={full_cv:+.6f}; "
                f"half1-fit→half2-test R²={h1_score:+.6f} "
                f"[{h1_ci[0]:+.6f}, {h1_ci[1]:+.6f}]; "
                f"half2-fit→half1-test R²={h2_score:+.6f} "
                f"[{h2_ci[0]:+.6f}, {h2_ci[1]:+.6f}]. {sign_text} "
                "Both half fits use session means and training-half centering/scaling; "
                "bootstrap resamples training and test sessions independently. "
                "No custom event window; POI summary metrics."
            ),
            {"estimate": h1_score, "low": float(h1_ci[0]), "high": float(h1_ci[1])},
            {"estimate": h2_score, "low": float(h2_ci[0]), "high": float(h2_ci[1])},
        ))

    pd.DataFrame(RESULTS, columns=RESULT_COLUMNS).to_csv(
        OUT / "results.csv", index=False,
    )
    for claim_id in map(str, range(1, 11)):
        group = [row for row in RESULTS if row["claim_id"] == claim_id]
        verdicts = {row["verdict"] for row in group}
        if "NOT_REPRODUCED" in verdicts:
            verdict = "NOT_REPRODUCED"
        elif "FAIL" in verdicts:
            verdict = "FAIL"
        else:
            verdict = "PASS"
        half2 = "; ".join(
            f"{row['level']} {row['half2_est']:+.3f} "
            f"[{row['half2_ci_lo']:+.3f}, {row['half2_ci_hi']:+.3f}]"
            for row in group if np.isfinite(row["half2_est"])
        )
        print(f"claim {claim_id}: {verdict}" + (f" | {half2}" if half2 else ""))
    print(f"wrote {OUT / 'results.csv'} and {OUT / 'halves.csv'}")


if __name__ == "__main__":
    main()
