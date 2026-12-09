"""CP: internal confirmation and downstream screening of CN Q6."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_cn import DURATION, FP, SESSION
from analyze_pitching_batch_ghi import DATA, HERE, HEIGHT, MASS, SPEED, corr, fit, load, output

KNEE = "rear_knee_net_transfer_j_kg"
CANDIDATES = ["rear_hip_transfer_J_kg", "fp_pelvis_rot_deg_s", "work_j_kg",
              "stride_length", "fp_com_x_m_s"]
OUT = HERE / "pitching_batch_cp_outputs"


def read_pitches():
    q6 = output("pitching_batch_cn", "q6_pitches", [SESSION, SPEED, MASS, FP, DURATION, KNEE, "status"])
    hip = output("pitching_batch_bf", "q192_stride_rear_hip_transfer_speed_pitches", [FP, CANDIDATES[0]])
    pelvis = output("pitching_batch_bi", "q208_fp_pelvis_rotation_speed_pitches", [FP, CANDIDATES[1]])
    com = output("pitching_batch_ay", "q157_plant_lateral_com_speed_pitches", [FP, CANDIDATES[4]])
    for source in (hip, pelvis, com):
        np.testing.assert_allclose(source[FP], q6.loc[source.index, FP], atol=1e-10, rtol=0)
    return q6.join([
        hip.drop(columns=FP), pelvis.drop(columns=FP), com.drop(columns=FP),
        output("pitching_batch_q", "airborne_per_pitch", [CANDIDATES[2]]),
        load(DATA / "poi/poi_metrics.csv", [CANDIDATES[3]]),
        load(DATA / "metadata.csv", [HEIGHT]),
    ])


def estimates(values, extras, candidate):
    speed, knee, duration = values[:, :3].T
    base = np.column_stack([knee / knee.std(), duration])
    baseline = fit(base, speed)[0]
    if not extras:
        return {"baseline_mph_sd": baseline}

    adjusted = fit(np.column_stack([base, values[:, 3:]]), speed)[0]
    terms = {
        "baseline_mph_sd": baseline,
        "adjusted_mph_sd": adjusted,
        "attenuation_pct": 100 * (1 - adjusted / baseline),
    }
    if candidate:
        terms["pearson_r"] = corr(knee, values[:, 3])
    else:
        controls = np.column_stack([duration, values[:, 3:]])
        pair = values[:, [0, 1]]
        residuals = pair - (pair.mean(axis=0) + (controls - controls.mean(axis=0)) @ fit(controls, pair))
        terms["partial_r"] = corr(*residuals.T)
    return terms


def summarize(label, pitches, extras=(), candidate=False):
    columns = [SPEED, KNEE, DURATION, *extras]
    complete = pitches.dropna(subset=columns)
    assert np.isfinite(complete[columns]).all().all()
    values = complete.groupby(SESSION)[columns].mean().to_numpy()
    n = len(values)
    point = estimates(values, extras, candidate)
    draws = np.random.default_rng(0).integers(n, size=(2000, n))
    samples = [list(estimates(values[draw], extras, candidate).values()) for draw in draws]
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return [
        dict(model=label, term=term, estimate=value, low=lower, high=upper,
             pitches=len(complete), pitchers=n)
        for (term, value), lower, upper in zip(point.items(), lo, hi)
    ]


def main():
    pitches = read_pitches()
    included = pitches.loc[pitches.status.eq("included")].copy()
    assert len(included) == 402 and included[SESSION].nunique() == 100
    assert np.isfinite(included[[SPEED, KNEE, DURATION, HEIGHT, MASS]]).all().all()
    assert included[["fp_pelvis_rot_deg_s", "stride_length", "fp_com_x_m_s"]].notna().all().all()
    halves = np.array_split(np.random.default_rng(32).permutation(sorted(included[SESSION].unique())), 2)
    rows = summarize("full", included)
    reference = pd.read_csv(HERE / "pitching_batch_cn_outputs/q6_summary.csv")
    original = reference.loc[reference.level.eq("B")].iloc[0]
    np.testing.assert_allclose(
        [rows[0][key] for key in ("estimate", "low", "high")],
        original[["estimate", "low", "high"]].to_numpy(dtype=float),
        atol=1e-10, rtol=0,
    )
    pitches["split"] = pd.Series(pd.NA, index=pitches.index, dtype="Int64")
    for index, half in enumerate(halves, 1):
        mask = pitches[SESSION].isin(half)
        pitches.loc[mask, "split"] = index
        rows.extend(summarize(f"half_{index}", included.loc[included[SESSION].isin(half)]))
    for candidate in CANDIDATES:
        rows.extend(summarize(candidate, included, [candidate], candidate=True))
    rows.extend(summarize("body_size", included, [HEIGHT, MASS]))
    summary = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    pitches.to_csv(OUT / "per_pitch.csv")
    summary.to_csv(OUT / "summary.csv", index=False)
    for row in summary.itertuples():
        if row.term != "baseline_mph_sd" or row.model in ("full", "half_1", "half_2"):
            print(f"{row.model} {row.term}: {row.estimate:+.3f} "
                  f"[{row.low:+.3f}, {row.high:+.3f}] ({row.pitches}/{row.pitchers})")


if __name__ == "__main__":
    main()
