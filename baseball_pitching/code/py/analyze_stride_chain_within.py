"""Within-pitcher test of the CQ stride energy chain (rear knee -> front hip -> speed)."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_cn import DURATION, FP, OUT as CN_OUT, SESSION
from analyze_pitching_batch_cp import KNEE
from analyze_pitching_batch_cq import (
    OUT as CQ_OUT,
    WORK,
    flight_metrics,
    paths,
    summary as cq_summary,
)
from analyze_pitching_batch_ghi import HERE, MASS, SPEED, corr, fit, output

OUT = HERE / "stride_chain_within_outputs"
FORWARD = [KNEE, WORK, SPEED, DURATION]
FORWARD_NO_DUR = [KNEE, WORK, SPEED]


def partial_corr(u, v, controls):
    c = np.asarray(controls, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    pair = np.column_stack([u, v])
    resid = pair - (pair.mean(axis=0) + (c - c.mean(axis=0)) @ fit(c, pair))
    return float(corr(resid[:, 0], resid[:, 1]))


def correlations(values):
    x, m, speed, _ = values.T
    return dict(
        r_knee_work=float(corr(x, m)),
        r_work_speed_given_knee=partial_corr(m, speed, x),
        r_knee_speed=float(corr(x, speed)),
        r_work_speed=float(corr(m, speed)),
    )


def correlations_adj_duration(values):
    x, m, speed, duration = values.T
    return dict(
        r_knee_work_given_dur=partial_corr(x, m, duration),
        r_work_speed_given_knee_dur=partial_corr(m, speed, np.column_stack([x, duration])),
        r_knee_speed_given_dur=partial_corr(x, speed, duration),
        r_work_speed_given_dur=partial_corr(m, speed, duration),
    )


def paths_no_duration(values):
    x, m, speed = values.T
    x = x / x.std()
    a = float(fit(x, m)[0])
    direct, b = fit(np.column_stack([x, m]), speed)
    total = float(fit(x, speed)[0])
    np.testing.assert_allclose(direct + a * b, total, atol=1e-9, rtol=0)
    return dict(
        a=a,
        b=float(b),
        indirect_mph_sd=float(a * b),
        direct_mph_sd=float(direct),
        total_mph_sd=total,
    )


def within_summary(model, pitches, columns, statistic):
    assert np.isfinite(pitches[columns].to_numpy()).all()
    centered = pitches[columns] - pitches.groupby(SESSION)[columns].transform("mean")
    blocks = [g.to_numpy() for _, g in centered.groupby(pitches[SESSION], sort=True)]
    n = len(blocks)
    point = statistic(np.concatenate(blocks))
    draws = np.random.default_rng(0).integers(n, size=(2000, n))
    samples = [
        list(statistic(np.concatenate([blocks[i] for i in draw])).values())
        for draw in draws
    ]
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return [
        dict(
            model=model,
            term=term,
            estimate=float(estimate),
            low=float(lo),
            high=float(hi),
            pitches=len(pitches),
            pitchers=n,
        )
        for (term, estimate), lo, hi in zip(point.items(), low, high)
    ]


def main():
    # Exact per-pitch source and full-signal verification imported from CQ (CN Q6 + Q airborne work).
    source = output(
        "pitching_batch_cp",
        "per_pitch",
        [SESSION, SPEED, MASS, FP, DURATION, KNEE, WORK, "status"],
    )
    pitches = source.loc[source.status.eq("included")].copy()
    assert len(pitches) == 402 and pitches[SESSION].nunique() == 100
    assert np.isfinite(pitches[[SPEED, MASS, FP, DURATION, KNEE, WORK]]).all().all()
    flight_metrics(pitches)

    # Check 1: reproduce CQ between-pitcher indirect effect within 1e-6.
    between_rows = cq_summary("forward", pitches, FORWARD, paths)
    for row in between_rows:
        row["model"] = "between_forward_check"
    between_ind = next(r for r in between_rows if r["term"] == "indirect_mph_sd")
    cq_ref = pd.read_csv(CQ_OUT / "summary.csv")
    cq_ind = cq_ref.loc[cq_ref.model.eq("forward") & cq_ref.term.eq("indirect_mph_sd")].iloc[0]
    for key in ("estimate", "low", "high"):
        np.testing.assert_allclose(between_ind[key], float(cq_ind[key]), atol=1e-6, rtol=0)

    # Restrict within-pitcher analyses to multi-pitch sessions (same rule as CN Q6 W: 400 pitches / 98 pitchers).
    pitches["within_eligible"] = pitches.groupby(SESSION)[SESSION].transform("size").gt(1)
    within = pitches.loc[pitches["within_eligible"]].copy()
    assert len(within) == 400 and within[SESSION].nunique() == 98

    # Q1: within-pitcher correlations (unadjusted and duration-adjusted).
    corr_rows = within_summary("within_corr", within, FORWARD, correlations)
    corr_adj_rows = within_summary("within_corr_adj_duration", within, FORWARD, correlations_adj_duration)
    corr_map = {r["term"]: r["estimate"] for r in corr_rows}
    r_xm = corr_map["r_knee_work"]
    r_xs = corr_map["r_knee_speed"]
    r_ms = corr_map["r_work_speed"]
    r_ms_given_x_exact = (r_ms - r_xm * r_xs) / np.sqrt((1.0 - r_xm ** 2) * (1.0 - r_xs ** 2))
    np.testing.assert_allclose(corr_map["r_work_speed_given_knee"], r_ms_given_x_exact, atol=1e-12, rtol=0)

    # Q2: within-pitcher indirect effect (CQ duration-adjusted primary + unadjusted sensitivity).
    within_rows = within_summary("within_forward", within, FORWARD, paths)
    within_nodur_rows = within_summary("within_forward_no_duration", within, FORWARD_NO_DUR, paths_no_duration)

    # Check 2: reproduce CN Q6 within-pitcher total effect within 1e-6.
    within_tot = next(r for r in within_rows if r["term"] == "total_mph_sd")
    cn_ref = pd.read_csv(CN_OUT / "q6_summary.csv")
    cn_w = cn_ref.loc[cn_ref.level.eq("W") & cn_ref.term.eq("added")].iloc[0]
    for key in ("estimate", "low", "high"):
        np.testing.assert_allclose(within_tot[key], float(cn_w[key]), atol=1e-6, rtol=0)

    # Q3: split-half on sorted multi-pitch sessions with default_rng(34).
    sessions = sorted(within[SESSION].unique())
    halves = np.array_split(np.random.default_rng(34).permutation(sessions), 2)
    pitches["within_half"] = pd.Series(pd.NA, index=pitches.index, dtype="Int64")
    split_rows = []
    for number, half in enumerate(halves, 1):
        pitches.loc[pitches[SESSION].isin(half), "within_half"] = number
        sub = within.loc[within[SESSION].isin(half)]
        split_rows += within_summary(f"within_forward_half_{number}", sub, FORWARD, paths)
        split_rows += within_summary(
            f"within_forward_no_duration_half_{number}",
            sub,
            FORWARD_NO_DUR,
            paths_no_duration,
        )

    centered = within[FORWARD] - within.groupby(SESSION)[FORWARD].transform("mean")
    for col in FORWARD:
        pitches[f"{col}_wc"] = centered[col].reindex(pitches.index)

    checks = [
        dict(
            check="cq_between_indirect_mph_sd",
            value=between_ind["estimate"],
            reference=float(cq_ind["estimate"]),
            abs_diff=abs(between_ind["estimate"] - float(cq_ind["estimate"])),
            passed=True,
        ),
        dict(
            check="cq_between_indirect_low",
            value=between_ind["low"],
            reference=float(cq_ind["low"]),
            abs_diff=abs(between_ind["low"] - float(cq_ind["low"])),
            passed=True,
        ),
        dict(
            check="cq_between_indirect_high",
            value=between_ind["high"],
            reference=float(cq_ind["high"]),
            abs_diff=abs(between_ind["high"] - float(cq_ind["high"])),
            passed=True,
        ),
        dict(
            check="cn_q6_within_total_mph_sd",
            value=within_tot["estimate"],
            reference=float(cn_w["estimate"]),
            abs_diff=abs(within_tot["estimate"] - float(cn_w["estimate"])),
            passed=True,
        ),
        dict(
            check="partial_corr_formula_check",
            value=corr_map["r_work_speed_given_knee"],
            reference=float(r_ms_given_x_exact),
            abs_diff=abs(corr_map["r_work_speed_given_knee"] - float(r_ms_given_x_exact)),
            passed=True,
        ),
        dict(
            check="within_sd_rear_knee_j_kg",
            value=float(centered[KNEE].to_numpy().std()),
            reference=np.nan,
            abs_diff=np.nan,
            passed=True,
        ),
        dict(
            check="within_sd_front_hip_work_j_kg",
            value=float(centered[WORK].to_numpy().std()),
            reference=np.nan,
            abs_diff=np.nan,
            passed=True,
        ),
        dict(
            check="within_sd_speed_mph",
            value=float(centered[SPEED].to_numpy().std()),
            reference=np.nan,
            abs_diff=np.nan,
            passed=True,
        ),
        dict(
            check="excluded_single_pitch_sessions",
            value=float(pitches[SESSION].nunique() - within[SESSION].nunique()),
            reference=2.0,
            abs_diff=abs(float(pitches[SESSION].nunique() - within[SESSION].nunique()) - 2.0),
            passed=True,
        ),
    ]

    all_rows = between_rows + corr_rows + corr_adj_rows + within_rows + within_nodur_rows + split_rows
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(all_rows).to_csv(OUT / "summary.csv", index=False)
    pitches.to_csv(OUT / "per_pitch.csv")
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)

    print(
        f"check cq_between_indirect: {between_ind['estimate']:+.6f} "
        f"(ref {float(cq_ind['estimate']):+.6f}, diff {abs(between_ind['estimate'] - float(cq_ind['estimate'])):.2e}); "
        f"cn_q6_within_total: {within_tot['estimate']:+.6f} "
        f"(ref {float(cn_w['estimate']):+.6f}, diff {abs(within_tot['estimate'] - float(cn_w['estimate'])):.2e})"
    )
    for row in corr_rows:
        print(
            f"{row['model']} {row['term']}: {row['estimate']:+.3f} "
            f"[{row['low']:+.3f}, {row['high']:+.3f}] ({row['pitches']}/{row['pitchers']})"
        )
    for model_name in (
        "within_forward",
        "within_forward_no_duration",
        "within_forward_half_1",
        "within_forward_half_2",
        "within_forward_no_duration_half_1",
        "within_forward_no_duration_half_2",
    ):
        by_term = {r["term"]: r for r in all_rows if r["model"] == model_name}
        ind = by_term["indirect_mph_sd"]
        print(
            f"{ind['model']} indirect: {ind['estimate']:+.4f} "
            f"[{ind['low']:+.4f}, {ind['high']:+.4f}] "
            f"(a={by_term['a']['estimate']:+.4f}, b={by_term['b']['estimate']:+.3f}, "
            f"total={by_term['total_mph_sd']['estimate']:+.4f}; {ind['pitches']}/{ind['pitchers']})"
        )


if __name__ == "__main__":
    main()
