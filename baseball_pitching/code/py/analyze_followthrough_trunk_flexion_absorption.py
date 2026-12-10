"""Post-release trunk forward flexion (BR -> MIR) and throwing-arm energy absorption.

Question:
    At the same pitch speed, does greater trunk forward flexion after release (BR -> MIR)
    co-occur with less negative mechanical work absorbed at the throwing shoulder (primary)
    or throwing elbow (secondary)?

Reused project definitions and overlaps (do not duplicate):
    - Post-release absorption (J/kg): exact q210 definition from
      `analyze_pitching_batch_bj.py` (`結論/細節/放球後肩吸收與球速.md`) and
      `analyze_pitching_batch_t.py` (`結論/細節/放球後至最大內旋的肩肘關節吸收.md`),
      importing `window` and `positive` directly from `analyze_pitching_batch_t.py`.
      Overlap: q210 & BK already established the speed-absorption link (both levels);
      BN (`結論/細節/放球後肩吸收共有的變項.md`) tested arm deceleration, MER angle,
      MER->BR duration, and mass as absorption covariates; AP q115
      (`結論/細節/放球前膝屈曲與隨揮肩淨功.md`) tested BR lead-knee flexion against
      signed net shoulder work (BR -> MIR) rather than negative-part absorption.
    - Events: `BR_time` and `MIR_time` from full-signal CSVs (`energy_flow.csv` and
      `joint_angles.csv`, cross-checked within 0.00015 s).
    - Trunk forward flexion: `torso_angle_x` (Flexion (+)/Extension (-)), sampled at
      `BR_time` and `MIR_time` via `analyze_pitching_batch_ar.samples`.
    - Estimation: pitcher-level means (`between`, additionally controlling height and mass)
      and pitcher-centred pitches (`within`, pitchers with >= 2 pitches), 2,000 pitcher-cluster
      bootstrap draws (seed 0) via `analyze_pitching_batch_ae.estimates` for both
      standardised beta and partial r.
    - Split-half check: sorted unique sessions shuffled with `np.random.default_rng(54)`
      into two halves, run for any predictor (`delta_torso_flex_deg`) estimate whose
      full-sample 95% CI excludes 0.
"""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import HEIGHT, MASS, estimates, fit
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import (
    BR, ELBOW, ID, MIR, PY, SHOULDER, SPEED, groups, load, positive, window,
)

OUT = PY / "followthrough_trunk_flexion_absorption_outputs"
Q210_PITCHES = (
    PY / "pitching_batch_bj_outputs" / "q210_post_release_shoulder_absorption_speed_pitches.csv"
)

TORSO_X = "torso_angle_x"
BR_TORSO = "br_torso_flex_deg"
MIR_TORSO = "mir_torso_flex_deg"
DELTA_TORSO = "delta_torso_flex_deg"
DURATION = "br_mir_ms"
SHOULDER_ABS = "post_br_shoulder_absorb_J_kg"
ELBOW_ABS = "post_br_elbow_absorb_J_kg"

BASE_CONTROLS = (SPEED, DURATION, BR_TORSO)
BETWEEN_CONTROLS = (*BASE_CONTROLS, HEIGHT, MASS)
WITHIN_CONTROLS = BASE_CONTROLS
OUTCOMES = (
    ("primary", SHOULDER_ABS),
    ("secondary", ELBOW_ABS),
)
SPLIT_SEED = 54

METRIC_LABELS = {
    TORSO_X: "Torso Angle X (Flexion (+)/Extension (-))",
    BR_TORSO: "Torso Angle X at BR (Flexion (+)/Extension (-), deg)",
    MIR_TORSO: "Torso Angle X at MIR (Flexion (+)/Extension (-), deg)",
    DELTA_TORSO: "Torso Angle X Change MIR - BR (Flexion (+)/Extension (-), deg)",
    SPEED: "Pitch Speed (mph)",
    DURATION: "BR-to-MIR Duration (ms)",
    HEIGHT: "Pitcher Height (m)",
    MASS: "Pitcher Mass (kg)",
    SHOULDER_ABS: "Post-BR Shoulder Absorption BR->MIR (J/kg, positive = absorbed)",
    ELBOW_ABS: "Post-BR Elbow Absorption BR->MIR (J/kg, positive = absorbed)",
}

SPLIT_COLUMNS = [
    "outcome", "role", "mode", "metric", "term", "term_label", "controls",
    "all_est", "all_lo", "all_hi",
    "half1_est", "half1_lo", "half1_hi", "half1_pitchers", "half1_pitches",
    "half2_est", "half2_lo", "half2_hi", "half2_pitchers", "half2_pitches",
    "same_sign", "half2_ci_excludes_0", "both_halves_ci_exclude_0", "confirmed",
]


def post_br_absorption_j_kg(energy_groups, mass_series, signal_col):
    """Integrate negative part of `signal_col` over [BR_time, MIR_time] / mass (J/kg).

    Reuses `analyze_pitching_batch_t.window` and `analyze_pitching_batch_t.positive`
    (the exact q210 post-release absorption integrator).
    """
    rows = {}
    for key, g in energy_groups.items():
        br, mir = float(g[BR].iat[0]), float(g[MIR].iat[0])
        t = g["time"].to_numpy()
        if not (np.isfinite(br) and np.isfinite(mir) and t[0] - 0.00015 <= br < mir <= t[-1] + 0.00015):
            rows[key] = (np.nan, np.nan, br, mir, "BR->MIR outside signal bounds")
            continue
        try:
            tt, values = window(g, br, mir, [signal_col])
        except ValueError as error:
            rows[key] = (np.nan, 1000.0 * (mir - br), br, mir, str(error))
            continue
        mass = float(mass_series.at[key])
        assert np.isfinite(mass) and mass > 0
        absorb = float(positive(tt, -values[:, 0]) / mass)
        rows[key] = (absorb, 1000.0 * (mir - br), br, mir, "")
    return pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["absorb_J_kg", DURATION, BR, MIR, "exclusion_reason"],
    ).rename_axis(ID)


def standardized_beta_and_partial_r(target, predictor, controls):
    """Return a metric callback computing standardised beta and partial r for all terms."""
    predictors = [predictor, *controls]

    def metric(frame):
        y = frame[target].to_numpy(dtype=float)
        x = frame[predictors].to_numpy(dtype=float)
        y_sd = y.std(ddof=0)
        x_sd = x.std(axis=0, ddof=0)
        assert y_sd > 0 and np.all(x_sd > 0)
        betas, _, rank, _ = np.linalg.lstsq(x / x_sd, y / y_sd, rcond=None)
        assert rank == len(predictors)
        result = {f"std_beta::{col}": float(b) for col, b in zip(predictors, betas)}
        ones = np.ones(len(frame), dtype=float)
        for col in predictors:
            others = [c for c in predictors if c != col]
            xy = frame[[col, target]].to_numpy(dtype=float, copy=True)
            z = np.column_stack([ones, frame[others].to_numpy(dtype=float)])
            xy = xy - z @ fit(z, xy)
            result[f"partial_r::{col}"] = float(np.corrcoef(xy[:, 0], xy[:, 1])[0, 1])
        return result

    return metric


def run_estimates(complete, mode, target, predictor, controls):
    """Run pitcher-cluster bootstrap (2,000 draws, seed 0) and unpack metric/term columns."""
    raw = estimates(complete, mode, standardized_beta_and_partial_r(target, predictor, controls))
    split_terms = raw["term"].str.split("::", n=1, expand=True)
    raw["metric"] = split_terms[0]
    raw["term"] = split_terms[1]
    raw["term_label"] = raw["term"].map(METRIC_LABELS)
    raw["outcome"] = target
    raw["controls"] = ", ".join(controls)
    raw["ci_excludes_0"] = (raw["low"] > 0) | (raw["high"] < 0)
    return raw


def split_sessions(sessions, seed=SPLIT_SEED):
    """Split sorted unique sessions into two halves with `np.random.default_rng(seed)`."""
    roster = np.sort(np.unique(sessions))
    order = np.random.default_rng(seed).permutation(roster)
    return np.array_split(order, 2)


def main():
    OUT.mkdir(exist_ok=True)

    poi = load("poi/poi_metrics.csv", "session", SPEED, "torso_anterior_tilt_br").set_index(
        ID, verify_integrity=True
    )
    meta = load("metadata.csv", HEIGHT, MASS).set_index(ID, verify_integrity=True)
    assert set(poi.index) == set(meta.index)
    assert len(poi) == 411 and poi["session"].nunique() == 100
    assert meta[MASS].gt(0).all() and meta[HEIGHT].gt(0).all()

    base = poi[["session", SPEED]].join(meta)
    for col in (HEIGHT, MASS):
        assert base.groupby("session")[col].nunique().eq(1).all()

    energy_groups = groups("energy_flow", BR, MIR, SHOULDER, ELBOW)
    assert set(energy_groups) == set(poi.index)
    shoulder_abs = post_br_absorption_j_kg(energy_groups, meta[MASS], SHOULDER).loc[poi.index]
    elbow_abs = post_br_absorption_j_kg(energy_groups, meta[MASS], ELBOW).loc[poi.index]

    angles = samples(
        poi,
        "joint_angles",
        (BR, MIR),
        (TORSO_X, TORSO_X),
        (BR_TORSO, MIR_TORSO),
    ).loc[poi.index]

    np.testing.assert_allclose(angles[BR].to_numpy(float), shoulder_abs[BR].to_numpy(float), atol=0.00015, rtol=0)
    np.testing.assert_allclose(angles[MIR].to_numpy(float), shoulder_abs[MIR].to_numpy(float), atol=0.00015, rtol=0)
    np.testing.assert_allclose(shoulder_abs[DURATION].to_numpy(float), elbow_abs[DURATION].to_numpy(float), atol=1e-12, rtol=0)

    df = base.copy()
    df[BR] = shoulder_abs[BR]
    df[MIR] = shoulder_abs[MIR]
    df[DURATION] = shoulder_abs[DURATION]
    df[BR_TORSO] = angles[BR_TORSO]
    df[MIR_TORSO] = angles[MIR_TORSO]
    df[DELTA_TORSO] = df[MIR_TORSO] - df[BR_TORSO]
    df[SHOULDER_ABS] = shoulder_abs["absorb_J_kg"]
    df[ELBOW_ABS] = elbow_abs["absorb_J_kg"]
    df["shoulder_exclusion"] = shoulder_abs["exclusion_reason"]
    df["elbow_exclusion"] = elbow_abs["exclusion_reason"]

    # Validate exact match with q210 frozen per-pitch output if available.
    q210_diff_str = "n/a"
    if Q210_PITCHES.exists():
        q210 = pd.read_csv(
            Q210_PITCHES,
            usecols=[ID, SHOULDER_ABS, DURATION],
            dtype={ID: str},
        ).set_index(ID, verify_integrity=True).loc[poi.index]
        abs_diff = float(np.max(np.abs(df[SHOULDER_ABS].to_numpy(float) - q210[SHOULDER_ABS].to_numpy(float))))
        ms_diff = float(np.max(np.abs(df[DURATION].to_numpy(float) - q210[DURATION].to_numpy(float))))
        np.testing.assert_allclose(df[SHOULDER_ABS].to_numpy(float), q210[SHOULDER_ABS].to_numpy(float), atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(df[DURATION].to_numpy(float), q210[DURATION].to_numpy(float), atol=1e-10, rtol=1e-10)
        q210_diff_str = f"abs={abs_diff:.2e},ms={ms_diff:.2e}"

    poi_br_diff = float(np.nanmax(np.abs(df[BR_TORSO].to_numpy(float) - poi["torso_anterior_tilt_br"].to_numpy(float))))

    h1, h2 = split_sessions(df["session"].to_numpy(), seed=SPLIT_SEED)
    df["split_half"] = np.where(df["session"].isin(h1), "half1", "half2")

    summary_frames = []
    split_rows = []

    for role, target in OUTCOMES:
        short = "shoulder" if target == SHOULDER_ABS else "elbow"
        fields_all = ["session", target, DELTA_TORSO, *BETWEEN_CONTROLS]
        included = df[fields_all].notna().all(axis=1)
        assert np.isfinite(df.loc[included, fields_all[1:]].to_numpy(dtype=float)).all()
        counts = df.loc[included, "session"].value_counts()
        df[f"included_{short}"] = included
        df[f"within_included_{short}"] = included & df["session"].map(counts).ge(2)

        for mode, controls in (("between", BETWEEN_CONTROLS), ("within", WITHIN_CONTROLS)):
            fields = ["session", target, DELTA_TORSO, *controls]
            complete = df.loc[included, fields]
            res = run_estimates(complete, mode, target, DELTA_TORSO, controls)
            res["role"] = role
            summary_frames.append(res)

            pred_rows = res.loc[res["term"].eq(DELTA_TORSO)].set_index("metric")
            triggered = [m for m in ("std_beta", "partial_r") if bool(pred_rows.at[m, "ci_excludes_0"])]
            if triggered:
                r1 = run_estimates(complete.loc[complete["session"].isin(h1)], mode, target, DELTA_TORSO, controls)
                r2 = run_estimates(complete.loc[complete["session"].isin(h2)], mode, target, DELTA_TORSO, controls)
                p1 = r1.loc[r1["term"].eq(DELTA_TORSO)].set_index("metric")
                p2 = r2.loc[r2["term"].eq(DELTA_TORSO)].set_index("metric")
                for m in triggered:
                    e_all, lo_all, hi_all = pred_rows.loc[m, ["estimate", "low", "high"]]
                    e1, lo1, hi1, np1, n1 = p1.loc[m, ["estimate", "low", "high", "pitchers", "pitches"]]
                    e2, lo2, hi2, np2, n2 = p2.loc[m, ["estimate", "low", "high", "pitchers", "pitches"]]
                    same_sign = bool(np.sign(e1) == np.sign(e2) == np.sign(e_all))
                    h1_ok = bool(lo1 > 0 or hi1 < 0)
                    h2_ok = bool(lo2 > 0 or hi2 < 0)
                    split_rows.append({
                        "outcome": target,
                        "role": role,
                        "mode": mode,
                        "metric": m,
                        "term": DELTA_TORSO,
                        "term_label": METRIC_LABELS[DELTA_TORSO],
                        "controls": ", ".join(controls),
                        "all_est": float(e_all),
                        "all_lo": float(lo_all),
                        "all_hi": float(hi_all),
                        "half1_est": float(e1),
                        "half1_lo": float(lo1),
                        "half1_hi": float(hi1),
                        "half1_pitchers": int(np1),
                        "half1_pitches": int(n1),
                        "half2_est": float(e2),
                        "half2_lo": float(lo2),
                        "half2_hi": float(hi2),
                        "half2_pitchers": int(np2),
                        "half2_pitches": int(n2),
                        "same_sign": same_sign,
                        "half2_ci_excludes_0": h2_ok,
                        "both_halves_ci_exclude_0": bool(h1_ok and h2_ok),
                        "confirmed": bool(same_sign and h2_ok),
                    })

    col_order = [
        "outcome", "role", "mode", "metric", "term", "term_label",
        "estimate", "low", "high", "ci_excludes_0", "pitches", "pitchers", "controls",
    ]
    summary = pd.concat(summary_frames, ignore_index=True)[col_order]
    split_summary = pd.DataFrame(split_rows, columns=SPLIT_COLUMNS)

    df.reset_index().to_csv(OUT / "per_pitch.csv", index=False)
    summary.to_csv(OUT / "models_summary.csv", index=False)
    split_summary.to_csv(OUT / "split_half_summary.csv", index=False)

    # Compact console output only.
    print(
        f"check: n={len(df)}/{df['session'].nunique()} "
        f"missing_shoulder={int(df[SHOULDER_ABS].isna().sum())} "
        f"missing_elbow={int(df[ELBOW_ABS].isna().sum())} "
        f"q210_diff=({q210_diff_str}) poi_br_torso_max_diff={poi_br_diff:.4f}deg",
        flush=True,
    )
    print(
        f"desc(mean+/-sd): delta_torso={df[DELTA_TORSO].mean():+.2f}+/-{df[DELTA_TORSO].std():.2f}deg "
        f"br_torso={df[BR_TORSO].mean():.2f}+/-{df[BR_TORSO].std():.2f}deg "
        f"br_mir={df[DURATION].mean():.1f}+/-{df[DURATION].std():.1f}ms "
        f"shoulder_abs={df[SHOULDER_ABS].mean():.3f}+/-{df[SHOULDER_ABS].std():.3f}J/kg "
        f"elbow_abs={df[ELBOW_ABS].mean():.3f}+/-{df[ELBOW_ABS].std():.3f}J/kg",
        flush=True,
    )
    for role, target in OUTCOMES:
        short = "shoulder" if target == SHOULDER_ABS else "elbow"
        for mode in ("between", "within"):
            sub = summary.loc[
                summary["outcome"].eq(target)
                & summary["mode"].eq(mode)
                & summary["term"].eq(DELTA_TORSO)
            ].set_index("metric")
            b = sub.loc["std_beta"]
            r = sub.loc["partial_r"]
            flag = " *" if (b["ci_excludes_0"] or r["ci_excludes_0"]) else ""
            print(
                f"{role:9s} {short:8s} {mode:7s}: "
                f"beta={b['estimate']:+.3f} [{b['low']:+.3f},{b['high']:+.3f}] | "
                f"partial_r={r['estimate']:+.3f} [{r['low']:+.3f},{r['high']:+.3f}] "
                f"({int(b['pitches'])}/{int(b['pitchers'])}){flag}",
                flush=True,
            )
    if split_summary.empty:
        print(f"split-half (seed={SPLIT_SEED}): none triggered (no predictor CI excluded 0)", flush=True)
    else:
        for row in split_summary.itertuples():
            short = "shoulder" if row.outcome == SHOULDER_ABS else "elbow"
            status = "PASS" if row.confirmed else "FAIL"
            print(
                f"split-half {short:8s} {row.mode:7s} {row.metric:9s}: "
                f"all={row.all_est:+.3f} | "
                f"h1={row.half1_est:+.3f} [{row.half1_lo:+.3f},{row.half1_hi:+.3f}] ({row.half1_pitches}/{row.half1_pitchers}) | "
                f"h2={row.half2_est:+.3f} [{row.half2_lo:+.3f},{row.half2_hi:+.3f}] ({row.half2_pitches}/{row.half2_pitchers}) -> {status}",
                flush=True,
            )


if __name__ == "__main__":
    main()
