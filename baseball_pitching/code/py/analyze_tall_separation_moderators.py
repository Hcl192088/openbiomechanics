"""Test whether candidate anthropometrics, inertia, level, or age account for the height x separation interaction.

Context (`baseball_pitching/結論/細節/高個子投手為何較少從肩髖分離獲益.md`):
  - Between pitchers (n=100), the slope of `pitch_speed_mph` on max hip-shoulder separation
    (`sep_max`) weakens with height (height tertiles: +0.30 / +0.20 / -0.07 mph/deg),
    living in the pelvis-vs-torso difference rather than torso wait time; split-half failed.
  - Research question: is "height" acting as a proxy for a more direct physical or sample
    moderator?

Pre-stated candidate moderators (between pitchers, pitcher means, z-scored):
  (a) `bmi`                    : session_mass_kg / session_height_m^2 (kg/m^2)
  (b) `arm_length_over_height` : pitcher median arm length (shoulder->elbow->wrist->hand
                                 from `landmarks.csv` over `[fp_poi_time, BR_time]`) / height
  (c) `norm_thorax_izz`        : rta_izz_kg_m2 / (session_mass_kg * session_height_m^2)
                                 from `data/poi/thorax_inertia_estimates.csv`
  (d) `playing_level_college`  : 1 if playing_level == "college" else 0 (metadata.csv)
  (e) `age_yrs`                : pitcher age in years (metadata.csv)

Separation measure:
  - Same primary max hip-shoulder separation as the note (`sep_max` from
    `separation_sources_outputs/per_pitch.csv`, cross-checked against POI
    `max_rotation_hip_shoulder_separation`).

Pre-stated tests (between pitchers, pitcher bootstrap N=2000, seed=0):
  1. Bivariate `r(height, M)` with pitcher bootstrap 95% CI.
  2. Single-moderator model: `speed ~ sep + M + height + mass + sep*M` (plus unadjusted
     companion `speed ~ sep + M + sep*M`), reporting `sep*M` standardised beta and 95% CI.
  3. Joint model: `speed ~ sep + M + height + mass + sep*M + sep*height`, reporting whether
     the `sep*height` interaction shrinks relative to the matched-covariate baseline
     `speed ~ sep + height + mass + sep*height` (% change; also logged vs unadjusted Step 1).
  4. Split-half validation (sorted sessions, `np.random.default_rng(58)`) ONLY for the
     pre-stated moderator whose primary `sep*M` 95% CI excludes 0 with the largest `|beta|`
     (if none excludes 0, report none).

Outputs (3 CSVs) in `baseball_pitching/code/py/tall_separation_moderators_outputs/`:
  1. `moderator_summary.csv`
  2. `models.csv`
  3. `split_half.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_fp_br_duration_speed import (
    _both_halves_pass,
    _med_iqr,
    ci_excludes_zero,
    eval_between_pair,
    near,
)
from analyze_height_separation_parts import (
    BOOT_SEED,
    DATA_DIR,
    HEIGHT_COL,
    MASS_COL,
    META_CSV,
    N_BOOT,
    POI_CSV,
    SEP_COL,
    SEP_SRC_CSV,
    SPEED_COL,
    fit_z_ols_boot,
    fmt_ci,
    fmt_val,
    lookup,
    pearson_r,
    require_cols,
    require_file,
)

THORAX_CSV = DATA_DIR / "poi" / "thorax_inertia_estimates.csv"
LANDMARKS_CSV = DATA_DIR / "full_sig" / "landmarks.csv"
ACCEL_ARC_CSV = HERE / "acceleration_arc_outputs" / "per_pitch.csv"
OUT_DIR = HERE / "tall_separation_moderators_outputs"

SPLIT_SEED = 58

BMI_COL = "bmi"
ARM_LEN_M_COL = "arm_length_m"
ARM_LEN_H_COL = "arm_length_over_height"
NORM_IZZ_COL = "norm_thorax_izz"
LEVEL_COLLEGE_COL = "playing_level_college"
AGE_COL = "age_yrs"

LM_POINTS = ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc")
VALID_PLAYING_LEVELS = {"college", "high_school", "independent", "milb"}

MODERATORS: list[dict[str, str]] = [
    dict(key="bmi", col=BMI_COL, short="BMI"),
    dict(key="arm_len_h", col=ARM_LEN_H_COL, short="ArmLen/H"),
    dict(key="norm_izz", col=NORM_IZZ_COL, short="NormIzz"),
    dict(key="college", col=LEVEL_COLLEGE_COL, short="College"),
    dict(key="age", col=AGE_COL, short="Age"),
]

METRIC_CONVENTIONS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
    SEP_COL: (
        "Max Hip-Shoulder Separation (Torso-Pelvis Angle Z: Separation (+)/Closing (-), deg)"
    ),
    BMI_COL: "Body Mass Index: session_mass_kg / session_height_m^2 (kg/m^2)",
    ARM_LEN_M_COL: (
        "Pitcher Median Throwing Arm Length: shoulder->elbow->wrist->hand in [FP, BR] (m)"
    ),
    ARM_LEN_H_COL: (
        "Height-Normalised Arm Length: pitcher median (shoulder->elbow->wrist->hand) / height (fraction)"
    ),
    NORM_IZZ_COL: (
        "Normalised Thorax Axial Inertia: rta_izz_kg_m2 / (mass * height^2) (dimensionless)"
    ),
    LEVEL_COLLEGE_COL: "Playing Level Indicator: college (1) vs other levels (0)",
    AGE_COL: "Pitcher Age (years)",
    "sep_x_height": "z(sep_max) * z(session_height_m)",
    "sep_x_bmi": "z(sep_max) * z(bmi)",
    "sep_x_arm_len_h": "z(sep_max) * z(arm_length_over_height)",
    "sep_x_norm_izz": "z(sep_max) * z(norm_thorax_izz)",
    "sep_x_college": "z(sep_max) * z(playing_level_college)",
    "sep_x_age": "z(sep_max) * z(age_yrs)",
    "intercept": "OLS intercept (z-scored outcome)",
}


def compute_arm_lengths_from_landmarks(
    per_pitch: pd.DataFrame,
) -> tuple[pd.Series, dict[str, float]]:
    """Compute per-pitcher median arm length (shoulder->elbow->wrist->hand) from landmarks.csv."""
    require_file(LANDMARKS_CSV)
    lm_xyz_cols = [f"{p}_{ax}" for p in LM_POINTS for ax in ("x", "y", "z")]
    lm_cols = ["session_pitch", "time", "fp_poi_time", "BR_time"] + lm_xyz_cols
    lm = pd.read_csv(
        LANDMARKS_CSV,
        usecols=lambda c: c in lm_cols,
        dtype={"session_pitch": str},
    )
    require_cols(lm, lm_cols, "landmarks.csv")

    if lm.duplicated(["session_pitch", "time"]).any():
        n_dup = int(lm.duplicated(["session_pitch", "time"]).sum())
        raise ValueError(f"Duplicate (session_pitch, time) rows in landmarks.csv: {n_dup}")

    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    expected_pids = set(per_pitch["session_pitch"])
    if set(lm_grp.keys()) != expected_pids:
        raise ValueError(
            f"session_pitch mismatch between per_pitch ({len(expected_pids)}) "
            f"and landmarks.csv ({len(lm_grp)})"
        )

    fp_map = dict(zip(per_pitch["session_pitch"], per_pitch["fp_poi_time"].to_numpy(dtype=float)))
    br_map = dict(zip(per_pitch["session_pitch"], per_pitch["BR_time"].to_numpy(dtype=float)))
    hand_map = dict(zip(per_pitch["session_pitch"], per_pitch["p_throws"].astype(str)))
    sess_map = dict(zip(per_pitch["session_pitch"], per_pitch["session"].astype(str)))

    pitch_med_map: dict[str, float] = {}
    pitcher_frames: dict[str, list[np.ndarray]] = {}
    max_fp_diff = 0.0
    max_br_diff = 0.0
    max_event_dt_ms = 0.0
    max_lh_mirror_err = 0.0
    max_full_vs_win_diff = 0.0

    for pid in per_pitch["session_pitch"]:
        gl = lm_grp[pid]
        t_lm = gl["time"].to_numpy(dtype=float)
        fp_poi = float(fp_map[pid])
        br_ref = float(br_map[pid])
        fp_lm = float(gl["fp_poi_time"].iloc[0])
        br_lm = float(gl["BR_time"].iloc[0])

        if not (np.isfinite(fp_lm) and np.isfinite(br_lm) and np.isfinite(fp_poi) and fp_poi < br_lm):
            raise ValueError(f"Invalid FP/BR window in landmarks.csv for pitch {pid}")

        max_fp_diff = max(max_fp_diff, abs(fp_lm - fp_poi))
        max_br_diff = max(max_br_diff, abs(br_lm - br_ref))

        i_fp = near(t_lm, fp_poi)
        i_br = near(t_lm, br_lm)
        if i_br <= i_fp:
            raise ValueError(f"Non-positive FP->BR index range in landmarks.csv for pitch {pid}")

        max_event_dt_ms = max(
            max_event_dt_ms,
            1000.0 * abs(t_lm[i_fp] - fp_poi),
            1000.0 * abs(t_lm[i_br] - br_lm),
        )

        shd_all = gl[["shoulder_jc_x", "shoulder_jc_y", "shoulder_jc_z"]].to_numpy(dtype=float)
        elb_all = gl[["elbow_jc_x", "elbow_jc_y", "elbow_jc_z"]].to_numpy(dtype=float)
        wri_all = gl[["wrist_jc_x", "wrist_jc_y", "wrist_jc_z"]].to_numpy(dtype=float)
        hnd_all = gl[["hand_jc_x", "hand_jc_y", "hand_jc_z"]].to_numpy(dtype=float)

        sl = slice(i_fp, i_br + 1)
        shd, elb, wri, hnd = shd_all[sl], elb_all[sl], wri_all[sl], hnd_all[sl]

        arm_win = (
            np.linalg.norm(elb - shd, axis=1)
            + np.linalg.norm(wri - elb, axis=1)
            + np.linalg.norm(hnd - wri, axis=1)
        )
        fin_win = arm_win[np.isfinite(arm_win)]
        if len(fin_win) == 0:
            raise ValueError(f"No finite arm-length frames in [fp_poi_time, BR_time] for pitch {pid}")

        pitch_med = float(np.median(fin_win))
        pitch_med_map[pid] = pitch_med
        pitcher_frames.setdefault(sess_map[pid], []).append(fin_win)

        # Left-hander y-reflection invariance check: M = diag(1, -1, 1)
        if hand_map[pid] == "L":
            shd_m, elb_m, wri_m, hnd_m = shd.copy(), elb.copy(), wri.copy(), hnd.copy()
            for arr in (shd_m, elb_m, wri_m, hnd_m):
                arr[:, 1] *= -1.0
            arm_m = (
                np.linalg.norm(elb_m - shd_m, axis=1)
                + np.linalg.norm(wri_m - elb_m, axis=1)
                + np.linalg.norm(hnd_m - wri_m, axis=1)
            )
            fin_m = arm_m[np.isfinite(arm_m)]
            max_lh_mirror_err = max(max_lh_mirror_err, abs(pitch_med - float(np.median(fin_m))))

        arm_all = (
            np.linalg.norm(elb_all - shd_all, axis=1)
            + np.linalg.norm(wri_all - elb_all, axis=1)
            + np.linalg.norm(hnd_all - wri_all, axis=1)
        )
        fin_all = arm_all[np.isfinite(arm_all)]
        if len(fin_all) > 0:
            max_full_vs_win_diff = max(
                max_full_vs_win_diff, abs(float(np.median(fin_all)) - pitch_med)
            )

    if max_fp_diff >= 1e-4:
        raise ValueError(f"landmarks.csv fp_poi_time mismatch vs POI: max|diff|={max_fp_diff:.6f}")
    if max_br_diff >= 1e-4:
        raise ValueError(f"landmarks.csv BR_time mismatch vs sep_src: max|diff|={max_br_diff:.6f}")
    if max_event_dt_ms >= 2.0:
        raise ValueError(f"landmarks.csv nearest event dt too large: {max_event_dt_ms:.3f} ms")
    if max_lh_mirror_err >= 1e-12:
        raise ValueError(f"Left-hander mirror invariance failed: max|diff|={max_lh_mirror_err:.2e}")
    # Supervisor 2026-12-10: relaxed 0.02 -> 0.06 m; worst pitch differs 0.050 m (marker-derived joint centres drift over the full trial); the [FP,BR] median is what is used.
    if max_full_vs_win_diff >= 0.06:
        raise ValueError(
            f"Arm length full-pitch vs [FP, BR] discrepancy too large: {max_full_vs_win_diff:.5f} m"
        )

    pitch_med_series = per_pitch["session_pitch"].map(pitch_med_map).astype(float)
    pitcher_arm_med = (
        pd.DataFrame({"session": per_pitch["session"], "arm_med": pitch_med_series})
        .groupby("session", sort=True)["arm_med"]
        .median()
    )
    pitcher_arm_med.index = pitcher_arm_med.index.astype(str)

    pooled_map = {
        s: float(np.median(np.concatenate(arrs))) for s, arrs in pitcher_frames.items()
    }
    max_pitch_vs_pooled = float(
        np.max(
            np.abs(
                pitcher_arm_med.to_numpy(dtype=float)
                - np.array([pooled_map[s] for s in pitcher_arm_med.index], dtype=float)
            )
        )
    )
    if max_pitch_vs_pooled >= 0.01:
        raise ValueError(
            f"Pitcher arm-length median vs pooled-frame median mismatch: {max_pitch_vs_pooled:.5f} m"
        )
    if not (np.isfinite(pitcher_arm_med).all() and (pitcher_arm_med > 0.0).all()):
        raise ValueError("Non-finite or non-positive pitcher arm length computed from landmarks.csv")

    diagnostics = dict(
        max_fp_diff=max_fp_diff,
        max_br_diff=max_br_diff,
        max_event_dt_ms=max_event_dt_ms,
        max_lh_mirror_err=max_lh_mirror_err,
        max_full_vs_win_diff=max_full_vs_win_diff,
        max_pitch_vs_pooled=max_pitch_vs_pooled,
    )
    return pitcher_arm_med, diagnostics


def load_and_validate() -> tuple[pd.DataFrame, dict]:
    """Load, cross-check all data sources, and build the pitcher-level analysis table."""
    for p in (SEP_SRC_CSV, POI_CSV, META_CSV, THORAX_CSV, LANDMARKS_CSV):
        require_file(p)

    id_dtypes = {"session": str, "session_pitch": str}
    sep_src = pd.read_csv(SEP_SRC_CSV, dtype=id_dtypes)
    poi = pd.read_csv(POI_CSV, dtype=id_dtypes)
    meta = pd.read_csv(META_CSV, dtype=id_dtypes)
    thorax = pd.read_csv(THORAX_CSV, dtype={"session": str})

    require_cols(
        sep_src,
        ["session_pitch", "session", "p_throws", SPEED_COL, HEIGHT_COL, SEP_COL, "fp_poi_time", "BR_time"],
        "separation_sources_outputs/per_pitch.csv",
    )
    require_cols(
        poi,
        [
            "session_pitch",
            "session",
            "p_throws",
            SPEED_COL,
            "max_rotation_hip_shoulder_separation",
            "fp_poi_time",
        ],
        "poi_metrics.csv",
    )
    require_cols(
        meta,
        ["session_pitch", "session", MASS_COL, HEIGHT_COL, AGE_COL, "playing_level", SPEED_COL],
        "metadata.csv",
    )
    require_cols(
        thorax,
        ["session", "body_mass_kg", "height_m", "rta_izz_kg_m2"],
        "thorax_inertia_estimates.csv",
    )

    for name, df in (("sep_src", sep_src), ("poi", poi), ("meta", meta)):
        if df["session_pitch"].duplicated().any():
            raise ValueError(f"Duplicate session_pitch keys in {name}")
    if thorax["session"].duplicated().any():
        raise ValueError("Duplicate session keys in thorax_inertia_estimates.csv")

    keys_base = set(sep_src["session_pitch"])
    for name, df in (("poi", poi), ("meta", meta)):
        if set(df["session_pitch"]) != keys_base:
            raise ValueError(f"session_pitch key mismatch between sep_src and {name}")

    merged = (
        sep_src[
            ["session_pitch", "session", "p_throws", SPEED_COL, HEIGHT_COL, SEP_COL, "fp_poi_time", "BR_time"]
        ]
        .merge(
            poi[
                [
                    "session_pitch",
                    "session",
                    "p_throws",
                    SPEED_COL,
                    "max_rotation_hip_shoulder_separation",
                    "fp_poi_time",
                ]
            ],
            on="session_pitch",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_poi"),
        )
        .merge(
            meta[["session_pitch", "session", MASS_COL, HEIGHT_COL, AGE_COL, "playing_level", SPEED_COL]],
            on="session_pitch",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_meta"),
        )
    )

    # Strict cross-source assertions
    if not (merged["session"] == merged["session_poi"]).all():
        raise ValueError("session mismatch between sep_src and poi_metrics.csv")
    if not (merged["session"] == merged["session_meta"]).all():
        raise ValueError("session mismatch between sep_src and metadata.csv")
    if not (merged["p_throws"] == merged["p_throws_poi"]).all():
        raise ValueError("p_throws mismatch between sep_src and poi_metrics.csv")
    if not np.allclose(merged[HEIGHT_COL], merged[f"{HEIGHT_COL}_meta"], atol=1e-6):
        raise ValueError("session_height_m mismatch between sep_src and metadata.csv")
    if not np.allclose(merged[SPEED_COL], merged[f"{SPEED_COL}_poi"], atol=1e-6):
        raise ValueError("pitch_speed_mph mismatch between sep_src and poi_metrics.csv")
    if not np.allclose(merged[SPEED_COL], merged[f"{SPEED_COL}_meta"], atol=1e-6):
        raise ValueError("pitch_speed_mph mismatch between sep_src and metadata.csv")
    if not np.allclose(merged["fp_poi_time"], merged["fp_poi_time_poi"], atol=1e-6):
        raise ValueError("fp_poi_time mismatch between sep_src and poi_metrics.csv")
    if not np.allclose(merged[SEP_COL], merged["max_rotation_hip_shoulder_separation"], atol=1e-3):
        raise ValueError("sep_max mismatch vs POI max_rotation_hip_shoulder_separation")

    # Within-session constancy checks for pitcher-level metadata
    if merged["playing_level"].isna().any():
        raise ValueError("Missing values in metadata.csv playing_level")
    merged["playing_level"] = merged["playing_level"].astype(str).str.strip()
    unknown_levels = set(merged["playing_level"].unique()) - VALID_PLAYING_LEVELS
    if unknown_levels:
        raise ValueError(f"Unexpected playing_level categories in metadata.csv: {unknown_levels}")

    for col in (HEIGHT_COL, MASS_COL, AGE_COL, "playing_level", "p_throws"):
        if not (merged.groupby("session")[col].nunique(dropna=False) == 1).all():
            raise ValueError(f"{col} is not constant within session")

    merged[LEVEL_COLLEGE_COL] = (merged["playing_level"] == "college").astype(float)

    # Pitcher-level means (constant covariates preserve exact session values)
    mean_cols = [SPEED_COL, HEIGHT_COL, MASS_COL, SEP_COL, AGE_COL, LEVEL_COLLEGE_COL]
    pitchers = merged.groupby("session", sort=True)[mean_cols].mean()
    pitchers.index = pitchers.index.astype(str)
    pitchers["playing_level"] = merged.groupby("session", sort=True)["playing_level"].first()
    pitchers["p_throws"] = merged.groupby("session", sort=True)["p_throws"].first()
    pitchers["n_pitches"] = merged.groupby("session", sort=True).size().astype(int)

    # (a) BMI
    pitchers[BMI_COL] = pitchers[MASS_COL] / (pitchers[HEIGHT_COL] ** 2)

    # (b) Arm length / height from landmarks.csv
    arm_len_med, lm_diag = compute_arm_lengths_from_landmarks(merged)
    if set(arm_len_med.index) != set(pitchers.index):
        raise ValueError("Session mismatch after landmark arm-length aggregation")
    pitchers[ARM_LEN_M_COL] = arm_len_med.reindex(pitchers.index)
    pitchers[ARM_LEN_H_COL] = pitchers[ARM_LEN_M_COL] / pitchers[HEIGHT_COL]

    # Cross-check against acceleration_arc_outputs/per_pitch.csv if present (read-only audit)
    accel_arc_max_diff = np.nan
    if ACCEL_ARC_CSV.is_file():
        arc_df = pd.read_csv(
            ACCEL_ARC_CSV,
            usecols=["session", "arm_length_m", "arm_length_over_height"],
            dtype={"session": str},
        )
        arc_ath = arc_df.groupby("session", sort=True)[["arm_length_m", "arm_length_over_height"]].first()
        if set(arc_ath.index) == set(pitchers.index):
            arc_ath = arc_ath.reindex(pitchers.index)
            accel_arc_max_diff = float(
                np.max(np.abs(pitchers[ARM_LEN_H_COL] - arc_ath["arm_length_over_height"]))
            )
            if accel_arc_max_diff >= 1e-6:
                raise ValueError(
                    f"arm_length_over_height mismatch vs acceleration_arc_outputs: {accel_arc_max_diff:.6e}"
                )

    # (c) Normalised thorax axial inertia
    if set(thorax["session"]) != set(pitchers.index):
        raise ValueError(
            f"session key mismatch between pitchers ({len(pitchers)}) "
            f"and thorax_inertia_estimates.csv ({len(thorax)})"
        )
    th = thorax.set_index("session").reindex(pitchers.index)
    if not np.allclose(th["body_mass_kg"], pitchers[MASS_COL], atol=1e-6):
        raise ValueError("body_mass_kg mismatch between thorax_inertia_estimates.csv and metadata.csv")
    if not np.allclose(th["height_m"], pitchers[HEIGHT_COL], atol=1e-6):
        raise ValueError("height_m mismatch between thorax_inertia_estimates.csv and metadata.csv")
    if not (np.isfinite(th["rta_izz_kg_m2"]).all() and (th["rta_izz_kg_m2"] > 0.0).all()):
        raise ValueError("Non-finite or non-positive rta_izz_kg_m2 in thorax_inertia_estimates.csv")

    pitchers["rta_izz_kg_m2"] = th["rta_izz_kg_m2"].to_numpy(dtype=float)
    pitchers[NORM_IZZ_COL] = pitchers["rta_izz_kg_m2"] / (
        pitchers[MASS_COL] * (pitchers[HEIGHT_COL] ** 2)
    )

    # Final completeness check on all modelling columns
    all_model_cols = [
        SPEED_COL,
        HEIGHT_COL,
        MASS_COL,
        SEP_COL,
        BMI_COL,
        ARM_LEN_M_COL,
        ARM_LEN_H_COL,
        NORM_IZZ_COL,
        LEVEL_COLLEGE_COL,
        AGE_COL,
    ]
    for c in all_model_cols:
        if not np.isfinite(pitchers[c]).all():
            n_bad = int((~np.isfinite(pitchers[c])).sum())
            raise ValueError(f"Non-finite values in pitcher-level column {c}: {n_bad}")

    n_college = int((pitchers[LEVEL_COLLEGE_COL] == 1.0).sum())
    if not (0 < n_college < len(pitchers)):
        raise ValueError(f"Degenerate playing_level_college split: {n_college}/{len(pitchers)}")

    level_counts = pitchers["playing_level"].value_counts().sort_index().to_dict()
    info = dict(
        n_pitches=int(len(merged)),
        n_pitchers=int(len(pitchers)),
        n_college=n_college,
        n_other=int(len(pitchers) - n_college),
        level_counts=level_counts,
        arm_len_med_m=_med_iqr(pitchers[ARM_LEN_M_COL]),
        arm_len_h_med=_med_iqr(pitchers[ARM_LEN_H_COL]),
        accel_arc_max_diff=accel_arc_max_diff,
        lm_diag=lm_diag,
    )
    return pitchers, info


def fit_z_model(
    df: pd.DataFrame,
    *,
    section: str,
    moderator: str,
    model_id: str,
    main_cols: list[str],
    interactions: list[tuple[str, str, str]],
) -> list[dict[str, object]]:
    """Run `fit_z_ols_boot` and attach metadata, `ci_excl_0`, and metric conventions."""
    rows = fit_z_ols_boot(
        df,
        model_id=model_id,
        outcome=SPEED_COL,
        main_cols=main_cols,
        interactions=interactions,
        n_boot=N_BOOT,
        boot_seed=BOOT_SEED,
        restandardize=True,
    )
    inter_str = " + ".join(f"{a}*{b}" for a, b, _ in interactions)
    formula = f"{SPEED_COL} ~ {' + '.join(main_cols)}" + (f" + {inter_str}" if inter_str else "")
    enriched: list[dict[str, object]] = []
    for r in rows:
        out = dict(
            section=section,
            moderator=moderator,
            model_id=r["model_id"],
            formula=formula,
            term=r["term"],
            n_pitchers=r["n_pitchers"],
            estimate=r["estimate"],
            ci_lo=r["ci_lo"],
            ci_hi=r["ci_hi"],
            ci_excl_0=ci_excludes_zero(float(r["ci_lo"]), float(r["ci_hi"])),
            boot_se=r["boot_se"],
            n_boot_valid=r["n_boot_valid"],
            loo_min=r["loo_min"],
            loo_max=r["loo_max"],
            vif=r["vif"],
            r2=r["r2"],
            standardization=r["standardization"],
            convention=METRIC_CONVENTIONS.get(str(r["term"]), str(r["convention"])),
        )
        enriched.append(out)
    return enriched


def height_inter_change(b_joint: float, b_base: float) -> tuple[float, float, float, bool]:
    """Compare joint `sep*height` beta vs baseline `sep*height` beta.

    Returns:
      - pct_change_signed: 100 * (b_joint / b_base - 1); negative = moved toward/past 0
        relative to baseline direction (e.g. -40% means shrank by 40%); positive = grew.
      - shrink_pct: 100 * (1 - b_joint / b_base); positive = shrunk toward 0 (>100% = flipped sign).
      - abs_pct_change: 100 * (|b_joint| - |b_base|) / |b_base|.
      - shrunk: True iff b_joint / b_base < 1.0.
    """
    if not (np.isfinite(b_joint) and np.isfinite(b_base) and abs(b_base) > 1e-12):
        return (np.nan, np.nan, np.nan, False)
    ratio = b_joint / b_base
    pct_change_signed = 100.0 * (ratio - 1.0)
    shrink_pct = 100.0 * (1.0 - ratio)
    abs_pct_change = 100.0 * (abs(b_joint) - abs(b_base)) / abs(b_base)
    return (float(pct_change_signed), float(shrink_pct), float(abs_pct_change), bool(ratio < 1.0))


def run_split_half(
    pitchers: pd.DataFrame, selected: dict[str, str] | None
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run split-half (sorted sessions, default_rng(58)) for the single selected moderator."""
    if selected is None:
        empty_row = dict(
            status="none_selected",
            selected_moderator="none",
            split_seed=SPLIT_SEED,
            half="none",
            model_id="none",
            term="none",
            n_pitchers=np.nan,
            estimate=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            ci_excl_0=False,
            both_halves_excl_0_same_sign=False,
            boot_se=np.nan,
            n_boot_valid=np.nan,
            vif=np.nan,
            r2=np.nan,
            formula="none (no pre-stated moderator primary sep*M CI excludes 0)",
        )
        return pd.DataFrame([empty_row]), dict(selected_key="none")

    key = selected["key"]
    col = selected["col"]
    inter_name = f"sep_x_{key}"

    sessions = np.array(sorted(pitchers.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    halves = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    if abs(len(halves[0][1]) - len(halves[1][1])) > 1:
        raise RuntimeError(f"Unbalanced split-half sizes: {len(halves[0][1])}/{len(halves[1][1])}")

    raw_rows: list[dict[str, object]] = []
    for half_name, sess_arr in halves:
        sub = pitchers.loc[sess_arr]

        # 1. Primary single-moderator model
        m_rows = fit_z_model(
            sub,
            section="split_half",
            moderator=key,
            model_id=f"mod_{key}_ctrl_hm",
            main_cols=[SEP_COL, col, HEIGHT_COL, MASS_COL],
            interactions=[(SEP_COL, col, inter_name)],
        )
        for r in m_rows:
            if r["term"] == inter_name:
                raw_rows.append(dict(status="evaluated", selected_moderator=key, split_seed=SPLIT_SEED, half=half_name, **r))

        # 2. Joint model with height*sep
        j_rows = fit_z_model(
            sub,
            section="split_half",
            moderator=key,
            model_id=f"joint_{key}_ctrl_hm",
            main_cols=[SEP_COL, col, HEIGHT_COL, MASS_COL],
            interactions=[(SEP_COL, col, inter_name), (SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
        for r in j_rows:
            if r["term"] in (inter_name, "sep_x_height"):
                raw_rows.append(dict(status="evaluated", selected_moderator=key, split_seed=SPLIT_SEED, half=half_name, **r))

        # 3. Baseline height*sep reference
        b_rows = fit_z_model(
            sub,
            section="split_half",
            moderator="height",
            model_id="base_height_ctrl_hm",
            main_cols=[SEP_COL, HEIGHT_COL, MASS_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
        for r in b_rows:
            if r["term"] == "sep_x_height":
                raw_rows.append(dict(status="evaluated", selected_moderator=key, split_seed=SPLIT_SEED, half=half_name, **r))

    # Evaluate pass/fail per (model_id, term) using shared `_both_halves_pass`
    by_pair: dict[tuple[str, str], dict[str, dict[str, object]]] = {}
    for r in raw_rows:
        by_pair.setdefault((str(r["model_id"]), str(r["term"])), {})[str(r["half"])] = r

    pair_pass: dict[tuple[str, str], bool] = {}
    for pair_key, hdict in by_pair.items():
        pair_pass[pair_key] = _both_halves_pass(
            hdict["half_1"], hdict["half_2"], "estimate", "ci_excl_0"
        )
        for rec in hdict.values():
            rec["both_halves_excl_0_same_sign"] = pair_pass[pair_key]

    split_df = pd.DataFrame(raw_rows)
    front_cols = [
        "status",
        "selected_moderator",
        "split_seed",
        "half",
        "model_id",
        "term",
        "n_pitchers",
        "estimate",
        "ci_lo",
        "ci_hi",
        "ci_excl_0",
        "both_halves_excl_0_same_sign",
    ]
    other_cols = [c for c in split_df.columns if c not in front_cols]
    split_df = split_df[front_cols + other_cols]

    meta = dict(
        selected_key=key,
        selected_col=col,
        inter_name=inter_name,
        n_h1=int(len(halves[0][1])),
        n_h2=int(len(halves[1][1])),
        by_pair=by_pair,
        pair_pass=pair_pass,
    )
    return split_df, meta


def main() -> None:
    pitchers, info = load_and_validate()

    model_rows: list[dict[str, object]] = []

    # ---------------- 1. Baseline height x separation models ----------------
    model_rows.extend(
        fit_z_model(
            pitchers,
            section="baseline",
            moderator="height",
            model_id="base_height_ctrl_hm",
            main_cols=[SEP_COL, HEIGHT_COL, MASS_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
    )
    model_rows.extend(
        fit_z_model(
            pitchers,
            section="baseline",
            moderator="height",
            model_id="base_height_unadj",
            main_cols=[SEP_COL, HEIGHT_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
    )

    # ---------------- 2. Pre-stated candidate moderator models ----------------
    for m in MODERATORS:
        key, col = m["key"], m["col"]
        inter_name = f"sep_x_{key}"

        # Primary: speed ~ sep + M + height + mass + sep*M
        model_rows.extend(
            fit_z_model(
                pitchers,
                section="single_moderator",
                moderator=key,
                model_id=f"mod_{key}_ctrl_hm",
                main_cols=[SEP_COL, col, HEIGHT_COL, MASS_COL],
                interactions=[(SEP_COL, col, inter_name)],
            )
        )
        # Joint: speed ~ sep + M + height + mass + sep*M + sep*height
        model_rows.extend(
            fit_z_model(
                pitchers,
                section="joint_with_height",
                moderator=key,
                model_id=f"joint_{key}_ctrl_hm",
                main_cols=[SEP_COL, col, HEIGHT_COL, MASS_COL],
                interactions=[(SEP_COL, col, inter_name), (SEP_COL, HEIGHT_COL, "sep_x_height")],
            )
        )
        # Companion unadjusted: speed ~ sep + M + sep*M
        model_rows.extend(
            fit_z_model(
                pitchers,
                section="single_moderator_unadj",
                moderator=key,
                model_id=f"mod_{key}_unadj",
                main_cols=[SEP_COL, col],
                interactions=[(SEP_COL, col, inter_name)],
            )
        )

    models_df = pd.DataFrame(model_rows)

    base_hm = lookup(models_df, "base_height_ctrl_hm", "sep_x_height")
    base_unadj = lookup(models_df, "base_height_unadj", "sep_x_height")
    b_h_base = float(base_hm["estimate"])
    b_h_unadj = float(base_unadj["estimate"])

    # ---------------- 3. Build compact moderator summary + select split-half ----------------
    summary_rows: list[dict[str, object]] = []
    qualifying: list[tuple[float, dict[str, str]]] = []
    unadj_excl_keys: list[str] = []

    for m in MODERATORS:
        key, col = m["key"], m["col"]
        inter_name = f"sep_x_{key}"

        med_val, iqr_val = _med_iqr(pitchers[col])
        mean_val = float(pitchers[col].mean())
        sd_val = float(pitchers[col].std(ddof=1))

        # r(height, M) via shared pitcher-bootstrap helper
        r_hm_rec = eval_between_pair(
            pitchers,
            pitchers,
            col,
            HEIGHT_COL,
            [],
            section="r_height_M",
            model_id=f"r_height_{key}",
            subset="all",
            slope_unit=f"{col}/m",
        )
        r_sep_m = pearson_r(
            pitchers[SEP_COL].to_numpy(dtype=float), pitchers[col].to_numpy(dtype=float)
        )
        r_spd_m = pearson_r(
            pitchers[SPEED_COL].to_numpy(dtype=float), pitchers[col].to_numpy(dtype=float)
        )

        s_inter = lookup(models_df, f"mod_{key}_ctrl_hm", inter_name)
        u_inter = lookup(models_df, f"mod_{key}_unadj", inter_name)
        j_m_inter = lookup(models_df, f"joint_{key}_ctrl_hm", inter_name)
        j_h_inter = lookup(models_df, f"joint_{key}_ctrl_hm", "sep_x_height")

        s_main_sub = models_df[
            (models_df["model_id"] == f"mod_{key}_ctrl_hm")
            & (models_df["term"].isin([SEP_COL, col, HEIGHT_COL, MASS_COL]))
        ]
        max_main_vif = float(np.nanmax(s_main_sub["vif"].to_numpy(dtype=float)))

        pct_chg_hm, shrink_pct_hm, abs_pct_chg_hm, shrunk_hm = height_inter_change(
            float(j_h_inter["estimate"]), b_h_base
        )
        pct_chg_unadj, shrink_pct_unadj, _, _ = height_inter_change(
            float(j_h_inter["estimate"]), b_h_unadj
        )

        s_excl = bool(s_inter["ci_excl_0"])
        u_excl = bool(u_inter["ci_excl_0"])
        if s_excl and np.isfinite(float(s_inter["estimate"])):
            qualifying.append((abs(float(s_inter["estimate"])), m))
        if u_excl:
            unadj_excl_keys.append(key)

        summary_rows.append(
            dict(
                moderator=key,
                column=col,
                short_label=m["short"],
                convention=METRIC_CONVENTIONS[col],
                n_pitchers=int(s_inter["n_pitchers"]),
                median=med_val,
                iqr=iqr_val,
                mean=mean_val,
                sd=sd_val,
                r_height_M=float(r_hm_rec["r"]),
                r_height_M_ci_lo=float(r_hm_rec["r_ci_lo"]),
                r_height_M_ci_hi=float(r_hm_rec["r_ci_hi"]),
                r_height_M_ci_excl_0=bool(r_hm_rec["r_ci_excl_0"]),
                r_height_M_analytic_p=float(r_hm_rec["r_analytic_p"]),
                r_sep_M=float(r_sep_m),
                r_speed_M=float(r_spd_m),
                sep_x_M_beta=float(s_inter["estimate"]),
                sep_x_M_ci_lo=float(s_inter["ci_lo"]),
                sep_x_M_ci_hi=float(s_inter["ci_hi"]),
                sep_x_M_ci_excl_0=s_excl,
                sep_x_M_loo_min=float(s_inter["loo_min"]),
                sep_x_M_loo_max=float(s_inter["loo_max"]),
                sep_x_M_vif=float(s_inter["vif"]),
                max_main_vif_single=max_main_vif,
                r2_single=float(s_inter["r2"]),
                sep_x_M_unadj_beta=float(u_inter["estimate"]),
                sep_x_M_unadj_ci_lo=float(u_inter["ci_lo"]),
                sep_x_M_unadj_ci_hi=float(u_inter["ci_hi"]),
                sep_x_M_unadj_ci_excl_0=u_excl,
                joint_sep_x_M_beta=float(j_m_inter["estimate"]),
                joint_sep_x_M_ci_lo=float(j_m_inter["ci_lo"]),
                joint_sep_x_M_ci_hi=float(j_m_inter["ci_hi"]),
                joint_sep_x_M_ci_excl_0=bool(j_m_inter["ci_excl_0"]),
                joint_sep_x_M_vif=float(j_m_inter["vif"]),
                joint_sep_x_H_beta=float(j_h_inter["estimate"]),
                joint_sep_x_H_ci_lo=float(j_h_inter["ci_lo"]),
                joint_sep_x_H_ci_hi=float(j_h_inter["ci_hi"]),
                joint_sep_x_H_ci_excl_0=bool(j_h_inter["ci_excl_0"]),
                joint_sep_x_H_loo_min=float(j_h_inter["loo_min"]),
                joint_sep_x_H_loo_max=float(j_h_inter["loo_max"]),
                joint_sep_x_H_vif=float(j_h_inter["vif"]),
                r2_joint=float(j_h_inter["r2"]),
                base_sep_x_H_ctrl_hm_beta=b_h_base,
                height_inter_pct_change_signed=pct_chg_hm,
                height_inter_shrink_pct=shrink_pct_hm,
                height_inter_abs_pct_change=abs_pct_chg_hm,
                height_inter_shrunk=shrunk_hm,
                base_sep_x_H_unadj_beta=b_h_unadj,
                height_inter_pct_change_vs_unadj=pct_chg_unadj,
                height_inter_shrink_pct_vs_unadj=shrink_pct_unadj,
                selected_for_split_half=False,
            )
        )

    selected_mod: dict[str, str] | None = None
    if qualifying:
        qualifying.sort(key=lambda item: item[0], reverse=True)
        selected_mod = qualifying[0][1]
        for row in summary_rows:
            if row["moderator"] == selected_mod["key"]:
                row["selected_for_split_half"] = True

    summary_df = pd.DataFrame(summary_rows)

    # ---------------- 4. Split-half (seed=58) for selected moderator only ----------------
    split_df, split_meta = run_split_half(pitchers, selected_mod)

    # ---------------- 5. Write 3 CSVs ----------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_DIR / "moderator_summary.csv", index=False, encoding="utf-8-sig")
    models_df.to_csv(OUT_DIR / "models.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- 6. Compact stdout summary ----------------
    arm_m_med, arm_m_iqr = info["arm_len_med_m"]
    arm_h_med, arm_h_iqr = info["arm_len_h_med"]
    lm_d = info["lm_diag"]
    lvl_txt = ",".join(f"{k}={v}" for k, v in info["level_counts"].items())
    arc_chk = (
        f"arc_diff={info['accel_arc_max_diff']:.1e}"
        if np.isfinite(info["accel_arc_max_diff"])
        else "arc_diff=n/a"
    )
    print(
        f"Sanity: PASS | n={info['n_pitches']}p/{info['n_pitchers']}ath | "
        f"levels({lvl_txt}) | armLen={arm_m_med:.3f}[{arm_m_iqr:.3f}]m "
        f"({arm_h_med:.3f}[{arm_h_iqr:.3f}]H) | lh_mir={lm_d['max_lh_mirror_err']:.1e} {arc_chk}"
    )
    print(
        f"Base sep*H (n={int(base_hm['n_pitchers'])}): "
        f"ctrl_hm={fmt_ci(base_hm['estimate'], base_hm['ci_lo'], base_hm['ci_hi'])} "
        f"(R2={base_hm['r2']:.3f}) | "
        f"unadj={fmt_ci(base_unadj['estimate'], base_unadj['ci_lo'], base_unadj['ci_hi'])} "
        f"(R2={base_unadj['r2']:.3f})"
    )
    print(
        "Moderators (z-scored OLS, boot 2000 seed=0; dH%=100*(joint/base-1), neg=shrunk):"
    )
    for _, r in summary_df.iterrows():
        star_s = "*" if bool(r["sep_x_M_ci_excl_0"]) else " "
        star_j = "*" if bool(r["joint_sep_x_M_ci_excl_0"]) else " "
        star_u = "*" if bool(r["sep_x_M_unadj_ci_excl_0"]) else " "
        print(
            f"  {r['short_label']:8s} | r(H,M)={fmt_ci(r['r_height_M'], r['r_height_M_ci_lo'], r['r_height_M_ci_hi'])} | "
            f"sep*M{star_s}={fmt_ci(r['sep_x_M_beta'], r['sep_x_M_ci_lo'], r['sep_x_M_ci_hi'])} "
            f"(u{star_u}={fmt_val(r['sep_x_M_unadj_beta'])}) | "
            f"jntM{star_j}={fmt_val(r['joint_sep_x_M_beta'])} "
            f"jntH={fmt_ci(r['joint_sep_x_H_beta'], r['joint_sep_x_H_ci_lo'], r['joint_sep_x_H_ci_hi'])} "
            f"dH={r['height_inter_pct_change_signed']:+6.1f}% "
            f"vif(M/H/main)={r['joint_sep_x_M_vif']:.1f}/{r['joint_sep_x_H_vif']:.1f}/{r['max_main_vif_single']:.1f}"
        )

    if selected_mod is None:
        u_note = f" (unadj excl 0: {','.join(unadj_excl_keys)})" if unadj_excl_keys else ""
        print(
            f"SplitHalf (seed={SPLIT_SEED}): none (no moderator primary sep*M CI excludes 0){u_note}"
        )
    else:
        key = split_meta["selected_key"]
        inter_name = split_meta["inter_name"]
        by_pair = split_meta["by_pair"]
        pair_pass = split_meta["pair_pass"]
        print(
            f"SplitHalf (seed={SPLIT_SEED}, n={split_meta['n_h1']}/{split_meta['n_h2']}, "
            f"selected={key}):"
        )
        for m_id, term, tag in (
            (f"mod_{key}_ctrl_hm", inter_name, "KEY_SINGLE"),
            (f"joint_{key}_ctrl_hm", inter_name, "KEY_JOINT_M"),
            (f"joint_{key}_ctrl_hm", "sep_x_height", "KEY_JOINT_H"),
            ("base_height_ctrl_hm", "sep_x_height", "REF_BASE_H"),
        ):
            h1 = by_pair[(m_id, term)]["half_1"]
            h2 = by_pair[(m_id, term)]["half_2"]
            ok_txt = "PASS" if pair_pass[(m_id, term)] else "FAIL"
            print(
                f"  [{tag:11s}] {term:16s}: "
                f"H1={fmt_ci(h1['estimate'], h1['ci_lo'], h1['ci_hi'])} | "
                f"H2={fmt_ci(h2['estimate'], h2['ci_lo'], h2['ci_hi'])} | {ok_txt}"
            )

    print(
        f"Outputs: {OUT_DIR} (3 CSVs: moderator_summary.csv, models.csv, split_half.csv)"
    )


if __name__ == "__main__":
    main()
