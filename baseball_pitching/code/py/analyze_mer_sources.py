"""Screen kinematic, timing, and anthropometric correlates of peak shoulder external rotation (MER).

Reuses helpers, constants, and data conventions from
`analyze_mer_varus_mechanism.py`, `analyze_kinematic_sequence.py`, and
`analyze_elbow_varus_efficiency.py`:
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata)
  - Foot plant (FP) = `fp_poi_time` strictly (never `fp_10_time` / `fp_100_time`)
  - Target = POI `max_shoulder_external_rotation` (MER, External (+)/Internal (-), deg),
    validated against `shoulder_angle_z` at `MER_time` and `max(shoulder_angle_z)` in
    `[fp_poi_time, BR_time]` (`r > 0.99` overall, R, and L)
  - MER-frame angles = read per pitch from `full_sig/joint_angles.csv` at nearest
    sample to `MER_time`; all 7 angle columns validated at `fp_poi_time` vs POI FP
    columns (`r > 0.999`, `med|d| < 0.1 deg`), and 4 available MER angles cross-validated
    vs POI `*_mer` columns (`r > 0.99` overall, R, and L)
  - Torso velocity peak = `argmax(torso_velo_z)` in `[fp_poi_time, BR_time]` from
    `full_sig/joint_velos.csv`, validated vs POI `max_torso_rotational_velo`
    (`r > 0.99` overall, R, and L)
  - Bootstrap CI = 2000 pitcher / pitcher-cluster resamples, `seed = 0`
  - Split-half = sorted sessions shuffled with `np.random.default_rng(16)`

Pre-stated candidates (13 total when `age_yrs` is present in `metadata.csv`):
  1.  `shoulder_external_rotation_fp`     : POI `shoulder_external_rotation_fp` (deg)
  2.  `shoulder_abduction_mer`            : `shoulder_angle_y` at `MER_time` (deg)
  3.  `shoulder_horizontal_abduction_mer` : `shoulder_angle_x` at `MER_time` (deg)
  4.  `elbow_flexion_mer`                 : `elbow_angle_x` at `MER_time` (deg)
  5.  `torso_forward_tilt_mer`            : `torso_angle_x` at `MER_time` (deg)
  6.  `torso_lateral_tilt_mer`            : `torso_angle_y` at `MER_time` (deg)
  7.  `torso_rotation_mer`                : `torso_angle_z` at `MER_time` (deg)
  8.  `max_torso_rotational_velo`         : POI `max_torso_rotational_velo` (deg/s)
  9.  `torso_peak_to_mer_lag_ms`          : `1000 * (MER_time - t_torso_peak)` (ms)
  10. `fp_to_mer_duration_ms`             : `1000 * (MER_time - fp_poi_time)` (ms)
  11. `session_height_m`                  : `metadata.csv` `session_height_m` (m)
  12. `session_mass_kg`                   : `metadata.csv` `session_mass_kg` (kg)
  13. `age_yrs` (if present in metadata)  : `metadata.csv` `age_yrs` (yr)

Analyses:
  1. Between pitchers (pitcher means): Pearson r with MER, pitcher bootstrap 95% CI
     (2000 resamples, seed 0), raw p-value, and Benjamini-Hochberg FDR q-value across
     the pre-stated candidate list. Within pitcher (pitcher-centred): Pearson r with
     pitcher-cluster bootstrap 95% CI (2000 resamples, seed 0).
  2. Multivariable between-pitcher OLS model of MER using all BH-significant
     (`q < 0.05`) between-pitcher candidates: full-sample coefficients + bootstrap CIs,
     R^2, adj R^2, VIFs, and leave-one-pitcher-out (LOPO) CV R^2 (plus nested-selection
     LOPO CV R^2 diagnostic).
  3. Split-half (`sorted(sessions)`, `np.random.default_rng(16)` shuffle) for the top 3
     between-pitcher and top 3 within-pitcher candidates (ranked by `|r|` on full sample):
     r + 95% bootstrap CI per half.

Outputs (4 CSVs) in:
  baseball_pitching/code/py/mer_sources_outputs/
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_elbow_varus_efficiency import bh_adjust
from analyze_kinematic_sequence import (
    MATCH_R_THRESHOLD,
    safe_within_pitcher_r,
)
from analyze_mer_varus_mechanism import (
    ANGLE_MATCH_MAD_TOL,
    ANGLE_MATCH_R_THRESHOLD,
    BOOT_SEED,
    DATA_DIR,
    HEIGHT_COL,
    MASS_COL,
    MER_COL,
    N_BOOT,
    PEAK_MATCH_R_THRESHOLD,
    SPEED_COL,
    _solve_centred_scaled_slopes,
    between_pitcher_joint_ols_ci,
    match_stats,
    near,
    pearson_r,
    r_pvalue,
    require_cols,
    safe_boot_r_ci,
)

OUT_DIR = HERE / "mer_sources_outputs"
SPLIT_SEED = 16
BH_ALPHA = 0.05

# Full-signal angles read at MER_time (and validated at fp_poi_time vs POI FP columns)
MER_ANGLE_SPECS: list[dict[str, str]] = [
    dict(
        key="shoulder_abduction_mer",
        sig_col="shoulder_angle_y",
        poi_fp_col="shoulder_abduction_fp",
        poi_mer_col="",
        source="joint_angles.csv:shoulder_angle_y@MER_time",
        label="Shoulder Angle Y at MER (Abduction (+)/Adduction (-), deg)",
        sign_convention="Abduction (+)/Adduction (-)",
        readme_sign_note=(
            "Validated vs POI shoulder_abduction_fp (positive ~85-95 deg for R & L); "
            "README Kinematics table prints reversed 'Add (+)/Abduction (-)'"
        ),
        units="deg",
    ),
    dict(
        key="shoulder_horizontal_abduction_mer",
        sig_col="shoulder_angle_x",
        poi_fp_col="shoulder_horizontal_abduction_fp",
        poi_mer_col="",
        source="joint_angles.csv:shoulder_angle_x@MER_time",
        label="Shoulder Angle X at MER (Horizontal Abduction (+)/Adduction (-), deg)",
        sign_convention="Horizontal Abduction (+)/Adduction (-)",
        readme_sign_note="Matches README Kinematics table & POI shoulder_horizontal_abduction_fp",
        units="deg",
    ),
    dict(
        key="elbow_flexion_mer",
        sig_col="elbow_angle_x",
        poi_fp_col="elbow_flexion_fp",
        poi_mer_col="elbow_flexion_mer",
        source="joint_angles.csv:elbow_angle_x@MER_time",
        label="Elbow Angle X at MER (Flexion (+)/Extension (-), deg)",
        sign_convention="Flexion (+)/Extension (-)",
        readme_sign_note="Matches README Kinematics table, POI elbow_flexion_fp & elbow_flexion_mer",
        units="deg",
    ),
    dict(
        key="torso_forward_tilt_mer",
        sig_col="torso_angle_x",
        poi_fp_col="torso_anterior_tilt_fp",
        poi_mer_col="torso_anterior_tilt_mer",
        source="joint_angles.csv:torso_angle_x@MER_time",
        label="Torso Angle X at MER (Flexion (+)/Extension (-), deg)",
        sign_convention="Flexion (+)/Extension (-)",
        readme_sign_note="Matches README Kinematics table, POI torso_anterior_tilt_fp & _mer",
        units="deg",
    ),
    dict(
        key="torso_lateral_tilt_mer",
        sig_col="torso_angle_y",
        poi_fp_col="torso_lateral_tilt_fp",
        poi_mer_col="torso_lateral_tilt_mer",
        source="joint_angles.csv:torso_angle_y@MER_time",
        label="Torso Angle Y at MER (Glove-Side (+)/Throwing-Side (-) Lateral Flexion, deg)",
        sign_convention="Glove-Side (+)/Throwing-Side (-) Lateral Flexion",
        readme_sign_note="Matches README Kinematics table, POI torso_lateral_tilt_fp & _mer",
        units="deg",
    ),
    dict(
        key="torso_rotation_mer",
        sig_col="torso_angle_z",
        poi_fp_col="torso_rotation_fp",
        poi_mer_col="torso_rotation_mer",
        source="joint_angles.csv:torso_angle_z@MER_time",
        label="Torso Angle Z at MER (Axial Rotation Towards (+)/Away (-) from Home Plate, deg)",
        sign_convention="Axial Rotation Towards (+)/Away (-) from Home Plate",
        readme_sign_note="Matches README Kinematics table, POI torso_rotation_fp & _mer",
        units="deg",
    ),
]

# Additional angle validated at FP & MER (target shoulder ER)
SHOULDER_ER_VAL_SPEC: dict[str, str] = dict(
    sig_col="shoulder_angle_z",
    poi_fp_col="shoulder_external_rotation_fp",
    poi_mer_col=MER_COL,
)


def build_candidate_specs(age_col: str | None) -> list[dict[str, str]]:
    """Build ordered list of pre-stated MER candidate specifications with README sign labels."""
    specs: list[dict[str, str]] = [
        dict(
            key="shoulder_external_rotation_fp",
            source="poi_metrics.csv:shoulder_external_rotation_fp",
            label="Shoulder External Rotation at FP (External (+)/Internal (-) Rotation, deg)",
            sign_convention="External (+)/Internal (-) Rotation",
            readme_sign_note=(
                "Matches README Kinematics table (Shoulder C3 _Z) & "
                "joint_angles.csv shoulder_angle_z at fp_poi_time"
            ),
            units="deg",
        ),
    ]
    for mspec in MER_ANGLE_SPECS:
        specs.append(
            dict(
                key=mspec["key"],
                source=mspec["source"],
                label=mspec["label"],
                sign_convention=mspec["sign_convention"],
                readme_sign_note=mspec["readme_sign_note"],
                units=mspec["units"],
            )
        )
    specs.extend(
        [
            dict(
                key="max_torso_rotational_velo",
                source="poi_metrics.csv:max_torso_rotational_velo",
                label=(
                    "Max Torso Rotational Velocity "
                    "(Axial Rotation Towards (+)/Away (-) from Home Plate, deg/s)"
                ),
                sign_convention="Axial Rotation Towards (+)/Away (-) from Home Plate",
                readme_sign_note=(
                    "Matches README Kinematics table (Torso C3 _Z) & "
                    "max(torso_velo_z) in [fp_poi_time, BR_time]"
                ),
                units="deg/s",
            ),
            dict(
                key="torso_peak_to_mer_lag_ms",
                source="1000*(MER_time - argmax_t(torso_velo_z in [fp_poi_time, BR_time]))",
                label="Torso Peak-to-MER Lag (MER After Torso Peak (+)/Before (-), ms)",
                sign_convention="MER After Torso Peak (+)/Before (-)",
                readme_sign_note=(
                    "Derived from MER_time minus time of validated torso_velo_z peak "
                    "in [fp_poi_time, BR_time]"
                ),
                units="ms",
            ),
            dict(
                key="fp_to_mer_duration_ms",
                source="1000*(MER_time - fp_poi_time)",
                label="FP-to-MER Duration (MER After FP (+)/Before (-), ms)",
                sign_convention="MER After FP (+)/Before (-)",
                readme_sign_note="Derived strictly from MER_time minus fp_poi_time (never fp_10/fp_100)",
                units="ms",
            ),
            dict(
                key=HEIGHT_COL,
                source=f"metadata.csv:{HEIGHT_COL}",
                label="Pitcher Height (Standing Height (+), m)",
                sign_convention="Standing Height (+)",
                readme_sign_note="Metadata pitcher-constant anthropometry (between-pitcher only)",
                units="m",
            ),
            dict(
                key=MASS_COL,
                source=f"metadata.csv:{MASS_COL}",
                label="Pitcher Mass (Body Mass (+), kg)",
                sign_convention="Body Mass (+)",
                readme_sign_note="Metadata pitcher-constant anthropometry (between-pitcher only)",
                units="kg",
            ),
        ]
    )
    if age_col is not None:
        specs.append(
            dict(
                key=age_col,
                source=f"metadata.csv:{age_col}",
                label="Pitcher Age (Chronological Age (+), yr)",
                sign_convention="Chronological Age (+)",
                readme_sign_note="Metadata pitcher-constant demographic (between-pitcher only)",
                units="yr",
            )
        )
    return specs


def compute_vifs(X: np.ndarray) -> np.ndarray:
    """Compute variance inflation factors (VIF) for columns of 2D array X."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    k = X.shape[1]
    if k == 0:
        return np.array([], dtype=float)
    if k == 1:
        return np.array([1.0], dtype=float)
    corr = np.corrcoef(X, rowvar=False)
    if not np.all(np.isfinite(corr)):
        return np.full(k, np.nan, dtype=float)
    try:
        inv_corr = np.linalg.inv(corr)
        return np.diag(inv_corr).astype(float)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan, dtype=float)


def lopo_cv_ols(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Leave-one-pitcher-out (LOPO) cross-validated OLS on pitcher means."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    out: dict[str, float] = dict(
        n_valid_folds=0,
        cv_r2=np.nan,
        cv_r2_vs_loo_mean=np.nan,
        cv_rmse=np.nan,
        cv_mae=np.nan,
        cv_pred_r=np.nan,
        hat_identity_max_err=np.nan,
    )
    if k == 0 or n < k + 3:
        return out

    y_pred = np.full(n, np.nan, dtype=float)
    y_null = np.full(n, np.nan, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_tr = X[mask]
        y_tr = y[mask]
        y_null[i] = float(y_tr.mean())
        beta_i = _solve_centred_scaled_slopes(X_tr, y_tr, centre=True)
        if beta_i is None:
            continue
        intercept_i = float(y_tr.mean() - float(np.dot(X_tr.mean(axis=0), beta_i)))
        y_pred[i] = float(intercept_i + float(np.dot(X[i], beta_i)))

    n_valid = int(np.isfinite(y_pred).sum())
    out["n_valid_folds"] = n_valid
    if n_valid != n:
        return out

    e_loo = y - y_pred
    press = float(np.dot(e_loo, e_loo))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    tss_loo = float(np.dot(y - y_null, y - y_null))
    out["cv_r2"] = float(1.0 - press / tss) if tss > 0.0 else np.nan
    out["cv_r2_vs_loo_mean"] = float(1.0 - press / tss_loo) if tss_loo > 0.0 else np.nan
    out["cv_rmse"] = float(np.sqrt(press / n))
    out["cv_mae"] = float(np.mean(np.abs(e_loo)))
    out["cv_pred_r"] = pearson_r(y, y_pred)

    # Exact OLS LOO identity check: e_loo_i == e_full_i / (1 - h_ii)
    beta_full = _solve_centred_scaled_slopes(X, y, centre=True)
    if beta_full is not None:
        intercept_full = float(y.mean() - float(np.dot(X.mean(axis=0), beta_full)))
        e_full = y - (intercept_full + X @ beta_full)
        X0 = X - X.mean(axis=0)
        sd = np.sqrt(np.mean(X0 * X0, axis=0))
        if np.all(np.isfinite(sd)) and np.all(sd > 0.0):
            Z = np.column_stack([np.ones(n, dtype=float), X0 / sd])
            try:
                ztz_inv = np.linalg.inv(Z.T @ Z)
                h_diag = np.einsum("ij,jk,ik->i", Z, ztz_inv, Z)
                if np.all(np.isfinite(h_diag)) and np.all(1.0 - h_diag > 1e-10):
                    e_formula = e_full / (1.0 - h_diag)
                    out["hat_identity_max_err"] = float(np.max(np.abs(e_loo - e_formula)))
            except np.linalg.LinAlgError:
                pass

    return out


def nested_lopo_cv_bh_ols(
    ath: pd.DataFrame,
    candidate_keys: list[str],
    ycol: str,
    alpha: float = BH_ALPHA,
) -> dict[str, float]:
    """Nested LOPO CV: re-run BH screening inside each training fold, then fit OLS."""
    sa = ath.dropna(subset=[ycol]).copy()
    n = len(sa)
    out: dict[str, float] = dict(
        n_folds=n,
        n_valid_folds=0,
        nested_cv_r2=np.nan,
        nested_cv_rmse=np.nan,
        mean_k_selected=np.nan,
    )
    if n < 6:
        return out

    y_all = sa[ycol].to_numpy(dtype=float)
    y_pred = np.full(n, np.nan, dtype=float)
    k_sel_list: list[int] = []

    for i in range(n):
        tr = sa.iloc[np.arange(n) != i]
        te = sa.iloc[i]

        pvals = np.full(len(candidate_keys), np.nan, dtype=float)
        for j, col in enumerate(candidate_keys):
            pair = tr[[col, ycol]].dropna()
            if len(pair) >= 4:
                rv = pearson_r(
                    pair[col].to_numpy(dtype=float),
                    pair[ycol].to_numpy(dtype=float),
                )
                pvals[j] = r_pvalue(rv, len(pair) - 2)
        qvals = bh_adjust(pvals)
        fold_cols = [
            col
            for col, qv in zip(candidate_keys, qvals)
            if np.isfinite(qv) and qv < alpha and pd.notna(te[col])
        ]
        k_sel_list.append(len(fold_cols))
        if not fold_cols:
            y_pred[i] = float(tr[ycol].mean())
            continue

        tr_cc = tr.dropna(subset=[ycol] + fold_cols)
        if len(tr_cc) < len(fold_cols) + 3:
            y_pred[i] = float(tr[ycol].mean())
            continue

        X_tr = np.column_stack([tr_cc[c].to_numpy(dtype=float) for c in fold_cols])
        y_tr = tr_cc[ycol].to_numpy(dtype=float)
        beta_i = _solve_centred_scaled_slopes(X_tr, y_tr, centre=True)
        if beta_i is None:
            continue
        intercept_i = float(y_tr.mean() - float(np.dot(X_tr.mean(axis=0), beta_i)))
        x_te = np.array([float(te[c]) for c in fold_cols], dtype=float)
        y_pred[i] = float(intercept_i + float(np.dot(x_te, beta_i)))

    n_valid = int(np.isfinite(y_pred).sum())
    out["n_valid_folds"] = n_valid
    out["mean_k_selected"] = float(np.mean(k_sel_list)) if k_sel_list else np.nan
    if n_valid != n:
        return out

    e_loo = y_all - y_pred
    press = float(np.dot(e_loo, e_loo))
    tss = float(np.dot(y_all - y_all.mean(), y_all - y_all.mean()))
    out["nested_cv_r2"] = float(1.0 - press / tss) if tss > 0.0 else np.nan
    out["nested_cv_rmse"] = float(np.sqrt(press / n))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(msg)

    add_bool_check(
        "bootstrap_config_seed0_2000",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0,
    )

    # ---------------- 1. Load POI & metadata ----------------
    poi_fp_val_cols = [spec["poi_fp_col"] for spec in MER_ANGLE_SPECS] + [
        SHOULDER_ER_VAL_SPEC["poi_fp_col"]
    ]
    poi_mer_val_cols = [
        spec["poi_mer_col"] for spec in MER_ANGLE_SPECS if spec["poi_mer_col"]
    ]
    poi_cols = list(
        dict.fromkeys(
            [
                "session_pitch",
                "session",
                "p_throws",
                SPEED_COL,
                MER_COL,
                "shoulder_external_rotation_fp",
                "max_torso_rotational_velo",
                "fp_poi_time",
                "fp_poi_range_ms",
                "fp_poi_n",
            ]
            + poi_fp_val_cols
            + poi_mer_val_cols
        )
    )

    poi_path = DATA_DIR / "poi" / "poi_metrics.csv"
    poi = pd.read_csv(poi_path, usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    # Rename POI MER validation columns to avoid name collisions with full-signal MER candidates
    poi_mer_rename = {c: f"poi_val_{c}" for c in poi_mer_val_cols}
    poi = poi.rename(columns=poi_mer_rename)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    meta_path = DATA_DIR / "metadata.csv"
    meta_header = pd.read_csv(meta_path, nrows=0).columns.tolist()
    if "age_yrs" in meta_header:
        age_col: str | None = "age_yrs"
    elif "age" in meta_header:
        age_col = "age"
    else:
        age_col = None
    add_check(
        "metadata_age_column_detected",
        age_col if age_col is not None else "absent (skipped)",
        "PASS" if age_col is not None else "SKIP",
    )

    meta_cols = ["session_pitch", "session", HEIGHT_COL, MASS_COL, SPEED_COL] + (
        [age_col] if age_col is not None else []
    )
    meta = pd.read_csv(meta_path, usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_bool_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_speed"})

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    sess_match_meta = bool((df["session"] == df["meta_session"].astype(str)).all())
    add_bool_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)

    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_speed"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_bool_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    hm_ok = bool(
        df[HEIGHT_COL].notna().all()
        and df[MASS_COL].notna().all()
        and (df[HEIGHT_COL] > 0).all()
        and (df[MASS_COL] > 0).all()
    )
    add_bool_check("meta_height_mass_complete_positive", hm_ok, hm_ok)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    add_bool_check("height_mass_constant_within_session", h_const and m_const, h_const and m_const)

    if age_col is not None:
        age_valid = df[age_col].dropna()
        age_pos = bool(len(age_valid) > 0 and (age_valid > 0).all())
        age_const = bool((df.groupby("session")[age_col].nunique(dropna=True) <= 1).all())
        age_miss = int(df[age_col].isna().sum())
        add_bool_check(
            "meta_age_positive_and_constant_within_session",
            f"col={age_col}, valid={len(age_valid)}/{len(df)}, missing={age_miss}, const={age_const}",
            age_pos and age_const,
        )

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_unique_per_session", hand_unique, hand_unique)

    mer_med_r = float(df.loc[df["p_throws"] == "R", MER_COL].median())
    mer_med_l = float(df.loc[df["p_throws"] == "L", MER_COL].median())
    mer_sign_ok = bool(
        np.isfinite(mer_med_r)
        and np.isfinite(mer_med_l)
        and mer_med_r > 0.0
        and mer_med_l > 0.0
    )
    add_bool_check(
        "mer_sign_positive_R_L",
        f"R={mer_med_r:.2f}, L={mer_med_l:.2f} deg",
        mer_sign_ok,
    )
    if not mer_sign_ok:
        stop_with_checks(
            f"STOP: MER handedness sign inconsistency (R={mer_med_r}, L={mer_med_l})."
        )

    # ---------------- 2. Load joint_angles.csv & extract MER-frame angles ----------------
    sig_angle_cols = [spec["sig_col"] for spec in MER_ANGLE_SPECS] + [
        SHOULDER_ER_VAL_SPEC["sig_col"]
    ]
    ang_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
    ] + sig_angle_cols
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang["session_pitch"] = ang["session_pitch"].astype(str)
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    poi_pids = set(df["session_pitch"])
    add_bool_check(
        "joint_angles_session_pitch_matches_poi",
        f"{len(ang_grp)} vs {len(poi_pids)}",
        set(ang_grp.keys()) == poi_pids,
    )
    if set(ang_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and joint_angles.csv.")

    ang_fp_mismatch = 0
    fp_snap_errs_ms: list[float] = []
    mer_snap_errs_ms: list[float] = []
    n_mer_outside_fp_br = 0
    ang_rows: list[dict[str, object]] = []

    for row in df[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp[sp]
        t = g["time"].to_numpy(dtype=float)

        fp_vals = g["fp_poi_time"].dropna().unique()
        br_vals = g["BR_time"].dropna().unique()
        mer_vals = g["MER_time"].dropna().unique()
        fp_t = float(fp_vals[0]) if len(fp_vals) > 0 else np.nan
        br_t = float(br_vals[0]) if len(br_vals) > 0 else np.nan
        mer_t = float(mer_vals[0]) if len(mer_vals) > 0 else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            ang_fp_mismatch += 1

        rec: dict[str, object] = dict(
            session_pitch=sp,
            BR_time=br_t,
            MER_time=mer_t,
            fp_to_mer_duration_ms=1000.0 * (mer_t - fp_t)
            if (np.isfinite(mer_t) and np.isfinite(fp_t))
            else np.nan,
            mer_angle_at_mer_time=np.nan,
            mer_time_argmax=np.nan,
            mer_angle_argmax=np.nan,
        )
        for sc in sig_angle_cols:
            rec[f"{sc}_fp_sig"] = np.nan
        for spec in MER_ANGLE_SPECS:
            rec[spec["key"]] = np.nan

        if np.isfinite(fp_t):
            i_fp = near(t, fp_t)
            fp_snap_errs_ms.append(abs(float(t[i_fp]) - fp_t) * 1000.0)
            for sc in sig_angle_cols:
                rec[f"{sc}_fp_sig"] = float(g[sc].iloc[i_fp])

            if np.isfinite(br_t) and br_t > fp_t:
                i_br = near(t, br_t)
                if i_br > i_fp:
                    t_win = t[i_fp : i_br + 1]
                    shz_win = g["shoulder_angle_z"].to_numpy(dtype=float)[i_fp : i_br + 1]
                    fin = np.isfinite(shz_win)
                    if fin.any():
                        idx_max = int(np.argmax(shz_win[fin]))
                        rec["mer_time_argmax"] = float(t_win[fin][idx_max])
                        rec["mer_angle_argmax"] = float(shz_win[fin][idx_max])

        if np.isfinite(mer_t):
            if np.isfinite(fp_t) and np.isfinite(br_t):
                if mer_t < fp_t - 1e-4 or mer_t > br_t + 1e-4:
                    n_mer_outside_fp_br += 1
            i_mer = near(t, mer_t)
            mer_snap_errs_ms.append(abs(float(t[i_mer]) - mer_t) * 1000.0)
            rec["mer_angle_at_mer_time"] = float(g["shoulder_angle_z"].iloc[i_mer])
            for spec in MER_ANGLE_SPECS:
                rec[spec["key"]] = float(g[spec["sig_col"]].iloc[i_mer])

        ang_rows.append(rec)

    df = df.merge(pd.DataFrame(ang_rows), on="session_pitch", how="left", validate="one_to_one")

    add_bool_check("fp_poi_time_matches_joint_angles", ang_fp_mismatch == 0, ang_fp_mismatch == 0)
    max_fp_snap = float(np.max(fp_snap_errs_ms)) if fp_snap_errs_ms else np.nan
    max_mer_snap = float(np.max(mer_snap_errs_ms)) if mer_snap_errs_ms else np.nan
    add_bool_check(
        "fp_joint_angles_snap_max_ms",
        f"{max_fp_snap:.4f}",
        np.isfinite(max_fp_snap) and max_fp_snap < 2.0,
    )
    add_bool_check(
        "mer_joint_angles_snap_max_ms",
        f"{max_mer_snap:.4f}",
        np.isfinite(max_mer_snap) and max_mer_snap < 2.0,
    )
    add_bool_check(
        "mer_time_within_fp_br_window",
        f"outside={n_mer_outside_fp_br}",
        n_mer_outside_fp_br == 0,
    )

    # Validate MER_time shoulder_angle_z and argmax against POI MER (overall, R, L)
    r_mer_t, mad_mer_t, n_mer_t = match_stats(df["mer_angle_at_mer_time"], df[MER_COL])
    r_mer_t_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "mer_angle_at_mer_time"],
        df.loc[df["p_throws"] == "R", MER_COL],
    )
    r_mer_t_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "mer_angle_at_mer_time"],
        df.loc[df["p_throws"] == "L", MER_COL],
    )
    mer_time_val_ok = bool(
        np.isfinite(r_mer_t)
        and r_mer_t > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_t_r)
        and r_mer_t_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_t_l)
        and r_mer_t_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "shoulder_angle_z_at_MER_time_vs_poi_MER",
        f"r={r_mer_t:.6f} (R={r_mer_t_r:.6f}, L={r_mer_t_l:.6f}), med|d|={mad_mer_t:.4f} deg (n={n_mer_t})",
        mer_time_val_ok,
    )

    mer_dt_ms = (df["mer_time_argmax"] - df["MER_time"]).dropna() * 1000.0
    mer_dt_med = float(np.median(np.abs(mer_dt_ms))) if len(mer_dt_ms) else np.nan
    add_bool_check(
        "mer_time_argmax_vs_official_MER_time_med_ms",
        f"{mer_dt_med:.4f}",
        np.isfinite(mer_dt_med) and mer_dt_med < 5.0,
    )

    # Validate all 7 full-signal angle columns at fp_poi_time vs POI FP columns (overall, R, L)
    fp_val_pairs = [(spec["sig_col"], spec["poi_fp_col"]) for spec in MER_ANGLE_SPECS] + [
        (SHOULDER_ER_VAL_SPEC["sig_col"], SHOULDER_ER_VAL_SPEC["poi_fp_col"])
    ]
    angle_fp_failed: list[str] = []
    for sc, pc in fp_val_pairs:
        fp_col = f"{sc}_fp_sig"
        r_a, mad_a, n_a = match_stats(df[fp_col], df[pc])
        r_r, _, _ = match_stats(
            df.loc[df["p_throws"] == "R", fp_col], df.loc[df["p_throws"] == "R", pc]
        )
        r_l, _, _ = match_stats(
            df.loc[df["p_throws"] == "L", fp_col], df.loc[df["p_throws"] == "L", pc]
        )
        ok = bool(
            np.isfinite(r_a)
            and r_a > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(r_r)
            and r_r > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(r_l)
            and r_l > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(mad_a)
            and mad_a < ANGLE_MATCH_MAD_TOL
        )
        add_bool_check(
            f"angle_fp_val_{sc}_vs_{pc}",
            f"r={r_a:.6f} (R={r_r:.6f}, L={r_l:.6f}), med|d|={mad_a:.4f} deg (n={n_a})",
            ok,
        )
        if not ok:
            angle_fp_failed.append(sc)

    # Cross-validate 4 full-signal angles at MER_time vs POI *_mer columns (overall, R, L)
    angle_mer_failed: list[str] = []
    for spec in MER_ANGLE_SPECS:
        if not spec["poi_mer_col"]:
            continue
        kcol = spec["key"]
        pcol = f"poi_val_{spec['poi_mer_col']}"
        r_a, mad_a, n_a = match_stats(df[kcol], df[pcol])
        r_r, _, _ = match_stats(
            df.loc[df["p_throws"] == "R", kcol], df.loc[df["p_throws"] == "R", pcol]
        )
        r_l, _, _ = match_stats(
            df.loc[df["p_throws"] == "L", kcol], df.loc[df["p_throws"] == "L", pcol]
        )
        ok = bool(
            np.isfinite(r_a)
            and r_a > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(r_r)
            and r_r > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(r_l)
            and r_l > PEAK_MATCH_R_THRESHOLD
        )
        add_bool_check(
            f"angle_mer_val_{spec['sig_col']}_vs_{spec['poi_mer_col']}",
            f"r={r_a:.6f} (R={r_r:.6f}, L={r_l:.6f}), med|d|={mad_a:.4f} deg (n={n_a})",
            ok,
        )
        if not ok:
            angle_mer_failed.append(spec["sig_col"])

    # Explicit sign check: shoulder_angle_y positive = abduction (README Kinematics table reversed)
    sh_y_med_r = float(df.loc[df["p_throws"] == "R", "shoulder_angle_y_fp_sig"].median())
    sh_y_med_l = float(df.loc[df["p_throws"] == "L", "shoulder_angle_y_fp_sig"].median())
    sh_y_pos_ok = bool(
        np.isfinite(sh_y_med_r)
        and np.isfinite(sh_y_med_l)
        and sh_y_med_r > 45.0
        and sh_y_med_l > 45.0
    )
    add_bool_check(
        "shoulder_angle_y_positive_abduction_vs_readme_note",
        f"FP med R={sh_y_med_r:.2f}, L={sh_y_med_l:.2f} deg (Abduction (+); README table reversed)",
        sh_y_pos_ok,
    )

    if not mer_time_val_ok or angle_fp_failed or angle_mer_failed or not sh_y_pos_ok:
        stop_with_checks(
            f"STOP: angle/MER validation failed (mer_ok={mer_time_val_ok}, "
            f"fp_failed={angle_fp_failed}, mer_failed={angle_mer_failed}, sh_y_ok={sh_y_pos_ok})."
        )

    # ---------------- 3. Load joint_velos.csv & extract torso_velo_z peak in FP->BR ----------------
    vel_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "torso_velo_z",
    ]
    vel = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_velos.csv", usecols=lambda c: c in vel_cols
    )
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel["session_pitch"] = vel["session_pitch"].astype(str)
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}

    add_bool_check(
        "joint_velos_session_pitch_matches_poi",
        f"{len(vel_grp)} vs {len(poi_pids)}",
        set(vel_grp.keys()) == poi_pids,
    )
    if set(vel_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and joint_velos.csv.")

    vel_fp_mismatch = 0
    vel_mer_mismatch = 0
    vel_br_mismatch = 0
    n_torso_hit_fp = 0
    n_torso_hit_br = 0
    n_torso_nan_win = 0
    vel_rows: list[dict[str, object]] = []

    for row in df[["session_pitch", "fp_poi_time", "MER_time", "BR_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_ref = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        mer_ref = float(row.MER_time) if pd.notna(row.MER_time) else np.nan
        br_ref = float(row.BR_time) if pd.notna(row.BR_time) else np.nan

        gv = vel_grp[sp]
        t_v = gv["time"].to_numpy(dtype=float)
        fp_vals = gv["fp_poi_time"].dropna().unique()
        mer_vals = gv["MER_time"].dropna().unique()
        br_vals = gv["BR_time"].dropna().unique()
        fp_v = float(fp_vals[0]) if len(fp_vals) > 0 else np.nan
        mer_v = float(mer_vals[0]) if len(mer_vals) > 0 else np.nan
        br_v = float(br_vals[0]) if len(br_vals) > 0 else np.nan

        if not (np.isfinite(fp_v) and np.isfinite(br_v)):
            stop_with_checks(f"STOP: NaN fp_poi_time or BR_time in joint_velos for {sp}")

        if np.isfinite(fp_ref) and abs(fp_ref - fp_v) > 1e-4:
            vel_fp_mismatch += 1
        if np.isfinite(mer_ref) and np.isfinite(mer_v) and abs(mer_ref - mer_v) > 1e-4:
            vel_mer_mismatch += 1
        if np.isfinite(br_ref) and abs(br_ref - br_v) > 1e-4:
            vel_br_mismatch += 1

        i_fp = near(t_v, fp_v)
        i_br = near(t_v, br_v)
        if i_br < i_fp:
            stop_with_checks(f"STOP: BR_time precedes fp_poi_time in joint_velos for {sp}")

        sig = gv["torso_velo_z"].to_numpy(dtype=float)
        win = sig[i_fp : i_br + 1]
        n_torso_nan_win += int(np.isnan(win).sum())

        if np.isfinite(win).any():
            j_pk = i_fp + int(np.nanargmax(win))
            t_pk = float(t_v[j_pk])
            v_pk = float(sig[j_pk])
            if j_pk == i_fp:
                n_torso_hit_fp += 1
            if j_pk == i_br:
                n_torso_hit_br += 1
            lag_ms = 1000.0 * (mer_v - t_pk) if np.isfinite(mer_v) else np.nan
        else:
            t_pk = np.nan
            v_pk = np.nan
            lag_ms = np.nan

        vel_rows.append(
            dict(
                session_pitch=sp,
                t_torso_peak_s=t_pk,
                torso_peak_velo_sig=v_pk,
                torso_peak_to_mer_lag_ms=lag_ms,
            )
        )

    df = df.merge(pd.DataFrame(vel_rows), on="session_pitch", how="left", validate="one_to_one")

    add_bool_check(
        "joint_velos_event_times_match_angles",
        f"fp_mis={vel_fp_mismatch}, mer_mis={vel_mer_mismatch}, br_mis={vel_br_mismatch}",
        vel_fp_mismatch == 0 and vel_mer_mismatch == 0 and vel_br_mismatch == 0,
    )

    r_tv_all, mad_tv_all, n_tv_all = match_stats(
        df["torso_peak_velo_sig"], df["max_torso_rotational_velo"]
    )
    r_tv_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "torso_peak_velo_sig"],
        df.loc[df["p_throws"] == "R", "max_torso_rotational_velo"],
    )
    r_tv_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "torso_peak_velo_sig"],
        df.loc[df["p_throws"] == "L", "max_torso_rotational_velo"],
    )
    tv_ok = bool(
        np.isfinite(r_tv_all)
        and r_tv_all >= MATCH_R_THRESHOLD
        and np.isfinite(r_tv_r)
        and r_tv_r >= MATCH_R_THRESHOLD
        and np.isfinite(r_tv_l)
        and r_tv_l >= MATCH_R_THRESHOLD
    )
    add_bool_check(
        "validate_torso_velo_z_peak_vs_poi",
        (
            f"r={r_tv_all:.6f} (R={r_tv_r:.6f}, L={r_tv_l:.6f}), "
            f"med|d|={mad_tv_all:.4f} deg/s (n={n_tv_all}); "
            f"hit_fp={n_torso_hit_fp}, hit_br={n_torso_hit_br}, nan_win={n_torso_nan_win}"
        ),
        tv_ok,
    )
    if not tv_ok:
        stop_with_checks(
            f"STOP: torso_velo_z peak failed POI validation "
            f"(r={r_tv_all:.6f}, R={r_tv_r:.6f}, L={r_tv_l:.6f})."
        )

    # ---------------- 4. Pitcher means & candidate list ----------------
    candidate_specs = build_candidate_specs(age_col)
    candidate_keys = [spec["key"] for spec in candidate_specs]
    spec_by_key = {spec["key"]: spec for spec in candidate_specs}

    mean_cols = [MER_COL, SPEED_COL] + candidate_keys
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    # ---------------- 5. Item 1: Between-pitcher (BH) & Within-pitcher screen ----------------
    screen_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        for spec in candidate_specs:
            key = spec["key"]
            sa = sub_ath.dropna(subset=[key, MER_COL])
            r_b, lo_b, hi_b, p_b = safe_boot_r_ci(
                sa[key].to_numpy(dtype=float),
                sa[MER_COL].to_numpy(dtype=float),
            )
            screen_rows.append(
                dict(
                    level="between",
                    subset=subset_name,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    readme_sign_note=spec["readme_sign_note"],
                    units=spec["units"],
                    n_pitchers=int(len(sa)),
                    n_pitches=int(sub_df.dropna(subset=[key, MER_COL]).shape[0]),
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=np.nan,
                    mean=float(sa[key].mean()) if len(sa) > 0 else np.nan,
                    sd=float(sa[key].std(ddof=1)) if len(sa) > 1 else np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=p_b,
                    bh_q=np.nan,
                    bh_sig=False,
                    rank_abs_r=np.nan,
                )
            )

            sp_cc = sub_df.dropna(subset=[key, MER_COL])
            r_w, lo_w, hi_w, n_ge2, n_var = safe_within_pitcher_r(sub_df, key, MER_COL)
            screen_rows.append(
                dict(
                    level="within",
                    subset=subset_name,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    readme_sign_note=spec["readme_sign_note"],
                    units=spec["units"],
                    n_pitchers=int(sp_cc["session"].nunique()),
                    n_pitches=int(len(sp_cc)),
                    n_pitchers_ge2=int(n_ge2),
                    n_pitchers_varying_x=int(n_var),
                    mean=float(sp_cc[key].mean()) if len(sp_cc) > 0 else np.nan,
                    sd=float(sp_cc[key].std(ddof=1)) if len(sp_cc) > 1 else np.nan,
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                    bh_q=np.nan,
                    bh_sig=False,
                    rank_abs_r=np.nan,
                )
            )

    screen_df = pd.DataFrame(screen_rows)

    # Apply Benjamini-Hochberg across the full pre-stated candidate list (between, subset='all')
    btw_all_mask = (screen_df["level"] == "between") & (screen_df["subset"] == "all")
    btw_pvals = screen_df.loc[btw_all_mask, "p_value"].to_numpy(dtype=float)
    btw_qvals = bh_adjust(btw_pvals)
    screen_df.loc[btw_all_mask, "bh_q"] = btw_qvals
    screen_df.loc[btw_all_mask, "bh_sig"] = np.isfinite(btw_qvals) & (btw_qvals < BH_ALPHA)

    # Rank candidates by |r| descending per level on subset='all'
    for lvl in ("between", "within"):
        m_all = (screen_df["level"] == lvl) & (screen_df["subset"] == "all")
        sub_l = screen_df.loc[m_all, ["candidate", "r"]].copy()
        sub_l["abs_r"] = sub_l["r"].abs()
        sub_l = sub_l.sort_values(by="abs_r", ascending=False, na_position="last", kind="mergesort")
        rank_map: dict[str, float] = {}
        rk = 1
        for _, rrow in sub_l.iterrows():
            if np.isfinite(rrow["abs_r"]):
                rank_map[str(rrow["candidate"])] = float(rk)
                rk += 1
            else:
                rank_map[str(rrow["candidate"])] = np.nan
        screen_df.loc[screen_df["level"] == lvl, "rank_abs_r"] = (
            screen_df.loc[screen_df["level"] == lvl, "candidate"].map(rank_map)
        )

    level_ord = {"between": 0, "within": 1}
    sub_ord = {"all": 0, "R": 1, "L": 2}
    screen_df["_lo"] = screen_df["level"].map(level_ord)
    screen_df["_so"] = screen_df["subset"].map(sub_ord)
    screen_df = (
        screen_df.sort_values(
            by=["_lo", "_so", "rank_abs_r"], na_position="last", kind="mergesort"
        )
        .drop(columns=["_lo", "_so"])
        .reset_index(drop=True)
    )

    btw_all_df = screen_df[
        (screen_df["level"] == "between") & (screen_df["subset"] == "all")
    ].reset_index(drop=True)
    wth_all_df = screen_df[
        (screen_df["level"] == "within") & (screen_df["subset"] == "all")
    ].reset_index(drop=True)

    top3_between = btw_all_df[btw_all_df["r"].notna()].head(3).copy()
    top3_within = wth_all_df[wth_all_df["r"].notna()].head(3).copy()
    bh_sig_cols = btw_all_df.loc[btw_all_df["bh_sig"], "candidate"].tolist()

    add_bool_check(
        "bh_screen_between_n_candidates",
        f"m={len(btw_all_df)}, bh_sig(q<{BH_ALPHA})={len(bh_sig_cols)} ({bh_sig_cols})",
        len(btw_all_df) == len(candidate_specs),
    )

    # ---------------- 6. Item 2: Multivariable between-pitcher model & LOPO CV R^2 ----------------
    nested_cv = nested_lopo_cv_bh_ols(ath, candidate_keys, MER_COL, alpha=BH_ALPHA)
    model_rows: list[dict[str, object]] = []
    cv_res: dict[str, float] = dict(
        n_valid_folds=0,
        cv_r2=np.nan,
        cv_r2_vs_loo_mean=np.nan,
        cv_rmse=np.nan,
        cv_mae=np.nan,
        cv_pred_r=np.nan,
        hat_identity_max_err=np.nan,
    )
    mv_fit: dict[str, object] = dict(
        n_pitchers=0,
        dfree=0,
        r2=np.nan,
        adj_r2=np.nan,
        intercept=np.nan,
        max_orth_err=np.nan,
        coefs={},
    )
    in_sample_rmse = np.nan

    if bh_sig_cols:
        sa_mv = ath.dropna(subset=[MER_COL] + bh_sig_cols).copy()
        mv_fit = between_pitcher_joint_ols_ci(sa_mv, MER_COL, bh_sig_cols)
        X_mv = np.column_stack([sa_mv[c].to_numpy(dtype=float) for c in bh_sig_cols])
        y_mv = sa_mv[MER_COL].to_numpy(dtype=float)
        cv_res = lopo_cv_ols(X_mv, y_mv)
        vifs = compute_vifs(X_mv)

        if np.isfinite(mv_fit["intercept"]):
            beta_vec = np.array(
                [float(mv_fit["coefs"][c]["beta"]) for c in bh_sig_cols], dtype=float
            )
            resid_in = y_mv - (float(mv_fit["intercept"]) + X_mv @ beta_vec)
            in_sample_rmse = float(np.sqrt(np.mean(resid_in * resid_in)))

        add_bool_check(
            "multivariable_ols_orthogonality",
            f"k={len(bh_sig_cols)}, n={mv_fit['n_pitchers']}, max|X0'e|={mv_fit['max_orth_err']:.2e}",
            np.isfinite(mv_fit["max_orth_err"]) and float(mv_fit["max_orth_err"]) < 1e-7,
        )
        add_bool_check(
            "lopo_cv_hat_matrix_identity",
            f"folds={int(cv_res['n_valid_folds'])}/{len(sa_mv)}, max_err={cv_res['hat_identity_max_err']:.2e}",
            int(cv_res["n_valid_folds"]) == len(sa_mv)
            and np.isfinite(cv_res["hat_identity_max_err"])
            and float(cv_res["hat_identity_max_err"]) < 1e-8,
        )

        model_rows.append(
            dict(
                row_type="model_summary",
                predictor="ALL_BH_SIGNIFICANT",
                label="; ".join(bh_sig_cols),
                units="deg",
                sign_convention="External (+)/Internal (-) Rotation",
                n_pitchers=int(mv_fit["n_pitchers"]),
                k_predictors=len(bh_sig_cols),
                dfree=int(mv_fit["dfree"]),
                r2=float(mv_fit["r2"]),
                adj_r2=float(mv_fit["adj_r2"]),
                in_sample_rmse_deg=in_sample_rmse,
                lopo_cv_r2=float(cv_res["cv_r2"]),
                lopo_cv_r2_vs_loo_mean=float(cv_res["cv_r2_vs_loo_mean"]),
                lopo_cv_rmse_deg=float(cv_res["cv_rmse"]),
                lopo_cv_mae_deg=float(cv_res["cv_mae"]),
                lopo_cv_pred_r=float(cv_res["cv_pred_r"]),
                nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                intercept=float(mv_fit["intercept"]),
                beta=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                beta_std=np.nan,
                se=np.nan,
                p_value=np.nan,
                vif=np.nan,
                max_orth_err=float(mv_fit["max_orth_err"]),
                hat_identity_max_err=float(cv_res["hat_identity_max_err"]),
            )
        )

        y_sd = float(np.std(y_mv, ddof=1)) if len(y_mv) > 1 else np.nan
        for j, col in enumerate(bh_sig_cols):
            spec = spec_by_key[col]
            cinfo = mv_fit["coefs"][col]
            x_sd = float(sa_mv[col].std(ddof=1)) if len(sa_mv) > 1 else np.nan
            b_val = float(cinfo["beta"])
            b_std = (
                float(b_val * x_sd / y_sd)
                if np.isfinite(b_val) and np.isfinite(x_sd) and np.isfinite(y_sd) and y_sd > 0.0
                else np.nan
            )
            model_rows.append(
                dict(
                    row_type="predictor",
                    predictor=col,
                    label=spec["label"],
                    units=f"deg per {spec['units']}",
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(mv_fit["n_pitchers"]),
                    k_predictors=len(bh_sig_cols),
                    dfree=int(mv_fit["dfree"]),
                    r2=float(mv_fit["r2"]),
                    adj_r2=float(mv_fit["adj_r2"]),
                    in_sample_rmse_deg=in_sample_rmse,
                    lopo_cv_r2=float(cv_res["cv_r2"]),
                    lopo_cv_r2_vs_loo_mean=float(cv_res["cv_r2_vs_loo_mean"]),
                    lopo_cv_rmse_deg=float(cv_res["cv_rmse"]),
                    lopo_cv_mae_deg=float(cv_res["cv_mae"]),
                    lopo_cv_pred_r=float(cv_res["cv_pred_r"]),
                    nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                    nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                    nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                    intercept=float(mv_fit["intercept"]),
                    beta=b_val,
                    ci_lo=float(cinfo["ci_lo"]),
                    ci_hi=float(cinfo["ci_hi"]),
                    beta_std=b_std,
                    se=float(cinfo["se"]),
                    p_value=float(cinfo["p_value"]),
                    vif=float(vifs[j]) if np.isfinite(vifs[j]) else np.nan,
                    max_orth_err=float(mv_fit["max_orth_err"]),
                    hat_identity_max_err=float(cv_res["hat_identity_max_err"]),
                )
            )
    else:
        add_check("multivariable_ols_bh_predictors", "0 predictors with BH q < 0.05", "SKIP")
        model_rows.append(
            dict(
                row_type="model_summary",
                predictor="NONE_BH_SIGNIFICANT",
                label="No candidates passed BH q < 0.05",
                units="deg",
                sign_convention="External (+)/Internal (-) Rotation",
                n_pitchers=int(ath[MER_COL].notna().sum()),
                k_predictors=0,
                dfree=0,
                r2=np.nan,
                adj_r2=np.nan,
                in_sample_rmse_deg=np.nan,
                lopo_cv_r2=np.nan,
                lopo_cv_r2_vs_loo_mean=np.nan,
                lopo_cv_rmse_deg=np.nan,
                lopo_cv_mae_deg=np.nan,
                lopo_cv_pred_r=np.nan,
                nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                intercept=np.nan,
                beta=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                beta_std=np.nan,
                se=np.nan,
                p_value=np.nan,
                vif=np.nan,
                max_orth_err=np.nan,
                hat_identity_max_err=np.nan,
            )
        )

    mv_df = pd.DataFrame(model_rows)

    # ---------------- 7. Item 3: Split-half (seed=16) for Top 3 Between & Top 3 Within ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups: list[tuple[str, np.ndarray]] = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_bool_check(
        "split_half_sizes_seed16",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict[str, object]] = []
    for rk_idx, (_, rrow) in enumerate(top3_between.iterrows(), start=1):
        key = str(rrow["candidate"])
        spec = spec_by_key[key]
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr].dropna(subset=[key, MER_COL])
            sub_p = df[df["session"].isin(sess_arr)].dropna(subset=[key, MER_COL])
            r_h, lo_h, hi_h, p_h = safe_boot_r_ci(
                sub_a[key].to_numpy(dtype=float),
                sub_a[MER_COL].to_numpy(dtype=float),
            )
            split_rows.append(
                dict(
                    level="between",
                    rank_full_sample=rk_idx,
                    split_seed=SPLIT_SEED,
                    half=half_name,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(len(sub_a)),
                    n_pitches=int(len(sub_p)),
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=np.nan,
                    r=r_h,
                    ci_lo=lo_h,
                    ci_hi=hi_h,
                    p_value=p_h,
                )
            )

    for rk_idx, (_, rrow) in enumerate(top3_within.iterrows(), start=1):
        key = str(rrow["candidate"])
        spec = spec_by_key[key]
        for half_name, sess_arr in split_groups:
            sub_p = df[df["session"].isin(sess_arr)]
            sub_cc = sub_p.dropna(subset=[key, MER_COL])
            r_h, lo_h, hi_h, n_ge2_h, n_var_h = safe_within_pitcher_r(sub_p, key, MER_COL)
            split_rows.append(
                dict(
                    level="within",
                    rank_full_sample=rk_idx,
                    split_seed=SPLIT_SEED,
                    half=half_name,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(sub_cc["session"].nunique()),
                    n_pitches=int(len(sub_cc)),
                    n_pitchers_ge2=int(n_ge2_h),
                    n_pitchers_varying_x=int(n_var_h),
                    r=r_h,
                    ci_lo=lo_h,
                    ci_hi=hi_h,
                    p_value=np.nan,
                )
            )

    split_df = pd.DataFrame(split_rows)

    # ---------------- 8. Save 4 CSVs ----------------
    checks_df = pd.DataFrame(checks)
    screen_df.to_csv(OUT_DIR / "screen_mer_sources.csv", index=False, encoding="utf-8-sig")
    mv_df.to_csv(OUT_DIR / "multivariable_between_model.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_top3.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 9. Concise stdout (Top 3 per level + CV R^2 only) ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"Candidates: {len(candidate_specs)} (age={age_col or 'absent'})"
    )

    def _half_str(lvl: str, key: str) -> str:
        h1 = split_df[
            (split_df["level"] == lvl)
            & (split_df["candidate"] == key)
            & (split_df["half"] == "half_1")
        ].iloc[0]
        h2 = split_df[
            (split_df["level"] == lvl)
            & (split_df["candidate"] == key)
            & (split_df["half"] == "half_2")
        ].iloc[0]
        return (
            f"H1={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] | "
            f"H2={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
        )

    print(
        f"Top 3 Between-Pitcher vs MER (BH q<{BH_ALPHA}: {len(bh_sig_cols)}/{len(candidate_specs)}; "
        f"split seed={SPLIT_SEED}):"
    )
    for _, rrow in top3_between.iterrows():
        key = str(rrow["candidate"])
        print(
            f"  #{int(rrow['rank_abs_r'])} {key:33s} | "
            f"r={rrow['r']:+.3f} [{rrow['ci_lo']:+.3f},{rrow['ci_hi']:+.3f}] q={rrow['bh_q']:.3g} | "
            f"{_half_str('between', key)}"
        )

    print(f"Top 3 Within-Pitcher vs MER (centred, cluster boot; split seed={SPLIT_SEED}):")
    for _, rrow in top3_within.iterrows():
        key = str(rrow["candidate"])
        print(
            f"  #{int(rrow['rank_abs_r'])} {key:33s} | "
            f"r={rrow['r']:+.3f} [{rrow['ci_lo']:+.3f},{rrow['ci_hi']:+.3f}] "
            f"(n_var={int(rrow['n_pitchers_varying_x'])}) | {_half_str('within', key)}"
        )

    if bh_sig_cols:
        print(
            f"Between Multivariable OLS (k={len(bh_sig_cols)}, n={int(mv_fit['n_pitchers'])}; "
            f"BH q<{BH_ALPHA}={bh_sig_cols}): "
            f"R2={mv_fit['r2']:.4f}, adj_R2={mv_fit['adj_r2']:.4f}, "
            f"LOPO CV R2={cv_res['cv_r2']:.4f} "
            f"(RMSE={cv_res['cv_rmse']:.2f} deg; nested CV R2={nested_cv['nested_cv_r2']:.4f})"
        )
    else:
        print(
            f"Between Multivariable OLS (k=0; BH q<{BH_ALPHA}=[]): "
            f"LOPO CV R2=NA (nested CV R2={nested_cv['nested_cv_r2']:.4f})"
        )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
