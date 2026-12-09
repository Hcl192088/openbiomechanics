"""Within-pitcher whole-body 'common driver' search on POI metrics.

Pre-stated procedure:
1. Load all numeric POI columns from baseball_pitching/data/poi/poi_metrics.csv except
   identifiers, pitch_speed_mph, FP reconstruction QC/event metadata, and release
   ball/hand/wrist speed/velocity columns. Keep pitchers with >= 2 pitches, drop
   columns with > 5% missing, and impute remaining missing values by pitcher median
   (pitcher-all-missing cells become 0 after within-pitcher centring; logged explicitly).
2. Centre every variable within pitcher; z-score on pooled centred SDs (within each
   CV training fold to prevent test-pitcher leakage, and on full sample for loadings).
3. Leave-one-pitcher-out (LOPO) CV:
   (a) PCA on centred predictors + OLS on first k=1..5 PCs for centred speed;
   (b) NIPALS PLS1 with k=1..5 components;
   (c) Ridge with inner pitcher-grouped 5-fold CV alpha.
   Report pooled out-of-sample within-pitcher R2 with pitcher-cluster bootstrap 95% CI.
4. For the better simple model (PC1 vs PLS1), report top-10 loadings with sign meaning
   and LOPO loading stability (median |cos| with full-sample component).
5. Compare against prior within-pitcher CV R2 anchors from:
   - 結論/細節/同投手內變異與預測上限.md (W11 5-fold CV R2 = 0.0752)
   - 結論/細節/同投手聯合模型加入空間後倒角.md (W11 + layback 5-fold CV R2 = 0.0832).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_pitching_batch_ci as ci
import analyze_pitching_batch_w as w

POI_PATH = w.ROOT / "data" / "poi" / "poi_metrics.csv"
OUT = HERE / "within_pitcher_common_driver_outputs"

KS = (1, 2, 3, 4, 5)
MISSING_MAX_FRAC = 0.05
RIDGE_ALPHAS = np.logspace(-1, 5, 25)

IDENTIFIERS = {w.ID, w.SESSION}
EVENT_QC_COLS = {"fp_poi_time", "fp_poi_range_ms", "fp_poi_n"}
RELEASE_VELO_TOKENS = ("hand", "wrist", "ball")

# Prior within-pitcher 5-fold pitcher-grouped CV R2 anchors (402 pitches / 100 pitchers)
PRIOR_W11_CV_R2 = 0.0752       # 同投手內變異與預測上限.md / batch W
PRIOR_CI_LAYBACK_R2 = 0.0832   # 同投手聯合模型加入空間後倒角.md / batch CI

# Programmatic sign/direction conventions grounded in baseball_pitching/README.md and AGENTS.md
SIGN_MEANING = {
    "max_shoulder_internal_rotational_velo": "+ = faster peak shoulder internal rotation (deg/s)",
    "max_elbow_extension_velo": "+ = faster peak elbow extension (deg/s)",
    "max_torso_rotational_velo": "+ = faster peak torso axial rotation toward home (deg/s)",
    "max_rotation_hip_shoulder_separation": "+ = greater peak hip-shoulder separation (deg)",
    "max_elbow_flexion": "+ = greater peak elbow flexion (deg)",
    "max_shoulder_external_rotation": "+ = greater peak shoulder external rotation / layback (deg)",
    "elbow_flexion_fp": "+ = greater elbow flexion at FP (deg)",
    "elbow_pronation_fp": "+ = forearm pronation (+) / supination (-) at FP (deg)",
    "rotation_hip_shoulder_separation_fp": "+ = greater hip-shoulder separation at FP (deg)",
    "shoulder_horizontal_abduction_fp": "+ = horizontal abduction (+) / adduction (-) at FP (deg)",
    "shoulder_abduction_fp": "+ = greater shoulder abduction at FP (deg)",
    "shoulder_external_rotation_fp": "+ = external (+) / internal (-) rotation at FP (deg)",
    "lead_knee_extension_angular_velo_fp": "+ = faster lead knee extension angular velo at FP (deg/s)",
    "lead_knee_extension_angular_velo_br": "+ = faster lead knee extension angular velo at BR (deg/s)",
    "lead_knee_extension_angular_velo_max": "+ = faster peak lead knee extension angular velo (deg/s)",
    "torso_anterior_tilt_fp": "+ = trunk flexion (+) / extension (-) at FP (deg)",
    "torso_lateral_tilt_fp": "+ = glove-side (+) / throwing-side (-) trunk tilt at FP (deg)",
    "torso_rotation_fp": "+ = trunk rotation toward (+) / away (-) from home at FP (deg)",
    "pelvis_anterior_tilt_fp": "+ = pelvis anterior (+) / posterior (-) tilt at FP (deg)",
    "pelvis_lateral_tilt_fp": "+ = throwing-side (+) / glove-side (-) pelvis hike at FP (deg)",
    "pelvis_rotation_fp": "+ = pelvis rotation toward (+) / away (-) from home at FP (deg)",
    "max_cog_velo_x": "+ = faster peak COM velocity toward home plate (m/s)",
    "torso_rotation_min": "+ = less counterrotation / more toward home at min torso rot (deg)",
    "max_pelvis_rotational_velo": "+ = faster peak pelvis axial rotation toward home (deg/s)",
    "glove_shoulder_horizontal_abduction_fp": "+ = glove shoulder horiz abd (+) / add (-) at FP (deg)",
    "glove_shoulder_abduction_fp": "+ = greater glove shoulder abduction at FP (deg)",
    "glove_shoulder_external_rotation_fp": "+ = glove shoulder ext (+) / int (-) rotation at FP (deg)",
    "glove_shoulder_abduction_mer": "+ = greater glove shoulder abduction at MER (deg)",
    "elbow_flexion_mer": "+ = greater elbow flexion at MER (deg)",
    "torso_anterior_tilt_mer": "+ = trunk flexion (+) / extension (-) at MER (deg)",
    "torso_lateral_tilt_mer": "+ = glove-side (+) / throwing-side (-) trunk tilt at MER (deg)",
    "torso_rotation_mer": "+ = trunk rotation toward (+) / away (-) from home at MER (deg)",
    "elbow_varus_moment": "+ = greater peak internal elbow varus moment (Nm)",
    "shoulder_internal_rotation_moment": "+ = greater peak internal shoulder IR moment (Nm)",
    "torso_anterior_tilt_br": "+ = trunk flexion (+) / extension (-) at BR (deg)",
    "torso_lateral_tilt_br": "+ = glove-side (+) / throwing-side (-) trunk tilt at BR (deg)",
    "torso_rotation_br": "+ = trunk rotation toward (+) / away (-) from home at BR (deg)",
    "lead_knee_extension_from_fp_to_br": "+ = more lead knee extension from FP to BR (deg)",
    "cog_velo_pkh": "+ = faster COM velocity toward home plate at PKH (m/s)",
    "stride_length": "+ = longer stride length (% body height)",
    "stride_angle": "+ = cross-body (+) / open (-) stride angle (deg)",
    "arm_slot": "+ = higher arm slot (global forearm projection angle, deg)",
    "timing_peak_torso_to_peak_pelvis_rot_velo": "+ = longer delay peak pelvis to peak torso rot velo (s)",
    "max_shoulder_horizontal_abduction": "+ = greater peak shoulder horizontal abduction (deg)",
    "shoulder_transfer_fp_br": "+ = greater energy transfer across throwing shoulder FP-BR (J)",
    "shoulder_generation_fp_br": "+ = greater throwing shoulder energy generation FP-BR (J)",
    "shoulder_absorption_fp_br": "+ = greater throwing shoulder energy absorption FP-BR (J)",
    "elbow_transfer_fp_br": "+ = greater energy transfer across throwing elbow FP-BR (J)",
    "elbow_generation_fp_br": "+ = greater throwing elbow energy generation FP-BR (J)",
    "elbow_absorption_fp_br": "+ = greater throwing elbow energy absorption FP-BR (J)",
    "lead_hip_transfer_fp_br": "+ = greater energy transfer across lead hip FP-BR (J)",
    "lead_hip_generation_fp_br": "+ = greater lead hip energy generation FP-BR (J)",
    "lead_hip_absorption_fp_br": "+ = greater lead hip energy absorption FP-BR (J)",
    "lead_knee_transfer_fp_br": "+ = greater energy transfer across lead knee FP-BR (J)",
    "lead_knee_generation_fp_br": "+ = greater lead knee energy generation FP-BR (J)",
    "lead_knee_absorption_fp_br": "+ = greater lead knee energy absorption FP-BR (J)",
    "rear_hip_transfer_pkh_fp": "+ = greater energy transfer across rear hip PKH-FP (J)",
    "rear_hip_generation_pkh_fp": "+ = greater rear hip energy generation PKH-FP (J)",
    "rear_hip_absorption_pkh_fp": "+ = greater rear hip energy absorption PKH-FP (J)",
    "rear_knee_transfer_pkh_fp": "+ = greater energy transfer across rear knee PKH-FP (J)",
    "rear_knee_generation_pkh_fp": "+ = greater rear knee energy generation PKH-FP (J)",
    "rear_knee_absorption_pkh_fp": "+ = greater rear knee energy absorption PKH-FP (J)",
    "pelvis_lumbar_transfer_fp_br": "+ = greater energy transfer pelvis to trunk FP-BR (J)",
    "thorax_distal_transfer_fp_br": "+ = greater energy transfer trunk to throwing shoulder FP-BR (J)",
    "rear_grf_x_max": "+ = greater peak rear-leg anterior push-off GRF (N)",
    "rear_grf_y_max": "+ = greater peak rear-leg lateral push-off GRF (N)",
    "rear_grf_z_max": "+ = greater peak rear-leg vertical GRF (N)",
    "rear_grf_mag_max": "+ = greater peak rear-leg resultant GRF (N)",
    "rear_grf_angle_at_max": "+ = steeper rear GRF projection angle at peak mag (deg)",
    "lead_grf_x_max": "+ = greater peak lead-leg posterior braking GRF (N)",
    "lead_grf_y_max": "+ = greater peak lead-leg lateral braking GRF (N)",
    "lead_grf_z_max": "+ = greater peak lead-leg vertical GRF (N)",
    "lead_grf_mag_max": "+ = greater peak lead-leg resultant GRF (N)",
    "lead_grf_angle_at_max": "+ = steeper lead GRF projection angle at peak mag (deg)",
    "peak_rfd_rear": "+ = greater peak rear-leg rate of force development (N/s)",
    "peak_rfd_lead": "+ = greater peak lead-leg rate of force development (N/s)",
    "max_rear_hip_internal_rotation_velo": "+ = faster peak rear hip internal rotation (deg/s)",
    "max_rear_hip_flexion": "+ = greater peak rear hip flexion (deg)",
}


def is_release_speed_col(name: str) -> bool:
    low = name.lower()
    if "speed" in low:
        return True
    if "velo" in low and any(tok in low for tok in RELEASE_VELO_TOKENS):
        return True
    return False


def load_and_prepare():
    if not POI_PATH.exists():
        raise FileNotFoundError(f"POI file not found: {POI_PATH}")
    raw = pd.read_csv(POI_PATH, dtype={w.ID: str, w.SESSION: str})
    required = {w.ID, w.SESSION, w.OUTCOME}
    missing_req = required - set(raw.columns)
    if missing_req:
        raise KeyError(f"Missing required POI columns: {sorted(missing_req)}")
    if not raw[w.ID].is_unique:
        raise ValueError("Duplicate session_pitch values found in poi_metrics.csv")

    n_raw = len(raw)
    n_raw_pitchers = int(raw[w.SESSION].nunique())
    y_na_mask = raw[w.OUTCOME].isna()
    n_y_na = int(y_na_mask.sum())
    df = raw.loc[~y_na_mask].copy()

    pitch_counts = df.groupby(w.SESSION)[w.ID].transform("size")
    n_single_pitches = int((pitch_counts < 2).sum())
    n_single_pitchers = int(df.loc[pitch_counts < 2, w.SESSION].nunique())
    df = df.loc[pitch_counts >= 2].reset_index(drop=True)

    audit_rows = []
    candidate_cols = []
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        miss_n = int(df[col].isna().sum())
        miss_pct = float(df[col].isna().mean())
        reason = None
        if col in IDENTIFIERS:
            reason = "identifier"
        elif col == w.OUTCOME:
            reason = "outcome"
        elif col in EVENT_QC_COLS:
            reason = "event_qc_metadata"
        elif not pd.api.types.is_numeric_dtype(df[col]):
            reason = "non_numeric"
        elif is_release_speed_col(col):
            reason = "release_hand_wrist_ball_speed_velo"
        elif miss_pct > MISSING_MAX_FRAC:
            reason = "missing_gt_5pct"

        if reason is not None:
            audit_rows.append({
                "column": col,
                "dtype": dtype_str,
                "status": "dropped",
                "reason": reason,
                "missing_n": miss_n,
                "missing_pct": miss_pct,
                "imputed_pitcher_median_n": 0,
                "imputed_all_missing_pitcher_n": 0,
                "within_sd": np.nan,
            })
        else:
            candidate_cols.append(col)
            audit_rows.append({
                "column": col,
                "dtype": dtype_str,
                "status": "retained",
                "reason": "retained",
                "missing_n": miss_n,
                "missing_pct": miss_pct,
                "imputed_pitcher_median_n": 0,
                "imputed_all_missing_pitcher_n": 0,
                "within_sd": np.nan,
            })

    audit_by_col = {row["column"]: row for row in audit_rows}
    work = df[[w.ID, w.SESSION, w.OUTCOME]].copy()
    for col in candidate_cols:
        s = df[col].astype(float)
        na_before = s.isna()
        if na_before.any():
            p_med = df.groupby(w.SESSION)[col].transform("median")
            s = s.fillna(p_med)
            imp_med = int((na_before & s.notna()).sum())
            still_na = s.isna()
            imp_all_miss = int(still_na.sum())
            if imp_all_miss > 0:
                # Pitcher has zero observations for this column; a constant per pitcher
                # becomes exact 0.0 after within-pitcher centring (no cross-pitcher leakage).
                s = s.fillna(0.0)
            audit_by_col[col]["imputed_pitcher_median_n"] = imp_med
            audit_by_col[col]["imputed_all_missing_pitcher_n"] = imp_all_miss
        if not np.isfinite(s.to_numpy()).all():
            raise ValueError(f"Non-finite values remain in column {col} after imputation")
        work[col] = s

    # Within-pitcher centring (same formula as analyze_pitching_batch_w / _ci)
    cols_all = [*candidate_cols, w.OUTCOME]
    centered = work[cols_all] - work.groupby(w.SESSION)[cols_all].transform("mean")

    predictors = []
    for col in candidate_cols:
        sd = float(centered[col].to_numpy(float).std(ddof=0))
        audit_by_col[col]["within_sd"] = sd
        if sd <= 1e-12:
            audit_by_col[col]["status"] = "dropped"
            audit_by_col[col]["reason"] = "zero_within_sd"
        else:
            predictors.append(col)

    y_sd = float(centered[w.OUTCOME].to_numpy(float).std(ddof=0))
    if y_sd <= 1e-12:
        raise ValueError("Outcome pitch_speed_mph has zero within-pitcher variance")
    audit_by_col[w.OUTCOME]["within_sd"] = y_sd

    meta = {
        "n_raw": n_raw,
        "n_raw_pitchers": n_raw_pitchers,
        "n_y_na": n_y_na,
        "n_single_pitches": n_single_pitches,
        "n_single_pitchers": n_single_pitchers,
        "n_pitches": len(work),
        "n_pitchers": int(work[w.SESSION].nunique()),
        "within_speed_sd_mph": y_sd,
    }
    return work, centered, predictors, pd.DataFrame(audit_rows), meta


def standardize_fold(x_tr_raw, x_te_raw):
    mu = x_tr_raw.mean(axis=0)
    sd = x_tr_raw.std(axis=0, ddof=0)
    if np.any(sd <= 1e-12):
        bad = np.flatnonzero(sd <= 1e-12).tolist()
        raise ValueError(f"Zero variance predictor column indices in training fold: {bad}")
    return (x_tr_raw - mu) / sd, (x_te_raw - mu) / sd


def fit_predict_pcr(x_tr, y_tr, x_te, ks=KS):
    """PCA on standardized x_tr + OLS on first k PCs for centred speed y_tr."""
    mu_x = x_tr.mean(axis=0)
    x_tr0 = x_tr - mu_x
    x_te0 = x_te - mu_x
    _, s, vt = np.linalg.svd(x_tr0, full_matrices=False)
    var_ratio = (s ** 2) / np.sum(s ** 2)
    max_k = min(max(ks), vt.shape[0])
    t_tr_all = x_tr0 @ vt[:max_k].T
    t_te_all = x_te0 @ vt[:max_k].T

    preds = {}
    for k in ks:
        t_tr = t_tr_all[:, :k]
        t_te = t_te_all[:, :k]
        design_tr = np.column_stack([np.ones(len(t_tr)), t_tr])
        coef = np.linalg.lstsq(design_tr, y_tr, rcond=None)[0]
        preds[k] = np.column_stack([np.ones(len(t_te)), t_te]) @ coef

    # Orient PC1 loading positively with pitch speed so '+' means faster pitch
    v1 = vt[0].copy()
    if float(np.dot(t_tr_all[:, 0], y_tr - y_tr.mean())) < 0.0:
        v1 = -v1
    return preds, v1, var_ratio[:max_k]


def fit_predict_pls(x_tr, y_tr, x_te, ks=KS):
    """Exact NIPALS PLS1 on standardized x_tr and centred speed y_tr."""
    max_k = max(ks)
    mu_x = x_tr.mean(axis=0)
    mu_y = float(y_tr.mean())
    e = (x_tr - mu_x).copy()
    f = (y_tr - mu_y).copy()
    x_te0 = x_te - mu_x
    p = x_tr.shape[1]

    W = np.zeros((p, max_k), dtype=float)
    P = np.zeros((p, max_k), dtype=float)
    q = np.zeros(max_k, dtype=float)
    T = np.zeros((len(x_tr), max_k), dtype=float)
    n_comp = 0
    for a in range(max_k):
        w_a = e.T @ f
        norm_w = float(np.linalg.norm(w_a))
        if norm_w <= 1e-12:
            break
        w_a = w_a / norm_w
        t_a = e @ w_a
        denom = float(t_a @ t_a)
        if denom <= 1e-12:
            break
        p_a = (e.T @ t_a) / denom
        q_a = float(f @ t_a) / denom
        e = e - np.outer(t_a, p_a)
        f = f - q_a * t_a
        W[:, a] = w_a
        P[:, a] = p_a
        q[a] = q_a
        T[:, a] = t_a
        n_comp += 1

    preds = {}
    betas = {}
    for k in ks:
        ke = min(k, n_comp)
        if ke == 0:
            preds[k] = np.full(len(x_te), mu_y, dtype=float)
            betas[k] = np.zeros(p, dtype=float)
        else:
            Wk, Pk, qk = W[:, :ke], P[:, :ke], q[:ke]
            R = Wk @ np.linalg.solve(Pk.T @ Wk, np.eye(ke))
            beta = R @ qk
            betas[k] = beta
            preds[k] = mu_y + x_te0 @ beta

    # Internal consistency check on training projection
    if n_comp > 0:
        ke = min(max_k, n_comp)
        y_from_t = mu_y + T[:, :ke] @ q[:ke]
        y_from_b = mu_y + (x_tr - mu_x) @ betas[ke]
        np.testing.assert_allclose(y_from_t, y_from_b, atol=1e-9, rtol=0.0)

    return preds, W[:, 0].copy(), P[:, 0].copy()


def ridge_betas_all_alphas(x_tr, y_tr, alphas):
    mu_x = x_tr.mean(axis=0)
    mu_y = float(y_tr.mean())
    u, s, vt = np.linalg.svd(x_tr - mu_x, full_matrices=False)
    uty = u.T @ (y_tr - mu_y)
    filt = s[:, None] / (s[:, None] ** 2 + alphas[None, :])
    betas = vt.T @ (filt * uty[:, None])
    return mu_x, mu_y, betas


def select_ridge_alpha_inner_cv(sessions_tr, x_c_tr, y_tr, alphas=RIDGE_ALPHAS,
                                n_folds=w.N_FOLDS, seed=w.SEED):
    """Pitcher-grouped inner K-fold CV on training pitchers (same split pattern as batch W)."""
    unique_tr = np.array(sorted(np.unique(sessions_tr)))
    perm = np.random.default_rng(seed).permutation(unique_tr)
    folds = np.array_split(perm, n_folds)
    oof = np.empty((len(y_tr), len(alphas)), dtype=float)
    for val_sess in folds:
        val_mask = np.isin(sessions_tr, val_sess)
        in_mask = ~val_mask
        x_in, x_val = standardize_fold(x_c_tr[in_mask], x_c_tr[val_mask])
        mu_x, mu_y, betas = ridge_betas_all_alphas(x_in, y_tr[in_mask], alphas)
        oof[val_mask] = mu_y + (x_val - mu_x) @ betas
    mse = np.mean((y_tr[:, None] - oof) ** 2, axis=0)
    best_idx = int(np.argmin(mse))
    return float(alphas[best_idx]), best_idx


def cosine_stability(fold_vecs, full_vec):
    full_norm = float(np.linalg.norm(full_vec))
    fold_norms = np.linalg.norm(fold_vecs, axis=1)
    abs_cos = np.abs(fold_vecs @ full_vec) / (fold_norms * full_norm)
    return {
        "median_abs_cos": float(np.median(abs_cos)),
        "q25_abs_cos": float(np.percentile(abs_cos, 25)),
        "q75_abs_cos": float(np.percentile(abs_cos, 75)),
        "min_abs_cos": float(np.min(abs_cos)),
    }


def main():
    work, centered, predictors, audit_df, meta = load_and_prepare()
    sessions = work[w.SESSION].to_numpy()
    roster = np.array(sorted(np.unique(sessions)))
    n_pitches = len(work)
    n_pitchers = len(roster)
    n_pred = len(predictors)
    if n_pitchers < 5:
        raise ValueError(f"Expected >= 5 pitchers for LOPO CV, got {n_pitchers}")

    x_c = centered[predictors].to_numpy(float)
    y_c = centered[w.OUTCOME].to_numpy(float)

    # Full-sample pooled z-score for in-sample fit, marginal r, and full-sample loadings
    x_z, _ = standardize_fold(x_c, x_c)
    y_sd = float(y_c.std(ddof=0))
    within_r_speed = (x_z.T @ (y_c - y_c.mean())) / (n_pitches * y_sd)

    in_pca_preds, full_pc1, full_pc_var = fit_predict_pcr(x_z, y_c, x_z, KS)
    in_pls_preds, full_pls1_w, full_pls1_p = fit_predict_pls(x_z, y_c, x_z, KS)
    full_ridge_alpha, _ = select_ridge_alpha_inner_cv(sessions, x_c, y_c)
    rmu_x, rmu_y, rbeta = ridge_betas_all_alphas(x_z, y_c, np.array([full_ridge_alpha]))
    in_ridge_pred = rmu_y + (x_z - rmu_x) @ rbeta[:, 0]

    in_preds = {f"PCA_k{k}": in_pca_preds[k] for k in KS}
    in_preds.update({f"PLS_k{k}": in_pls_preds[k] for k in KS})
    in_preds["Ridge_innerCV"] = in_ridge_pred

    # Leave-one-pitcher-out CV (fit on n_pitchers - 1 pitchers, test on held-out pitcher)
    model_order = [*(f"PCA_k{k}" for k in KS), *(f"PLS_k{k}" for k in KS), "Ridge_innerCV"]
    oof_preds = {name: np.empty(n_pitches, dtype=float) for name in model_order}
    lopo_pc1 = np.empty((n_pitchers, n_pred), dtype=float)
    lopo_pls1_w = np.empty((n_pitchers, n_pred), dtype=float)
    lopo_pls1_p = np.empty((n_pitchers, n_pred), dtype=float)
    ridge_alphas_lopo = np.empty(n_pitchers, dtype=float)

    for m, held_out in enumerate(roster):
        te = sessions == held_out
        tr = ~te
        x_tr, x_te = standardize_fold(x_c[tr], x_c[te])
        y_tr = y_c[tr]

        pca_p, v1_m, _ = fit_predict_pcr(x_tr, y_tr, x_te, KS)
        for k in KS:
            oof_preds[f"PCA_k{k}"][te] = pca_p[k]
        lopo_pc1[m] = v1_m

        pls_p, w1_m, p1_m = fit_predict_pls(x_tr, y_tr, x_te, KS)
        for k in KS:
            oof_preds[f"PLS_k{k}"][te] = pls_p[k]
        lopo_pls1_w[m] = w1_m
        lopo_pls1_p[m] = p1_m

        alpha_m, _ = select_ridge_alpha_inner_cv(sessions[tr], x_c[tr], y_tr)
        mu_x, mu_y, betas = ridge_betas_all_alphas(x_tr, y_tr, np.array([alpha_m]))
        oof_preds["Ridge_innerCV"][te] = mu_y + (x_te - mu_x) @ betas[:, 0]
        ridge_alphas_lopo[m] = alpha_m

    # Loading stability across LOPO folds
    pc1_stab = cosine_stability(lopo_pc1, full_pc1)
    pls1_w_stab = cosine_stability(lopo_pls1_w, full_pls1_w)
    pls1_p_stab = cosine_stability(lopo_pls1_p, full_pls1_p)

    # Pitcher-cluster bootstrap 95% CI on pooled LOPO R2 (reusing batch CI cluster_indices/r2/interval)
    draws = ci.cluster_indices(sessions)
    summary_rows = []
    for name in model_order:
        pred = oof_preds[name]
        lopo_r2 = float(ci.r2(y_c, pred))
        boot_r2 = np.array([ci.r2(y_c[idx], pred[idx]) for idx in draws])
        bounds = ci.interval(boot_r2)
        rmse = float(np.sqrt(np.mean((y_c - pred) ** 2)))
        corr = float(np.corrcoef(y_c, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0
        in_r2 = float(ci.r2(y_c, in_preds[name]))

        if name.startswith("PCA_k"):
            k = int(name.split("k")[1])
            method = "PCA_OLS"
            param = f"k={k}"
            cum_var = float(np.sum(full_pc_var[:k]))
            note = f"x_var_cum={cum_var:.3f}"
            if k == 1:
                note += f"; pc1_med_cos={pc1_stab['median_abs_cos']:.4f}"
        elif name.startswith("PLS_k"):
            k = int(name.split("k")[1])
            method = "PLS"
            param = f"k={k}"
            note = (
                f"w1_med_cos={pls1_w_stab['median_abs_cos']:.4f}; "
                f"p1_med_cos={pls1_p_stab['median_abs_cos']:.4f}"
                if k == 1 else ""
            )
        else:
            method = "Ridge"
            param = "innerCV_5fold"
            q25, q50, q75 = np.percentile(ridge_alphas_lopo, [25, 50, 75])
            note = f"alpha_med={q50:.1f} [IQR {q25:.1f}-{q75:.1f}]; full_alpha={full_ridge_alpha:.1f}"

        summary_rows.append({
            "model": name,
            "method": method,
            "k_or_param": param,
            "n_pitches": n_pitches,
            "n_pitchers": n_pitchers,
            "n_predictors": n_pred,
            "in_sample_r2": in_r2,
            "lopo_r2": lopo_r2,
            "lopo_r2_lo": float(bounds["lo"]),
            "lopo_r2_hi": float(bounds["hi"]),
            "lopo_rmse_mph": rmse,
            "lopo_corr": corr,
            "delta_vs_prior_w11_0752": lopo_r2 - PRIOR_W11_CV_R2,
            "delta_vs_prior_ci_0832": lopo_r2 - PRIOR_CI_LAYBACK_R2,
            "note": note,
        })

    summary_df = pd.DataFrame(summary_rows)
    r2_lookup = dict(zip(summary_df["model"], summary_df["lopo_r2"]))

    # Select better simple 1-component model (PC1 vs PLS1)
    if r2_lookup["PLS_k1"] >= r2_lookup["PCA_k1"]:
        best_simple = "PLS_k1"
        best_simple_label = "PLS1 weight (w1)"
        best_vec = full_pls1_w
        best_stab = pls1_w_stab
    else:
        best_simple = "PCA_k1"
        best_simple_label = "PC1 loading (v1)"
        best_vec = full_pc1
        best_stab = pc1_stab

    unmapped = [c for c in predictors if c not in SIGN_MEANING]
    within_sd_map = dict(zip(audit_df["column"], audit_df["within_sd"]))
    load_rows = []
    for j, col in enumerate(predictors):
        load_rows.append({
            "variable": col,
            "best_simple_model": best_simple,
            "best_simple_loading": float(best_vec[j]),
            "abs_best_loading": float(abs(best_vec[j])),
            "pc1_loading": float(full_pc1[j]),
            "pls1_weight_w1": float(full_pls1_w[j]),
            "pls1_x_loading_p1": float(full_pls1_p[j]),
            "within_r_speed": float(within_r_speed[j]),
            "within_sd": float(within_sd_map[col]),
            "sign_meaning": SIGN_MEANING.get(col, "sign convention not mapped"),
        })
    loadings_df = (
        pd.DataFrame(load_rows)
        .sort_values("abs_best_loading", ascending=False)
        .reset_index(drop=True)
    )
    loadings_df.insert(0, "rank", np.arange(1, len(loadings_df) + 1))

    # Write <= 3 CSVs
    OUT.mkdir(exist_ok=True)
    summary_df.to_csv(OUT / "cv_model_summary.csv", index=False)
    loadings_df.drop(columns=["abs_best_loading"]).to_csv(
        OUT / "common_driver_loadings.csv", index=False
    )
    audit_df.to_csv(OUT / "feature_audit.csv", index=False)

    # Compact console output
    dropped = audit_df.loc[audit_df["status"] == "dropped"]
    imp_med_tot = int(audit_df["imputed_pitcher_median_n"].sum())
    imp_all_tot = int(audit_df["imputed_all_missing_pitcher_n"].sum())
    print(
        f"SAMPLE: {n_pitches}/{meta['n_raw']} pitches, {n_pitchers}/{meta['n_raw_pitchers']} pitchers "
        f"(>=2 filter dropped {meta['n_single_pitches']} pitches / {meta['n_single_pitchers']} pitchers; "
        f"y_NA={meta['n_y_na']}); within speed SD={meta['within_speed_sd_mph']:.3f} mph"
    )
    print(
        f"FEATURES: {n_pred} retained, {len(dropped)} dropped; "
        f"imputed pitcher-median={imp_med_tot} cells, pitcher-all-missing(=0 centred)={imp_all_tot} cells"
    )
    for reason, grp in dropped.groupby("reason", sort=True):
        print(f"DROPPED [{reason}] ({len(grp)}): {', '.join(grp['column'].tolist())}")
    if unmapped:
        print(f"WARN unmapped sign_meaning: {', '.join(unmapped)}")

    print("LOPO_CV_RESULTS (pooled out-of-sample within-pitcher R2, 2000 pitcher-bootstrap 95% CI):")
    for r in summary_df.itertuples(index=False):
        extra = f" | {r.note}" if r.note else ""
        print(
            f"  {r.model:14s} inR2={r.in_sample_r2:+.4f}  LOPO_R2={r.lopo_r2:+.4f} "
            f"[{r.lopo_r2_lo:+.4f}, {r.lopo_r2_hi:+.4f}]  RMSE={r.lopo_rmse_mph:.4f}  r={r.lopo_corr:+.4f}{extra}"
        )

    best_overall = summary_df.loc[summary_df["lopo_r2"].idxmax()]
    print(
        f"PRIOR_COMPARE: prior W11 5-fold CV R2={PRIOR_W11_CV_R2:+.4f}, "
        f"W11+layback={PRIOR_CI_LAYBACK_R2:+.4f} | "
        f"best_overall={best_overall['model']} ({best_overall['lopo_r2']:+.4f}, "
        f"d_W11={best_overall['delta_vs_prior_w11_0752']:+.4f}, "
        f"d_CI={best_overall['delta_vs_prior_ci_0832']:+.4f}) | "
        f"best_simple={best_simple} ({r2_lookup[best_simple]:+.4f})"
    )
    print(
        f"BEST_SIMPLE: {best_simple} ({best_simple_label}) LOPO stability: "
        f"median |cos|={best_stab['median_abs_cos']:.4f} "
        f"[IQR {best_stab['q25_abs_cos']:.4f}-{best_stab['q75_abs_cos']:.4f}, min={best_stab['min_abs_cos']:.4f}] "
        f"(PC1 med={pc1_stab['median_abs_cos']:.4f}; PLS1 w1 med={pls1_w_stab['median_abs_cos']:.4f}, "
        f"p1 med={pls1_p_stab['median_abs_cos']:.4f})"
    )
    print(f"TOP_10_LOADINGS ({best_simple}, oriented so + = faster within-pitcher speed):")
    for r in loadings_df.head(10).itertuples(index=False):
        print(
            f"  {r.rank:2d}. {r.variable:42s} load={r.best_simple_loading:+.4f} "
            f"(r_spd={r.within_r_speed:+.3f}) | {r.sign_meaning}"
        )


if __name__ == "__main__":
    main()
