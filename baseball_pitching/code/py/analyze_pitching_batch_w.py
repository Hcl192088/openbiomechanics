"""Within-pitcher multivariable synthesis model of pitch speed (Batch W)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "pitching_batch_w_outputs"

ID = "session_pitch"
SESSION = "session"
OUTCOME = "pitch_speed_mph"
N_BOOT = 2000
SEED = 0
N_FOLDS = 5

# (model_col_name, relative_path_from_baseball_pitching, source_col_name)
SOURCES = [
    ("max_torso_rotational_velo", "data/poi/poi_metrics.csv", "max_torso_rotational_velo"),
    ("pelvis_advance_ms", "code/py/pitching_batch_u_outputs/u7_pitches.csv", "advance_ms"),
    ("vx_sagittal_lean", "code/py/pitching_batch_def_outputs/e_pitches.csv", "vx_sagittal_lean"),
    ("glove_pre_Wkg", "code/py/pitching_batch_t_outputs/glove_pitches.csv", "pre_Wkg"),
    ("mer_pre_Jkg", "code/py/pitching_batch_t_outputs/mer_pitches.csv", "pre_Jkg"),
    ("mer_deg", "code/py/pitching_batch_t_outputs/mer_pitches.csv", "mer_deg"),
    ("torso_advance_ms", "code/py/pitching_batch_v_outputs/v2_pitches.csv", "torso_advance_ms"),
    ("base_advance_ms", "code/py/pitching_batch_v_outputs/v2_pitches.csv", "base_advance_ms"),
    ("jfp_trunk_base_rel_com", "code/py/shoulder_speed_sources_outputs/per_pitch.csv", "jfp_trunk_base_rel_com"),
    ("speed_trunk_base_rel_com", "code/py/shoulder_speed_sources_outputs/per_pitch.csv", "speed_trunk_base_rel_com"),
    ("speed_com", "code/py/shoulder_speed_sources_outputs/per_pitch.csv", "speed_com"),
]
PREDICTORS = [name for name, _, _ in SOURCES]


def check_and_load():
    """Verify required files/columns exist and inner-join all predictors + POI."""
    file_specs = {}
    for model_name, rel_path, src_col in SOURCES:
        file_specs.setdefault(rel_path, []).append((model_name, src_col))

    poi_rel = "data/poi/poi_metrics.csv"
    poi_req = [ID, SESSION, OUTCOME, *(src for _, src in file_specs[poi_rel])]
    missing_found = False

    def validate_file(rel_path, req_cols):
        nonlocal missing_found
        path = ROOT / rel_path
        if not path.exists():
            print(f"MISSING: file not found -> {rel_path}")
            missing_found = True
            return None
        header = pd.read_csv(path, nrows=0).columns.tolist()
        missing_cols = [c for c in dict.fromkeys(req_cols) if c not in header]
        if missing_cols:
            print(f"MISSING: {rel_path} missing columns -> {missing_cols}")
            missing_found = True
            return None
        return pd.read_csv(path, usecols=list(dict.fromkeys(req_cols)), dtype={ID: str})

    tables = {poi_rel: validate_file(poi_rel, poi_req)}
    for rel_path, pairs in file_specs.items():
        if rel_path == poi_rel:
            continue
        req = [ID, *(src for _, src in pairs)]
        tables[rel_path] = validate_file(rel_path, req)

    if missing_found:
        sys.exit(1)

    # Rename non-POI source columns to unique model names before inner join.
    poi_df = tables[poi_rel].rename(
        columns={src: name for name, src in file_specs[poi_rel] if src != name}
    )
    coverage_rows = [{
        "source_csv": poi_rel,
        "rows_raw": len(poi_df),
        "pitchers_raw": int(poi_df[SESSION].nunique()),
        "columns_loaded": ",".join(src for _, src in file_specs[poi_rel]),
    }]

    merged = poi_df.copy()
    for rel_path, pairs in file_specs.items():
        if rel_path == poi_rel:
            continue
        df_part = tables[rel_path].rename(
            columns={src: name for name, src in pairs if src != name}
        )
        coverage_rows.append({
            "source_csv": rel_path,
            "rows_raw": len(df_part),
            "pitchers_raw": np.nan,
            "columns_loaded": ",".join(src for _, src in pairs),
        })
        merged = merged.merge(df_part, on=ID, how="inner", validate="one_to_one")

    merged[SESSION] = merged[SESSION].astype(str)
    na_mask = merged[[OUTCOME, *PREDICTORS]].isna().any(axis=1)
    n_na_dropped = int(na_mask.sum())
    if n_na_dropped > 0:
        merged = merged.loc[~na_mask].copy()

    coverage_rows.append({
        "source_csv": "INNER_JOIN_FINAL",
        "rows_raw": len(merged),
        "pitchers_raw": int(merged[SESSION].nunique()),
        "columns_loaded": f"dropped_na={n_na_dropped}",
    })
    return merged, pd.DataFrame(coverage_rows)


def fit_within_stats(block_array):
    """Compute marginal r, standardized OLS betas, mph/SD betas, partial r, and R2."""
    n, m = block_array.shape
    p = m - 1
    sd = block_array.std(axis=0, ddof=0)
    if (sd == 0).any():
        raise ValueError("Zero variance column encountered in sample/bootstrap draw")
    z = (block_array - block_array.mean(axis=0)) / sd
    xz = z[:, :p]
    yz = z[:, p]

    marginal_r = (xz.T @ yz) / n
    design = np.column_stack([np.ones(n), xz])
    coef_full = np.linalg.lstsq(design, yz, rcond=None)[0]
    beta_std = coef_full[1:]
    beta_mph = beta_std * sd[p]

    y_hat = design @ coef_full
    ss_res = np.sum((yz - y_hat) ** 2)
    ss_tot = np.sum((yz - yz.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    corr_all = np.corrcoef(z, rowvar=False)
    inv_corr = np.linalg.pinv(corr_all)
    diag_p = np.diag(inv_corr)[:p]
    diag_y = inv_corr[p, p]
    partial_r = -inv_corr[:p, p] / np.sqrt(np.maximum(diag_p * diag_y, 1e-15))

    return np.concatenate([marginal_r, beta_std, beta_mph, partial_r, [r2]])


def compute_vif(xz):
    """Compute VIF, tolerance, and max absolute pairwise correlation per predictor."""
    n, p = xz.shape
    corr = np.corrcoef(xz, rowvar=False)
    rows = []
    for j in range(p):
        others = np.delete(xz, j, axis=1)
        design = np.column_stack([np.ones(n), others])
        coef = np.linalg.lstsq(design, xz[:, j], rcond=None)[0]
        pred = design @ coef
        ss_res = np.sum((xz[:, j] - pred) ** 2)
        ss_tot = np.sum((xz[:, j] - xz[:, j].mean()) ** 2)
        r2_j = 1.0 - ss_res / ss_tot
        vif_j = 1.0 / (1.0 - r2_j) if r2_j < 1.0 else np.inf

        other_corrs = np.abs(np.delete(corr[j], j))
        other_names = [PREDICTORS[k] for k in range(p) if k != j]
        max_idx = int(np.argmax(other_corrs))
        rows.append({
            "vif": float(vif_j),
            "tolerance": float(1.0 - r2_j),
            "r2_with_others": float(r2_j),
            "max_abs_other_r": float(other_corrs[max_idx]),
            "max_abs_other_predictor": other_names[max_idx],
        })
    return pd.DataFrame(rows), pd.DataFrame(corr, index=PREDICTORS, columns=PREDICTORS)


def pitcher_grouped_cv(sessions_arr, x_c, y_c, draws):
    """Run pitcher-grouped 5-fold CV for centered speed on standardized predictors."""
    unique_sessions = np.array(sorted(np.unique(sessions_arr)))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(unique_sessions)
    folds = np.array_split(perm, N_FOLDS)

    y_hat_cv = np.empty_like(y_c)
    fold_rows = []
    for k, test_sess in enumerate(folds):
        test_mask = np.isin(sessions_arr, test_sess)
        train_mask = ~test_mask
        mu_tr = x_c[train_mask].mean(axis=0)
        sd_tr = x_c[train_mask].std(axis=0, ddof=0)
        if (sd_tr == 0).any():
            raise ValueError(f"Zero variance predictor in CV training fold {k + 1}")
        x_tr = (x_c[train_mask] - mu_tr) / sd_tr
        x_te = (x_c[test_mask] - mu_tr) / sd_tr

        design_tr = np.column_stack([np.ones(int(train_mask.sum())), x_tr])
        coef = np.linalg.lstsq(design_tr, y_c[train_mask], rcond=None)[0]
        pred_te = np.column_stack([np.ones(int(test_mask.sum())), x_te]) @ coef
        y_hat_cv[test_mask] = pred_te

        ss_res_f = np.sum((y_c[test_mask] - pred_te) ** 2)
        ss_tot_f = np.sum((y_c[test_mask] - y_c[test_mask].mean()) ** 2)
        fold_rows.append({
            "fold": k + 1,
            "n_pitches": int(test_mask.sum()),
            "n_pitchers": int(len(test_sess)),
            "fold_r2": float(1.0 - ss_res_f / ss_tot_f) if ss_tot_f > 0 else np.nan,
            "fold_rmse_mph": float(np.sqrt(np.mean((y_c[test_mask] - pred_te) ** 2))),
        })

    cv_r2 = float(1.0 - np.sum((y_c - y_hat_cv) ** 2) / np.sum((y_c - y_c.mean()) ** 2))
    cv_rmse = float(np.sqrt(np.mean((y_c - y_hat_cv) ** 2)))

    # Pitcher-cluster bootstrap CI on out-of-fold predictions.
    pair_df = pd.DataFrame({"session": sessions_arr, "y": y_c, "yhat": y_hat_cv})
    pair_blocks = [g[["y", "yhat"]].to_numpy(float) for _, g in pair_df.groupby("session", sort=True)]
    boot_r2 = np.empty(len(draws))
    boot_rmse = np.empty(len(draws))
    for i, draw in enumerate(draws):
        sample = np.concatenate([pair_blocks[idx] for idx in draw])
        yb, yhb = sample[:, 0], sample[:, 1]
        boot_r2[i] = 1.0 - np.sum((yb - yhb) ** 2) / np.sum((yb - yb.mean()) ** 2)
        boot_rmse[i] = np.sqrt(np.mean((yb - yhb) ** 2))

    cv_r2_lo, cv_r2_hi = np.percentile(boot_r2, [2.5, 97.5])
    cv_rmse_lo, cv_rmse_hi = np.percentile(boot_rmse, [2.5, 97.5])
    return {
        "cv5_r2": cv_r2,
        "cv5_r2_lo": float(cv_r2_lo),
        "cv5_r2_hi": float(cv_r2_hi),
        "cv5_rmse_mph": cv_rmse,
        "cv5_rmse_lo": float(cv_rmse_lo),
        "cv5_rmse_hi": float(cv_rmse_hi),
    }, pd.DataFrame(fold_rows)


def main():
    df, coverage_df = check_and_load()
    n_pitches = len(df)
    n_pitchers = int(df[SESSION].nunique())
    n_single = int((df.groupby(SESSION)[ID].count() == 1).sum())

    cols = [*PREDICTORS, OUTCOME]
    grouped = df.groupby(SESSION)[cols]
    centered = df[cols] - grouped.transform("mean")
    x_c = centered[PREDICTORS].to_numpy(float)
    y_c = centered[OUTCOME].to_numpy(float)

    x_sd = x_c.std(axis=0, ddof=0)
    y_sd = float(y_c.std(ddof=0))
    if (x_sd == 0).any() or y_sd == 0:
        raise ValueError("Zero within-pitcher variance in outcome or predictor")
    x_z = (x_c - x_c.mean(axis=0)) / x_sd

    # VIF & correlation matrix
    vif_df, corr_df = compute_vif(x_z)

    # Full-sample OLS + marginal/partial r + pitcher-cluster bootstrap (2000, seed 0)
    centered_arr = centered.to_numpy(float)
    point = fit_within_stats(centered_arr)

    centered_with_sess = centered.copy()
    centered_with_sess[SESSION] = df[SESSION].to_numpy()
    blocks = [
        g[cols].to_numpy(float)
        for _, g in centered_with_sess.groupby(SESSION, sort=True)
    ]
    draws = np.random.default_rng(SEED).integers(len(blocks), size=(N_BOOT, len(blocks)))
    boot = np.stack([fit_within_stats(np.concatenate([blocks[idx] for idx in draw])) for draw in draws])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    p = len(PREDICTORS)
    s_marg = slice(0, p)
    s_bstd = slice(p, 2 * p)
    s_bmph = slice(2 * p, 3 * p)
    s_part = slice(3 * p, 4 * p)
    idx_r2 = 4 * p

    in_r2 = float(point[idx_r2])
    in_r2_lo, in_r2_hi = float(lo[idx_r2]), float(hi[idx_r2])
    adj_r2 = float(1.0 - (1.0 - in_r2) * (n_pitches - 1) / (n_pitches - p - 1))
    in_rmse = float(np.sqrt((1.0 - in_r2) * np.mean((y_c - y_c.mean()) ** 2)))

    cv_stats, fold_df = pitcher_grouped_cv(df[SESSION].to_numpy(), x_c, y_c, draws)

    summary_rows = []
    for j, (name, rel_path, src_col) in enumerate(SOURCES):
        b_lo = float(lo[s_bstd][j])
        b_hi = float(hi[s_bstd][j])
        summary_rows.append({
            "predictor": name,
            "source_csv": rel_path,
            "source_col": src_col,
            "within_sd": float(x_sd[j]),
            "marginal_r": float(point[s_marg][j]),
            "marginal_r_lo": float(lo[s_marg][j]),
            "marginal_r_hi": float(hi[s_marg][j]),
            "beta_std": float(point[s_bstd][j]),
            "beta_std_lo": b_lo,
            "beta_std_hi": b_hi,
            "beta_mph_per_sd": float(point[s_bmph][j]),
            "beta_mph_lo": float(lo[s_bmph][j]),
            "beta_mph_hi": float(hi[s_bmph][j]),
            "partial_r": float(point[s_part][j]),
            "partial_r_lo": float(lo[s_part][j]),
            "partial_r_hi": float(hi[s_part][j]),
            "vif": float(vif_df.loc[j, "vif"]),
            "tolerance": float(vif_df.loc[j, "tolerance"]),
            "max_abs_other_r": float(vif_df.loc[j, "max_abs_other_r"]),
            "max_abs_other_predictor": vif_df.loc[j, "max_abs_other_predictor"],
            "survives_jointly": bool(b_lo > 0.0 or b_hi < 0.0),
        })
    summary_df = pd.DataFrame(summary_rows)

    fit_df = pd.DataFrame([{
        "n_pitches": n_pitches,
        "n_pitchers": n_pitchers,
        "n_predictors": p,
        "n_single_pitch_sessions": n_single,
        "within_speed_sd_mph": y_sd,
        "in_sample_r2": in_r2,
        "in_sample_r2_lo": in_r2_lo,
        "in_sample_r2_hi": in_r2_hi,
        "in_sample_adj_r2": adj_r2,
        "in_sample_rmse_mph": in_rmse,
        **cv_stats,
    }])

    OUT.mkdir(exist_ok=True)
    summary_df.to_csv(OUT / "model_summary.csv", index=False)
    fit_df.to_csv(OUT / "model_fit.csv", index=False)
    fold_df.to_csv(OUT / "cv_folds.csv", index=False)
    corr_df.to_csv(OUT / "within_corr_matrix.csv")
    coverage_df.to_csv(OUT / "join_coverage.csv", index=False)

    surviving = summary_df.loc[summary_df["survives_jointly"], "predictor"].tolist()
    max_vif_row = summary_df.loc[summary_df["vif"].idxmax()]
    print(f"Sample: {n_pitches} pitches, {n_pitchers} pitchers (single-pitch sessions={n_single})")
    print(
        f"Fit: in-sample R2={in_r2:.4f} [{in_r2_lo:.4f}, {in_r2_hi:.4f}], "
        f"adj R2={adj_r2:.4f}, 5-fold CV R2={cv_stats['cv5_r2']:.4f} "
        f"[{cv_stats['cv5_r2_lo']:.4f}, {cv_stats['cv5_r2_hi']:.4f}]"
    )
    print(
        f"VIF max={max_vif_row['vif']:.2f} ({max_vif_row['predictor']}); "
        f"jointly surviving (95% CI excl 0): {', '.join(surviving) if surviving else 'none'}"
    )
    for _, r in summary_df.iterrows():
        mark = "*" if r["survives_jointly"] else " "
        print(
            f"{mark} {r['predictor']:24s} marg_r={r['marginal_r']:+.3f} "
            f"[{r['marginal_r_lo']:+.3f},{r['marginal_r_hi']:+.3f}] | "
            f"beta={r['beta_std']:+.3f} [{r['beta_std_lo']:+.3f},{r['beta_std_hi']:+.3f}] "
            f"({r['beta_mph_per_sd']:+.3f} mph/SD) | VIF={r['vif']:.2f}"
        )


if __name__ == "__main__":
    main()
