"""Build HP-only pitch speed prediction models from hp_obp.csv and apply them
to Ken's full 5-test VALD ForceDecks profile (CMJ, SJ, IMTP, HT, PPU).

Validation uses 5-fold GroupKFold by athlete_uid so no athlete spans train and
validation folds. Outputs structured CSV/JSON results and a summary figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[3]
HP_DATA_PATH = ROOT / "high_performance" / "data" / "hp_obp.csv"
KEN_PROFILE_CSV = ROOT / "ken_data" / "ken_hp_profile.csv"
OUTPUT_DIR = ROOT / "baseball_pitching" / "data" / "hp_pitch_speed_prediction"
FIGURE_PATH = ROOT / "baseball_pitching" / "imgs" / "ken_hp_pitch_speed_prediction.png"

TARGET = "pitch_speed_mph"
GROUP = "athlete_uid"
LEVEL = "playing_level"
MPH_TO_KMH = 1.609344

# Ken's verified VALD ForceDecks values extracted from ken_data/*.pdf (2026-04-25)
# Standing BW across CMJ (66.4), SJ (66.3), HT (66.5), IMTP (66.7) -> mean 66.475 kg
BW_KG_MEAN = (66.4 + 66.3 + 66.5 + 66.7) / 4.0
BW_LBS_MEAN = BW_KG_MEAN * 2.20462262185
IMTP_BW_KG = 66.7
IMTP_PEAK_MAX_N = 3549.0
IMTP_NET_BW_MAX_N = 2895.0  # Peak Vertical Force (Net of BW) [N], matches hp_obp definition
RELATIVE_STRENGTH = IMTP_NET_BW_MAX_N / (IMTP_BW_KG * 9.80665)

KEN_ACTUAL_MAX_KMH = 116.0
KEN_ACTUAL_MAX_MPH = KEN_ACTUAL_MAX_KMH / MPH_TO_KMH

KEN_PROFILE: dict[str, float] = {
    # Body weight & relative strength
    "body_weight_[lbs]": BW_LBS_MEAN,
    "relative_strength": RELATIVE_STRENGTH,
    # CMJ (4 reps)
    "jump_height_(imp-mom)_[cm]_mean_cmj": 49.3,
    "peak_power_[w]_mean_cmj": 4312.0,
    "peak_power_/_bm_[w/kg]_mean_cmj": 64.9,
    "rsi-modified_[m/s]_mean_cmj": 0.74,
    "concentric_peak_force_[n]_mean_cmj": 1949.0,
    "eccentric_deceleration_impulse_(asymmetry)_[%_l,r]_mean_cmj": -10.325,
    "p1_concentric_impulse_asymmetry_[%_l,r]_mean_cmj": -7.5,
    "p2_concentric_impulse_asymmetry_[%_l,r]_mean_cmj": 1.7,
    # SJ (4 reps)
    "jump_height_(imp-mom)_[cm]_mean_sj": 46.5,
    "peak_power_[w]_mean_sj": 4431.0,
    "peak_power_/_bm_[w/kg]_mean_sj": 66.8,
    "p1_concentric_impulse_asymmetry_[%_l,r]_mean_sj": -3.275,
    "p2_concentric_impulse_asymmetry_[%_l,r]_mean_sj": 0.525,
    # IMTP (2 reps, max)
    "peak_vertical_force_[n]_max_imtp": IMTP_PEAK_MAX_N,
    "net_peak_vertical_force_[n]_max_imtp": IMTP_NET_BW_MAX_N,
    # Hop Test (2 reps, mean of best RSI)
    "best_rsi_(flight/contact_time)_mean_ht": 2.35,
    # Plyometric Push-Up (3 reps)
    "peak_takeoff_force_[n]_mean_pp": 913.0,
    "peak_eccentric_force_[n]_mean_pp": 913.0,
    "peak_takeoff_force_asymmetry_[%_l,r]_mean_pp": 3.867,
    "peak_eccentric_force_asymmetry_[%_l,r]_mean_pp": 4.0,
}

VALD_15_CORE = [
    "jump_height_(imp-mom)_[cm]_mean_cmj",
    "peak_power_[w]_mean_cmj",
    "peak_power_/_bm_[w/kg]_mean_cmj",
    "rsi-modified_[m/s]_mean_cmj",
    "concentric_peak_force_[n]_mean_cmj",
    "jump_height_(imp-mom)_[cm]_mean_sj",
    "peak_power_[w]_mean_sj",
    "peak_power_/_bm_[w/kg]_mean_sj",
    "peak_vertical_force_[n]_max_imtp",
    "net_peak_vertical_force_[n]_max_imtp",
    "best_rsi_(flight/contact_time)_mean_ht",
    "peak_takeoff_force_[n]_mean_pp",
    "peak_eccentric_force_[n]_mean_pp",
    "relative_strength",
    "body_weight_[lbs]",
]

VALD_22_FULL = VALD_15_CORE + [
    "eccentric_deceleration_impulse_(asymmetry)_[%_l,r]_mean_cmj",
    "p1_concentric_impulse_asymmetry_[%_l,r]_mean_cmj",
    "p2_concentric_impulse_asymmetry_[%_l,r]_mean_cmj",
    "p1_concentric_impulse_asymmetry_[%_l,r]_mean_sj",
    "p2_concentric_impulse_asymmetry_[%_l,r]_mean_sj",
    "peak_takeoff_force_asymmetry_[%_l,r]_mean_pp",
    "peak_eccentric_force_asymmetry_[%_l,r]_mean_pp",
]

SIX_SELECTED = [
    "peak_power_[w]_mean_cmj",
    "peak_power_[w]_mean_sj",
    "peak_vertical_force_[n]_max_imtp",
    "best_rsi_(flight/contact_time)_mean_ht",
    "peak_eccentric_force_[n]_mean_pp",
    "body_weight_[lbs]",
]

CMJ_SJ_POWER = [
    "peak_power_[w]_mean_cmj",
    "peak_power_[w]_mean_sj",
]

FEATURE_PANELS = {
    "vald_15_core": VALD_15_CORE,
    "vald_22_full": VALD_22_FULL,
    "six_selected": SIX_SELECTED,
    "cmj_sj_power": CMJ_SJ_POWER,
}

SHORT_LABELS = {
    "jump_height_(imp-mom)_[cm]_mean_cmj": "CMJ Height (cm)",
    "peak_power_[w]_mean_cmj": "CMJ Peak Power (W)",
    "peak_power_/_bm_[w/kg]_mean_cmj": "CMJ Power/BM (W/kg)",
    "rsi-modified_[m/s]_mean_cmj": "CMJ RSI-mod (m/s)",
    "concentric_peak_force_[n]_mean_cmj": "CMJ Conc Force (N)",
    "jump_height_(imp-mom)_[cm]_mean_sj": "SJ Height (cm)",
    "peak_power_[w]_mean_sj": "SJ Peak Power (W)",
    "peak_power_/_bm_[w/kg]_mean_sj": "SJ Power/BM (W/kg)",
    "peak_vertical_force_[n]_max_imtp": "IMTP Peak Force (N)",
    "net_peak_vertical_force_[n]_max_imtp": "IMTP Net Force (N)",
    "best_rsi_(flight/contact_time)_mean_ht": "Hop Test Best RSI",
    "peak_takeoff_force_[n]_mean_pp": "PPU Takeoff Force (N)",
    "peak_eccentric_force_[n]_mean_pp": "PPU Ecc Force (N)",
    "relative_strength": "Relative Strength (IMTP)",
    "body_weight_[lbs]": "Body Weight (lbs)",
}


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "mae_mph": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mph": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "median_ae_mph": float(np.median(abs_err)),
        "p80_ae_mph": float(np.quantile(abs_err, 0.80)),
        "p90_ae_mph": float(np.quantile(abs_err, 0.90)),
        "r2": float(r2_score(y_true, y_pred)),
        "resid_q10_mph": float(np.quantile(y_true - y_pred, 0.10)),
        "resid_q25_mph": float(np.quantile(y_true - y_pred, 0.25)),
        "resid_q75_mph": float(np.quantile(y_true - y_pred, 0.75)),
        "resid_q90_mph": float(np.quantile(y_true - y_pred, 0.90)),
    }


def build_models() -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 4, 60))),
            ]
        ),
        "extra_trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=600,
                        min_samples_leaf=5,
                        max_features=0.7,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=600,
                        min_samples_leaf=5,
                        max_features=0.7,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gbr": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        max_depth=4,
                        learning_rate=0.04,
                        min_samples_leaf=15,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def save_ken_profile_csv(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, val in KEN_PROFILE.items():
        s = data[col].dropna()
        # Exclude the single obvious 258.92 outlier in CMJ RSI-mod when computing percentile
        if col == "rsi-modified_[m/s]_mean_cmj":
            s_clean = s[s < 5.0]
        else:
            s_clean = s
        pct = float((s_clean <= val).mean() * 100.0)
        in_range = bool(s_clean.min() <= val <= s_clean.max())
        rows.append(
            {
                "metric": col,
                "ken_value": val,
                "hp_n": int(len(s_clean)),
                "hp_min": float(s_clean.min()),
                "hp_median": float(s_clean.median()),
                "hp_max": float(s_clean.max()),
                "ken_percentile": pct,
                "in_training_range": in_range,
            }
        )
    profile_df = pd.DataFrame(rows)
    KEN_PROFILE_CSV.parent.mkdir(parents=True, exist_ok=True)
    profile_df.to_csv(KEN_PROFILE_CSV, index=False)
    return profile_df


def find_nearest_neighbors(data: pd.DataFrame, cols: list[str], k: int = 15) -> pd.DataFrame:
    complete = data[cols + [TARGET, LEVEL, GROUP]].dropna().copy()
    # Filter the single CMJ RSI-mod 258.92 outlier so z-scores are not distorted
    if "rsi-modified_[m/s]_mean_cmj" in cols:
        complete = complete[complete["rsi-modified_[m/s]_mean_cmj"] < 5.0].copy()

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(complete[cols])
    ken_vec = pd.DataFrame([{c: KEN_PROFILE[c] for c in cols}])
    ken_scaled = scaler.transform(ken_vec)

    nn = NearestNeighbors(n_neighbors=min(k, len(complete)), metric="euclidean")
    nn.fit(x_scaled)
    dists, idxs = nn.kneighbors(ken_scaled)
    neighbors = complete.iloc[idxs[0]].copy()
    neighbors.insert(0, "euclidean_z_dist", dists[0])
    neighbors["pitch_speed_kmh"] = neighbors[TARGET] * MPH_TO_KMH
    return neighbors


def main() -> None:
    raw = pd.read_csv(HP_DATA_PATH)
    raw[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
    data = raw.loc[raw[TARGET].gt(40)].copy()

    # Clean single obvious data-entry outlier (258.92 m/s) in CMJ RSI-mod -> set to NaN
    rsi_outlier_mask = data["rsi-modified_[m/s]_mean_cmj"] > 5.0
    n_rsi_outliers = int(rsi_outlier_mask.sum())
    data.loc[rsi_outlier_mask, "rsi-modified_[m/s]_mean_cmj"] = np.nan

    profile_df = save_ken_profile_csv(data)

    y = data[TARGET].to_numpy(dtype=float)
    groups = data[GROUP].to_numpy()
    cv = GroupKFold(n_splits=5)

    results = []
    oof_store: dict[str, np.ndarray] = {}
    complete_masks: dict[str, np.ndarray] = {}

    for panel_name, cols in FEATURE_PANELS.items():
        x = data[cols]
        ken_x = pd.DataFrame([{c: KEN_PROFILE[c] for c in cols}])
        complete_mask = x.notna().all(axis=1).to_numpy()
        complete_masks[panel_name] = complete_mask

        panel_oof_preds = {}
        panel_ken_preds = {}

        for model_name, pipe in build_models().items():
            oof = cross_val_predict(pipe, x, y, groups=groups, cv=cv, n_jobs=1)
            pipe.fit(x, y)
            ken_pred_mph = float(pipe.predict(ken_x)[0])

            key = f"{panel_name}__{model_name}"
            oof_store[key] = oof
            panel_oof_preds[model_name] = oof
            panel_ken_preds[model_name] = ken_pred_mph

            all_m = metric_summary(y, oof)
            comp_m = metric_summary(y[complete_mask], oof[complete_mask])
            results.append(
                {
                    "panel": panel_name,
                    "n_features": len(cols),
                    "model": model_name,
                    "complete_n": int(complete_mask.sum()),
                    "all_mae_mph": all_m["mae_mph"],
                    "all_rmse_mph": all_m["rmse_mph"],
                    "all_r2": all_m["r2"],
                    "comp_mae_mph": comp_m["mae_mph"],
                    "comp_rmse_mph": comp_m["rmse_mph"],
                    "comp_r2": comp_m["r2"],
                    "comp_p80_ae_mph": comp_m["p80_ae_mph"],
                    "comp_p90_ae_mph": comp_m["p90_ae_mph"],
                    "ken_pred_mph": ken_pred_mph,
                    "ken_pred_kmh": ken_pred_mph * MPH_TO_KMH,
                    "ken_pi50_low_kmh": (ken_pred_mph + comp_m["resid_q25_mph"]) * MPH_TO_KMH,
                    "ken_pi50_high_kmh": (ken_pred_mph + comp_m["resid_q75_mph"]) * MPH_TO_KMH,
                    "ken_pi80_low_kmh": (ken_pred_mph + comp_m["resid_q10_mph"]) * MPH_TO_KMH,
                    "ken_pi80_high_kmh": (ken_pred_mph + comp_m["resid_q90_mph"]) * MPH_TO_KMH,
                }
            )

        # Ensemble average of Ridge + ExtraTrees + RandomForest + HistGBR
        ens_oof = np.mean(list(panel_oof_preds.values()), axis=0)
        ens_ken_mph = float(np.mean(list(panel_ken_preds.values())))
        key = f"{panel_name}__ensemble"
        oof_store[key] = ens_oof
        all_m = metric_summary(y, ens_oof)
        comp_m = metric_summary(y[complete_mask], ens_oof[complete_mask])
        results.append(
            {
                "panel": panel_name,
                "n_features": len(cols),
                "model": "ensemble",
                "complete_n": int(complete_mask.sum()),
                "all_mae_mph": all_m["mae_mph"],
                "all_rmse_mph": all_m["rmse_mph"],
                "all_r2": all_m["r2"],
                "comp_mae_mph": comp_m["mae_mph"],
                "comp_rmse_mph": comp_m["rmse_mph"],
                "comp_r2": comp_m["r2"],
                "comp_p80_ae_mph": comp_m["p80_ae_mph"],
                "comp_p90_ae_mph": comp_m["p90_ae_mph"],
                "ken_pred_mph": ens_ken_mph,
                "ken_pred_kmh": ens_ken_mph * MPH_TO_KMH,
                "ken_pi50_low_kmh": (ens_ken_mph + comp_m["resid_q25_mph"]) * MPH_TO_KMH,
                "ken_pi50_high_kmh": (ens_ken_mph + comp_m["resid_q75_mph"]) * MPH_TO_KMH,
                "ken_pi80_low_kmh": (ens_ken_mph + comp_m["resid_q10_mph"]) * MPH_TO_KMH,
                "ken_pi80_high_kmh": (ens_ken_mph + comp_m["resid_q90_mph"]) * MPH_TO_KMH,
            }
        )

    res_df = pd.DataFrame(results).sort_values(["comp_mae_mph", "all_mae_mph"]).reset_index(drop=True)
    neighbors_df = find_nearest_neighbors(data, VALD_15_CORE, k=15)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUTPUT_DIR / "ken_hp_model_predictions.csv", index=False)
    neighbors_df.to_csv(OUTPUT_DIR / "ken_hp_nearest_neighbors.csv", index=False)

    # Pick primary model: lowest complete-profile MAE among vald_15_core / vald_22_full
    primary_row = res_df.iloc[0]
    primary_key = f"{primary_row['panel']}__{primary_row['model']}"
    primary_oof = oof_store[primary_key]
    primary_comp = complete_masks[primary_row["panel"]]

    # Feature importance from ExtraTrees on vald_15_core for interpretability
    et_pipe = build_models()["extra_trees"]
    et_pipe.fit(data[VALD_15_CORE], y)
    et_imp = pd.Series(
        et_pipe.named_steps["model"].feature_importances_[: len(VALD_15_CORE)],
        index=VALD_15_CORE,
    ).sort_values(ascending=False)

    # Save summary JSON
    summary = {
        "rows_used": int(len(data)),
        "athletes_used": int(data[GROUP].nunique()),
        "rsi_outliers_cleaned": n_rsi_outliers,
        "ken_bw_kg_mean": round(BW_KG_MEAN, 3),
        "ken_bw_lbs_mean": round(BW_LBS_MEAN, 2),
        "ken_relative_strength": round(RELATIVE_STRENGTH, 3),
        "ken_actual_max_kmh": KEN_ACTUAL_MAX_KMH,
        "ken_actual_max_mph": round(KEN_ACTUAL_MAX_MPH, 2),
        "primary_model": primary_row.to_dict(),
        "nearest_15_speed_summary": {
            "n": int(len(neighbors_df)),
            "median_mph": float(neighbors_df[TARGET].median()),
            "median_kmh": float(neighbors_df["pitch_speed_kmh"].median()),
            "mean_kmh": float(neighbors_df["pitch_speed_kmh"].mean()),
            "min_kmh": float(neighbors_df["pitch_speed_kmh"].min()),
            "max_kmh": float(neighbors_df["pitch_speed_kmh"].max()),
            "level_counts": neighbors_df[LEVEL].value_counts().to_dict(),
        },
        "top5_et_features_vald15": {k: round(float(v), 4) for k, v in et_imp.head(5).items()},
    }
    (OUTPUT_DIR / "ken_hp_prediction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Build 2x2 English-labeled figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel A: Actual vs Predicted (OOF) for primary model on complete profiles
    ax = axes[0, 0]
    y_comp_kmh = y[primary_comp] * MPH_TO_KMH
    pred_comp_kmh = primary_oof[primary_comp] * MPH_TO_KMH
    ax.scatter(pred_comp_kmh, y_comp_kmh, alpha=0.35, s=26, color="#4C78A8", label=f"Complete HP profiles (n={primary_comp.sum()})")
    lo = min(pred_comp_kmh.min(), y_comp_kmh.min()) - 3
    hi = max(pred_comp_kmh.max(), y_comp_kmh.max()) + 3
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, alpha=0.7, label="Identity (y = x)")
    ken_p = primary_row["ken_pred_kmh"]
    ax.errorbar(
        ken_p,
        ken_p,
        yerr=[[ken_p - primary_row["ken_pi80_low_kmh"]], [primary_row["ken_pi80_high_kmh"] - ken_p]],
        fmt="D",
        color="#6A0DAD",
        ecolor="#6A0DAD",
        elinewidth=2,
        capsize=5,
        markersize=8,
        zorder=6,
        label=f"Ken pred: {ken_p:.1f} km/h (80% PI)",
    )
    ax.scatter(
        ken_p,
        KEN_ACTUAL_MAX_KMH,
        marker="*",
        s=240,
        color="#FFD700",
        edgecolor="black",
        zorder=7,
        label=f"Ken actual max: {KEN_ACTUAL_MAX_KMH:.0f} km/h",
    )
    ax.set_title(
        f"A. Best HP-Only Model OOF Validation ({primary_row['panel']} / {primary_row['model']})\n"
        f"Complete-profile MAE={primary_row['comp_mae_mph']:.2f} mph ({primary_row['comp_mae_mph']*MPH_TO_KMH:.1f} km/h), R²={primary_row['comp_r2']:.3f}"
    )
    ax.set_xlabel("Predicted Pitch Speed (km/h)")
    ax.set_ylabel("Actual Pitch Speed (km/h)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Model comparison for Ken's prediction
    ax = axes[0, 1]
    show_df = res_df[res_df["model"].isin(["ensemble", "extra_trees", "ridge"])].copy()
    show_df["label"] = show_df["panel"] + "\n(" + show_df["model"] + ")"
    show_df = show_df.sort_values("ken_pred_kmh")
    y_pos = np.arange(len(show_df))
    ax.barh(y_pos, show_df["ken_pred_kmh"], color="#54A24B", alpha=0.75, height=0.6)
    ax.errorbar(
        show_df["ken_pred_kmh"],
        y_pos,
        xerr=[
            show_df["ken_pred_kmh"] - show_df["ken_pi80_low_kmh"],
            show_df["ken_pi80_high_kmh"] - show_df["ken_pred_kmh"],
        ],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.4,
        capsize=3,
    )
    ax.axvline(KEN_ACTUAL_MAX_KMH, color="#D62728", linestyle="--", linewidth=1.8, label=f"Actual max ({KEN_ACTUAL_MAX_KMH:.0f} km/h)")
    for idx_i, (_, r) in enumerate(show_df.iterrows()):
        ax.text(r["ken_pi80_high_kmh"] + 0.6, idx_i, f"{r['ken_pred_kmh']:.1f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(show_df["label"], fontsize=8)
    ax.set_xlim(95, 152)
    ax.set_xlabel("Predicted Pitch Speed (km/h) with 80% Empirical PI")
    ax.set_title("B. Ken's Predicted Pitch Speed Across HP Feature Panels & Models")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Ken's 15 core HP metrics percentile in hp_obp.csv
    ax = axes[1, 0]
    core_p = profile_df[profile_df["metric"].isin(VALD_15_CORE)].copy()
    core_p["short"] = core_p["metric"].map(SHORT_LABELS)
    core_p = core_p.sort_values("ken_percentile")
    colors = ["#E45756" if p < 30 else ("#F58518" if p < 60 else "#4C78A8") for p in core_p["ken_percentile"]]
    ax.barh(core_p["short"], core_p["ken_percentile"], color=colors, alpha=0.85)
    ax.axvline(50, color="black", linestyle=":", alpha=0.6)
    for idx_i, (_, r) in enumerate(core_p.iterrows()):
        ax.text(min(r["ken_percentile"] + 1.5, 97), idx_i, f"{r['ken_percentile']:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Percentile in OBP HP Dataset (%)")
    ax.set_title("C. Ken's 15 Core HP Metrics Relative to OBP Pitchers")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Nearest 15 HP neighbors pitch speed distribution
    ax = axes[1, 1]
    lvl_colors = {"High School": "#FF6B6B", "College": "#4ECDC4", "Pro": "#45B7D1"}
    for lvl, grp in neighbors_df.groupby(LEVEL):
        ax.scatter(
            grp["euclidean_z_dist"],
            grp["pitch_speed_kmh"],
            s=75,
            alpha=0.85,
            color=lvl_colors.get(lvl, "#888888"),
            edgecolor="black",
            linewidth=0.6,
            label=f"{lvl} (n={len(grp)})",
        )
    ax.axhline(neighbors_df["pitch_speed_kmh"].median(), color="#6A0DAD", linestyle="-.", linewidth=1.6, label=f"15-NN median: {neighbors_df['pitch_speed_kmh'].median():.1f} km/h")
    ax.axhline(primary_row["ken_pred_kmh"], color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Model pred: {primary_row['ken_pred_kmh']:.1f} km/h")
    ax.axhline(KEN_ACTUAL_MAX_KMH, color="#D62728", linestyle="--", linewidth=1.8, label=f"Ken actual max: {KEN_ACTUAL_MAX_KMH:.0f} km/h")
    ax.set_xlabel("Standardized Distance to Ken (15-metric Euclidean z-dist)")
    ax.set_ylabel("Actual Pitch Speed (km/h)")
    ax.set_title("D. Actual Pitch Speed of 15 Most Similar HP Profiles")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "Full 5-Test VALD HP Pitch Speed Prediction for Ken\n"
        f"BW={BW_KG_MEAN:.1f} kg ({BW_LBS_MEAN:.1f} lbs) | CMJ={KEN_PROFILE['peak_power_[w]_mean_cmj']:.0f} W | SJ={KEN_PROFILE['peak_power_[w]_mean_sj']:.0f} W | IMTP={IMTP_PEAK_MAX_N:.0f} N (RelStr={RELATIVE_STRENGTH:.2f}) | HT RSI={KEN_PROFILE['best_rsi_(flight/contact_time)_mean_ht']:.2f} | PPU={KEN_PROFILE['peak_eccentric_force_[n]_mean_pp']:.0f} N",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Concise stdout summary
    print(f"VALIDATION: rows={len(data)}, athletes={data[GROUP].nunique()}, rsi_outliers_cleaned={n_rsi_outliers}")
    print(f"OUT_OF_RANGE_COUNT: {(~profile_df['in_training_range']).sum()}")
    print("\nTOP_MODELS:")
    cols_show = ["panel", "model", "comp_mae_mph", "comp_r2", "ken_pred_mph", "ken_pred_kmh", "ken_pi80_low_kmh", "ken_pi80_high_kmh"]
    print(res_df[cols_show].head(10).round(2).to_string(index=False))
    print("\nNEAREST_15_SUMMARY:", summary["nearest_15_speed_summary"])
    print("\nTOP_PERCENTILES:")
    print(profile_df[profile_df["metric"].isin(VALD_15_CORE)][["metric", "ken_value", "hp_median", "ken_percentile"]].sort_values("ken_percentile", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
