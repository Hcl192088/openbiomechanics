from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[2]


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def r2_summary(df, predictor, target):
    clean = df[[predictor, target]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 20:
        raise ValueError(f"Not enough rows for {predictor} -> {target}: n={len(clean)}")

    x = clean[[predictor]].to_numpy(float)
    y = clean[target].to_numpy(float)
    model = LinearRegression().fit(x, y)
    r, p = stats.pearsonr(clean[predictor], clean[target])
    return {
        "predictor": predictor,
        "target": target,
        "n": len(clean),
        "r": r,
        "p": p,
        "r2": model.score(x, y),
        "coef": model.coef_[0],
        "intercept": model.intercept_,
    }


def calculate_current_fp_br_metrics():
    poi = pd.read_csv(ROOT / "data" / "poi" / "poi_metrics.csv")
    meta = pd.read_csv(ROOT / "data" / "metadata.csv")
    velos = pd.read_csv(
        ROOT / "data" / "full_sig" / "joint_velos.csv",
        usecols=["session_pitch", "time", "torso_velo_z", "fp_poi_time", "BR_time"],
    )

    require_columns(poi, ["session_pitch", "shoulder_transfer_fp_br"], "poi")
    require_columns(meta, ["session_pitch", "session_mass_kg"], "metadata")
    require_columns(
        velos,
        ["session_pitch", "time", "torso_velo_z", "fp_poi_time", "BR_time"],
        "joint_velos",
    )

    base = poi[["session_pitch", "shoulder_transfer_fp_br"]].merge(
        meta[["session_pitch", "session_mass_kg"]],
        on="session_pitch",
        how="inner",
        validate="one_to_one",
    )
    base["shoulder_transfer_per_kg"] = (
        base["shoulder_transfer_fp_br"].abs() / base["session_mass_kg"]
    )

    rows = []
    for session_pitch, group in velos.groupby("session_pitch", sort=False):
        group = group.sort_values("time").dropna(subset=["torso_velo_z"])
        if group.empty:
            continue

        fp_values = group["fp_poi_time"].dropna().unique()
        br_values = group["BR_time"].dropna().unique()
        if len(fp_values) != 1 or len(br_values) != 1:
            raise ValueError(f"{session_pitch} has ambiguous FP/BR event times")

        fp_time = float(fp_values[0])
        br_time = float(br_values[0])
        if br_time <= fp_time:
            raise ValueError(f"{session_pitch} has BR_time <= fp_poi_time")

        window = group[(group["time"] >= fp_time) & (group["time"] <= br_time)].copy()
        if len(window) < 5:
            continue

        acceleration = window["torso_velo_z"].diff() / window["time"].diff()
        peak_abs_idx = window["torso_velo_z"].abs().idxmax()
        br_idx = (window["time"] - br_time).abs().idxmin()
        post_peak = window.loc[peak_abs_idx:].copy()

        rows.append(
            {
                "session_pitch": session_pitch,
                "max_abs_torso_velo_z_fp_br": window["torso_velo_z"].abs().max(),
                "max_pos_torso_accel_z_fp_br": acceleration.max(),
                "max_abs_torso_accel_z_fp_br": acceleration.abs().max(),
                "max_decel_abs_accel_z_fp_br": (-acceleration).clip(lower=0).max(),
                "peak_abs_to_br_drop_abs_velo_z": abs(
                    window.loc[peak_abs_idx, "torso_velo_z"]
                )
                - abs(window.loc[br_idx, "torso_velo_z"]),
                "post_peak_abs_velo_drop_z": abs(
                    window.loc[peak_abs_idx, "torso_velo_z"]
                )
                - post_peak["torso_velo_z"].abs().min(),
            }
        )

    features = pd.DataFrame(rows)
    if features.empty:
        raise ValueError("No FP-BR torso velocity features were calculated")

    return base.merge(features, on="session_pitch", how="inner", validate="one_to_one")


def main():
    df = calculate_current_fp_br_metrics()
    target = "shoulder_transfer_per_kg"
    predictors = [
        "max_abs_torso_velo_z_fp_br",
        "max_pos_torso_accel_z_fp_br",
        "max_abs_torso_accel_z_fp_br",
        "max_decel_abs_accel_z_fp_br",
        "peak_abs_to_br_drop_abs_velo_z",
        "post_peak_abs_velo_drop_z",
    ]

    print("Current project definition")
    print("Target: abs(shoulder_transfer_fp_br) / session_mass_kg")
    print("Window: fp_poi_time -> BR_time")
    print(f"N merged: {len(df)}")
    print()

    summaries = [r2_summary(df, predictor, target) for predictor in predictors]
    for row in sorted(summaries, key=lambda item: item["r2"], reverse=True):
        print(
            f"{row['predictor']:35s} "
            f"n={row['n']:3d} r={row['r']: .4f} "
            f"R2={row['r2']:.4f} p={row['p']:.3e}"
        )


if __name__ == "__main__":
    main()
