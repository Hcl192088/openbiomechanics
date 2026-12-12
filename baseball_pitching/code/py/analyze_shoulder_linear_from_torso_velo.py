import numpy as np
import pandas as pd


LIN_PATH = "baseball_pitching/data/full_sig/linear_kinematics.csv"
VELO_PATH = "baseball_pitching/data/full_sig/joint_velos.csv"


def fit_ols(y, predictors):
    x = np.column_stack([np.ones(len(predictors)), predictors])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    pred = x @ beta
    resid = y - pred
    sst = ((y - y.mean()) ** 2).sum()
    sse = (resid**2).sum()
    r2 = 1 - sse / sst
    n = len(y)
    p = predictors.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return beta, r2, adj_r2


def main():
    lin = pd.read_csv(LIN_PATH)
    velos = pd.read_csv(VELO_PATH)

    df = lin[
        [
            "session_pitch",
            "time",
            "shoulder_linear_velocity",
            "fp_poi_time",
            "BR_time",
        ]
    ].merge(
        velos[["session_pitch", "time", "torso_velo_z", "torso_velo_x"]],
        on=["session_pitch", "time"],
        how="inner",
    )

    window = df[
        (df["time"] >= df["fp_poi_time"])
        & (df["time"] <= df["BR_time"])
    ].dropna(
        subset=["shoulder_linear_velocity", "torso_velo_z", "torso_velo_x"]
    )
    peak_idx = window.groupby("session_pitch")["shoulder_linear_velocity"].idxmax()
    peak = window.loc[peak_idx].copy().sort_values("session_pitch")

    y = peak["shoulder_linear_velocity"].to_numpy()
    predictors = peak[["torso_velo_z", "torso_velo_x"]].to_numpy()
    beta, r2, adj_r2 = fit_ols(y, predictors)

    print("MODEL: peak shoulder_linear_velocity during fp_poi_time-BR")
    print("FORMULA: shoulder_linear_velocity ~ torso_velo_z + torso_velo_x")
    print(f"n={len(peak)}")
    print(f"R2={r2:.4f}")
    print(f"Adj_R2={adj_r2:.4f}")
    print(f"coef_const={beta[0]:.6f}")
    print(f"coef_torso_velo_z={beta[1]:.6f}")
    print(f"coef_torso_velo_x={beta[2]:.6f}")
    print(
        "corr_shoulder_torso_z="
        f"{peak['shoulder_linear_velocity'].corr(peak['torso_velo_z']):.4f}"
    )
    print(
        "corr_shoulder_torso_x="
        f"{peak['shoulder_linear_velocity'].corr(peak['torso_velo_x']):.4f}"
    )
    print(
        "corr_torso_z_torso_x="
        f"{peak['torso_velo_z'].corr(peak['torso_velo_x']):.4f}"
    )


if __name__ == "__main__":
    main()
