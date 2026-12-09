import numpy as np
import pandas as pd


from pathlib import Path

from audit_segment_velocity_frames import export_signs, torso_angle_frame
from check_torso_velo_x_flexion import FULL_SIG_DIR, POI_PATH, xyz_cols

OUT = Path(__file__).with_name("shoulder_linear_from_torso_velo_labfix_outputs")
KEY = ["session_pitch", "time"]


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
    target = "shoulder_linear_velocity"
    lin = pd.read_csv(FULL_SIG_DIR / "linear_kinematics.csv", usecols=KEY + [target, "fp_poi_time", "BR_time"])
    velos = pd.read_csv(FULL_SIG_DIR / "joint_velos.csv", usecols=KEY + xyz_cols("torso_velo"))
    angles = pd.read_csv(FULL_SIG_DIR / "joint_angles.csv", usecols=KEY + xyz_cols("torso_angle"))
    points = ("shoulder_jc", "thorax_prox", "thorax_dist")
    landmarks = pd.read_csv(FULL_SIG_DIR / "landmarks.csv", usecols=KEY + xyz_cols(*points))
    poi = pd.read_csv(POI_PATH, usecols=["session_pitch", "session", "p_throws"])
    df = lin.merge(velos, on=KEY, validate="one_to_one")
    assert len(df) == len(lin) == len(velos)
    original = ["torso_velo_z", "torso_velo_x"]
    win = df[df.time.between(df.fp_poi_time, df.BR_time)].dropna(subset=[target, *original])
    peak = win.loc[win.groupby("session_pitch")[target].idxmax()].sort_values("session_pitch")
    peak = (peak.merge(angles, on=KEY, validate="one_to_one")
            .merge(landmarks, on=KEY, validate="one_to_one")
            .merge(poi, on="session_pitch", validate="one_to_one"))
    assert len(peak) == len(poi)
    lab_cols = xyz_cols("torso_lab")
    for hand, g in peak.groupby("p_throws"):
        basis = torso_angle_frame(g[xyz_cols("torso_angle")].to_numpy(), hand)
        local = np.radians(g[xyz_cols("torso_velo")].to_numpy()) * export_signs("torso", hand)
        peak.loc[g.index, lab_cols] = np.einsum("nij,nj->ni", basis, local)
    sh, prox, dist = (peak[xyz_cols(p)].to_numpy() for p in points)
    peak["rigid_forward"] = np.cross(peak[lab_cols].to_numpy(), sh - (prox + dist) / 2)[:, 0]
    models = {"original_local_z_x": original, "lab_z_x": ["torso_lab_z", "torso_lab_x"],
              "rigid_forward": ["rigid_forward"]}
    columns = [target, *original, *lab_cols, "rigid_forward"]
    assert np.isfinite(peak[columns]).all().all()
    groups = peak.groupby("session")[columns]
    samples = {"all": peak, "between": groups.mean(), "within": peak[columns] - groups.transform("mean")}
    indices = list(peak.groupby("session").indices.values())
    rng = np.random.default_rng(0)
    draws = rng.integers(len(indices), size=(2000, len(indices)))
    pitch_draws = [np.concatenate([indices[i] for i in draw]) for draw in draws]
    rows = []
    for level, sample in samples.items():
        for name, predictors in models.items():
            y = sample[target].to_numpy()
            x = sample[predictors].to_numpy()
            _, r2, adj = fit_ols(y, x)
            boot = [fit_ols(y[idx], x[idx])[1] for idx in (draws if level == "between" else pitch_draws)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append((level, name, len(sample), r2, adj, lo, hi))
    results = pd.DataFrame(rows, columns=["level", "model", "n", "r2", "adj_r2", "ci_low", "ci_high"])
    OUT.mkdir(exist_ok=True)
    results.to_csv(OUT / "summary.csv", index=False)
    peak[[*KEY, "session", "p_throws", *columns]].to_csv(OUT / "per_pitch.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
