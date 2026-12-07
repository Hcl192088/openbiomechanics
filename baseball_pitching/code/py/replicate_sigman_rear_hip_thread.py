"""Replicate Sigman's rear-hip thread (X, 2025-08-29) on OBP data.

Source rankings: Driveline internal database, n = 8,308 pitches, pitch-level
Pearson r. Here: OBP, pitch-level Pearson r with participant-cluster bootstrap
CI, plus athlete-level r (participant means).

Conventions (project data dictionary, interactive_regression.py):
  rear_hip_angle_x  Extension (+) / Flexion (-)
  rear_hip_angle_y  Abduction (+) / Adduction (-)
  rear_hip_angle_z  External (+) / Internal (-) rotation
Events: FP = fp_poi_time, BR = BR_time, PKH = pkh_time; nearest 360 Hz frame.
"Load" (Sigman's PRHF) = frame of peak rear hip flexion (min rear_hip_angle_x)
inside PKH -> FP. This is a reconstruction: the source does not define it.
Combined "Hip X+Y" etc. are not defined in the source; here they are sums of
z-scores of the source-style maxima (max abs X, max Y, max Z), sign-aligned to
the outcome. Treat as exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "sigman_rear_hip_thread_outputs"
RNG_SEED = 20261207
N_BOOT = 2_000


def participant_id(session_pitch: pd.Series) -> pd.Series:
    return session_pitch.astype(str).str.split("_", n=1).str[0]


def boot_ci(frame: pd.DataFrame, x: str, y: str) -> tuple[float, float]:
    rng = np.random.default_rng(RNG_SEED)
    groups = [(g[x].to_numpy(), g[y].to_numpy()) for _, g in frame.groupby("participant")]
    est = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(groups), size=len(groups))
        est[i] = np.corrcoef(
            np.concatenate([groups[j][0] for j in idx]),
            np.concatenate([groups[j][1] for j in idx]),
        )[0, 1]
    return tuple(np.quantile(est, [0.025, 0.975]))


def per_pitch_features(angles: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for sp, g in angles.groupby("session_pitch"):
        t = g["time"].to_numpy()
        x, y, z = (g[f"rear_hip_angle_{a}"].to_numpy() for a in "xyz")
        ev = g.iloc[0]
        fp_i = int(np.argmin(np.abs(t - ev["fp_poi_time"])))
        br_i = int(np.argmin(np.abs(t - ev["BR_time"])))
        pkh_i = int(np.argmin(np.abs(t - ev["pkh_time"])))
        r = {
            # whole-signal maxima (same convention as the pelvis replication)
            "max_abs_rear_hip_angle_x": np.nanmax(np.abs(x)),
            "max_rear_hip_angle_x": np.nanmax(x),
            "max_rear_hip_angle_y": np.nanmax(y),
            "max_rear_hip_angle_z": np.nanmax(z),
            "min_rear_hip_angle_z": np.nanmin(z),
            # pre-FP window (thread says the back leg's job ends at FP)
            "peak_flexion_pkh_fp": -np.nanmin(x[pkh_i:fp_i + 1]),
            "peak_abduction_pkh_fp": np.nanmax(y[pkh_i:fp_i + 1]),
            "peak_internal_rot_pkh_fp": -np.nanmin(z[pkh_i:fp_i + 1]),
            "rear_hip_angle_x_fp": x[fp_i],
            "rear_hip_angle_x_fp_to_br": x[br_i] - x[fp_i],
        }
        load_i = pkh_i + int(np.nanargmin(x[pkh_i:fp_i + 1]))
        r["rear_hip_angle_z_load"] = z[load_i]
        rows[sp] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    angles = pd.read_csv(
        DATA / "full_sig" / "joint_angles.csv",
        usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time",
                 "rear_hip_angle_x", "rear_hip_angle_y", "rear_hip_angle_z"],
    ).dropna(subset=["pkh_time", "fp_poi_time", "BR_time"])
    poi = pd.read_csv(
        DATA / "poi" / "poi_metrics.csv",
        usecols=["session_pitch", "pitch_speed_mph", "max_cog_velo_x",
                 "max_pelvis_rotational_velo", "max_torso_rotational_velo",
                 "stride_length"],
    ).set_index("session_pitch")
    df = poi.join(per_pitch_features(angles), how="inner").reset_index(names="session_pitch")
    df["participant"] = participant_id(df["session_pitch"])

    # Sign check of conventions, printed once.
    print(f"pitches={len(df)} participants={df['participant'].nunique()}")
    print("median max_abs_x / max_y / min_z / max_z:",
          df[["max_abs_rear_hip_angle_x", "max_rear_hip_angle_y",
              "min_rear_hip_angle_z", "max_rear_hip_angle_z"]].median().round(1).tolist())

    z = lambda c: (df[c] - df[c].mean()) / df[c].std()
    combos = {"X": "max_abs_rear_hip_angle_x", "Y": "max_rear_hip_angle_y",
              "Z": "max_rear_hip_angle_z"}

    # (outcome, label, column, source r)
    tests = [
        ("pitch_speed_mph", "Max Rear Hip Angle Z", "max_rear_hip_angle_z", 0.177),
        ("pitch_speed_mph", "Min Rear Hip Angle Z (max IR, signed)", "min_rear_hip_angle_z", np.nan),
        ("pitch_speed_mph", "Peak IR PKH-FP (+=more IR)", "peak_internal_rot_pkh_fp", np.nan),
        ("pitch_speed_mph", "Max COG Velocity X", "max_cog_velo_x", 0.273),
        ("max_cog_velo_x", "Stride Length", "stride_length", 0.520),
        ("max_cog_velo_x", "Max Rear Hip Angle Y", "max_rear_hip_angle_y", 0.362),
        ("max_cog_velo_x", "Peak Abduction PKH-FP", "peak_abduction_pkh_fp", np.nan),
        ("max_cog_velo_x", "Rear Hip Angle X FP-BR", "rear_hip_angle_x_fp_to_br", 0.268),
        ("max_cog_velo_x", "Rear Hip Angle X FP", "rear_hip_angle_x_fp", 0.249),
        ("max_cog_velo_x", "Max abs Rear Hip Angle X", "max_abs_rear_hip_angle_x", 0.231),
        ("max_cog_velo_x", "Peak Flexion PKH-FP", "peak_flexion_pkh_fp", np.nan),
        ("max_cog_velo_x", "Rear Hip Angle Z Load (recon.)", "rear_hip_angle_z_load", -0.204),
        ("max_cog_velo_x", "Max Rear Hip Angle Z", "max_rear_hip_angle_z", 0.204),
        ("max_torso_rotational_velo", "Max Pelvis Rotational Velocity", "max_pelvis_rotational_velo", 0.372),
    ]
    for keys, src in [("XY", 0.369), ("YZ", 0.364), ("XZ", 0.272), ("XYZ", 0.374)]:
        col = f"hip_{keys}_z"
        df[col] = sum(np.sign(df[combos[k]].corr(df["max_cog_velo_x"])) * z(combos[k]) for k in keys)
        tests.append(("max_cog_velo_x", f"Hip {'+'.join(keys)} (z-sum, guess)", col, src))

    out = []
    for outcome, label, col, src in tests:
        d = df[[col, outcome, "participant"]].dropna()
        r = d[col].corr(d[outcome])
        lo, hi = boot_ci(d, col, outcome)
        m = d.groupby("participant")[[col, outcome]].mean()
        out.append(dict(outcome=outcome, predictor=label, column=col, n=len(d),
                        r_pitch=r, ci_lo=lo, ci_hi=hi,
                        r_athlete=m[col].corr(m[outcome]), n_athlete=len(m),
                        source_r=src))
    # Confound check: is the abduction-COG link more than stride length?
    def resid(a, b):
        d = df[[a, b]].dropna()
        return d[a] - np.polyval(np.polyfit(d[b], d[a], 1), d[b])
    for col in ["max_rear_hip_angle_y", "rear_hip_angle_x_fp"]:
        pr = resid(col, "stride_length").corr(resid("max_cog_velo_x", "stride_length"))
        print(f"partial r({col}, max_cog_velo_x | stride_length) = {pr:+.3f}")
        out.append(dict(outcome="max_cog_velo_x", predictor=f"{col} | stride_length (partial)",
                        column=col, n=len(df), r_pitch=pr, source_r=np.nan))
    print(f"r(max_rear_hip_angle_y, stride_length) = "
          f"{df['max_rear_hip_angle_y'].corr(df['stride_length']):+.3f}")
    res = pd.DataFrame(out)
    res.to_csv(OUT / "sigman_rear_hip_replication.csv", index=False)
    for row in res.itertuples():
        print(f"{row.outcome[:10]:10s} {row.predictor[:38]:38s} r={row.r_pitch:+.3f} "
              f"[{row.ci_lo:+.2f},{row.ci_hi:+.2f}] ath={row.r_athlete:+.3f} src={row.source_r:+.3f}")


if __name__ == "__main__":
    main()
