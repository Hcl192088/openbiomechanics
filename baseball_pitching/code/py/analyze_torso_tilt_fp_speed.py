"""Torso tilt at foot plant (fp_poi_time) vs pitch speed.

Angles: POI torso_anterior_tilt_fp (= torso_angle_x at fp_poi_time) and torso_lateral_tilt_fp
(= torso_angle_y at fp_poi_time); fp_poi_time was reconstructed from these exact POI values.
Also checks the same angles at MER and BR from the full signal for comparison.

Stats per metric: between-athlete r on athlete means (bootstrap CI over athletes), partial r controlling
body mass + height, within-athlete r on athlete-centered values, quadratic term p (athlete means),
and partial r of each tilt controlling the other one at the same event.
Outputs: torso_tilt_fp_speed_outputs/summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "torso_tilt_fp_speed_outputs"
OUT.mkdir(exist_ok=True)
NB = 2000
key = ["session_pitch", "time"]


def resid(v, B):
    return v - B @ np.linalg.lstsq(B, v, rcond=None)[0]


def main():
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv",
                      usecols=["session_pitch", "torso_anterior_tilt_fp", "torso_lateral_tilt_fp"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session", "session_pitch", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=key + ["torso_angle_x", "torso_angle_y", "fp_poi_time", "MER_time", "BR_time"])
    rows = []
    for sp, g in J.groupby("session_pitch"):
        ev = g[["fp_poi_time", "MER_time", "BR_time"]].iloc[0]
        if ev.isna().any():
            continue
        t = g["time"].to_numpy()
        r = {"session_pitch": sp}
        for name, te in zip(["fp_sig", "mer", "br"], ev):
            r[f"ant_{name}"] = np.interp(te, t, g["torso_angle_x"].to_numpy())
            r[f"lat_{name}"] = np.interp(te, t, g["torso_angle_y"].to_numpy())
        rows.append(r)
    df = (poi.merge(meta, on="session_pitch", validate="one_to_one")
          .merge(pd.DataFrame(rows), on="session_pitch", validate="one_to_one")
          .rename(columns={"torso_anterior_tilt_fp": "ant_fp", "torso_lateral_tilt_fp": "lat_fp"}))
    # consistency: POI FP value must equal full-signal angle at fp_poi_time
    for a in ["ant", "lat"]:
        d = (df[f"{a}_fp"] - df[f"{a}_fp_sig"]).abs().max()
        if d > 0.05:
            raise ValueError(f"{a}: POI FP vs full-signal at fp_poi_time differ by {d:.3f} deg")
    df.to_csv(OUT / "per_pitch.csv", index=False)

    A = df.drop(columns="session_pitch").groupby("session").mean()
    W = df.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    y = A["pitch_speed_mph"].to_numpy()
    B = np.column_stack([np.ones(len(A)), A["session_mass_kg"], A["session_height_m"]])
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    res = []
    for ev in ["fp", "mer", "br"]:
        for a, other in [("ant", "lat"), ("lat", "ant")]:
            v = A[f"{a}_{ev}"].to_numpy()
            o = A[f"{other}_{ev}"].to_numpy()
            bs = np.array([np.corrcoef(v[i], y[i])[0, 1] for i in idx])
            Bo = np.column_stack([B, o])
            ry, rv = resid(y, B), resid(v, B)
            rbo = [np.corrcoef(resid(v[i], Bo[i]), resid(y[i], Bo[i]))[0, 1] for i in idx]
            q = sm.OLS(y, np.column_stack([B, v - v.mean(), (v - v.mean()) ** 2])).fit()
            res.append({"event": ev, "angle": a, "athletes": len(A), "pitches": len(df),
                        "mean_deg": v.mean(), "between_sd_deg": v.std(ddof=1),
                        "r_between": np.corrcoef(v, y)[0, 1],
                        "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                        "r_partial_body": np.corrcoef(rv, ry)[0, 1],
                        "mph_per_10deg_body_adj": 10 * np.linalg.lstsq(np.column_stack([B, v]), y, rcond=None)[0][-1],
                        "r_partial_body_other": np.corrcoef(resid(v, Bo), resid(y, Bo))[0, 1],
                        "lo_partial_other": np.percentile(rbo, 2.5), "hi_partial_other": np.percentile(rbo, 97.5),
                        "quad_p": q.pvalues[-1],
                        "r_within": np.corrcoef(W[f"{a}_{ev}"], W["pitch_speed_mph"])[0, 1],
                        "r_ant_lat_between": np.corrcoef(A[f"ant_{ev}"], A[f"lat_{ev}"])[0, 1]})
    # FP lateral tilt vs FP upper-thorax forward offset (from analyze_trunk_over_pelvis_speed.py output)
    off = pd.read_csv(OUT.parent / "trunk_over_pelvis_speed_outputs/per_pitch.csv",
                      usecols=["session_pitch", "forward_fp_cm"])
    F = (df.merge(off, on="session_pitch", validate="one_to_one").drop(columns="session_pitch")
         .groupby("session").mean().loc[A.index])
    f, lat = F["forward_fp_cm"].to_numpy(), A["lat_fp"].to_numpy()
    res.append({"event": "fp", "angle": "lat_vs_forward_offset",
                "r_between": np.corrcoef(lat, f)[0, 1],
                "r_partial_body_other": np.corrcoef(resid(lat, np.column_stack([B, f])),
                                                    resid(y, np.column_stack([B, f])))[0, 1],
                "r_offset_partial_body_lat": np.corrcoef(resid(f, np.column_stack([B, lat])),
                                                         resid(y, np.column_stack([B, lat])))[0, 1]})
    print(f"fp lat~fwd offset r {res[-1]['r_between']:+.2f} | lat|offset {res[-1]['r_partial_body_other']:+.2f} "
          f"offset|lat {res[-1]['r_offset_partial_body_lat']:+.2f}")
    out = pd.DataFrame(res)
    out.to_csv(OUT / "summary.csv", index=False)
    for _, r in out[out["angle"].isin(["ant", "lat"])].iterrows():
        print(f"{r.event:3s} {r.angle}: mean {r.mean_deg:6.1f} sd {r.between_sd_deg:4.1f} | "
              f"r {r.r_between:+.2f} ({r.lo:+.2f},{r.hi:+.2f}) body {r.r_partial_body:+.2f} "
              f"+other {r.r_partial_body_other:+.2f} ({r.lo_partial_other:+.2f},{r.hi_partial_other:+.2f}) "
              f"quad p {r.quad_p:.2f} within {r.r_within:+.2f} | ant~lat r {r.r_ant_lat_between:+.2f}")


if __name__ == "__main__":
    main()
