"""Centre-of-mass (COM) direction during the stride (PKH -> fp_poi_time) vs the qualitative `hip_extension`
label and pitch speed.

The horizontal COM velocity direction at FP was already tested in analyze_hip_extension_direction.py
(com_vel_dir_fp). This script adds the sagittal direction (forward vs down / up) and path metrics.

COM = landmarks.csv centerofmass_{x,y,z} (m, 360 Hz, lab +x toward home, +z up; not mirrored).
Velocity = np.gradient. Check: max COM vx in PKH -> FP vs POI max_cog_velo_x (must agree).
Metrics (window PKH -> FP, FP = fp_poi_time; angles in deg, + = upward, 0 = straight toward home):
  elev_fp        : COM velocity elevation atan2(vz, vx) at FP
  elev_disp      : COM displacement elevation PKH -> FP, atan2(dz, dx)
  drop_cm        : COM height at PKH minus minimum height in PKH -> FP (sinking depth)
  t_min_z_ms     : time of minimum COM height relative to FP
  elev_peak_vx   : velocity elevation at the time of peak forward velocity
  t_peak_vx_ms   : time of peak forward COM velocity relative to FP
  vx_fp, peak_vx : forward COM velocity at FP / peak (m/s)
  lat_disp_dir   : horizontal displacement direction PKH -> FP, atan2(arm side, forward); arm side + (-y RHP)
Label: AUC = P(good > bad), Mann-Whitney p. Speed: athlete-mean r (bootstrap CI), partial for mass + height,
within-athlete r. Also athlete-mean r with head_forward_cm at FP (analyze_head_trunk_stack_fp.py output).
Outputs: com_direction_hip_extension_outputs/{per_pitch.csv, summary.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
LAB = HERE.parents[2] / "experiments/qualitative_mechanics/labels.csv"
OUT = HERE / "com_direction_hip_extension_outputs"
NB = 2000
METRICS = ["elev_fp", "elev_disp", "drop_cm", "t_min_z_ms", "elev_peak_vx", "t_peak_vx_ms", "vx_fp", "peak_vx",
           "lat_disp_dir"]


def main():
    OUT.mkdir(exist_ok=True)
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time"]
                    + [f"centerofmass_{a}" for a in "xyz"])
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "p_throws", "max_cog_velo_x"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session", "session_pitch", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    info = poi.merge(meta, on="session_pitch", validate="one_to_one").set_index("session_pitch")
    rows, skipped = [], []
    for sp, g in L.groupby("session_pitch"):
        pkh, fp = g[["pkh_time", "fp_poi_time"]].iloc[0]
        if sp not in info.index or np.isnan([pkh, fp]).any():
            skipped.append((sp, "missing pkh / fp_poi_time / metadata"))
            continue
        t = g["time"].to_numpy()
        P = g[[f"centerofmass_{a}" for a in "xyz"]].to_numpy()
        if np.isnan(P).any():
            skipped.append((sp, "nan COM"))
            continue
        V = np.gradient(P, t, axis=0)
        w = (t >= pkh) & (t <= fp)
        tw, Pw, Vw = t[w], P[w], V[w]
        at = lambda arr, a: np.interp(fp, t, arr[:, a])
        ip = np.argmax(Vw[:, 0])
        iz = np.argmin(Pw[:, 2])
        d = np.array([at(P, a) - np.interp(pkh, t, P[:, a]) for a in range(3)])
        side = -1 if info.at[sp, "p_throws"] == "R" else 1
        rows.append({"session_pitch": sp, "session": info.at[sp, "session"],
                     "elev_fp": np.degrees(np.arctan2(at(V, 2), at(V, 0))),
                     "elev_disp": np.degrees(np.arctan2(d[2], d[0])),
                     "drop_cm": 100 * (np.interp(pkh, t, P[:, 2]) - Pw[iz, 2]),
                     "t_min_z_ms": 1e3 * (tw[iz] - fp),
                     "elev_peak_vx": np.degrees(np.arctan2(Vw[ip, 2], Vw[ip, 0])),
                     "t_peak_vx_ms": 1e3 * (tw[ip] - fp),
                     "vx_fp": at(V, 0), "peak_vx": Vw[ip, 0],
                     "lat_disp_dir": np.degrees(np.arctan2(side * d[1], d[0])),
                     "poi_max_cog_velo_x": info.at[sp, "max_cog_velo_x"]})
    df = pd.DataFrame(rows).merge(info[["pitch_speed_mph", "session_mass_kg", "session_height_m"]],
                                  left_on="session_pitch", right_index=True)
    ok = df["poi_max_cog_velo_x"].notna()
    r_chk = np.corrcoef(df.loc[ok, "peak_vx"], df.loc[ok, "poi_max_cog_velo_x"])[0, 1]
    diff = (df.loc[ok, "peak_vx"] - df.loc[ok, "poi_max_cog_velo_x"]).median()
    print(f"pitches {len(df)} skipped {len(skipped)} | peak vx vs POI max_cog_velo_x r {r_chk:.3f}, "
          f"median diff {diff:+.3f} m/s")
    if r_chk < 0.9 or abs(diff) > 0.1:
        raise ValueError("COM velocity does not reproduce POI max_cog_velo_x")
    head = pd.read_csv(HERE / "head_trunk_stack_fp_outputs/per_pitch.csv", usecols=["session_pitch", "head_forward_cm"])
    df = df.merge(head, on="session_pitch", how="left")
    df.to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(skipped, columns=["session_pitch", "reason"]).to_csv(OUT / "skipped.csv", index=False)

    lab = pd.read_csv(LAB, usecols=["session_pitch", "hip_extension", "skipped"])
    lab = lab[(lab["skipped"].astype(str) != "True") & lab["hip_extension"].isin(["good", "bad"])]
    lab = lab.merge(df, on="session_pitch", validate="one_to_one")
    A = df.drop(columns="session_pitch").groupby("session").mean()
    W = df.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    y = A["pitch_speed_mph"].to_numpy()
    B = np.column_stack([np.ones(len(A)), A["session_mass_kg"], A["session_height_m"]])
    rs = lambda v: v - B @ np.linalg.lstsq(B, v, rcond=None)[0]
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    hm = A["head_forward_cm"].notna().to_numpy()
    res = []
    for c in METRICS:
        gd, bd = lab.loc[lab.hip_extension == "good", c], lab.loc[lab.hip_extension == "bad", c]
        u = stats.mannwhitneyu(gd, bd)
        v = A[c].to_numpy()
        bs = [np.corrcoef(v[i], y[i])[0, 1] for i in idx]
        res.append({"metric": c, "n_good": len(gd), "n_bad": len(bd), "good_mean": gd.mean(), "bad_mean": bd.mean(),
                    "auc_good_higher": u.statistic / (len(gd) * len(bd)), "p_label": u.pvalue,
                    "mean": v.mean(), "between_sd": v.std(ddof=1), "r_speed": np.corrcoef(v, y)[0, 1],
                    "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                    "r_partial_body": np.corrcoef(rs(v), rs(y))[0, 1],
                    "r_within": np.corrcoef(W[c], W["pitch_speed_mph"])[0, 1],
                    "r_head_forward_between": np.corrcoef(v[hm], A["head_forward_cm"].to_numpy()[hm])[0, 1]})
    out = pd.DataFrame(res)
    out.to_csv(OUT / "summary.csv", index=False)

    # is the sagittal-direction signal just forward speed or head position? athlete means, partial r
    part = []
    for c in ["elev_fp", "elev_peak_vx"]:
        for ctrl in [["peak_vx"], ["head_forward_cm"], ["peak_vx", "head_forward_cm"]]:
            Am = A[hm]
            X = np.column_stack([B[hm]] + [Am[k].to_numpy() for k in ctrl])
            rr = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
            v, yy = Am[c].to_numpy(), Am["pitch_speed_mph"].to_numpy()
            bs = []
            for i in np.random.default_rng(1).integers(0, len(Am), (NB, len(Am))):
                Xi = X[i]
                e = lambda q: q - Xi @ np.linalg.lstsq(Xi, q, rcond=None)[0]
                bs.append(np.corrcoef(e(v[i]), e(yy[i]))[0, 1])
            part.append({"metric": c, "controls": "body+" + "+".join(ctrl),
                         "r_partial": np.corrcoef(rr(v), rr(yy))[0, 1],
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
            print(f"{c:13s} | body+{'+'.join(ctrl):24s} partial r {part[-1]['r_partial']:+.2f} "
                  f"({part[-1]['lo']:+.2f},{part[-1]['hi']:+.2f})")
    pd.DataFrame(part).to_csv(OUT / "partial.csv", index=False)
    for _, r in out.iterrows():
        print(f"{r.metric:13s} good {r.good_mean:7.1f} bad {r.bad_mean:7.1f} AUC {r.auc_good_higher:.2f} "
              f"p {r.p_label:.2f} | mean {r['mean']:7.1f} sd {r.between_sd:5.1f} r {r.r_speed:+.2f} "
              f"({r.lo:+.2f},{r.hi:+.2f}) body {r.r_partial_body:+.2f} within {r.r_within:+.2f} "
              f"| head r {r.r_head_forward_between:+.2f}")


if __name__ == "__main__":
    main()
