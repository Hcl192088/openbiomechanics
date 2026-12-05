"""Does "starting pelvis rotation earlier" (Driveline's explanation) account for why pitchers with larger
hip-shoulder separation throw harder, given that peak pelvis rotation velocity is unrelated to speed?

Angles / velocities: full-signal pelvis_angle_z, torso_angle_z, pelvis_velo_z (left-handers mirrored to
right-handed convention; pelvis_angle_z rises from negative at PKH to positive at FP in all pitches).
Separation at FP = rotation_hip_shoulder_separation_fp (POI) ~= pelvis_rotation_fp - torso_rotation_fp (r 0.98).
FP = fp_poi_time.  Peak = max pelvis_velo_z in PKH -> BR.
Early-rotation metrics (per pitch):
  t{30,50,70}_fp / t{30,50,70}_pkh : last upward crossing of {30,50,70}% of peak pelvis_velo_z before the peak,
                                    ms relative to FP and to PKH
  ang_m100, ang_m50                : pelvis_angle_z at FP-100 ms / FP-50 ms
  rot_by_fp                        : pelvis_angle_z(FP) - min pelvis_angle_z in PKH -> FP
  pkh_fp_ms                        : FP - PKH
Athlete means (100 pitchers): r with speed (bootstrap CI), r with separation at FP, partial r with speed
controlling separation, and the separation -> speed link split into pelvis_rotation_fp and torso_rotation_fp.
Outputs: early_pelvis_rotation_separation_outputs/{per_pitch.csv, summary.csv, split.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "early_pelvis_rotation_separation_outputs"
NB = 2000


def resid(v, X):
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def main():
    OUT.mkdir(exist_ok=True)
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time", "pelvis_angle_z"])
    V = pd.read_csv(DATA / "full_sig/joint_velos.csv", usecols=["session_pitch", "time", "pelvis_velo_z"])
    d = J.merge(V, on=["session_pitch", "time"], validate="one_to_one")
    rows = []
    for sp, g in d.groupby("session_pitch"):
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        if np.isnan([pkh, fp, br]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        t, a, w = g.time.to_numpy(), g.pelvis_angle_z.to_numpy(), g.pelvis_velo_z.to_numpy()
        ip = np.argmax(w)
        r = {"session_pitch": sp, "peak_w": w[ip], "t_peak_fp": 1e3 * (t[ip] - fp), "pkh_fp_ms": 1e3 * (fp - pkh),
             "ang_m100": np.interp(fp - 0.1, t, a), "ang_m50": np.interp(fp - 0.05, t, a),
             "rot_by_fp": np.interp(fp, t, a) - a[t <= fp].min()}
        for q in [30, 50, 70]:
            below = np.flatnonzero(w[:ip] < q / 100 * w[ip])
            if len(below) == 0:
                r[f"t{q}_fp"] = r[f"t{q}_pkh"] = np.nan
                continue
            k = below[-1]
            tc = t[k] + (q / 100 * w[ip] - w[k]) / (w[k + 1] - w[k]) * (t[k + 1] - t[k])
            r[f"t{q}_fp"], r[f"t{q}_pkh"] = 1e3 * (tc - fp), 1e3 * (tc - pkh)
        for k in [80, 60, 40, 20, 10, 0]:
            r[f"w_m{k}f"] = np.interp(fp - k / 360, t, w)       # pelvis_velo_z k frames before FP
        rows.append(r)
    P = pd.DataFrame(rows)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "pelvis_rotation_fp", "torso_rotation_fp",
                                                            "rotation_hip_shoulder_separation_fp",
                                                            "max_rotation_hip_shoulder_separation"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph", "session_mass_kg"])
    P = P.merge(poi, on="session_pitch", validate="one_to_one").merge(meta, on="session_pitch", validate="one_to_one")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    print(f"pitches {len(P)}; missing t30 {P.t30_fp.isna().sum()}")

    A = P.drop(columns="session_pitch").groupby("session").mean()
    Wc = P.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    y = A.pitch_speed_mph.to_numpy()
    sep = A.rotation_hip_shoulder_separation_fp.to_numpy()
    one = np.ones(len(A))
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    feats = ["w_m40f", "w_m20f", "w_m10f", "t30_fp", "t50_fp", "t70_fp", "t30_pkh", "t50_pkh", "t70_pkh", "ang_m100", "ang_m50", "rot_by_fp",
             "pkh_fp_ms", "t_peak_fp", "peak_w", "pelvis_rotation_fp", "torso_rotation_fp",
             "rotation_hip_shoulder_separation_fp", "max_rotation_hip_shoulder_separation"]
    out = []
    for f in feats:
        x = A[f].to_numpy()
        ok = ~np.isnan(x)
        bs = [np.corrcoef(x[i], y[i])[0, 1] for i in idx if not np.isnan(x[i]).any()]
        X2 = np.column_stack([one, sep])
        out.append({"metric": f, "mean": np.nanmean(x), "sd": np.nanstd(x, ddof=1),
                    "r_speed": np.corrcoef(x[ok], y[ok])[0, 1], "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                    "r_sep_fp": np.corrcoef(x[ok], sep[ok])[0, 1],
                    "partial_speed_given_sep": np.corrcoef(resid(x[ok], X2[ok]), resid(y[ok], X2[ok]))[0, 1],
                    "r_within": np.corrcoef(Wc[f].fillna(0), Wc.pitch_speed_mph)[0, 1]})
    S = pd.DataFrame(out)
    S.to_csv(OUT / "summary.csv", index=False)
    for r in S.itertuples():
        print(f"{r.metric:38s} mean {r.mean:7.1f} | r spd {r.r_speed:+.2f} ({r.lo:+.2f},{r.hi:+.2f}) | r sep {r.r_sep_fp:+.2f} "
              f"| spd|sep {r.partial_speed_given_sep:+.2f} | within {r.r_within:+.2f}")

    # Reconcile with the FP-aligned SPM in 骨盆旋轉速度時序分析 (pitch-level top vs bottom speed quartile, pelvis
    # velocity higher before FP): same quantity (pelvis_velo_z k frames before FP), pitch level vs athlete level,
    # quartile difference vs continuous r.  Pitch-level p ignores repeated pitches per athlete.
    from scipy import stats
    rec = []
    for k in [80, 60, 40, 20, 10, 0]:
        c = f"w_m{k}f"
        for lvl, T in [("pitch", P), ("athlete", A.reset_index())]:
            q1, q3 = T.pitch_speed_mph.quantile([.25, .75])
            hi, lo = T.loc[T.pitch_speed_mph >= q3, c], T.loc[T.pitch_speed_mph <= q1, c]
            rr, pr = stats.pearsonr(T[c], T.pitch_speed_mph)
            rec.append({"frames_before_fp": k, "level": lvl, "n": len(T), "top_q_mean": hi.mean(), "bottom_q_mean": lo.mean(),
                        "diff": hi.mean() - lo.mean(), "p_quartile": stats.ttest_ind(hi, lo, equal_var=False).pvalue,
                        "r": rr, "p_r": pr})
    Rc = pd.DataFrame(rec)
    Rc.to_csv(OUT / "velocity_before_fp_levels.csv", index=False)
    for r in Rc.itertuples():
        print(f"FP-{r.frames_before_fp:2d}f {r.level:7s} n {r.n:3d} | top {r.top_q_mean:6.0f} bottom {r.bottom_q_mean:6.0f} "
              f"diff {r.diff:+5.0f} p {r.p_quartile:.3g} | r {r.r:+.2f} p {r.p_r:.3g}")

    # which side of separation carries the speed link: pelvis open vs torso closed (standardized betas)
    z = lambda v: (v - v.mean()) / v.std()
    Xs = np.column_stack([one, z(A.pelvis_rotation_fp.to_numpy()), z(A.torso_rotation_fp.to_numpy())])
    beta = np.linalg.lstsq(Xs, z(y), rcond=None)[0][1:]
    bb = []
    for i in idx:
        bb.append(np.linalg.lstsq(np.column_stack([one, z(A.pelvis_rotation_fp.to_numpy()[i]),
                                                   z(A.torso_rotation_fp.to_numpy()[i])]), z(y[i]), rcond=None)[0][1:])
    bb = np.array(bb)
    split = pd.DataFrame({"term": ["pelvis_rotation_fp", "torso_rotation_fp"], "beta_std": beta,
                          "lo": np.percentile(bb, 2.5, axis=0), "hi": np.percentile(bb, 97.5, axis=0),
                          "r_pelvis_torso": np.corrcoef(A.pelvis_rotation_fp, A.torso_rotation_fp)[0, 1]})
    split.to_csv(OUT / "split.csv", index=False)
    print("speed ~ pelvis_rot_fp + torso_rot_fp (std beta):",
          " ".join(f"{r.term} {r.beta_std:+.2f} ({r.lo:+.2f},{r.hi:+.2f})" for r in split.itertuples()),
          f"| r(pelvis,torso) {split.r_pelvis_torso.iloc[0]:+.2f}")


if __name__ == "__main__":
    main()
