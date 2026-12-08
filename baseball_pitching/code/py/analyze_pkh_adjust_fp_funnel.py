"""Driveline 'funnel in' test on OBP (2026-12-08).

Driveline, 'The Interaction of Biomechanics and Command' (2026-02-18; 27 pitchers x 10 middle-middle fastballs, miss
distance from Intended Zones Tracker): pitchers whose angular velocities at peak knee height (PKH) vary more from pitch
to pitch, while their foot-plant (FP) positions (throwing shoulder IR/abduction, glove shoulder abduction, trunk) vary
less, have smaller miss distance ('funnel in').

OBP has no intended target, so the outcome here is release-point scatter: per-pitcher SD of throwing wrist y/z at BR_time
(from rails_stack_drift_outputs/per_pitch.csv; the sign flip of y does not change the SD).  Pitchers with >= 3 pitches.

Per pitcher, per feature: log SD across that pitcher's pitches.  Each log SD is z-scored across pitchers; a composite is
the mean of its features' z.
  PKH variability  : joint_velos.csv, nearest frame to pkh_time.  'pkh_all' = 35 angular velocity channels (knee y/z excluded),
                     'pkh_core' = pelvis, torso, torso-pelvis (9 channels).
  FP variability   : POI *_fp angles (FP = fp_poi_time in POI).  'fp_dl' = the Driveline set (shoulder abduction,
                     shoulder external rotation, glove shoulder abduction, torso anterior/lateral tilt, torso rotation);
                     'fp_all' = all 15 POI FP angles.
  release scatter  : log sqrt(SD_y^2 + SD_z^2) (cm).
Funnel-in prediction: release ~ - PKH variability + FP variability (both in one model); log ratio PKH - FP negative.
Per-feature sweep: r(log SD of each PKH velocity, release) with a permutation null for the count of negative r.
Output: pkh_fp_funnel_outputs/{per_pitcher.csv, models.csv, pkh_feature_sweep.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "pkh_fp_funnel_outputs"
NB = 2000
CORE = [f"{s}_velo_{a}" for s in ["pelvis", "torso", "torso_pelvis"] for a in "xyz"]
FP_DL = ["shoulder_abduction_fp", "shoulder_external_rotation_fp", "glove_shoulder_abduction_fp",
         "torso_anterior_tilt_fp", "torso_lateral_tilt_fp", "torso_rotation_fp"]
FP_ALL = FP_DL + ["elbow_flexion_fp", "elbow_pronation_fp", "rotation_hip_shoulder_separation_fp",
                  "shoulder_horizontal_abduction_fp", "pelvis_anterior_tilt_fp", "pelvis_lateral_tilt_fp",
                  "pelvis_rotation_fp", "glove_shoulder_horizontal_abduction_fp",
                  "glove_shoulder_external_rotation_fp"]


def pkh_velos():
    head = pd.read_csv(DATA / "full_sig/joint_velos.csv", nrows=0).columns
    # knee y/z velocities are (near-)constant in some pitchers (hinge-like), giving SD = 0 -> excluded
    vel = [c for c in head if "_velo_" in c and not (("_knee_velo_" in c) and c[-1] in "yz")]
    J = pd.read_csv(DATA / "full_sig/joint_velos.csv", usecols=["session_pitch", "time", "pkh_time"] + vel)
    J = J.dropna(subset=["pkh_time"])
    i = (J.time - J.pkh_time).abs().groupby(J.session_pitch).idxmin()
    return J.loc[i, ["session_pitch"] + vel].reset_index(drop=True), vel


def zlogsd(G, cols):
    S = np.log(G[cols].std())
    S = S.replace(-np.inf, np.nan)
    return (S - S.mean()) / S.std()


def ols_beta(X, y):
    X = np.c_[np.ones(len(y)), X]
    return np.linalg.lstsq(X, y, rcond=None)[0][1:]


def main():
    OUT.mkdir(exist_ok=True)
    V, vel = pkh_velos()
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch"] + FP_ALL)
    R = pd.read_csv(HERE / "rails_stack_drift_outputs/per_pitch.csv", usecols=["session_pitch", "session", "rel_y",
                                                                               "rel_z"])
    P = R.merge(V, on="session_pitch").merge(poi, on="session_pitch")
    P = P[P.groupby("session").session_pitch.transform("size") >= 3]
    G = P.groupby("session")
    Z = {"pkh_all": zlogsd(G, vel), "pkh_core": zlogsd(G, CORE), "fp_dl": zlogsd(G, FP_DL),
         "fp_all": zlogsd(G, FP_ALL)}
    A = pd.DataFrame({k: v.mean(axis=1) for k, v in Z.items()})
    A["n"] = G.size()
    A["rel_sd_y_cm"], A["rel_sd_z_cm"] = 100 * G.rel_y.std(), 100 * G.rel_z.std()
    A["release"] = np.log(np.hypot(A.rel_sd_y_cm, A.rel_sd_z_cm))
    A.to_csv(OUT / "per_pitcher.csv")
    print(f"pitchers {len(A)} (pitches/pitcher {A.n.min()}-{A.n.max()}, median {A.n.median():.0f}); "
          f"release scatter median {np.exp(A.release).median():.1f} cm")

    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for pk, fp in [("pkh_all", "fp_dl"), ("pkh_core", "fp_dl"), ("pkh_all", "fp_all"), ("pkh_core", "fp_all")]:
        X, y = A[[pk, fp]].to_numpy(), A.release.to_numpy()
        Xs, ys = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
        b = ols_beta(Xs, ys)
        bb = np.array([ols_beta(Xs[i], ys[i]) for i in idx])
        ratio = A[pk] - A[fp]
        rr = [np.corrcoef(ratio.to_numpy()[i], y[i])[0, 1] for i in idx]
        rows.append(dict(pkh=pk, fp=fp, r_pkh=A[pk].corr(A.release), r_fp=A[fp].corr(A.release),
                         r_pkh_fp=A[pk].corr(A[fp]),
                         beta_pkh=b[0], beta_pkh_lo=np.quantile(bb[:, 0], .025), beta_pkh_hi=np.quantile(bb[:, 0], .975),
                         beta_fp=b[1], beta_fp_lo=np.quantile(bb[:, 1], .025), beta_fp_hi=np.quantile(bb[:, 1], .975),
                         r_ratio=ratio.corr(A.release), r_ratio_lo=np.quantile(rr, .025),
                         r_ratio_hi=np.quantile(rr, .975), r_n_release=A.n.corr(A.release)))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "models.csv", index=False)
    for m in M.itertuples():
        print(f"{m.pkh:8s}+{m.fp:6s} r pkh {m.r_pkh:+.2f} fp {m.r_fp:+.2f} (pkh~fp {m.r_pkh_fp:+.2f}) | joint beta pkh "
              f"{m.beta_pkh:+.2f} [{m.beta_pkh_lo:+.2f},{m.beta_pkh_hi:+.2f}] fp {m.beta_fp:+.2f} "
              f"[{m.beta_fp_lo:+.2f},{m.beta_fp_hi:+.2f}] | ratio r {m.r_ratio:+.2f} [{m.r_ratio_lo:+.2f},"
              f"{m.r_ratio_hi:+.2f}]")
    print(f"r(pitches per pitcher, release) {M.r_n_release.iloc[0]:+.2f}")

    # per-feature sweep: Driveline saw 'more negative correlations than expected'
    S = Z["pkh_all"]
    y = A.release
    r_obs = S.apply(lambda c: c.corr(y))
    rng = np.random.default_rng(1)
    null_neg, null_mean = [], []
    for _ in range(NB):
        yp = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
        rp = S.apply(lambda c: c.corr(yp))
        null_neg.append((rp < 0).sum())
        null_mean.append(rp.mean())
    pd.DataFrame({"r_logsd_release": r_obs}).sort_values("r_logsd_release").to_csv(OUT / "pkh_feature_sweep.csv")
    n_neg = int((r_obs < 0).sum())
    print(f"PKH velo features with r<0: {n_neg}/{len(r_obs)} (perm p one-sided {np.mean(np.array(null_neg) >= n_neg):.3f}); "
          f"mean r {r_obs.mean():+.3f} (perm p lower {np.mean(np.array(null_mean) <= r_obs.mean()):.3f}); "
          f"most negative {r_obs.idxmin()} {r_obs.min():+.2f}, most positive {r_obs.idxmax()} {r_obs.max():+.2f}")


if __name__ == "__main__":
    main()
