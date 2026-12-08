"""What goes with a more open pelvis and a more closed torso at FP?  (2026-12-08)

Separation at FP = pelvis open - torso open; faster pitchers have pelvis open AND torso held closed
(analyze_early_pelvis_rotation_separation.py).  Candidate drivers from Driveline '1.2 Pitching Mechanics':
  pelvis open : lead leg clears into FP / longer stride phase ("delay landing"), hold back-foot anchor
                ("spread the floor", hip extension), stride direction (p31-34)
  torso closed: throwing elbow moves posteriorly in Pickup (scap retraction ~ horizontal abduction) to keep the
                trunk from rotating early (p10, p16); glove arm pulls without opening the lead shoulder (p19);
                torso counter-rotation (p28)
Outcomes (pitcher means, 100): pelvis_rotation_fp; torso_rotation_fp; torso_rotation_fp | pelvis_rotation_fp
(partial r, because torso and pelvis FP angles are r 0.83 between pitchers); also within-pitcher r.
Angles: pelvis_angle_z / torso_angle_z rise toward home (more open = larger).  rear_hip_angle_x Extension (+)/
Flexion (-); rear_hip_angle_y Abduction (+)/Adduction (-); shoulder_angle_x Horizontal Ab (+)/Adduction (-).
FP = fp_poi_time, PKH = pkh_time.  Outputs: pelvis_open_torso_closed_outputs/{per_pitch.csv, drivers.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "pelvis_open_torso_closed_outputs"
NB = 2000


def full_signal_features():
    cols = ["session_pitch", "time", "pkh_time", "fp_poi_time", "pelvis_angle_z", "torso_angle_z",
            "rear_hip_angle_x", "rear_hip_angle_y", "shoulder_angle_x", "glove_shoulder_angle_x"]
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv", usecols=lambda c: c in cols)
    missing = set(cols) - set(J.columns)
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    rows = []
    for sp, g in J.groupby("session_pitch"):
        pkh, fp = g[["pkh_time", "fp_poi_time"]].iloc[0]
        if np.isnan([pkh, fp]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= fp)].sort_values("time")
        f = g.iloc[-1]
        rows.append({"session_pitch": sp,
                     "pelvis_min_pkh_fp": g.pelvis_angle_z.min(),            # counter-rotation (most closed)
                     "torso_min_pkh_fp": g.torso_angle_z.min(),
                     "rear_hip_x_fp": f.rear_hip_angle_x,
                     "rear_hip_y_max_pkh_fp": g.rear_hip_angle_y.max(),
                     "shoulder_ha_max_pkh_fp": g.shoulder_angle_x.max(),
                     "glove_ha_fp": f.glove_shoulder_angle_x})
    return pd.DataFrame(rows)


def pr(x, y, z=None):
    ok = ~(np.isnan(x) | np.isnan(y) | (np.zeros_like(x, bool) if z is None else np.isnan(z)))
    x, y = x[ok], y[ok]
    if z is not None:
        Z = np.c_[np.ones(ok.sum()), z[ok]]
        x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return np.corrcoef(x, y)[0, 1]


def main():
    OUT.mkdir(exist_ok=True)
    F = full_signal_features()
    early = pd.read_csv(HERE / "early_pelvis_rotation_separation_outputs/per_pitch.csv",
                        usecols=["session_pitch", "pkh_fp_ms", "w_m20f"])
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[
        "session_pitch", "pelvis_rotation_fp", "torso_rotation_fp", "stride_length", "stride_angle",
        "max_cog_velo_x", "shoulder_horizontal_abduction_fp", "max_shoulder_horizontal_abduction",
        "glove_shoulder_horizontal_abduction_fp", "glove_shoulder_abduction_fp", "torso_rotation_min",
        "rear_grf_x_max", "max_rear_hip_flexion"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = (F.merge(early, on="session_pitch", validate="one_to_one").merge(poi, on="session_pitch", validate="one_to_one")
         .merge(meta, on="session_pitch", validate="one_to_one"))
    P["stride_pct_height"] = P.stride_length / P.session_height_m
    P["rear_grf_x_per_kg"] = P.rear_grf_x_max / P.session_mass_kg
    P.to_csv(OUT / "per_pitch.csv", index=False)

    feats = {
        "pelvis": ["pkh_fp_ms", "stride_pct_height", "stride_angle", "max_cog_velo_x", "rear_hip_x_fp",
                   "rear_hip_y_max_pkh_fp", "rear_grf_x_per_kg", "pelvis_min_pkh_fp", "w_m20f"],
        "torso": ["shoulder_horizontal_abduction_fp", "shoulder_ha_max_pkh_fp", "max_shoulder_horizontal_abduction",
                  "glove_shoulder_horizontal_abduction_fp", "glove_ha_fp", "glove_shoulder_abduction_fp",
                  "torso_min_pkh_fp", "torso_rotation_min"],
    }
    num = P.select_dtypes("number").columns.drop(["session_pitch", "session"], errors="ignore")
    A = P.groupby("session")[list(num)].mean()
    W = P[list(num)] - P.groupby("session")[list(num)].transform("mean")
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for grp, fl in feats.items():
        for f in fl:
            x = A[f].to_numpy()
            pel, tor, spd = (A[c].to_numpy() for c in ["pelvis_rotation_fp", "torso_rotation_fp", "pitch_speed_mph"])
            bt = np.array([pr(x[i], tor[i], pel[i]) for i in idx])
            bp = np.array([pr(x[i], pel[i]) for i in idx])
            rows.append(dict(
                group=grp, feature=f, mean=A[f].mean(),
                r_pelvis_fp=pr(x, pel), r_pelvis_lo=np.nanquantile(bp, .025), r_pelvis_hi=np.nanquantile(bp, .975),
                r_torso_fp=pr(x, tor),
                r_torso_given_pelvis=pr(x, tor, pel), r_tgp_lo=np.nanquantile(bt, .025),
                r_tgp_hi=np.nanquantile(bt, .975),
                r_speed=pr(x, spd),
                within_r_pelvis=pr(W[f].to_numpy(), W.pelvis_rotation_fp.to_numpy()),
                within_r_torso_given_pelvis=pr(W[f].to_numpy(), W.torso_rotation_fp.to_numpy(),
                                               W.pelvis_rotation_fp.to_numpy())))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "drivers.csv", index=False)
    print(f"pitches {len(P)} pitchers {len(A)}  r(pelvis_fp, torso_fp) between {A.pelvis_rotation_fp.corr(A.torso_rotation_fp):.2f}")
    for z in D.itertuples():
        print(f"{z.group:6s} {z.feature:40s} pel {z.r_pelvis_fp:+.2f} [{z.r_pelvis_lo:+.2f},{z.r_pelvis_hi:+.2f}] "
              f"tor|pel {z.r_torso_given_pelvis:+.2f} [{z.r_tgp_lo:+.2f},{z.r_tgp_hi:+.2f}] "
              f"spd {z.r_speed:+.2f}  win pel {z.within_r_pelvis:+.2f} tor|pel {z.within_r_torso_given_pelvis:+.2f}")


if __name__ == "__main__":
    main()
