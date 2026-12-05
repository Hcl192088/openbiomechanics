"""Does the speed link of lead-hip axial torque work (lead foot in the air, PKH -> lead contact) run through
pelvis rotation / hip-shoulder separation, or is it independent?

Input: pelvis_rotation_sources_outputs/per_pitch.csv (analyze_pelvis_rotation_sources.py),
POI pelvis_rotation_fp, torso_rotation_fp, rotation_hip_shoulder_separation_fp,
max_rotation_hip_shoulder_separation, max_pelvis_rotational_velo, max_torso_rotational_velo.
X = lead_z_torque_pkh_contact net work / body mass (J/kg).
Athlete means: r(X, mediator), r(mediator, speed), partial r(X, speed | body mass + mediator) with bootstrap CI,
and bootstrap indirect effect (a*b, standardized) for each mediator alone.
Also within-pitcher speed SD and within-pitcher reliability (ICC) of X, to judge within-athlete power.
Outputs: lead_hip_torque_separation_outputs/summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "lead_hip_torque_separation_outputs"
NB = 2000
MED = ["pelvis_rotation_fp", "torso_rotation_fp", "rotation_hip_shoulder_separation_fp",
       "max_rotation_hip_shoulder_separation", "max_pelvis_rotational_velo", "max_torso_rotational_velo"]


def z(v):
    return (v - v.mean()) / v.std()


def resid(v, X):
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def main():
    OUT.mkdir(exist_ok=True)
    P = pd.read_csv(HERE / "pelvis_rotation_sources_outputs/per_pitch.csv")
    P = P[P["t_contact_ms"].notna()].copy()
    P["X"] = (P["lead_z_torque_pkh_contact_pos"] + P["lead_z_torque_pkh_contact_neg"]) / P["session_mass_kg"]
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch"] + MED)
    D = P[["session_pitch", "session", "X", "pitch_speed_mph", "session_mass_kg"]].merge(
        poi, on="session_pitch", validate="one_to_one")
    A = D.drop(columns="session_pitch").groupby("session").mean()
    y = A["pitch_speed_mph"].to_numpy()
    x = A["X"].to_numpy()
    B = np.column_stack([np.ones(len(A)), A["session_mass_kg"]])
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for m in MED:
        mv = A[m].to_numpy()
        X2 = np.column_stack([B, mv])
        pr = np.corrcoef(resid(x, X2), resid(y, X2))[0, 1]
        bs_pr, bs_ind = [], []
        for i in idx:
            Xi = X2[i]
            bs_pr.append(np.corrcoef(resid(x[i], Xi), resid(y[i], Xi))[0, 1])
            zx, zm, zy = z(x[i]), z(mv[i]), z(y[i])
            a = np.polyfit(zx, zm, 1)[0]
            b = np.linalg.lstsq(np.column_stack([np.ones(len(zx)), zm, zx]), zy, rcond=None)[0][1]
            bs_ind.append(a * b)
        zx, zm, zy = z(x), z(mv), z(y)
        a = np.polyfit(zx, zm, 1)[0]
        b, c = np.linalg.lstsq(np.column_stack([np.ones(len(zx)), zm, zx]), zy, rcond=None)[0][1:]
        rows.append({"mediator": m, "r_x_med": np.corrcoef(x, mv)[0, 1], "r_med_speed": np.corrcoef(mv, y)[0, 1],
                     "r_x_speed": np.corrcoef(x, y)[0, 1],
                     "partial_x_speed_body_med": pr, "lo": np.percentile(bs_pr, 2.5), "hi": np.percentile(bs_pr, 97.5),
                     "indirect_std": a * b, "ind_lo": np.percentile(bs_ind, 2.5), "ind_hi": np.percentile(bs_ind, 97.5),
                     "direct_std": c})
    X2 = np.column_stack([B] + [A[m].to_numpy() for m in MED])
    allp = np.corrcoef(resid(x, X2), resid(y, X2))[0, 1]
    S = pd.DataFrame(rows)
    S.loc[len(S)] = {"mediator": "ALL_SIX", "partial_x_speed_body_med": allp}

    # within-athlete power
    Wd = D.groupby("session")[["pitch_speed_mph", "X"]].transform(lambda s: s - s.mean())
    n_per = D.groupby("session").size()
    sd_w_speed = np.sqrt((Wd["pitch_speed_mph"] ** 2).sum() / (len(D) - len(n_per)))
    var_w_x = (Wd["X"] ** 2).sum() / (len(D) - len(n_per))
    var_b_x = A["X"].var() - var_w_x / n_per.mean()
    icc = var_b_x / (var_b_x + var_w_x)
    S.loc[len(S)] = {"mediator": "WITHIN_INFO", "r_x_med": sd_w_speed, "r_med_speed": A["pitch_speed_mph"].std(),
                     "r_x_speed": icc}
    S.to_csv(OUT / "summary.csv", index=False)
    print(f"X vs speed (athlete) r {np.corrcoef(x, y)[0, 1]:+.2f}; partial body+all six {allp:+.2f}")
    for r in S.iloc[:len(MED)].itertuples():
        print(f"{r.mediator:38s} r(X,M) {r.r_x_med:+.2f} r(M,spd) {r.r_med_speed:+.2f} | partial {r.partial_x_speed_body_med:+.2f} "
              f"({r.lo:+.2f},{r.hi:+.2f}) | indirect {r.indirect_std:+.3f} ({r.ind_lo:+.3f},{r.ind_hi:+.3f})")
    print(f"within-athlete speed SD {sd_w_speed:.2f} mph vs between-athlete SD {A['pitch_speed_mph'].std():.2f}; "
          f"ICC of X {icc:.2f}; pitches/athlete {n_per.mean():.1f}")


if __name__ == "__main__":
    main()
