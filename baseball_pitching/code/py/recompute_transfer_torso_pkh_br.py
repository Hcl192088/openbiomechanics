"""Recompute 能量轉移與軀幹旋轉 results with an FP-independent shoulder transfer window (2026-12-08).

POI shoulder_transfer_fp_br integrates from fp_poi_time, which ties it to how far the body has rotated at FP
(see 肩部轉移的積分窗與同投手內來源).  Here every between-pitcher result in that note that uses shoulder transfer is
recomputed side by side with tr_pkh_br = integral of max(shoulder_energy_transfer_stp + _jfp, 0) over PKH -> BR.
1. pitch-level model speed ~ transfer + max_torso_rotational_velo (411): R2, partial R2, r(transfer, torso velo)
2. mass suppression (100 pitcher means): r and partial r (| mass, | mass + height) of max torso velo with transfer
3. uncorrected r (pitcher means, J) with the note's 9 kinematic variables (omega-drop proxies omitted)
4. 10-fold CV R2 (pitcher means): mass; mass + 9 variables
Plus within-pitcher (mixed model, per within-SD) for shoulder external rotation: max and at FP.
Output: transfer_torso_pkh_br_outputs/{model.csv, suppression.csv, uncorrected.csv, cv.csv, external_rotation.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from analyze_shoulder_transfer_within_cues import DATA, mixed, window_transfers

HERE = Path(__file__).resolve().parent
OUT = HERE / "transfer_torso_pkh_br_outputs"
VARS = ["shoulder_horizontal_abduction_fp", "rotation_hip_shoulder_separation_fp", "torso_anterior_tilt_br",
        "torso_anterior_tilt_mer", "max_shoulder_external_rotation", "torso_rotation_fp",
        "max_shoulder_horizontal_abduction", "max_torso_rotational_velo", "max_shoulder_internal_rotational_velo"]
TR = {"fp_br": "shoulder_transfer_fp_br", "pkh_br": "tr_pkh_br"}


def partial(d, x, y, cov):
    X = sm.add_constant(d[cov])
    rx = d[x] - sm.OLS(d[x], X).fit().fittedvalues
    ry = d[y] - sm.OLS(d[y], X).fit().fittedvalues
    return rx.corr(ry)


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv",
                      usecols=["session_pitch", "shoulder_transfer_fp_br", "shoulder_external_rotation_fp"] + VARS)
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = poi.merge(meta, on="session_pitch", validate="one_to_one").merge(window_transfers(), on="session_pitch",
                                                                         validate="one_to_one")
    bad = P.tr_pkh_br.isna()
    print(f"dropping {bad.sum()} pitch(es) with NaN shoulder power in PKH->BR: {P.session_pitch[bad].tolist()}")
    P = P[~bad]
    A = P.groupby("session").mean(numeric_only=True)

    # 1
    rows = []
    for k, t in TR.items():
        full = sm.OLS(P.pitch_speed_mph, sm.add_constant(P[[t, "max_torso_rotational_velo"]])).fit()
        r2_t = sm.OLS(P.pitch_speed_mph, sm.add_constant(P[[t]])).fit().rsquared
        r2_v = sm.OLS(P.pitch_speed_mph, sm.add_constant(P[["max_torso_rotational_velo"]])).fit().rsquared
        rows.append(dict(window=k, r2=full.rsquared, dr2_transfer=full.rsquared - r2_v,
                         partial_r2_transfer=(full.rsquared - r2_v) / (1 - r2_v),
                         dr2_torso=full.rsquared - r2_t, partial_r2_torso=(full.rsquared - r2_t) / (1 - r2_t),
                         r_transfer_torso=P[t].corr(P.max_torso_rotational_velo)))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "model.csv", index=False)
    for r in M.itertuples():
        print(f"1 {r.window}: R2 {r.r2:.3f}  transfer dR2 {r.dr2_transfer:.3f} pR2 {r.partial_r2_transfer:.3f}  "
              f"torso dR2 {r.dr2_torso:.3f} pR2 {r.partial_r2_torso:.3f}  r(tr,torso) {r.r_transfer_torso:+.3f}")

    # 2
    rows = []
    for k, t in TR.items():
        A[t + "_kg"] = A[t] / A.session_mass_kg
        rows.append(dict(window=k, r=A.max_torso_rotational_velo.corr(A[t]),
                         partial_mass=partial(A, "max_torso_rotational_velo", t, ["session_mass_kg"]),
                         partial_mass_height=partial(A, "max_torso_rotational_velo", t,
                                                     ["session_mass_kg", "session_height_m"]),
                         r_per_kg=A.max_torso_rotational_velo.corr(A[t + "_kg"])))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "suppression.csv", index=False)
    for r in S.itertuples():
        print(f"2 {r.window}: torso velo r {r.r:+.2f} | mass {r.partial_mass:+.2f} | mass+ht "
              f"{r.partial_mass_height:+.2f} | per kg {r.r_per_kg:+.2f}")

    # 3
    U = pd.DataFrame([dict(var=v, **{f"r_{k}": A[v].corr(A[t]) for k, t in TR.items()},
                           **{f"pmass_{k}": partial(A, v, t, ["session_mass_kg"]) for k, t in TR.items()})
                      for v in VARS])
    U.to_csv(OUT / "uncorrected.csv", index=False)
    for r in U.itertuples():
        print(f"3 {r.var:40s} r {r.r_fp_br:+.2f} -> {r.r_pkh_br:+.2f}   | mass {r.pmass_fp_br:+.2f} -> "
              f"{r.pmass_pkh_br:+.2f}")

    # 4
    cv = KFold(10, shuffle=True, random_state=0)
    rows = []
    for k, t in TR.items():
        for name, X in [("mass", ["session_mass_kg"]), ("mass+9", ["session_mass_kg"] + VARS)]:
            sc = [cross_val_score(LinearRegression(), A[X], A[t], cv=KFold(10, shuffle=True, random_state=s),
                                  scoring="r2").mean() for s in range(20)]
            ins = LinearRegression().fit(A[X], A[t]).score(A[X], A[t])
            rows.append(dict(window=k, model=name, r2=ins, cv_r2=np.mean(sc)))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "cv.csv", index=False)
    for r in C.itertuples():
        print(f"4 {r.window} {r.model:7s} R2 {r.r2:.3f} CV R2 {r.cv_r2:.3f}")

    # external rotation, within pitcher
    rows = []
    for x in ["max_shoulder_external_rotation", "shoulder_external_rotation_fp"]:
        for y in ["tr_pkh_br", "shoulder_transfer_fp_br", "pitch_speed_mph"]:
            m = mixed(P, y, x)
            rows.append(dict(x=x, y=y, **m))
        rows.append(dict(x=x, y="between_r_speed", within_r=A[x].corr(A.pitch_speed_mph)))
        rows.append(dict(x=x, y="between_r_tr_pkh_br_kg", within_r=A[x].corr(A.tr_pkh_br_kg)))
        rows.append(dict(x=x, y="between_partial_tr_pkh_br|mass",
                         within_r=partial(A, x, "tr_pkh_br", ["session_mass_kg"])))
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "external_rotation.csv", index=False)
    for r in E.itertuples():
        extra = "" if pd.isna(r.per_sd) else f" {r.per_sd:+.3f}/SD [{r.lo:+.3f},{r.hi:+.3f}] p {r.p:.3f} (SD {r.x_within_sd:.1f})"
        print(f"ER {r.x:32s} {r.y:32s} r {r.within_r:+.2f}{extra}")


if __name__ == "__main__":
    main()
