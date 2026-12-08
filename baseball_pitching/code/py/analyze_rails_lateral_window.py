""""Keep your throw between the rails" (Baseball Performance Center, Instagram, 'The WINDOW of Rotation (Rails)').
Viewed from behind (centre-field camera), two vertical rails frame the pitcher's body at the set position; the cue is
that the delivery and rotation should stay inside that window instead of drifting/flying out to the sides.
No written definition was found, so the rails are operationalised here (2026-12-08):

Lateral axis = lab y (lab +x toward home, +z up).  landmarks.csv is NOT mirrored for left-handers, so y is multiplied
by -1 for p_throws == 'L'; the sign is then oriented so that + = throwing-arm side (checked: throwing wrist at BR).
Rails = lateral extent (min..max y) of the core body landmarks at PKH (rear/lead hip, thorax_prox/dist, both shoulder
joint centres): the body's width as seen from behind at the start of the move.
Per pitch, PKH -> BR_time (FP = fp_poi_time):
  core_out_arm / core_out_glove : how far (m) the core landmarks go outside the arm-side / glove-side rail
  core_lane_width               : max - min lateral position of core landmarks over the whole window (m)
  com_drift_fp / com_drift_br   : centre-of-mass lateral shift from PKH (m, + = arm side)
  trunk_top_br                  : thorax_prox lateral position at BR relative to the rail centre (m)
  wrist_out_br                  : throwing wrist outside the arm-side rail at BR (m; arm slot width)
  glove_out_max                 : glove wrist max outside the glove-side rail (m)
  lead_hip_fp                   : lead hip lateral position at FP relative to rail centre (m; stride direction proxy)
Speed: pitcher means r (bootstrap CI), partial r | mass + height; within pitcher mixed model (per within-SD).
Also POI stride_angle (+ = cross-body) for reference, and qualitative 'direction' labels (AUC, small n).
Output: rails_lateral_window_outputs/{per_pitch.csv, results.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_shoulder_transfer_within_cues import mixed
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "rails_lateral_window_outputs"
LABELS = HERE.parents[2] / "experiments/qualitative_mechanics/labels.csv"
NB = 2000
CORE = ["rear_hip", "lead_hip", "thorax_prox", "thorax_dist", "shoulder_jc", "glove_shoulder_jc"]


def per_pitch():
    ys = [f"{c}_y" for c in CORE] + ["centerofmass_y", "wrist_jc_y", "glove_wrist_jc_y"]
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time"] + ys)
    hand = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"]).set_index(
        "session_pitch").p_throws
    rows = []
    for sp, g in L.groupby("session_pitch"):
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        if np.isnan([pkh, fp, br]).any() or sp not in hand.index:
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        s = -1.0 if hand[sp] == "L" else 1.0
        Y = {c: s * g[c].to_numpy() for c in ys}
        t = g.time.to_numpy()
        ifp = int(np.argmin(np.abs(t - fp)))
        core = np.vstack([Y[f"{c}_y"] for c in CORE])
        lo, hi = core[:, 0].min(), core[:, 0].max()
        rows.append(dict(session_pitch=sp, p_throws=hand[sp], rail_lo=lo, rail_hi=hi, rail_width=hi - lo,
                         core_min=core.min(), core_max=core.max(),
                         com_fp=Y["centerofmass_y"][ifp] - Y["centerofmass_y"][0],
                         com_br=Y["centerofmass_y"][-1] - Y["centerofmass_y"][0],
                         trunk_top_br=Y["thorax_prox_y"][-1] - (lo + hi) / 2,
                         wrist_br=Y["wrist_jc_y"][-1], glove_min=Y["glove_wrist_jc_y"].min(),
                         glove_max=Y["glove_wrist_jc_y"].max(),
                         lead_hip_fp=Y["lead_hip_y"][ifp] - (lo + hi) / 2,
                         wrist_br_rel_centre=Y["wrist_jc_y"][-1] - (lo + hi) / 2))
    P = pd.DataFrame(rows)
    # orient + = throwing-arm side using the throwing wrist at BR (should be on the same side for R and L after flip)
    med = P.groupby("p_throws").wrist_br_rel_centre.median()
    if np.sign(med.get("R", 0)) != np.sign(med.get("L", 0)):
        raise SystemExit(f"handedness flip failed: median wrist side at BR {med.to_dict()}")
    o = np.sign(med["R"])
    print(f"wrist at BR rel. rail centre median R {med['R']:+.2f} L {med['L']:+.2f} m -> arm side sign {o:+.0f}")
    if o > 0:
        arm_rail, glove_rail = P.rail_hi, P.rail_lo
        P["core_out_arm"] = (P.core_max - arm_rail).clip(lower=0)
        P["core_out_glove"] = (glove_rail - P.core_min).clip(lower=0)
        P["wrist_out_br"] = P.wrist_br - arm_rail
        P["glove_out_max"] = (glove_rail - P.glove_min).clip(lower=0)
    else:
        arm_rail, glove_rail = P.rail_lo, P.rail_hi
        P["core_out_arm"] = (arm_rail - P.core_min).clip(lower=0)
        P["core_out_glove"] = (P.core_max - glove_rail).clip(lower=0)
        P["wrist_out_br"] = arm_rail - P.wrist_br
        P["glove_out_max"] = (P.glove_max - glove_rail).clip(lower=0)
    for c in ["com_fp", "com_br", "trunk_top_br", "lead_hip_fp"]:
        P[c] = o * P[c]          # + = arm side
    P["core_lane_width"] = P.core_max - P.core_min
    return P


def main():
    OUT.mkdir(exist_ok=True)
    P = per_pitch()
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "stride_angle", "arm_slot"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = P.merge(poi, on="session_pitch").merge(meta, on="session_pitch")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    feats = ["rail_width", "core_lane_width", "core_out_arm", "core_out_glove", "com_fp", "com_br", "trunk_top_br",
             "lead_hip_fp", "wrist_out_br", "glove_out_max", "stride_angle"]
    A = P.groupby("session").mean(numeric_only=True)
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for f in feats:
        x, y = A[f].to_numpy(), A.pitch_speed_mph.to_numpy()
        bt = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
        w = mixed(P, "pitch_speed_mph", f)
        rows.append(dict(feature=f, median=P[f].median(), pct_nonzero=(P[f] != 0).mean(),
                         btw_r=np.corrcoef(x, y)[0, 1], lo=np.quantile(bt, .025), hi=np.quantile(bt, .975),
                         btw_partial_mass_height=partial(A, f, "pitch_speed_mph", ["session_mass_kg",
                                                                                    "session_height_m"]),
                         r_arm_slot=A[f].corr(A.arm_slot), within_r=w["within_r"],
                         within_mph_per_sd=w["per_sd"], within_p=w["p"], within_sd=w["x_within_sd"]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "results.csv", index=False)
    print(f"pitches {len(P)} pitchers {len(A)}")
    for r in R.itertuples():
        print(f"{r.feature:16s} med {r.median:+.3f} | btw r {r.btw_r:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] "
              f"|mass,ht {r.btw_partial_mass_height:+.2f} slot {r.r_arm_slot:+.2f} | win r {r.within_r:+.2f} "
              f"{r.within_mph_per_sd:+.3f} mph/SD p {r.within_p:.3f}")

    # Is a wider lane just harder rotation?  within-pitcher r with peak torso rotational velocity
    tv = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "max_torso_rotational_velo"])
    Q = P.merge(tv, on="session_pitch")
    c = ["core_lane_width", "core_out_arm", "max_torso_rotational_velo", "pitch_speed_mph"]
    W = Q[c] - Q.groupby("session")[c].transform("mean")
    for f in ["core_lane_width", "core_out_arm"]:
        X = np.c_[np.ones(len(W)), W.max_torso_rotational_velo]
        rs = W.pitch_speed_mph - X @ np.linalg.lstsq(X, W.pitch_speed_mph, rcond=None)[0]
        rf = W[f] - X @ np.linalg.lstsq(X, W[f], rcond=None)[0]
        print(f"within: r({f}, torso velo) {W[f].corr(W.max_torso_rotational_velo):+.2f}; "
              f"r({f}, speed | torso velo) {rf.corr(rs):+.2f}")

    if LABELS.exists():
        lab = pd.read_csv(LABELS, usecols=["session_pitch", "direction"]).merge(P, on="session_pitch")
        lab = lab[lab.direction.isin(["good", "bad"])]
        from sklearn.metrics import roc_auc_score
        out = []
        for f in feats:
            if lab[f].nunique() > 1 and lab.direction.nunique() == 2:
                out.append(f"{f} {roc_auc_score(lab.direction == 'bad', lab[f]):.2f}")
        print(f"direction label (bad vs good, n={len(lab)}) AUC: " + ", ".join(out))


if __name__ == "__main__":
    main()
