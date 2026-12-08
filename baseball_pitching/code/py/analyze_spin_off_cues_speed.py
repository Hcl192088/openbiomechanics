"""Do the cues behind the visual 'torso over-rotation' label relate to pitch speed? (2026-12-08)

The label (1 rater, 30 pitches; experiments/qualitative_mechanics/analyze_torso_over_rotation_label.py) did not track
axial rotation at BR; it tracked an upright trunk that turns 'flat'.  Cues taken from that screen (signs: + = more
'over'-like):
  tilt_fp        torso_anterior_tilt_fp (POI; flexion +), over = more upright at FP (less leaned back)    sign +
  flex_fp_br     torso_anterior_tilt_br - torso_anterior_tilt_fp (forward trunk flexion over the throw)  sign -
  pelvis_fp      pelvis_rotation_fp                                                                     sign -
  glove_out_br   |glove_hand_jc_y - thorax_prox_y| at BR (landmarks, cm)                               sign +
  arm_slot       POI arm_slot                                                                           sign -
  elbow_lead_mer elbow_jc_x - shoulder_jc_x at MER (lab +x = home, cm)                                  sign +
spin_off_score = mean of the signed z-scores (z across all pitches).  It is NOT fitted to the labels.
Speed tests on all 411 pitches / 100 pitchers and, to keep the label pitchers out, on pitchers not in labels.csv:
  between: pitcher means, bootstrap r, partial | mass + height; within: mixed model (pitcher random intercept).
Also: does spin_off_score reproduce the labels (AUC) -- a sanity check that it is the same construct.
Output: spin_off_cues_outputs/{per_pitch.csv, speed.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze_shoulder_transfer_within_cues import mixed
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
LABELS = HERE.parents[2] / "experiments/qualitative_mechanics/labels.csv"
OUT = HERE / "spin_off_cues_outputs"
NB = 2000
SIGN = {"tilt_fp": 1, "flex_fp_br": -1, "pelvis_fp": -1, "glove_out_br": 1, "arm_slot": -1, "elbow_lead_mer": 1}


def landmark_cues(hand):
    L = pd.read_csv(DATA / "full_sig/landmarks.csv", dtype={"session_pitch": str},
                    usecols=["session_pitch", "time", "MER_time", "BR_time", "glove_hand_jc_y", "thorax_prox_y",
                             "elbow_jc_x", "shoulder_jc_x"])
    rows = []
    for sp, g in L.groupby("session_pitch"):
        mer, br = g[["MER_time", "BR_time"]].iloc[0]
        if np.isnan([mer, br]).any():
            continue
        t = g.time.to_numpy()
        b, m = g.iloc[int(np.argmin(np.abs(t - br)))], g.iloc[int(np.argmin(np.abs(t - mer)))]
        rows.append(dict(session_pitch=sp, glove_out_br=100 * abs(b.glove_hand_jc_y - b.thorax_prox_y),
                         elbow_lead_mer=100 * (m.elbow_jc_x - m.shoulder_jc_x)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", dtype={"session_pitch": str},
                      usecols=["session_pitch", "p_throws", "torso_anterior_tilt_fp", "torso_anterior_tilt_br",
                               "pelvis_rotation_fp", "arm_slot"])
    meta = pd.read_csv(DATA / "metadata.csv", dtype={"session_pitch": str},
                       usecols=["session_pitch", "session", "user", "pitch_speed_mph", "session_mass_kg",
                                "session_height_m"])
    P = poi.merge(meta, on="session_pitch").merge(landmark_cues(poi.p_throws), on="session_pitch")
    P["tilt_fp"] = P.torso_anterior_tilt_fp
    P["flex_fp_br"] = P.torso_anterior_tilt_br - P.torso_anterior_tilt_fp
    P["pelvis_fp"] = P.pelvis_rotation_fp
    P["spin_off_score"] = sum(s * (P[c] - P[c].mean()) / P[c].std() for c, s in SIGN.items()) / len(SIGN)
    lab = pd.read_csv(LABELS, dtype={"session_pitch": str, "pitcher_id": str})
    P["labeled_pitcher"] = P.user.map(lambda u: f"{int(u):06d}").isin(lab.pitcher_id)
    P.to_csv(OUT / "per_pitch.csv", index=False)

    L = lab[lab.torso_over_rotation.isin(["over", "normal"])].merge(P, on="session_pitch")
    print(f"label check: spin_off_score AUC {roc_auc_score(L.torso_over_rotation == 'over', L.spin_off_score):.2f} "
          f"(n {len(L)})")
    rows = []
    for subset, D in [("all", P), ("unlabeled pitchers", P[~P.labeled_pitcher])]:
        A = D.groupby("session").mean(numeric_only=True)
        idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
        for x in ["spin_off_score", *SIGN]:
            a, b = A[x].to_numpy(), A.pitch_speed_mph.to_numpy()
            rb = [np.corrcoef(a[i], b[i])[0, 1] for i in idx]
            w = mixed(D, "pitch_speed_mph", x)
            rows.append(dict(subset=subset, cue=x, n_pitch=len(D), n_pitcher=len(A), btw_r=np.corrcoef(a, b)[0, 1],
                             lo=np.quantile(rb, .025), hi=np.quantile(rb, .975),
                             btw_partial_mh=partial(A, x, "pitch_speed_mph", ["session_mass_kg", "session_height_m"]),
                             within_r=w["within_r"], within_mph_per_sd=w["per_sd"], within_lo=w["lo"],
                             within_hi=w["hi"], within_p=w["p"]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "speed.csv", index=False)
    for r in R.itertuples():
        print(f"{r.subset:18s} {r.cue:15s} btw r {r.btw_r:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] |m,h {r.btw_partial_mh:+.2f}"
              f" | within {r.within_mph_per_sd:+.2f} mph/SD [{r.within_lo:+.2f},{r.within_hi:+.2f}] p {r.within_p:.3f}")


if __name__ == "__main__":
    main()
