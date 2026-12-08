"""What does the visual `torso_over_rotation` label actually track? (exploratory, 2026-12-08)

The pilot (1 rater, 30 pitches) showed the label runs opposite to torso_rotation_br.  Here a short, pre-chosen list of
visually plausible cues is scored against the label (over = 1).  AUC > 0.5: larger value in `over`.
CI: pitcher-cluster bootstrap (resample pitchers), 2000x.

Landmark features (landmarks.csv, nearest 360 Hz frame; lab +x = home plate, +z = up; left-handers' y mirrored so
+y is the same side for everyone; m -> cm):
  elbow_lead_{mer,br}    elbow_jc_x - shoulder_jc_x            (elbow ahead of throwing shoulder toward home)
  hand_lead_br           hand_jc_x - shoulder_jc_x
  trunk_over_lead_br     thorax_prox_x - lead_ankle_jc_x       (upper trunk out over the front foot)
  trunk_over_lead_fp     same at FP (fp_poi_time)
  shoulder_line_yaw_br   horizontal angle of glove_shoulder -> throwing shoulder vs +x (deg, 0 = shoulders pointing at
                         home; 180 = reversed) -- visual "chest turned"
  glove_out_br           |glove_hand_jc_y - thorax_prox_y|     (glove flying out to the side)
  shoulder_drop_br       glove_shoulder_jc_z - shoulder_jc_z   (glove shoulder above throwing shoulder = tilt)
POI: torso_anterior_tilt_{fp,mer,br}, torso_lateral_tilt_br, torso_rotation_br, pelvis_rotation_fp, arm_slot.
Output: torso_over_rotation_label_outputs/{features.csv, auc.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "baseball_pitching" / "data"
OUT = HERE / "torso_over_rotation_label_outputs"
NB = 2000
POI = ["torso_anterior_tilt_fp", "torso_anterior_tilt_mer", "torso_anterior_tilt_br", "torso_lateral_tilt_br",
       "torso_rotation_br", "pelvis_rotation_fp", "arm_slot"]


def landmark_features(pitches):
    cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"]
    xyz = ["elbow_jc", "shoulder_jc", "hand_jc", "thorax_prox", "lead_ankle_jc", "glove_shoulder_jc", "glove_hand_jc"]
    L = pd.read_csv(DATA / "full_sig/landmarks.csv", dtype={"session_pitch": str},
                    usecols=cols + [f"{m}_{a}" for m in xyz for a in "xyz"])
    L = L[L.session_pitch.isin(pitches.index)]
    rows = []
    for sp, g in L.groupby("session_pitch"):
        t = g.time.to_numpy()
        fr = {e: g.iloc[int(np.argmin(np.abs(t - g[c].iloc[0])))] for e, c in
              [("fp", "fp_poi_time"), ("mer", "MER_time"), ("br", "BR_time")]}
        s = -1.0 if pitches.loc[sp, "p_throws"] == "L" else 1.0
        br = fr["br"]
        dx = br.shoulder_jc_x - br.glove_shoulder_jc_x
        dy = s * (br.shoulder_jc_y - br.glove_shoulder_jc_y)
        rows.append(dict(
            session_pitch=sp,
            elbow_lead_mer=100 * (fr["mer"].elbow_jc_x - fr["mer"].shoulder_jc_x),
            elbow_lead_br=100 * (br.elbow_jc_x - br.shoulder_jc_x),
            hand_lead_br=100 * (br.hand_jc_x - br.shoulder_jc_x),
            trunk_over_lead_br=100 * (br.thorax_prox_x - br.lead_ankle_jc_x),
            trunk_over_lead_fp=100 * (fr["fp"].thorax_prox_x - fr["fp"].lead_ankle_jc_x),
            shoulder_line_yaw_br=np.degrees(np.arctan2(dy, dx)),
            glove_out_br=100 * abs(br.glove_hand_jc_y - br.thorax_prox_y),
            shoulder_drop_br=100 * (br.glove_shoulder_jc_z - br.shoulder_jc_z)))
    return pd.DataFrame(rows).set_index("session_pitch")


def main():
    OUT.mkdir(exist_ok=True)
    lab = pd.read_csv(HERE / "labels.csv", dtype={"session_pitch": str, "pitcher_id": str})
    lab = lab[lab.torso_over_rotation.isin(["over", "normal"])].set_index("session_pitch")
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", dtype={"session_pitch": str},
                      usecols=["session_pitch", "pitch_speed_mph"] + POI).set_index("session_pitch")
    F = lab[["pitcher_id", "p_throws", "torso_over_rotation"]].join(poi).join(landmark_features(lab))
    F["over"] = (F.torso_over_rotation == "over").astype(int)
    F.to_csv(OUT / "features.csv")
    feats = [c for c in F.columns if c not in ("pitcher_id", "p_throws", "torso_over_rotation", "over")]
    pitchers = F.pitcher_id.unique()
    groups = {p: F.index[F.pitcher_id == p] for p in pitchers}
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(NB):
        idx = np.concatenate([groups[p] for p in rng.choice(pitchers, len(pitchers))])
        B = F.loc[idx]
        if B.over.nunique() == 2:
            boots.append({f: roc_auc_score(B.over, B[f]) for f in feats})
    boots = pd.DataFrame(boots)
    rows = []
    for f in feats:
        rows.append(dict(feature=f, auc=roc_auc_score(F.over, F[f]), lo=boots[f].quantile(.025),
                         hi=boots[f].quantile(.975), mean_over=F.loc[F.over == 1, f].mean(),
                         mean_normal=F.loc[F.over == 0, f].mean()))
    R = pd.DataFrame(rows)
    R["strength"] = (R.auc - .5).abs()
    R = R.sort_values("strength", ascending=False).drop(columns="strength")
    R.to_csv(OUT / "auc.csv", index=False)
    print(f"pitches {len(F)} (over {F.over.sum()}), pitchers {len(pitchers)}")
    for r in R.itertuples():
        print(f"{r.feature:24s} AUC {r.auc:.2f} [{r.lo:.2f},{r.hi:.2f}]  over {r.mean_over:+.1f}  normal {r.mean_normal:+.1f}")
    print("r(torso_anterior_tilt_fp, trunk_over_lead_br) = "
          f"{F.torso_anterior_tilt_fp.corr(F.trunk_over_lead_br):+.2f}; "
          f"r(tilt_fp, elbow_lead_br) = {F.torso_anterior_tilt_fp.corr(F.elbow_lead_br):+.2f}")


if __name__ == "__main__":
    main()
