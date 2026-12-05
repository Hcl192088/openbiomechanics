"""Which 'counter-rotator' definition reproduces Thorne's 10/31/31/41/56 % by peak-HSS quintile (pitch level)?"""
import numpy as np
import pandas as pd

D = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")
p = pd.read_csv(D + "/poi/poi_metrics.csv", usecols=["session_pitch", "max_rotation_hip_shoulder_separation",
                                                    "torso_rotation_fp", "torso_rotation_min", "pelvis_rotation_fp"])
target = np.array([10, 31, 31, 41, 56])
p["q"] = pd.qcut(p.max_rotation_hip_shoulder_separation, 5, labels=False)
cands = {}
for th in range(-40, 21, 5):
    cands[f"torso_rotation_fp < {th}"] = p.torso_rotation_fp < th
for th in range(-70, -9, 5):
    cands[f"torso_rotation_min < {th}"] = p.torso_rotation_min < th
for th in range(-30, 31, 5):
    cands[f"torso_rotation_fp - pelvis_rotation_fp ... (torso behind pelvis by >{th+30})"] = \
        (p.pelvis_rotation_fp - p.torso_rotation_fp) > th + 30
res = []
for k, m in cands.items():
    pct = 100 * m.groupby(p.q).mean().to_numpy()
    res.append((np.abs(pct - target).mean(), k, np.round(pct).astype(int).tolist(), round(100 * m.mean(), 1)))
res.sort()
print("target", target.tolist())
for e, k, pct, overall in res[:3]:
    print(f"MAE {e:4.1f} | {k:60s} | {pct} | overall {overall}%")
