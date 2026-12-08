"""'Hip goes sideways vs hip goes toward the plate' during the stride (2026-12-08).

The rater describes the qualitative `hip_extension` label as: bad = the hip travels sideways, good = the hip travels
toward the throwing direction.  analyze_hip_extension_direction.py only tested end-point / FP-instant directions
(net PKH->FP pelvis displacement, velocity direction at FP) and found nothing (AUC 0.37-0.61).  Here the whole path is
traced, because 'sideways first, then forward' can end at the same FP direction.

Window PKH (pkh_time) -> FP (fp_poi_time), resampled to 0..100 %.  Points: pelvis centre (mid rear_hip/lead_hip),
rear_hip, lead_hip.  Lab +x = home; lateral = lab y with + = throwing-arm side (RHP: -y; landmarks.csv not mirrored),
so + = glute / first-base side for a RHP seen from 2B, - = glove / toe side.  Positions relative to PKH, cm.
Per pitch, per point:
  lat_arm_max / lat_glove_max  max lateral excursion toward arm / glove side
  lat_50                       lateral offset at 50 % of PKH->FP
  dir_50                       atan2(lateral, forward) of the displacement at 50 % (deg; 0 = straight at home)
  lat_share_1st                mean |v_lat| / (|v_fwd| + |v_lat|) over the first half
  straightness                 straight PKH->FP distance / horizontal path length (1 = straight)
Label: AUC good vs bad (1 rater, 30 pitches), pitcher-cluster bootstrap CI; pointwise AUC of lateral offset over time.
Speed (all 100 pitchers): between r (pitcher means, bootstrap CI), partial | mass + height; within (mixed model).
Output: hip_path_lateral_outputs/{per_pitch.csv, label_auc.csv, pointwise_auc.csv, speed.csv}
        imgs/hip_path_top_view_label.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze_shoulder_transfer_within_cues import mixed
from recompute_transfer_torso_pkh_br import partial

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
IMG = HERE.parents[1] / "imgs"
LAB = HERE.parents[2] / "experiments/qualitative_mechanics/labels.csv"
OUT = HERE / "hip_path_lateral_outputs"
NB = 2000
PCT = np.linspace(0, 100, 101)
POINTS = {"pelvis": ("rear_hip", "lead_hip"), "rear_hip": ("rear_hip",), "lead_hip": ("lead_hip",)}
FEATS = ["lat_arm_max", "lat_glove_max", "lat_50", "dir_50", "lat_share_1st", "straightness"]


def traces():
    L = pd.read_csv(DATA / "full_sig/landmarks.csv", dtype={"session_pitch": str},
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time"]
                    + [f"{p}_{a}" for p in ("rear_hip", "lead_hip") for a in "xy"])
    hand = pd.read_csv(DATA / "poi/poi_metrics.csv", dtype={"session_pitch": str},
                       usecols=["session_pitch", "p_throws"]).set_index("session_pitch").p_throws
    rows, curves = [], {}
    for sp, g in L.groupby("session_pitch"):
        pkh, fp = g[["pkh_time", "fp_poi_time"]].iloc[0]
        if np.isnan([pkh, fp]).any():
            continue
        g = g.sort_values("time")
        t = g.time.to_numpy()
        s = -1.0 if hand[sp] == "R" else 1.0
        tt = pkh + (fp - pkh) * PCT / 100
        r = {"session_pitch": sp}
        for name, parts in POINTS.items():
            x = np.mean([np.interp(tt, t, g[f"{p}_x"]) for p in parts], axis=0)
            y = s * np.mean([np.interp(tt, t, g[f"{p}_y"]) for p in parts], axis=0)
            fx, ly = 100 * (x - x[0]), 100 * (y - y[0])
            vx, vy = np.gradient(fx), np.gradient(ly)
            seg = np.hypot(np.diff(fx), np.diff(ly)).sum()
            r.update({f"{name}_lat_arm_max": max(ly.max(), 0), f"{name}_lat_glove_max": max(-ly.min(), 0),
                      f"{name}_lat_50": ly[50], f"{name}_dir_50": np.degrees(np.arctan2(ly[50], fx[50])),
                      f"{name}_lat_share_1st": np.mean(np.abs(vy[:51]) / (np.abs(vx[:51]) + np.abs(vy[:51]) + 1e-9)),
                      f"{name}_straightness": np.hypot(fx[-1], ly[-1]) / seg})
            curves[(sp, name)] = (fx, ly)
        rows.append(r)
    return pd.DataFrame(rows), curves


def main():
    OUT.mkdir(exist_ok=True)
    P, curves = traces()
    meta = pd.read_csv(DATA / "metadata.csv", dtype={"session_pitch": str},
                       usecols=["session_pitch", "session", "pitch_speed_mph", "session_mass_kg", "session_height_m"])
    P = P.merge(meta, on="session_pitch")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    lab = pd.read_csv(LAB, dtype={"session_pitch": str, "pitcher_id": str})
    X = lab.loc[lab.hip_extension.isin(["good", "bad"]), ["session_pitch", "pitcher_id", "hip_extension"]] \
        .merge(P, on="session_pitch")
    y = (X.hip_extension == "good").to_numpy()
    pit = X.pitcher_id.unique()
    rng = np.random.default_rng(0)
    boot_idx = []
    while len(boot_idx) < NB:
        idx = np.concatenate([np.flatnonzero(X.pitcher_id == p) for p in rng.choice(pit, len(pit))])
        if len(set(y[idx])) == 2:
            boot_idx.append(idx)
    cols = [f"{n}_{f}" for n in POINTS for f in FEATS]
    rows = []
    for c in cols:
        v = X[c].to_numpy()
        bs = [roc_auc_score(y[i], v[i]) for i in boot_idx]
        rows.append(dict(feature=c, auc=roc_auc_score(y, v), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                         good=v[y].mean(), bad=v[~y].mean()))
    A = pd.DataFrame(rows)
    A["strength"] = (A.auc - .5).abs()
    A = A.sort_values("strength", ascending=False).drop(columns="strength")
    A.to_csv(OUT / "label_auc.csv", index=False)
    print(f"label pitches {len(X)} (good {y.sum()}, bad {(~y).sum()}), pitchers {len(pit)}; top cues:")
    for r in A.head(6).itertuples():
        print(f"  {r.feature:26s} AUC {r.auc:.2f} [{r.lo:.2f},{r.hi:.2f}] good {r.good:+6.1f} bad {r.bad:+6.1f}")

    # pointwise AUC of lateral offset over the stride
    pw = []
    for name in POINTS:
        M = np.array([curves[(sp, name)][1] for sp in X.session_pitch])
        pw.append(pd.Series([roc_auc_score(y, M[:, k]) for k in range(101)], index=PCT, name=name))
    PW = pd.concat(pw, axis=1)
    PW.to_csv(OUT / "pointwise_auc.csv")
    for name in POINTS:
        k = (PW[name] - .5).abs().idxmax()
        print(f"  pointwise lateral offset {name:8s}: strongest at {k:.0f}% AUC {PW.loc[k, name]:.2f}")

    # speed, all pitchers, for the three strongest label cues
    S = []
    for c in A.feature.head(3):
        G = P.groupby("session").mean(numeric_only=True)
        idx = np.random.default_rng(1).integers(0, len(G), (NB, len(G)))
        a, b = G[c].to_numpy(), G.pitch_speed_mph.to_numpy()
        rb = [np.corrcoef(a[i], b[i])[0, 1] for i in idx]
        w = mixed(P, "pitch_speed_mph", c)
        S.append(dict(feature=c, btw_r=np.corrcoef(a, b)[0, 1], lo=np.quantile(rb, .025), hi=np.quantile(rb, .975),
                      partial_mh=partial(G, c, "pitch_speed_mph", ["session_mass_kg", "session_height_m"]),
                      within_r=w["within_r"], within_p=w["p"], pop_median=P[c].median()))
    S = pd.DataFrame(S)
    S.to_csv(OUT / "speed.csv", index=False)
    for r in S.itertuples():
        print(f"  speed {r.feature:26s} btw r {r.btw_r:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] |m,h {r.partial_mh:+.2f} "
              f"within r {r.within_r:+.2f} p {r.within_p:.3f} (all-pitch median {r.pop_median:+.1f})")

    # top view of mean pelvis-centre path, good vs bad
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for lbl, col in [("good", "#2a6fdb"), ("bad", "#d1495b")]:
        sel = X.session_pitch[X.hip_extension == lbl]
        fx = np.mean([curves[(sp, "pelvis")][0] for sp in sel], axis=0)
        ly = np.mean([curves[(sp, "pelvis")][1] for sp in sel], axis=0)
        for sp in sel:
            ax.plot(curves[(sp, "pelvis")][0], curves[(sp, "pelvis")][1], color=col, lw=0.6, alpha=0.25)
        ax.plot(fx, ly, color=col, lw=2.2, label=f"{lbl} (n={len(sel)})")
        ax.plot(fx[50], ly[50], "o", color=col, ms=6)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("Toward home plate from PKH (cm)")
    ax.set_ylabel("Lateral from PKH (cm)\nArm/glute side (+) / Glove/toe side (-)")
    ax.set_title("Pelvis-centre path PKH->FP, top view (dot = 50% of stride)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(IMG / "hip_path_top_view_label.png")


if __name__ == "__main__":
    main()
