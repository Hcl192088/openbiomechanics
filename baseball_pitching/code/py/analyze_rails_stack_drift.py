"""Rails v2: the post's own definition (Baseball Performance Center, 'The WINDOW of Rotation (Rails)', 2026-06-19).

Claim: in the leg lift, head, torso and centre of mass are stacked on top of each other; carry that stacked position
down the mound and rotate to the target.  If pieces drift too far over the glute or leak out over the toes too early,
rotation goes where the weight shifted -> inconsistent command, timing and force transfer.

Seen from behind, the rails are the lateral (lab y) window.  Because the pitcher stands sideways at the set, lab y is
the toes <-> glute axis: chest/toes face 3B for a RHP, glute faces 1B.  After mirroring left-handers (landmarks.csv is
not mirrored) the throwing-arm side at BR is -y for RHP (checked in analyze_rails_lateral_window.py), which is the glute
side; the glove side is the toes side.  Here + = glute side.
No head landmark: thorax_prox (upper trunk) is the head/upper-torso proxy.  Mid-hip = mean of rear_hip and lead_hip.

Per pitch (PKH = pkh_time, FP = fp_poi_time, BR = BR_time; 360 Hz):
  stack_pkh            : thorax_prox y - COM y at PKH (m)  -> |.| = how un-stacked at the top of the leg lift
  stack_fp             : same at FP
  com_glute / com_toes : max COM shift toward glute / toes from its PKH position during PKH -> FP (m)
  top_glute / top_toes : same for thorax_prox
  com_drift_fp         : COM shift at FP (+ glute)
Outcomes:
  speed (between: pitcher means, partial | mass + height; within: mixed model)
  force transfer: PKH->BR positive shoulder transfer (肩部轉移的積分窗與同投手內來源)
  command proxy: release-point scatter = per-pitcher SD of throwing wrist y and z at BR (pitchers with >= 3 pitches),
                 and within pitcher |release deviation from own mean| vs |drift deviation from own mean|
  timing proxy : per-pitcher SD of FP->BR duration
Output: rails_stack_drift_outputs/{per_pitch.csv, speed_transfer.csv, consistency.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_shoulder_transfer_within_cues import mixed, window_transfers
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "rails_stack_drift_outputs"
NB = 2000
FEATS = ["stack_pkh_abs", "stack_fp_abs", "stack_pkh", "stack_fp", "com_glute", "com_toes", "top_glute", "top_toes",
         "com_drift_fp"]


def per_pitch():
    ys = ["thorax_prox_y", "centerofmass_y", "rear_hip_y", "lead_hip_y", "wrist_jc_y"]
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time", "wrist_jc_z"] + ys)
    hand = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"]).set_index(
        "session_pitch").p_throws
    rows = []
    for sp, g in L.groupby("session_pitch"):
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        if np.isnan([pkh, fp, br]).any():
            continue
        g = g.sort_values("time")
        t = g.time.to_numpy()
        # mirror L to R convention, then flip so + = glute side (RHP glute side is -y)
        s = (-1.0 if hand[sp] == "L" else 1.0) * -1.0
        Y = {c: s * g[c].to_numpy() for c in ys}
        i0, i1, i2 = (int(np.argmin(np.abs(t - v))) for v in (pkh, fp, br))
        com, top = Y["centerofmass_y"], Y["thorax_prox_y"]
        dc, dt = com[i0:i1 + 1] - com[i0], top[i0:i1 + 1] - top[i0]
        rows.append(dict(session_pitch=sp, stack_pkh=top[i0] - com[i0], stack_fp=top[i1] - com[i1],
                         com_glute=max(dc.max(), 0), com_toes=max(-dc.min(), 0),
                         top_glute=max(dt.max(), 0), top_toes=max(-dt.min(), 0), com_drift_fp=dc[-1],
                         rel_y=Y["wrist_jc_y"][i2], rel_z=g.wrist_jc_z.to_numpy()[i2], fp_br_ms=1e3 * (br - fp)))
    P = pd.DataFrame(rows)
    P["stack_pkh_abs"] = P.stack_pkh.abs()
    P["stack_fp_abs"] = P.stack_fp.abs()
    return P


def boot_r(A, x, y, idx):
    a, b = A[x].to_numpy(), A[y].to_numpy()
    return np.corrcoef(a, b)[0, 1], *np.quantile([np.corrcoef(a[i], b[i])[0, 1] for i in idx], [.025, .975])


def main():
    OUT.mkdir(exist_ok=True)
    P = per_pitch()
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    P = P.merge(meta, on="session_pitch").merge(window_transfers()[["session_pitch", "tr_pkh_br"]], on="session_pitch")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    print(f"pitches {len(P)} pitchers {P.session.nunique()}; medians (m): " + ", ".join(
        f"{f} {P[f].median():+.3f}" for f in FEATS))
    A = P.groupby("session").mean(numeric_only=True)
    A["tr_kg"] = A.tr_pkh_br / A.session_mass_kg
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for f in FEATS:
        r, lo, hi = boot_r(A, f, "pitch_speed_mph", idx)
        ws = mixed(P, "pitch_speed_mph", f)
        wt = mixed(P.dropna(subset=["tr_pkh_br"]), "tr_pkh_br", f)
        rows.append(dict(feature=f, btw_r_speed=r, lo=lo, hi=hi,
                         btw_partial_speed=partial(A, f, "pitch_speed_mph", ["session_mass_kg", "session_height_m"]),
                         btw_r_transfer_kg=A[f].corr(A.tr_kg), within_r_speed=ws["within_r"],
                         within_speed_mph_per_sd=ws["per_sd"], within_speed_p=ws["p"],
                         within_r_transfer=wt["within_r"], within_transfer_J_per_sd=wt["per_sd"],
                         within_transfer_p=wt["p"]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "speed_transfer.csv", index=False)
    for r in R.itertuples():
        print(f"{r.feature:14s} speed btw {r.btw_r_speed:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] |m,h {r.btw_partial_speed:+.2f}"
              f" win {r.within_speed_mph_per_sd:+.3f} mph/SD p {r.within_speed_p:.3f} | transfer btw/kg "
              f"{r.btw_r_transfer_kg:+.2f} win {r.within_r_transfer:+.2f} p {r.within_transfer_p:.3f}")

    # command / timing proxies
    G = P.groupby("session")
    C = pd.DataFrame({"n": G.size(), "rel_sd_y_cm": 100 * G.rel_y.std(), "rel_sd_z_cm": 100 * G.rel_z.std(),
                      "fp_br_sd_ms": G.fp_br_ms.std()})
    for f in ["com_glute", "com_toes", "top_glute", "top_toes", "com_drift_fp", "stack_fp"]:
        C[f + "_mean"] = G[f].mean()
        C[f + "_sd"] = G[f].std()
    C["drift_abs_mean"] = G.com_drift_fp.apply(lambda v: v.abs().mean())
    C["stack_fp_abs_mean"] = G.stack_fp_abs.mean()
    C = C[C.n >= 3]
    rows = []
    for y in ["rel_sd_y_cm", "rel_sd_z_cm", "fp_br_sd_ms"]:
        for x in ["com_glute_mean", "com_toes_mean", "top_glute_mean", "top_toes_mean", "drift_abs_mean",
                  "stack_fp_abs_mean", "com_drift_fp_sd", "top_glute_sd", "top_toes_sd", "stack_fp_sd"]:
            rows.append(dict(level="between (pitchers n>=3)", y=y, x=x, r=C[x].corr(C[y]), n=len(C)))
    # within: does a pitch that drifts unlike usual land its release point farther from usual?
    D = P[P.session.isin(C.index)].copy()
    for c in ["rel_y", "rel_z", "com_drift_fp", "stack_fp", "top_glute", "top_toes"]:
        D[c + "_dev"] = D[c] - D.groupby("session")[c].transform("mean")
    D["rel_dist_cm"] = 100 * np.hypot(D.rel_y_dev, D.rel_z_dev)
    for x in ["com_drift_fp_dev", "stack_fp_dev", "top_glute_dev", "top_toes_dev"]:
        rows.append(dict(level="within |deviation|", y="rel_dist_cm", x=x, r=D[x].abs().corr(D.rel_dist_cm),
                         n=len(D)))
        rows.append(dict(level="within signed", y="rel_y_dev", x=x, r=D[x].corr(D.rel_y_dev), n=len(D)))
    # translation only (slope ~1: hand shifts as much as the body) or amplified (slope > 1: rotation direction changes)?
    for x in ["com_drift_fp_dev", "top_glute_dev"]:
        b = np.polyfit(D[x], D.rel_y_dev, 1)[0]
        rows.append(dict(level="within slope (m/m)", y="rel_y_dev", x=x, r=b, n=len(D)))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "consistency.csv", index=False)
    print(f"release SD median: y {C.rel_sd_y_cm.median():.1f} cm, z {C.rel_sd_z_cm.median():.1f} cm; "
          f"FP->BR SD {C.fp_br_sd_ms.median():.1f} ms ({len(C)} pitchers)")
    for r in K.itertuples():
        if abs(r.r) >= 0.15 or r.level != "between (pitchers n>=3)":
            print(f"{r.level:24s} {r.y:12s} ~ {r.x:20s} r {r.r:+.2f} (n {r.n})")


if __name__ == "__main__":
    main()
