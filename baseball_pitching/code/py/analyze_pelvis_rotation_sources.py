"""Where does pelvis rotation come from?  Rear-hip vs lead-hip torque about the pelvis long axis.

Context: Driveline (1.2 Pitching Mechanics, p32/p34) says hip rotation starts as the lead leg clears into
stride-foot contact and continues by inertial interaction torque, the back foot stays anchored and pushes
linearly. The rear-leg-tension view says the rear hip actively rotates the pelvis.

Method (same validated decomposition as analyze_pelvis_tilt_drivers.py, window widened to PKH -> BR):
  pelvis-side torque power at a hip, per axis = s_axis * M_hip(pelvis frame) * omega_pelvis(pelvis frame)
  signs fitted per side x handedness so that the 3-axis sum reproduces
  pelvis_<side>hip_seg_pwr - jsign * <side>_hip_energy_transfer_jfp (official Visual3D); must reach r >= 0.95.
  z component = torque power on pelvis axial rotation (+ = hip moment speeds up the current rotation).
  JFP (joint-force power into the pelvis at each hip, all directions) and the lumbar segment power
  (pelvis_thorax_seg_pwr) are reported as totals only - they are not resolved to the rotation axis.
Windows: PKH -> FP (FP = fp_poi_time), FP -> time of peak |pelvis_velo_z| (searched FP-100 ms .. BR),
         peak -> BR. If peak precedes FP, FP->peak is empty and noted.
Also: |pelvis_velo_z| at FP as share of its peak (how much rotation speed exists before landing).
Speed: athlete means, r with pitch speed (bootstrap CI), within-athlete r.
Outputs: pelvis_rotation_sources_outputs/{checks.csv, per_pitch.csv, budget.csv, speed.csv}
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "pelvis_rotation_sources_outputs"
NB = 2000
KEY = ["session_pitch", "time"]


def fit_signs(M, W, target):
    best = None
    for s in product([1.0, -1.0], repeat=3):
        c = (M * W * np.array(s)).sum(axis=1)
        mae = float(np.mean(np.abs(target - c)))
        if best is None or mae < best[2]:
            best = (np.array(s), float(np.corrcoef(target, c)[0, 1]), mae)
    return best[0], best[1]


def integ(p, t, m):
    if m.sum() < 2:
        return 0.0, 0.0
    return (float(np.trapezoid(np.maximum(p[m], 0), t[m])), float(np.trapezoid(np.minimum(p[m], 0), t[m])))


def main():
    OUT.mkdir(exist_ok=True)
    fs = ROOT / "data/full_sig"
    e = pd.read_csv(fs / "energy_flow.csv", usecols=KEY + ["pkh_time", "fp_poi_time", "BR_time",
                    "pelvis_leadhip_seg_pwr", "pelvis_rearhip_seg_pwr", "pelvis_thorax_seg_pwr",
                    "lead_hip_energy_transfer_jfp", "rear_hip_energy_transfer_jfp"])
    f = pd.read_csv(fs / "forces_moments.csv",
                    usecols=KEY + [f"{s}_hip_pelvis_moment_{a}" for s in ["lead", "rear"] for a in "xyz"])
    v = pd.read_csv(fs / "joint_velos.csv", usecols=KEY + [f"pelvis_velo_{a}" for a in "xyz"])
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"])
    meta = pd.read_csv(ROOT / "data/metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                           "session_mass_kg"])
    d = (e.merge(f, on=KEY, validate="one_to_one").merge(v, on=KEY, validate="one_to_one")
         .merge(poi, on="session_pitch", validate="many_to_one"))
    if len(d) != len(e):
        raise ValueError("exact time-key merge lost rows")
    d = d.sort_values(KEY)
    w = d[(d["time"] >= d["pkh_time"]) & (d["time"] <= d["BR_time"])].dropna().copy()

    Wv = np.radians(w[[f"pelvis_velo_{a}" for a in "xyz"]].to_numpy(float))
    checks = {"rows": len(w), "pitches": w["session_pitch"].nunique()}
    for side in ["lead", "rear"]:
        M = w[[f"{side}_hip_pelvis_moment_{a}" for a in "xyz"]].to_numpy(float)
        sp = w[f"pelvis_{side}hip_seg_pwr"].to_numpy(float)
        jfp = w[f"{side}_hip_energy_transfer_jfp"].to_numpy(float)
        pz, pj = np.full(len(w), np.nan), np.full(len(w), np.nan)
        for hand in ["R", "L"]:
            m = (w["p_throws"] == hand).to_numpy()
            best = None
            for js in (1.0, -1.0):
                s, r = fit_signs(M[m], Wv[m], sp[m] - js * jfp[m])
                if best is None or r > best[1]:
                    best = (s, r, js)
            s, r, js = best
            checks[f"{side}_{hand}_signs"] = str(tuple(int(x) for x in s))
            checks[f"{side}_{hand}_jfp_sign"] = int(js)
            checks[f"{side}_{hand}_r"] = round(r, 4)
            if r < 0.95:
                raise ValueError(f"{side} {hand}: STP reconstruction r = {r:.3f} < 0.95; stop")
            pz[m] = s[2] * M[m, 2] * Wv[m, 2]
            pj[m] = js * jfp[m]
        w[f"{side}_z_torque_pwr"] = pz
        w[f"{side}_jfp_pwr"] = pj
    print("sign checks r:", {k: v for k, v in checks.items() if k.endswith("_r")})

    # lead-foot contact (lead_force_z > 10% body weight, first crossing after PKH) - used only to split the
    # PKH -> FP window into lead-foot-in-air and contact-before-FP parts; it is not an analysis FP.
    F = pd.read_csv(fs / "force_plate.csv", usecols=["session_pitch", "time", "pkh_time", "lead_force_z"])
    mass = meta.set_index("session_pitch")["session_mass_kg"]
    tc = {}
    for sp_id, g in F.groupby("session_pitch"):
        if sp_id not in mass.index:
            continue
        g = g[g["time"] >= g["pkh_time"].iloc[0]]
        hit = np.flatnonzero(g["lead_force_z"].to_numpy(float) > 0.1 * 9.81 * mass[sp_id])
        if len(hit):
            tc[sp_id] = g["time"].to_numpy(float)[hit[0]]

    srcs = {"rear_z_torque": "rear_z_torque_pwr", "lead_z_torque": "lead_z_torque_pwr",
            "rear_jfp": "rear_jfp_pwr", "lead_jfp": "lead_jfp_pwr", "lumbar_total": "pelvis_thorax_seg_pwr"}
    rows = []
    for sp_id, g in w.groupby("session_pitch", sort=False):
        t = g["time"].to_numpy(float)
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        wz = g["pelvis_velo_z"].to_numpy(float)
        srch = (t >= fp - 0.1) & (t <= br)
        ipk = np.flatnonzero(srch)[np.argmax(np.abs(wz[srch]))]
        tpk = t[ipk]
        row = {"session_pitch": sp_id, "t_peak_ms": 1e3 * (tpk - fp),
               "wz_fp_share": abs(np.interp(fp, t, wz)) / abs(wz[ipk]), "wz_peak": abs(wz[ipk])}
        wins = {"pkh_fp": (t >= pkh) & (t <= fp), "fp_peak": (t >= fp) & (t <= tpk), "peak_br": (t >= tpk) & (t <= br)}
        c0 = tc.get(sp_id, np.nan)
        row["t_contact_ms"] = 1e3 * (c0 - fp)
        if not np.isnan(c0):
            wins["pkh_contact"] = (t >= pkh) & (t <= min(c0, fp))
            wins["contact_fp"] = (t >= c0) & (t <= fp)
        else:
            wins["pkh_contact"] = wins["contact_fp"] = np.zeros(len(t), bool)
            row["t_contact_ms"] = np.nan
        for wn, m in wins.items():
            for k, c in srcs.items():
                pos, neg = integ(g[c].to_numpy(float), t, m)
                row[f"{k}_{wn}_pos"], row[f"{k}_{wn}_neg"] = pos, neg
        rows.append(row)
    P = pd.DataFrame(rows).merge(meta, on="session_pitch", validate="one_to_one")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    pd.Series(checks).to_csv(OUT / "checks.csv", header=["value"])

    A = P.drop(columns="session_pitch").groupby("session").mean()
    print(f"pitches {len(P)} athletes {len(A)} | peak pelvis rotation {A.t_peak_ms.median():+.0f} ms rel FP "
          f"(IQR {A.t_peak_ms.quantile(.25):+.0f}..{A.t_peak_ms.quantile(.75):+.0f}); "
          f"|w_z| at FP = {A.wz_fp_share.median():.0%} of peak; peak-before-FP share {(P.t_peak_ms < 0).mean():.0%}")
    print(f"lead contact (10% BW) rel FP: median {P.t_contact_ms.median():+.0f} ms "
          f"(IQR {P.t_contact_ms.quantile(.25):+.0f}..{P.t_contact_ms.quantile(.75):+.0f}), missing {P.t_contact_ms.isna().sum()}")
    if P.t_contact_ms.isna().any():
        P = P[P.t_contact_ms.notna()]
        A = P.drop(columns="session_pitch").groupby("session").mean()
    WINS = ["pkh_contact", "contact_fp", "pkh_fp", "fp_peak", "peak_br"]
    bud = []
    for wn in WINS:
        for k in srcs:
            bud.append({"window": wn, "source": k, "pos_j": A[f"{k}_{wn}_pos"].mean(),
                        "neg_j": A[f"{k}_{wn}_neg"].mean(),
                        "net_j": (A[f"{k}_{wn}_pos"] + A[f"{k}_{wn}_neg"]).mean()})
    bud = pd.DataFrame(bud)
    bud.to_csv(OUT / "budget.csv", index=False)
    for wn in WINS:
        b = bud[bud.window == wn]
        print(f"{wn:8s} " + " | ".join(f"{r.source} +{r.pos_j:.0f}/{r.neg_j:.0f}" for r in b.itertuples()))

    # speed relations of the axial torque work
    y = A["pitch_speed_mph"].to_numpy()
    Wc = P.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    sp_rows = []
    feats = {f"{s}_z_torque_{wn}_net": (A[f"{s}_z_torque_{wn}_pos"] + A[f"{s}_z_torque_{wn}_neg"]) / A["session_mass_kg"]
             for s in ["rear", "lead"] for wn in ["pkh_contact", "contact_fp", "pkh_fp", "fp_peak"]}
    feats_w = {f"{s}_z_torque_{wn}_net": (Wc[f"{s}_z_torque_{wn}_pos"] + Wc[f"{s}_z_torque_{wn}_neg"])
               for s in ["rear", "lead"] for wn in ["pkh_contact", "contact_fp", "pkh_fp", "fp_peak"]}
    feats["wz_peak"], feats_w["wz_peak"] = A["wz_peak"], Wc["wz_peak"]
    feats["wz_fp_share"], feats_w["wz_fp_share"] = A["wz_fp_share"], Wc["wz_fp_share"]
    for k, x in feats.items():
        x = x.to_numpy()
        bs = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
        sp_rows.append({"metric": k, "per_kg": k.endswith("_net"), "r_between": np.corrcoef(x, y)[0, 1],
                        "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                        "r_within": np.corrcoef(feats_w[k], Wc["pitch_speed_mph"])[0, 1]})
    S = pd.DataFrame(sp_rows)
    S.to_csv(OUT / "speed.csv", index=False)
    for r in S.itertuples():
        print(f"{r.metric:24s} r {r.r_between:+.2f} ({r.lo:+.2f},{r.hi:+.2f}) within {r.r_within:+.2f}")


if __name__ == "__main__":
    main()
