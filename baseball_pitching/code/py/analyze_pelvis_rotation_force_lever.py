"""Pelvis axial rotation from hip joint FORCES acting at the hip joint centres (lever arm), compared with the
hip joint MOMENTS (analyze_pelvis_rotation_sources.py).

Power of a hip joint force on the pelvis:  F . v_hip = F . v_c + (r x F) . omega    (r = hip JC - c,
hip JC fixed in the pelvis).  The rotational part projected on the pelvis long axis,
  P_lever_z = (e_z . (r x F)) * (e_z . omega),
is the work that a push / pull at the hip does on pelvis axial rotation through the hip's offset from the
pelvis centre.  c = hip-JC midpoint (pelvis COM is not exported; sensitivity: c shifted +-3 cm along the
pelvis anterior axis).

Frames and checks (stop if any fails):
  R_pel = intrinsic ZYX of (pelvis_angle_z, _y, _x); left-handers R -> M R M, M = diag(1,-1,1)
          (validated in analyze_forward_lean_pelvis_vs_lumbar.py; re-checked here: R x-axis vs hip-to-hip
          landmark vector |median cos| >= 0.99).
  omega from dR/dt R^T; its pelvis-z component vs official pelvis_velo_z: |r| >= 0.99 per handedness.
  Force on pelvis in lab = R * diag(s) * <side>_hip_pelvis_force; signs s fitted per side x handedness so
          that F . v_hipJC reproduces the official pelvis-side JFP (= -<side>_hip_energy_transfer_jfp, sign also
          searched); r >= 0.95.
  Decomposition residual F.v_hip - [F.v_c + (r x F).omega] reported (rigidity of hip JCs in the pelvis).
Windows: PKH -> lead contact (lead_force_z > 10% BW, split only) -> FP (fp_poi_time) -> peak |pelvis_velo_z|
         -> BR.  Joint-moment z work is read from pelvis_rotation_sources_outputs/per_pitch.csv.
Outputs: pelvis_rotation_force_lever_outputs/{checks.csv, per_pitch.csv, budget.csv, speed.csv}
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FS = ROOT / "data/full_sig"
OUT = HERE / "pelvis_rotation_force_lever_outputs"
KEY = ["session_pitch", "time"]
MIR = np.diag([1.0, -1.0, 1.0])
NB = 2000
SIDES = ["rear", "lead"]
SHIFTS = {"c0": 0.0, "c_ant3": 0.03, "c_post3": -0.03}


def load():
    L = pd.read_csv(FS / "landmarks.csv", usecols=KEY + [f"{s}_hip_{a}" for s in SIDES for a in "xyz"])
    J = pd.read_csv(FS / "joint_angles.csv", usecols=KEY + ["pkh_time", "fp_poi_time", "BR_time"]
                    + [f"pelvis_angle_{a}" for a in "xyz"])
    V = pd.read_csv(FS / "joint_velos.csv", usecols=KEY + ["pelvis_velo_z"])
    Fm = pd.read_csv(FS / "forces_moments.csv", usecols=KEY + [f"{s}_hip_pelvis_force_{a}" for s in SIDES for a in "xyz"])
    E = pd.read_csv(FS / "energy_flow.csv", usecols=KEY + [f"{s}_hip_energy_transfer_jfp" for s in SIDES])
    d = (J.merge(L, on=KEY, validate="one_to_one").merge(V, on=KEY, validate="one_to_one")
         .merge(Fm, on=KEY, validate="one_to_one").merge(E, on=KEY, validate="one_to_one"))
    if len(d) != len(J):
        raise ValueError("exact time-key merge lost rows")
    return d


def frames(g, throws):
    t = g["time"].to_numpy(float)
    Rr = Rotation.from_euler("ZYX", g[["pelvis_angle_z", "pelvis_angle_y", "pelvis_angle_x"]].to_numpy(float),
                             degrees=True).as_matrix()
    R = np.einsum("ij,njk,kl->nil", MIR, Rr, MIR) if throws == "L" else Rr
    ax = g[[f"lead_hip_{a}" for a in "xyz"]].to_numpy(float) - g[[f"rear_hip_{a}" for a in "xyz"]].to_numpy(float)
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    cos = float(np.median(np.einsum("ij,ij->i", R[:, :, 0], ax)))
    W = np.einsum("nij,nkj->nik", np.gradient(R, t, axis=0), R)
    W = 0.5 * (W - np.transpose(W, (0, 2, 1)))
    om = np.column_stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]])
    return t, R, om, cos


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"]).set_index("session_pitch")
    meta = pd.read_csv(ROOT / "data/metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph", "session_mass_kg"])
    d = load()
    d = d[(d["time"] >= d["pkh_time"]) & (d["time"] <= d["BR_time"])].dropna()

    # pass 1: frames, omega check, per-frame quantities for sign fitting
    rec, cos_bad, store = [], [], {}
    for sp, g in d.groupby("session_pitch", sort=False):
        g = g.sort_values("time")
        th = poi.at[sp, "p_throws"]
        t, R, om, cos = frames(g, th)
        if abs(cos) < 0.99:
            cos_bad.append((sp, cos))
            continue
        ez = R[:, :, 2]
        wz = np.einsum("ij,ij->i", om, ez)
        hips = {s: g[[f"{s}_hip_{a}" for a in "xyz"]].to_numpy(float) for s in SIDES}
        vh = {s: np.gradient(hips[s], t, axis=0) for s in SIDES}
        store[sp] = (g, th, t, R, om, ez, wz, hips, vh)
        rec.append(pd.DataFrame({"session_pitch": sp, "p_throws": th, "wz_calc": np.degrees(wz),
                                 "wz_off": g["pelvis_velo_z"].to_numpy(float)}))
    if cos_bad:
        raise ValueError(f"pelvis frame vs hip axis failed for {len(cos_bad)} pitches, e.g. {cos_bad[:3]}")
    Wck = pd.concat(rec)
    checks = {"pitches": len(store)}
    for th in ["R", "L"]:
        m = Wck["p_throws"] == th
        r = np.corrcoef(Wck.loc[m, "wz_calc"], Wck.loc[m, "wz_off"])[0, 1]
        checks[f"omega_z_vs_official_{th}_r"] = round(r, 4)
        if abs(r) < 0.99:
            raise ValueError(f"omega_z vs pelvis_velo_z r = {r:.3f} for {th}")

    # lead contact (needed before sign fitting)
    Fp = pd.read_csv(FS / "force_plate.csv", usecols=["session_pitch", "time", "pkh_time", "lead_force_z"])
    mass = meta.set_index("session_pitch")["session_mass_kg"]
    tc = {}
    for sp, g in Fp.groupby("session_pitch"):
        if sp in mass.index:
            g = g[g["time"] >= g["pkh_time"].iloc[0]]
            hit = np.flatnonzero(g["lead_force_z"].to_numpy(float) > 0.1 * 9.81 * mass[sp])
            if len(hit):
                tc[sp] = g["time"].to_numpy(float)[hit[0]]

    # Force signs: official pelvis-side JFP = js * transfer_jfp ~= sum_i s_i F_i (R e_i . v_hip).
    # Rear: all PKH->BR frames.  Lead: lead-foot-in-air frames only (PKH -> contact).  After lead contact the
    # official lead JFP is ~1.7x smaller than F . v(landmark lead hip) (r ~ 0.89); a constant pelvis-fixed
    # hip-JC offset did not explain it (fitted offsets 6-100 cm, implausible), so the official lead JFP after
    # contact probably uses a different point velocity (e.g. thigh proximal end).  Signs are frame conventions
    # and do not change at contact; lead lever-arm results after contact are flagged as not JFP-validated.
    # Single pitches whose own reconstruction r < 0.8 (with the side/handedness signs) are excluded and
    # listed in excluded.csv; the pooled r of the remaining pitches must be >= 0.95.
    sgn, excluded = {}, {}
    for s in SIDES:
        for th in ["R", "L"]:
            cols, tgt, post_c, post_t, ids = [], [], [], [], []
            for sp, (g, th_, t, R, om, ez, wz, hips, vh) in store.items():
                if th_ != th or sp not in tc:
                    continue
                F = g[[f"{s}_hip_pelvis_force_{a}" for a in "xyz"]].to_numpy(float)
                C = F * np.einsum("nji,nj->ni", R, vh[s])       # F_i * (e_i . v)
                T = g[f"{s}_hip_energy_transfer_jfp"].to_numpy(float)
                m = (t < tc[sp]) if s == "lead" else np.ones(len(t), bool)
                cols.append(C[m])
                tgt.append(T[m])
                ids.append(sp)
                if s == "lead":
                    post_c.append(C[~m])
                    post_t.append(T[~m])
            C, T = np.vstack(cols), np.concatenate(tgt)
            best = None
            for js in (1.0, -1.0):
                for ss in product([1.0, -1.0], repeat=3):
                    c = (C * np.array(ss)).sum(axis=1)
                    mae = np.mean(np.abs(js * T - c))
                    if best is None or mae < best[0]:
                        best = (mae, np.array(ss), js, np.corrcoef(js * T, c)[0, 1])
            mae, ss, js, r_all = best
            sgn[(s, th)] = ss
            keep_c, keep_t = [], []
            for sp, c_, t_ in zip(ids, cols, tgt):
                pc = (c_ * ss).sum(axis=1)
                rp = np.corrcoef(js * t_, pc)[0, 1] if len(pc) > 2 else np.nan
                if not rp >= 0.8:
                    excluded[sp] = f"{s} hip JFP reconstruction r = {rp:.2f} ({'in air' if s == 'lead' else 'PKH-BR'})"
                else:
                    keep_c.append(pc)
                    keep_t.append(js * t_)
            r = np.corrcoef(np.concatenate(keep_t), np.concatenate(keep_c))[0, 1]
            checks[f"{s}_{th}_jfp_r_all_pitches"] = round(r_all, 4)
            checks[f"{s}_{th}_force_signs"] = str(tuple(int(x) for x in ss))
            checks[f"{s}_{th}_jfp_sign"] = int(js)
            checks[f"{s}_{th}_jfp_r"] = round(r, 4)
            if s == "lead":
                pc, pt_ = (np.vstack(post_c) * ss).sum(axis=1), js * np.concatenate(post_t)
                checks[f"lead_{th}_after_contact_r_diag"] = round(float(np.corrcoef(pt_, pc)[0, 1]), 4)
                checks[f"lead_{th}_after_contact_scale_diag"] = round(float(np.median(np.abs(pc)) / np.median(np.abs(pt_))), 3)
    checks["excluded_pitches"] = len(excluded)
    pd.Series(excluded, name="reason").rename_axis("session_pitch").to_csv(OUT / "excluded.csv")
    print("checks:", {k: v for k, v in checks.items() if k.endswith("_r") or "diag" in k or k == "excluded_pitches"})
    bad = [k for k, v in checks.items() if k.endswith("jfp_r") and v < 0.95]
    if bad:
        raise ValueError(f"JFP reconstruction below 0.95: {bad}; stop")
    rows, resid = [], []
    for sp, (g, th, t, R, om, ez, wz, hips, vh) in store.items():
        if sp not in tc or sp in excluded:
            continue
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        c0 =(hips["rear"] + hips["lead"]) / 2
        vc0 = np.gradient(c0, t, axis=0)
        srch = (t >= fp - 0.1) & (t <= br)
        tpk = t[np.flatnonzero(srch)[np.argmax(np.abs(wz[srch]))]]
        wins = {"pkh_contact": (t >= pkh) & (t <= min(tc[sp], fp)), "contact_fp": (t >= tc[sp]) & (t <= fp),
                "fp_peak": (t >= fp) & (t <= tpk), "peak_br": (t >= tpk) & (t <= br)}
        row = {"session_pitch": sp}
        for s in SIDES:
            F = np.einsum("nij,nj->ni", R, g[[f"{s}_hip_pelvis_force_{a}" for a in "xyz"]].to_numpy(float) * sgn[(s, th)])
            P_tot = np.einsum("ij,ij->i", F, vh[s])
            for cn, sh in SHIFTS.items():
                c = c0 + sh * R[:, :, 1]
                vc = vc0 + np.cross(om, sh * R[:, :, 1])
                r = hips[s] - c
                tau_z = np.einsum("ij,ij->i", np.cross(r, F), ez)
                P_lev = tau_z * wz
                if cn == "c0":
                    P_rot_all = np.einsum("ij,ij->i", np.cross(r, F), om)
                    P_tr = np.einsum("ij,ij->i", F, vc)
                    resid.append(np.median(np.abs(P_tot - P_tr - P_rot_all)) / (np.median(np.abs(P_tot)) + 1e-9))
                for wn, m in wins.items():
                    if m.sum() < 2:
                        row[f"{s}_lever_{cn}_{wn}_pos"] = row[f"{s}_lever_{cn}_{wn}_neg"] = 0.0
                        continue
                    row[f"{s}_lever_{cn}_{wn}_pos"] = float(np.trapezoid(np.maximum(P_lev[m], 0), t[m]))
                    row[f"{s}_lever_{cn}_{wn}_neg"] = float(np.trapezoid(np.minimum(P_lev[m], 0), t[m]))
                    if cn == "c0":
                        row[f"{s}_trans_{wn}_net"] = float(np.trapezoid(P_tr[m], t[m]))
                        # mean lever-arm torque about the long axis (N m), sign: + speeds up current rotation
                        row[f"{s}_tauz_{wn}_mean"] = float(np.mean(tau_z[m] * np.sign(wz[m])))
        rows.append(row)
    checks["decomp_residual_median_rel"] = round(float(np.median(resid)), 4)
    print("decomposition residual (median |res| / median |P|):", checks["decomp_residual_median_rel"])

    P = pd.DataFrame(rows).merge(meta, on="session_pitch", validate="one_to_one")
    mom = pd.read_csv(HERE / "pelvis_rotation_sources_outputs/per_pitch.csv")
    keep = ["session_pitch"] + [f"{s}_z_torque_{w}_{k}" for s in SIDES
                                for w in ["pkh_contact", "contact_fp", "fp_peak", "peak_br"] for k in ["pos", "neg"]]
    P = P.merge(mom[keep], on="session_pitch", validate="one_to_one")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    pd.Series(checks).to_csv(OUT / "checks.csv", header=["value"])

    A = P.drop(columns="session_pitch").groupby("session").mean()
    bud = []
    for wn in ["pkh_contact", "contact_fp", "fp_peak", "peak_br"]:
        for s in SIDES:
            rr = {"window": wn, "side": s,
                  "moment_net_j": (A[f"{s}_z_torque_{wn}_pos"] + A[f"{s}_z_torque_{wn}_neg"]).mean()}
            for cn in SHIFTS:
                rr[f"lever_{cn}_net_j"] = (A[f"{s}_lever_{cn}_{wn}_pos"] + A[f"{s}_lever_{cn}_{wn}_neg"]).mean()
            rr["lever_c0_pos_j"] = A[f"{s}_lever_c0_{wn}_pos"].mean()
            rr["lever_c0_neg_j"] = A[f"{s}_lever_c0_{wn}_neg"].mean()
            rr["translation_net_j"] = A[f"{s}_trans_{wn}_net"].mean()
            bud.append(rr)
    bud = pd.DataFrame(bud)
    bud.to_csv(OUT / "budget.csv", index=False)
    for r in bud.itertuples():
        print(f"{r.window:11s} {r.side:4s} moment {r.moment_net_j:+6.1f} | lever {r.lever_c0_net_j:+6.1f} "
              f"(+{r.lever_c0_pos_j:.1f}/{r.lever_c0_neg_j:.1f}; ant3 {r.lever_c_ant3_net_j:+.1f}, post3 "
              f"{r.lever_c_post3_net_j:+.1f}) | translation {r.translation_net_j:+6.1f}")

    y = A["pitch_speed_mph"].to_numpy()
    Wc = P.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    out = []
    for s in SIDES:
        for wn in ["pkh_contact", "fp_peak"]:
            k = f"{s}_lever_c0_{wn}"
            x = ((A[f"{k}_pos"] + A[f"{k}_neg"]) / A["session_mass_kg"]).to_numpy()
            xw = Wc[f"{k}_pos"] + Wc[f"{k}_neg"]
            bs = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
            out.append({"metric": f"{k}_net_per_kg", "r_between": np.corrcoef(x, y)[0, 1],
                        "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                        "r_within": np.corrcoef(xw, Wc["pitch_speed_mph"])[0, 1]})
    S = pd.DataFrame(out)
    S.to_csv(OUT / "speed.csv", index=False)
    for r in S.itertuples():
        print(f"{r.metric:34s} r {r.r_between:+.2f} ({r.lo:+.2f},{r.hi:+.2f}) within {r.r_within:+.2f}")


if __name__ == "__main__":
    main()
