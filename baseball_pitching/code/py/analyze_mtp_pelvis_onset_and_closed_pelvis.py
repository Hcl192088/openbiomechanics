"""Two questions (2026-12-07):

Q1. "Pelvis starts rotating at MTP (elbow furthest back)."  No MTP definition exists in local materials, so
    MTP is operationalised three ways inside PKH -> MER_time (lab +x = toward home, all pitches):
      mtp_ha     : max shoulder_angle_x (horizontal abduction +), i.e. elbow furthest behind the shoulder line
                   relative to the trunk (joint angle, left-handers already mirrored)
      mtp_elb_pel: min of elbow_jc_x - pelvis centre x (pelvis centre = mean of rear_hip / lead_hip landmarks)
      mtp_elb_sh : min of elbow_jc_x - shoulder_jc_x (throwing elbow behind throwing shoulder along x)
    Pelvis rotation onset (pelvis_velo_z, PKH -> peak):
      on0  : last upward crossing of 0 deg/s before peak (pelvis starts turning toward home)
      on10 / on30 : last upward crossing of 10% / 30% of peak
      closed: time of min pelvis_angle_z in PKH -> FP (most closed)
    All times in ms relative to FP = fp_poi_time.  Report median gap (onset - MTP), and pitcher-level r of the two
    times (do they move together?) and of the gap with speed.

Q2. FP pelvis rotation < 30 deg ("too closed") pitchers were ~1.7 mph slower (see 肩髖分離的最佳範圍與收回速度).
    What else differs?  Pitcher means; pelvis_rotation_fp continuous r with candidate features and band means
    (<30 / 30-40 / >40).
Outputs: mtp_pelvis_onset_outputs/{per_pitch.csv, q1_timing.csv, q2_closed_pelvis.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "mtp_pelvis_onset_outputs"
NB = 2000


def cross_up(t, w, thr, ip):
    below = np.flatnonzero(w[:ip] < thr)
    if len(below) == 0 or below[-1] + 1 > ip:
        return np.nan
    k = below[-1]
    return t[k] + (thr - w[k]) / (w[k + 1] - w[k]) * (t[k + 1] - t[k])


def per_pitch():
    ev = ["pkh_time", "fp_poi_time", "MER_time", "BR_time"]
    J = pd.read_csv(DATA / "full_sig/joint_angles.csv",
                    usecols=["session_pitch", "time", *ev, "pelvis_angle_z", "shoulder_angle_x"])
    V = pd.read_csv(DATA / "full_sig/joint_velos.csv", usecols=["session_pitch", "time", "pelvis_velo_z"])
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "elbow_jc_x", "shoulder_jc_x", "rear_hip_x", "lead_hip_x"])
    d = J.merge(V, on=["session_pitch", "time"], validate="one_to_one").merge(
        L, on=["session_pitch", "time"], validate="one_to_one")
    rows = []
    for sp, g in d.groupby("session_pitch"):
        pkh, fp, mer, br = g[ev].iloc[0]
        if np.isnan([pkh, fp, mer, br]).any():
            continue
        g = g[(g.time >= pkh) & (g.time <= br)].sort_values("time")
        t = g.time.to_numpy()
        w = g.pelvis_velo_z.to_numpy()
        ip = int(np.argmax(w))
        m = (t <= mer)
        tm = t[m]
        elb_pel = (g.elbow_jc_x - (g.rear_hip_x + g.lead_hip_x) / 2).to_numpy()[m]
        elb_sh = (g.elbow_jc_x - g.shoulder_jc_x).to_numpy()[m]
        ha = g.shoulder_angle_x.to_numpy()[m]
        pre = t <= fp
        r = {"session_pitch": sp,
             "mtp_ha": tm[np.nanargmax(ha)], "mtp_elb_pel": tm[np.nanargmin(elb_pel)],
             "mtp_elb_sh": tm[np.nanargmin(elb_sh)],
             "on0": cross_up(t, w, 0.0, ip), "on10": cross_up(t, w, 0.1 * w[ip], ip),
             "on30": cross_up(t, w, 0.3 * w[ip], ip),
             "closed": t[pre][np.argmin(g.pelvis_angle_z.to_numpy()[pre])]}
        for k in list(r)[1:]:
            r[k] = 1e3 * (r[k] - fp)
        r["mer_ms"] = 1e3 * (mer - fp)
        r["max_ha_deg"] = np.nanmax(ha)
        rows.append(r)
    return pd.DataFrame(rows)


def boot_r(A, x, y, rng_idx):
    a, b = A[x].to_numpy(), A[y].to_numpy()
    ok = ~(np.isnan(a) | np.isnan(b))
    est = [np.corrcoef(a[i][ok[i]], b[i][ok[i]])[0, 1] for i in rng_idx]
    return np.corrcoef(a[ok], b[ok])[0, 1], *np.quantile(est, [0.025, 0.975])


def main():
    OUT.mkdir(exist_ok=True)
    P = per_pitch()
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv").drop(columns=["session", "pitch_speed_mph"], errors="ignore")
    poi = poi.merge(pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "pitch_speed_mph"]),
                    on="session_pitch", validate="one_to_one")
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "session_mass_kg",
                                                       "session_height_m"])
    P = P.merge(poi, on="session_pitch", validate="one_to_one").merge(meta, on="session_pitch", validate="one_to_one")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    num = P.select_dtypes("number").columns
    A = P.groupby("session")[list(num)].mean()
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    print(f"pitches {len(P)}, pitchers {len(A)}")

    # Q1
    rows = []
    for mtp in ["mtp_ha", "mtp_elb_pel", "mtp_elb_sh"]:
        for on in ["on0", "on10", "on30", "closed"]:
            gap = P[on] - P[mtp]
            A[f"gap_{on}_{mtp}"] = (A[on] - A[mtp])
            r_t, lo_t, hi_t = boot_r(A, mtp, on, idx)
            r_s, lo_s, hi_s = boot_r(A, f"gap_{on}_{mtp}", "pitch_speed_mph", idx)
            rows.append(dict(mtp=mtp, onset=on, mtp_med_ms=P[mtp].median(), onset_med_ms=P[on].median(),
                             gap_med_ms=gap.median(), gap_iqr_lo=gap.quantile(.25), gap_iqr_hi=gap.quantile(.75),
                             pct_within_30ms=(gap.abs() <= 30).mean(), r_times=r_t, r_times_lo=lo_t,
                             r_times_hi=hi_t, r_gap_speed=r_s, r_gap_speed_lo=lo_s, r_gap_speed_hi=hi_s))
    q1 = pd.DataFrame(rows)
    q1.to_csv(OUT / "q1_timing.csv", index=False)
    for x in ["mtp_ha", "mtp_elb_pel", "mtp_elb_sh", "on0", "on10", "on30", "closed"]:
        r, lo, hi = boot_r(A, x, "pitch_speed_mph", idx)
        print(f"Q1 {x:12s} median {P[x].median():+6.0f} ms  r_speed {r:+.2f} [{lo:+.2f},{hi:+.2f}]")
    for z in q1.itertuples():
        if z.onset in ("on0", "on10"):
            print(f"Q1 {z.onset}-{z.mtp}: gap {z.gap_med_ms:+.0f} [{z.gap_iqr_lo:+.0f},{z.gap_iqr_hi:+.0f}] "
                  f"|gap|<=30ms {z.pct_within_30ms:.0%}  r_times {z.r_times:+.2f}  r_gap_speed {z.r_gap_speed:+.2f}")

    # Q2
    feats = ["pitch_speed_mph", "torso_rotation_fp", "rotation_hip_shoulder_separation_fp",
             "max_rotation_hip_shoulder_separation", "max_pelvis_rotational_velo", "max_torso_rotational_velo",
             "stride_length", "stride_angle", "max_cog_velo_x", "pelvis_lateral_tilt_fp", "torso_lateral_tilt_fp",
             "lead_knee_extension_angular_velo_fp", "shoulder_horizontal_abduction_fp", "max_rear_hip_flexion",
             "glove_shoulder_horizontal_abduction_fp", "arm_slot", "on0", "on10", "closed", "mtp_ha",
             "session_height_m", "session_mass_kg"]
    A["band"] = pd.cut(A.pelvis_rotation_fp, [-np.inf, 30, 40, np.inf], labels=["lt30", "30_40", "gt40"],
                       right=False)
    rows = []
    for f in feats:
        r, lo, hi = boot_r(A, "pelvis_rotation_fp", f, idx)
        mb = A.groupby("band", observed=True)[f].mean()
        rows.append(dict(feature=f, r_pelvis_fp=r, lo=lo, hi=hi, **{f"mean_{b}": mb.get(b) for b in mb.index}))
    q2 = pd.DataFrame(rows)
    q2.to_csv(OUT / "q2_closed_pelvis.csv", index=False)
    # Does the <30 deg speed deficit survive adjustment?  w_m20f = pelvis_velo_z 20 frames before FP, from
    # analyze_early_pelvis_rotation_separation.py (run that first).
    import statsmodels.formula.api as smf
    w20 = pd.read_csv(HERE / "early_pelvis_rotation_separation_outputs/per_pitch.csv",
                      usecols=["session_pitch", "w_m20f"])
    A = A.join(P[["session_pitch", "session"]].merge(w20, on="session_pitch").groupby("session").w_m20f.mean())
    A["lt30"] = (A.pelvis_rotation_fp < 30).astype(int)
    adj = []
    for cov in ["", " + w_m20f", " + shoulder_horizontal_abduction_fp", " + lead_knee_extension_angular_velo_fp",
                " + torso_rotation_fp", " + on10"]:
        m = smf.ols("pitch_speed_mph ~ lt30" + cov, A).fit()
        ci = m.conf_int().loc["lt30"]
        adj.append(dict(covariate=cov.strip(" +") or "none", lt30_mph=m.params["lt30"], lo=ci[0], hi=ci[1],
                        p=m.pvalues["lt30"]))
        print(f"Q2 adj {adj[-1]['covariate']:38s} <30 effect {m.params['lt30']:+.2f} mph p={m.pvalues['lt30']:.3f}")
    pd.DataFrame(adj).to_csv(OUT / "q2_lt30_adjusted.csv", index=False)
    print("Q2 n per band:", A.band.value_counts().to_dict())
    for z in q2.itertuples():
        print(f"Q2 {z.feature:40s} r {z.r_pelvis_fp:+.2f} [{z.lo:+.2f},{z.hi:+.2f}]  "
              f"<30 {z.mean_lt30:7.1f} 30-40 {z.mean_30_40:7.1f} >40 {z.mean_gt40:7.1f}")


def elbow_behind_shoulder_checks():
    """Follow-up (2026-12-08) on mtp_elb_sh (time of elbow furthest behind throwing shoulder along lab x, ms rel FP):
    between-pitcher r with speed and co-moving metrics; speed ~ mtp_elb_sh + max torso velo + mass (pitcher means);
    within-pitcher mixed model with speed.  Run main() first (reads mtp_pelvis_onset_outputs/per_pitch.csv)."""
    import statsmodels.api as sm
    from analyze_shoulder_transfer_within_cues import mixed
    P = pd.read_csv(OUT / "per_pitch.csv")
    c = ["mtp_elb_sh", "pitch_speed_mph", "max_torso_rotational_velo", "max_shoulder_external_rotation", "mer_ms",
         "torso_rotation_fp", "shoulder_horizontal_abduction_fp", "session_mass_kg"]
    A = P.groupby("session")[c].mean()
    rows = [dict(test=f"between r with {k}", value=A.mtp_elb_sh.corr(A[k])) for k in c[1:]]
    m = sm.OLS(A.pitch_speed_mph, sm.add_constant(A[["mtp_elb_sh", "max_torso_rotational_velo",
                                                    "session_mass_kg"]])).fit()
    rows += [dict(test="speed ~ mtp + torso velo + mass: mtp coef (mph/ms)", value=m.params["mtp_elb_sh"]),
             dict(test="speed ~ mtp + torso velo + mass: mtp p", value=m.pvalues["mtp_elb_sh"])]
    w = mixed(P, "pitch_speed_mph", "mtp_elb_sh")
    rows += [dict(test="within r speed", value=w["within_r"]), dict(test="within mph per SD", value=w["per_sd"]),
             dict(test="within p", value=w["p"]), dict(test="within SD ms", value=w["x_within_sd"]),
             dict(test="median ms rel FP", value=P.mtp_elb_sh.median()), dict(test="median MER ms", value=P.mer_ms.median())]
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "q3_elbow_behind_shoulder.csv", index=False)
    for r in R.itertuples():
        print(f"Q3 {r.test:50s} {r.value:+.3f}")


if __name__ == "__main__":
    main()
    elbow_behind_shoulder_checks()
