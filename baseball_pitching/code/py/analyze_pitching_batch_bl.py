"""BL: Q1 where braking-driven trunk flexion goes; Q2 updated within-pitcher joint speed model; Q3 glove-shoulder abduction correlates.

Pre-stated definitions (fixed before running; no alternative windows/endpoints are tried)
Q1  x = landmark sagittal pitch-rate flexion (deg/s, q47 window slice(lo,cut), cut=(fp+mer)//2, lo=(fp+cut)//2;
        value = `flexion` of trunk_flexion_rate_redo_outputs/flexion_per_pitch.csv `flexion_new_rate_b`).
    outcomes (one each): peak_hand_m_s (glove per_pitch), br_wrist_m_s (q107), shoulder_transfer_Jkg and elbow_transfer_Jkg
        (= shoulder/elbow_transfer_fp_br per kg, glove per_pitch), mer_angle = POI max_shoulder_external_rotation,
        mer_br_ms = (BR_time - MER_time)*1000.  pitch_speed_mph is a reference row only (not ranked).
    statistic = WITHIN-pitcher partial r controlling mer_ms = (MER_time - fp_poi_time)*1000 (FP->MER duration), same r_row()
        (pitcher-cluster bootstrap 2000, seed 0) as BK.
    split-half (BK roster: sorted sessions, default_rng(0).permutation, 2 halves): the outcome with highest |r| in half 1
        (among the six) is tested in half 2 (same sign and half-2 95% CI excludes 0).
Q2  Model of 結論/細節/同投手內球速的聯合模型.md = batch W (11 predictors, within-pitcher centred, OLS, pitcher-grouped 5-fold CV, seed 0).
    Audit: none of the 11 W predictors is built from torso_velo_x (vx_sagittal_lean is landmark based; max_torso_rotational_velo is the
    scalar torso_velo_z peak), so replacement (a) is a no-op; the landmark flexion rate is instead ADDED.
    M0 = W (11).  M1 = M0 + landmark flexion.  M2 = M1 + br_glove_abd_deg + mer_glove_abd_deg (BK-confirmed q209 term and its control).
    M3 (sensitivity, outcome-side) = M2 + post_br_shoulder_absorb_J_kg + br_mir_ms (q210; post-release so it cannot be a cue the pitcher uses before release).
    All models on the same pitches (intersection); same fold assignment as W; bootstrap CI of CV R2 and paired delta vs M0 (pitcher draws seed 0, 2000).
Q3  y = br_glove_abd_deg (glove shoulder abduction at BR, glove_shoulder_angle_y).  x: torso_angle_y at BR_time, session_height_m (between only),
    w2_gsh_Wkg (glove-shoulder moment power per kg, fp_poi_time -> torso_velo_z peak; glove_arm_energy_source_outputs), stride_length (POI).
    Between = pitcher means, within = centred; plain Pearson r, pitcher-cluster bootstrap CI.  Exploratory.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_pitching_batch_bk as bk
import analyze_pitching_batch_w as w
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load

OUT = PY / "pitching_batch_bl_outputs"
BIG = Path(r"C:\Users\User\AppData\Local\Temp\claude\2f3c48915e220038\f7cf6827-1fac-4041-8918-61378ae1eb2f\scratchpad\sol_frames\bl")
BJ = PY / "pitching_batch_bj_outputs"
OUTCOMES = ["peak_hand_m_s", "br_wrist_m_s", "shoulder_transfer_Jkg", "elbow_transfer_Jkg", "mer_angle", "mer_br_ms"]


def rd(path, **kw):
    return pd.read_csv(path, dtype={ID: str}, **kw)


def build():
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, "max_shoulder_external_rotation", "stride_length").set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    ev = samples(poi, "joint_angles", (BR, MER), ("torso_angle_y", "torso_angle_y"), ("torso_lat_br", "torso_lat_mer"))
    d = poi.join(ev[["torso_lat_br", BR, MER]])
    d["mer_ms"] = (d[MER] - d[FP]) * 1000
    d["mer_br_ms"] = (d[BR] - d[MER]) * 1000
    d["mer_angle"] = d.max_shoulder_external_rotation
    d = d.join(rd(PY / "trunk_flexion_rate_redo_outputs/flexion_per_pitch.csv", usecols=[ID, "flexion_new_rate_b"]).set_index(ID)
               .rename(columns={"flexion_new_rate_b": "flexion"}))
    g = rd(PY / "pitching_batch_glove_outputs/per_pitch.csv", usecols=["session_pitch", "peak_hand_m_s", "shoulder_transfer_Jkg",
                                                                        "elbow_transfer_Jkg"]).set_index(ID)
    d = d.join(g).join(rd(PY / "pitching_batch_ao_outputs/q107_braking_pitches.csv", usecols=[ID, "br_wrist_m_s"]).set_index(ID))
    d = d.join(rd(BJ / "q209_br_glove_shoulder_abduction_speed_pitches.csv", usecols=[ID, "br_glove_abd_deg", "mer_glove_abd_deg"]).set_index(ID))
    d = d.join(rd(BJ / "q210_post_release_shoulder_absorption_speed_pitches.csv", usecols=[ID, "post_br_shoulder_absorb_J_kg", "br_mir_ms"]).set_index(ID))
    d = d.join(rd(PY / "glove_arm_energy_source_outputs/per_pitch.csv", usecols=[ID, "w2_gsh_Wkg"]).set_index(ID))
    h = rd(PY.parents[1] / "data/metadata.csv", usecols=[ID, "session_height_m"]).set_index(ID)
    d = d.join(h)
    # sanity: FP->MER duration equals the q47 table's mer_ms; per-kg transfer is consistent with the J transfer
    q47 = rd(bk.BIG / "redo_work/ab/q47_2_pose_pitches.csv", usecols=[ID, "mer_ms", "flexion"]).set_index(ID)
    j = d.join(q47, rsuffix="_q47", how="inner")
    assert np.allclose(j.mer_ms, j.mer_ms_q47, atol=1e-6) and np.allclose(j.flexion, j.flexion_q47, atol=1e-6)
    d["session"] = d.session.astype(int)
    return d


def half_info():
    ref = rd(BJ / "q209_br_glove_shoulder_abduction_speed_pitches.csv", usecols=[ID, "session"])
    return bk.halves(ref.session.unique())


def q1(d):
    h1, h2 = half_info()
    rows = []
    for name in [*OUTCOMES, SPEED]:
        sub = d[["session", "flexion", name, "mer_ms"]].dropna()
        rec = {"outcome": name, "ranked": name != SPEED}
        for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
            s = sub if sel is None else sub[sub.session.isin(sel)]
            r, lo, hi, npit, n = bk.r_row(s, "flexion", name, ("mer_ms",), "within")
            rec.update({f"{label}_r": r, f"{label}_lo": lo, f"{label}_hi": hi, f"{label}_pitchers": npit, f"{label}_pitches": n})
        plain = bk.r_row(sub, "flexion", name, (), "within")
        rec["all_plain_r"] = plain[0]
        rec["all_plain_lo"], rec["all_plain_hi"] = plain[1], plain[2]
        rows.append(rec)
    res = pd.DataFrame(rows)
    rk = res[res.ranked]
    top = rk.loc[rk.half1_r.abs().idxmax()]
    res["half1_top"] = res.outcome == top.outcome
    res["top_confirmed"] = [bool(o == top.outcome and np.sign(r.half1_r) == np.sign(r.half2_r) and (r.half2_lo > 0 or r.half2_hi < 0))
                            for o, r in zip(res.outcome, res.itertuples())]
    res.to_csv(OUT / "q1_flexion_outcomes.csv", index=False)
    for r in res.itertuples():
        print(f"Q1 {r.outcome:22s} within partial r={r.all_r:+.3f} [{r.all_lo:+.3f},{r.all_hi:+.3f}] n={r.all_pitches}/{r.all_pitchers} "
              f"h1={r.half1_r:+.3f} h2={r.half2_r:+.3f} [{r.half2_lo:+.3f},{r.half2_hi:+.3f}]{' <-top' if r.half1_top else ''}"
              f"{' CONFIRMED' if r.top_confirmed else ''}", flush=True)


def oof_cv(sessions, x_c, y_c):
    perm = np.random.default_rng(w.SEED).permutation(np.array(sorted(np.unique(sessions))))
    yhat = np.empty_like(y_c)
    for test in np.array_split(perm, w.N_FOLDS):
        te = np.isin(sessions, test)
        mu, sd = x_c[~te].mean(0), x_c[~te].std(0, ddof=0)
        a = np.column_stack([np.ones((~te).sum()), (x_c[~te] - mu) / sd])
        coef = np.linalg.lstsq(a, y_c[~te], rcond=None)[0]
        yhat[te] = np.column_stack([np.ones(te.sum()), (x_c[te] - mu) / sd]) @ coef
    return yhat


def q2(d):
    base = list(w.PREDICTORS)
    base_src = {n: s for n, _, s in w.SOURCES}
    wd, _ = w.check_and_load()
    wd = wd.set_index(ID)
    new = d[["flexion", "br_glove_abd_deg", "mer_glove_abd_deg", "post_br_shoulder_absorb_J_kg", "br_mir_ms"]]
    m = wd[[w.SESSION, w.OUTCOME, *base]].join(new, how="inner").dropna()
    assert len(m) == 402, len(m)
    models = {"M0_W11": base,
              "M1_plus_landmark_flexion": [*base, "flexion"],
              "M2_plus_glove_abduction": [*base, "flexion", "br_glove_abd_deg", "mer_glove_abd_deg"],
              "M3_sens_plus_post_release_absorption": [*base, "flexion", "br_glove_abd_deg", "mer_glove_abd_deg",
                                                       "post_br_shoulder_absorb_J_kg", "br_mir_ms"]}
    sess = m[w.SESSION].to_numpy()
    cols_all = list(dict.fromkeys(c for v in models.values() for c in v)) + [w.OUTCOME]
    cen = m[cols_all] - m.groupby(w.SESSION)[cols_all].transform("mean")
    ids = pd.Series(sess).astype(str)
    usess = sorted(np.unique(sess))
    pos = {s: np.where(sess == s)[0] for s in usess}
    draws = np.random.default_rng(w.SEED).integers(len(usess), size=(w.N_BOOT, len(usess)))
    y = cen[w.OUTCOME].to_numpy(float)
    idxs = [np.concatenate([pos[usess[k]] for k in dr]) for dr in draws]
    r2 = {}
    fitrows, coefrows = [], []
    for name, preds in models.items():
        x = cen[preds].to_numpy(float)
        yh = oof_cv(sess, x, y)
        cv = 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        b = np.array([1 - ((y[i] - yh[i]) ** 2).sum() / ((y[i] - y[i].mean()) ** 2).sum() for i in idxs])
        r2[name] = (cv, b)
        full = w.fit_within_stats(np.column_stack([x, y]))
        p = len(preds)
        in_r2 = full[4 * p]
        fitrows.append({"model": name, "n_predictors": p, "n_pitches": len(m), "n_pitchers": len(usess), "in_sample_r2": in_r2,
                        "cv5_r2": cv, "cv5_lo": np.quantile(b, .025), "cv5_hi": np.quantile(b, .975)})
        blocks = [np.column_stack([x, y])[pos[s]] for s in usess]
        boot = np.stack([w.fit_within_stats(np.concatenate([blocks[k] for k in dr])) for dr in draws])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, c in enumerate(preds):
            coefrows.append({"model": name, "term": c, "beta_mph_per_sd": full[2 * p + j], "lo": lo[2 * p + j], "hi": hi[2 * p + j],
                             "marginal_r": full[j], "partial_r": full[3 * p + j]})
    for f in fitrows:
        dl = r2[f["model"]][1] - r2["M0_W11"][1]
        f["delta_cv_vs_M0"] = r2[f["model"]][0] - r2["M0_W11"][0]
        f["delta_lo"], f["delta_hi"] = np.quantile(dl, [.025, .975])
    pd.DataFrame(fitrows).to_csv(OUT / "q2_model_cv.csv", index=False)
    pd.DataFrame(coefrows).to_csv(OUT / "q2_coefficients.csv", index=False)
    for f in fitrows:
        print(f"Q2 {f['model']:38s} p={f['n_predictors']:2d} in-R2={f['in_sample_r2']:.3f} CV-R2={f['cv5_r2']:+.3f} "
              f"[{f['cv5_lo']:+.3f},{f['cv5_hi']:+.3f}] dCV={f['delta_cv_vs_M0']:+.3f} [{f['delta_lo']:+.3f},{f['delta_hi']:+.3f}]", flush=True)
    cf = pd.DataFrame(coefrows)
    for model, term in (("M1_plus_landmark_flexion", "flexion"), ("M2_plus_glove_abduction", "br_glove_abd_deg"),
                        ("M2_plus_glove_abduction", "glove_pre_Wkg"),
                        ("M3_sens_plus_post_release_absorption", "post_br_shoulder_absorb_J_kg")):
        r = cf[(cf.model == model) & (cf.term == term)].iloc[0]
        print(f"Q2 coef {model[:2]} {term}: {r.beta_mph_per_sd:+.3f} mph/SD [{r.lo:+.3f},{r.hi:+.3f}]", flush=True)


def q3(d):
    rows = []
    y = "br_glove_abd_deg"
    for x in ("torso_lat_br", "session_height_m", "w2_gsh_Wkg", "stride_length"):
        sub = d[["session", y, x]].dropna()
        for mode in ("between", "within"):
            if mode == "within" and x == "session_height_m":
                continue
            r, lo, hi, npit, n = bk.r_row(sub, y, x, (), mode)
            rows.append({"x": x, "mode": mode, "r": r, "lo": lo, "hi": hi, "pitchers": npit, "pitches": n})
            print(f"Q3 {y} ~ {x:17s} {mode:7s} r={r:+.3f} [{lo:+.3f},{hi:+.3f}] n={n}/{npit}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "q3_glove_abduction.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    d = build()
    d.to_csv(BIG / "per_pitch.csv")
    q1(d)
    q2(d)
    q3(d)


if __name__ == "__main__":
    main()
