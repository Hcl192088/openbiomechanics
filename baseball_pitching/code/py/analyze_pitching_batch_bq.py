"""BQ: Q1 glove-arm timing FP->MER vs glove abduction -> peak hand speed; Q4 shoulder external-rotator eccentric load vs post-release
absorption -> speed; Q5 slim within-pitcher joint model.

Pre-stated definitions (fixed before running; no alternative windows/endpoints are tried)
Q1  gw_x(t) = glove_wrist_jc_x - thorax_prox_x (lab x toward home).  v = np.gradient(gw_x, t).  gl_t_ms = (t at min v within [fp_poi_time, MER_time]
    - fp_poi_time) * 1000 (time of peak backward = -x velocity relative to thorax).  Also record gl_vmin (that min v, m/s) and whether the minimum sits
    on a window edge (reported only; not used to change the definition).  gelb_mer = glove_elbow_angle_x at the MER_time frame (joint_angles; project
    dictionary: elbow_angle_x = flexion (+)).  gw_x, gw_z at MER as in BP.
    (i) partial r(br_glove_abd_deg, gl_t_ms | mer_glove_abd_deg), same for gelb_mer; (ii) partial r(gl_t_ms / gelb_mer, peak_hand_m_s | mer_glove_abd_deg);
    (iii) coefficient of br_glove_abd_deg in peak_hand ~ abd + mer_abd, then + gl_t_ms, + gelb_mer, + both, + both + gw_x + gw_z; ratio to base.
    Between = pitcher means, within = centred; pitcher-cluster bootstrap 2000, seed 0.
Q4  Shoulder IR/ER axis = upper-arm longitudinal axis z (README: shoulder_upper_arm_moment_z = moment about the upper arm long axis; shoulder_velo_z
    paired with it).  Validation first: three-axis power sum_k s_k * M_k(upper_arm) * radians(shoulder_velo_k) vs official shoulder_energy_generated over
    BR->MIR, signs s fixed per hand by the best of the 8 sign patterns on frame-level r (R: pattern found, L: pattern found), pass bar r >= .95 and
    NRMSE <= .10 as in batch AF.  P_z = s_z * M_z * radians(velo_z).  er_load = integral over BR->MIR of max(0, -P_z) dt / session_mass_kg (J/kg), same
    interpolated-endpoint trapezoid (`positive`) as q210 absorption.
    (i) partial r(post_br_shoulder_absorb_J_kg, er_load | br_mir_ms, br_wrist_m_s) between/within; r(er_load, speed | same controls);
    (ii) coefficient of absorption in speed ~ absorb + br_mir_ms + br_wrist_m_s, then + er_load; ratio.
Q5  Full model = W11 (M0 of batch BL, 402 pitches).  Rule (single pass): keep predictors whose within-pitcher pitcher-cluster bootstrap 95% CI (2000, seed 0) of
    the full-model mph/SD coefficient excludes 0; refit; compare grouped 5-fold CV R2 (same folds as W/BL) with paired pitcher-bootstrap CI of the delta.
    Sensitivity (selection-leak-free): inside each training fold, apply the same rule with 500 bootstrap draws (seed 0) on that fold's training pitchers only.
Q6  Axis check first: glove_shoulder_angle_x at fp_poi_time must equal POI glove_shoulder_horizontal_abduction_fp (corr >= .99, max abs diff reported).
    Then at BR_time: hab_br = glove_shoulder_angle_x, hab_mer = same axis at MER_time (horizontal abduction +), abd_br/abd_mer = glove_shoulder_angle_y
    (q209).  (a) speed ~ hab_br (+ hab_mer); (b) speed ~ abd_br + abd_mer + hab_br + hab_mer, coefficient of abd_br vs q209 base (speed ~ abd_br + abd_mer);
    (c) peak_hand ~ abd_br + abd_mer, then + hab_br + hab_mer: ratio of abd_br coefficient; also r(abd_br, hab_br | abd_mer, hab_mer).
    Between/within, pitcher bootstrap 2000 seed 0.  Speed = POI pitch_speed_mph (411 pitches where available).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_pitching_batch_bk as bk
import analyze_pitching_batch_w as w
from analyze_pitching_batch_ae import MASS
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_bl import oof_cv
from analyze_pitching_batch_bp import at_event, prow, ratios, rd, show
from analyze_pitching_batch_t import BR, FP, ID, MER, MIR, PY, SPEED, groups, positive, window

OUT = PY / "pitching_batch_bq_outputs"
BIG = Path(r"C:\Users\User\AppData\Local\Temp\claude\2f3c48915e220038\f7cf6827-1fac-4041-8918-61378ae1eb2f\scratchpad\sol_frames\bq")
BL = bk.BIG.parent / "bl" / "per_pitch.csv"
DATA = PY.parents[1] / "data"
ABS = "post_br_shoulder_absorb_J_kg"


# ---------------------------------------------------------------- Q1
def glove_timing():
    rows = {}
    for key, g in groups("landmarks", FP, MER, "glove_wrist_jc_x", "thorax_prox_x").items():
        t = g.time.to_numpy()
        i, j = event_frames(t, g[[FP, MER]].iloc[0].to_numpy())
        v = np.gradient((g.glove_wrist_jc_x - g.thorax_prox_x).to_numpy(), t)[i:j + 1]
        k = int(np.argmin(v))
        rows[key] = (1000 * (t[i + k] - t[i]), v[k], float(k in (0, len(v) - 1)))
    return pd.DataFrame(rows, index=["gl_t_ms", "gl_vmin", "gl_edge"]).T


def q1(d):
    x = d[["session", "br_glove_abd_deg", "mer_glove_abd_deg", "peak_hand_m_s"]].join(glove_timing())
    pts = ["glove_wrist_jc_x", "glove_wrist_jc_z", "thorax_prox_x", "thorax_prox_z"]
    v = at_event("landmarks", MER, pts)
    x["gw_x"] = v.glove_wrist_jc_x - v.thorax_prox_x
    x["gw_z"] = v.glove_wrist_jc_z - v.thorax_prox_z
    x["gelb_mer"] = at_event("joint_angles", MER, ["glove_elbow_angle_x"]).glove_elbow_angle_x
    x["mer_ms"] = (d[MER] - d[FP]) * 1000
    x.to_csv(BIG / "q1_per_pitch.csv")
    x = x.dropna()
    print(f"Q1 n={len(x)} gl_t_ms median {x.gl_t_ms.median():.0f} ms (IQR {x.gl_t_ms.quantile(.25):.0f}-{x.gl_t_ms.quantile(.75):.0f}); "
          f"edge-min share {x.gl_edge.mean():.2f}; gelb_mer mean {x.gelb_mer.mean():.1f} sd {x.gelb_mer.std():.1f}; "
          f"corr(gl_t_ms, mer_ms) {x.gl_t_ms.corr(x.mer_ms):+.2f}", flush=True)
    c = ("mer_glove_abd_deg",)
    rows = [prow(x, "br_glove_abd_deg", f, c, m) for f in ("gl_t_ms", "gelb_mer") for m in ("between", "within")]
    rows += [prow(x, f, "peak_hand_m_s", c, m) for f in ("gl_t_ms", "gelb_mer") for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q1_timing_r.csv", index=False)
    show("Q1r", rows)
    sets = [("base", []), ("plus_gl_t", ["gl_t_ms"]), ("plus_gelb", ["gelb_mer"]), ("plus_both", ["gl_t_ms", "gelb_mer"]),
            ("plus_both_gw", ["gl_t_ms", "gelb_mer", "gw_x", "gw_z"])]
    out = []
    for m in ("between", "within"):
        out += ratios(x, "peak_hand_m_s", ["br_glove_abd_deg", "mer_glove_abd_deg"], sets, "br_glove_abd_deg", m)
    pd.DataFrame(out).to_csv(OUT / "q1_timing_coef.csv", index=False)
    show("Q1c", out)


# ---------------------------------------------------------------- Q4
def er_load(poi):
    mom, vel = [f"shoulder_upper_arm_moment_{a}" for a in "xyz"], [f"shoulder_velo_{a}" for a in "xyz"]
    en = groups("energy_flow", BR, MIR, "shoulder_energy_generated")
    mo, ve = groups("forces_moments", *mom), groups("joint_velos", *vel)
    assert set(en) == set(mo) == set(ve)
    hand = rd(DATA / "poi/poi_metrics.csv", usecols=[ID, "p_throws"]).set_index(ID).p_throws
    # sign patterns chosen once from the pooled BR->MIR frames (8 patterns, best frame r), per hand
    frames = {}
    for key, e in en.items():
        a = e.merge(mo[key][["time", *mom]], on="time", validate="one_to_one").merge(ve[key][["time", *vel]], on="time", validate="one_to_one")
        br, mir = a[[BR, MIR]].iloc[0]
        m = (a.time >= br) & (a.time <= mir)
        y_, p_ = a.loc[m, "shoulder_energy_generated"].to_numpy(), a.loc[m, mom].to_numpy() * np.radians(a.loc[m, vel].to_numpy())
        if m.sum() < 3 or not (np.isfinite(y_).all() and np.isfinite(p_).all()):
            continue
        frames[key] = (y_, p_)
    import itertools
    sign, vrows = {}, []
    for h in "RL":
        ks = [k for k in frames if hand[k] == h]
        y = np.concatenate([frames[k][0] for k in ks])
        p = np.concatenate([frames[k][1] for k in ks])
        best = max(itertools.product([-1, 1], repeat=3), key=lambda s: np.corrcoef(p @ np.array(s), y)[0, 1])
        sign[h] = np.array(best, float)
        c = p @ sign[h]
        vrows.append({"hand": h, "pitches": len(ks), "frames": len(y), "signs_xyz": str(best), "frame_r": np.corrcoef(c, y)[0, 1],
                      "nrmse": np.sqrt(np.mean((c - y) ** 2) / np.mean(y ** 2)),
                      "z_axis_share_rms": np.sqrt(np.mean((p[:, 2]) ** 2)) / np.sqrt(np.mean(y ** 2))})
    v = pd.DataFrame(vrows)
    v["passed"] = (v.frame_r >= .95) & (v.nrmse <= .10)
    v.to_csv(OUT / "q4_validation.csv", index=False)
    for r in v.itertuples():
        print(f"Q4 validation {r.hand}: {r.pitches} pitches, signs {r.signs_xyz}, frame r {r.frame_r:.3f}, NRMSE {r.nrmse:.3f}, passed={r.passed}", flush=True)
    rows = {}
    for key, e in en.items():
        a = e.merge(mo[key][["time", *mom]], on="time").merge(ve[key][["time", *vel]], on="time")
        a["pz"] = sign[hand[key]][2] * a[mom[2]] * np.radians(a[vel[2]])
        br, mir = a[[BR, MIR]].iloc[0]
        try:
            t, p = window(a, br, mir, ["pz"])
        except (ValueError, AssertionError):
            continue
        rows[key] = positive(t, -p[:, 0])
    return pd.Series(rows, name="er_load_J")


def q4(d):
    mass = rd(DATA / "metadata.csv", usecols=[ID, MASS]).set_index(ID)[MASS]
    x = d[["session", SPEED, ABS, "br_mir_ms", "br_wrist_m_s"]].join(er_load(d).rename("er_load"))
    x["er_load"] = x.er_load / mass
    x.to_csv(BIG / "q4_per_pitch.csv")
    x = x.dropna()
    print(f"Q4 n={len(x)} er_load median {x.er_load.median():.3f} J/kg; absorb median {x[ABS].median():.3f}; corr(raw) {x.er_load.corr(x[ABS]):+.2f}", flush=True)
    c = ("br_mir_ms", "br_wrist_m_s")
    rows = [prow(x, ABS, "er_load", c, m) for m in ("between", "within")] + [prow(x, "er_load", SPEED, c, m) for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q4_load_r.csv", index=False)
    show("Q4r", rows)
    out = []
    for m in ("between", "within"):
        out += ratios(x, SPEED, [ABS, *c], [("base", []), ("plus_er_load", ["er_load"])], ABS, m)
    pd.DataFrame(out).to_csv(OUT / "q4_load_coef.csv", index=False)
    show("Q4c", out)


# ---------------------------------------------------------------- Q5
def fit_std(x, y):
    mu, sd = x.mean(0), x.std(0, ddof=0)
    a = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    return mu, sd, np.linalg.lstsq(a, y, rcond=None)[0]


def q5(d):
    base = list(w.PREDICTORS)
    wd, _ = w.check_and_load()
    m = wd.set_index(ID)[[w.SESSION, w.OUTCOME, *base]].dropna()
    assert len(m) == 402
    sess = m[w.SESSION].to_numpy()
    cen = m[base + [w.OUTCOME]] - m.groupby(w.SESSION)[base + [w.OUTCOME]].transform("mean")
    usess = sorted(np.unique(sess))
    pos = {s: np.where(sess == s)[0] for s in usess}
    draws = np.random.default_rng(w.SEED).integers(len(usess), size=(w.N_BOOT, len(usess)))
    y = cen[w.OUTCOME].to_numpy(float)
    xa = cen[base].to_numpy(float)
    p = len(base)
    blocks = [np.column_stack([xa, y])[pos[s]] for s in usess]
    full = w.fit_within_stats(np.column_stack([xa, y]))
    boot = np.stack([w.fit_within_stats(np.concatenate([blocks[k] for k in dr])) for dr in draws])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    beta = full[2 * p:3 * p]
    keep = [j for j in range(p) if lo[2 * p + j] > 0 or hi[2 * p + j] < 0]
    assert keep
    coef = pd.DataFrame({"term": base, "beta_mph_per_sd": beta, "lo": lo[2 * p:3 * p], "hi": hi[2 * p:3 * p], "kept_in_slim": [j in keep for j in range(p)]})
    coef.to_csv(OUT / "q5_coef.csv", index=False)
    print("Q5 kept:", [base[j] for j in keep], flush=True)
    idxs = [np.concatenate([pos[usess[k]] for k in dr]) for dr in draws]

    def cvr2(yh, i=slice(None)):
        return 1 - ((y[i] - yh[i]) ** 2).sum() / ((y[i] - y[i].mean()) ** 2).sum()

    yh_old, yh_slim = oof_cv(sess, xa, y), oof_cv(sess, xa[:, keep], y)
    # nested (selection inside each training fold)
    perm = np.random.default_rng(w.SEED).permutation(np.array(usess))
    yh_nest = np.empty_like(y)
    nsel = []
    for test in np.array_split(perm, w.N_FOLDS):
        te = np.isin(sess, test)
        tr_s = [s for s in usess if s not in set(test)]
        tb = [np.column_stack([xa, y])[pos[s]] for s in tr_s]
        dr = np.random.default_rng(w.SEED).integers(len(tr_s), size=(500, len(tr_s)))
        bt = np.stack([w.fit_within_stats(np.concatenate([tb[k] for k in r])) for r in dr])
        l, h = np.percentile(bt, [2.5, 97.5], axis=0)
        kj = [j for j in range(p) if l[2 * p + j] > 0 or h[2 * p + j] < 0]
        nsel.append([base[j] for j in kj])
        if not kj:
            yh_nest[te] = y[~te].mean()
            continue
        mu, sd, b = fit_std(xa[~te][:, kj], y[~te])
        yh_nest[te] = np.column_stack([np.ones(te.sum()), (xa[te][:, kj] - mu) / sd]) @ b
    res = {"old_full11": yh_old, "slim": yh_slim, "slim_nested": yh_nest}
    ref = np.array([cvr2(yh_old, i) for i in idxs])
    rows = []
    for name, yh in res.items():
        bt = np.array([cvr2(yh, i) for i in idxs])
        dl = bt - ref
        rows.append({"model": name, "n_predictors": {"old_full11": p, "slim": len(keep), "slim_nested": np.nan}[name], "cv5_r2": cvr2(yh),
                     "lo": np.quantile(bt, .025), "hi": np.quantile(bt, .975), "delta_vs_old": cvr2(yh) - cvr2(yh_old),
                     "delta_lo": np.quantile(dl, .025), "delta_hi": np.quantile(dl, .975)})
    pd.DataFrame(rows).to_csv(OUT / "q5_cv.csv", index=False)
    for r in rows:
        print(f"Q5 {r['model']:12s} CV-R2 {r['cv5_r2']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] delta {r['delta_vs_old']:+.3f} [{r['delta_lo']:+.3f},{r['delta_hi']:+.3f}]", flush=True)
    print("Q5 nested selections per fold:", nsel, flush=True)


def q6(d):
    from analyze_pitching_batch_ar import samples
    poi = rd(DATA / "poi/poi_metrics.csv", usecols=[ID, "session", SPEED, FP, "glove_shoulder_horizontal_abduction_fp"]).set_index(ID)
    fpv = at_event("joint_angles", FP, ["glove_shoulder_angle_x"]).glove_shoulder_angle_x
    j = poi.join(fpv).dropna()
    diff = (j.glove_shoulder_angle_x - j.glove_shoulder_horizontal_abduction_fp).abs()
    print(f"Q6 axis check n={len(j)} corr {j.glove_shoulder_angle_x.corr(j.glove_shoulder_horizontal_abduction_fp):.4f} max|diff| {diff.max():.3f} deg", flush=True)
    assert j.glove_shoulder_angle_x.corr(j.glove_shoulder_horizontal_abduction_fp) >= .99
    v = samples(poi[["session", SPEED, FP]], "joint_angles", (BR, MER), ("glove_shoulder_angle_x",) * 2, ("hab_br", "hab_mer"))
    x = poi[["session", SPEED]].join(v[["hab_br", "hab_mer"]]).join(d[["br_glove_abd_deg", "mer_glove_abd_deg", "peak_hand_m_s"]]).rename(
        columns={"br_glove_abd_deg": "abd_br", "mer_glove_abd_deg": "abd_mer"})
    x.to_csv(BIG / "q6_per_pitch.csv")
    xs = x.dropna(subset=[SPEED, "hab_br", "hab_mer", "abd_br", "abd_mer"])
    print(f"Q6 n={len(xs)} corr(abd_br, hab_br) {xs.abd_br.corr(xs.hab_br):+.2f}; hab_br mean {xs.hab_br.mean():+.1f} sd {xs.hab_br.std():.1f}", flush=True)
    out = []
    for m in ("between", "within"):
        out += ratios(xs, SPEED, ["abd_br", "abd_mer"], [("base_q209", []), ("plus_hab", ["hab_br", "hab_mer"])], "abd_br", m)
        out += ratios(xs, SPEED, ["hab_br"], [("hab_alone", [])], "hab_br", m)
        out += ratios(xs, SPEED, ["hab_br", "hab_mer"], [("hab_with_mer", [])], "hab_br", m)
    xp = xs.dropna(subset=["peak_hand_m_s"])
    for m in ("between", "within"):
        out += [dict(r, target="peak_hand") for r in ratios(xp, "peak_hand_m_s", ["abd_br", "abd_mer"], [("peakhand_base", []), ("peakhand_plus_hab", ["hab_br", "hab_mer"])], "abd_br", m)]
    pd.DataFrame(out).to_csv(OUT / "q6_hab_coef.csv", index=False)
    show("Q6c", out)
    rows = [prow(xs, "abd_br", "hab_br", ("abd_mer", "hab_mer"), m) for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q6_hab_r.csv", index=False)
    show("Q6r", rows)


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    d = rd(BL).set_index(ID)
    import sys
    for name, f in (("q1", q1), ("q4", q4), ("q5", q5), ("q6", q6)):
        if len(sys.argv) < 2 or name in sys.argv[1:]:
            f(d)


if __name__ == "__main__":
    main()
