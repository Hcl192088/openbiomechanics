"""BO: Q1 lead foot progression angle from raw C3D heel/toe markers and the ankle-dorsiflexion link; Q2 glove abduction -> peak hand speed -> speed
split-half (between); Q3 glove abduction vs MER->BR change in thorax lateral tilt.

Pre-stated definitions (fixed before running)
Q1  Lead foot = LHEE/LTOE for RHP, RHEE/RTOE for LHP (raw C3D, 360 Hz, metres).  Frame = round(fp_poi_time*360) + 1 (coordinator's one-frame
    correction; a 0-frame version is stored as a sensitivity column only).  v = toe - heel in the lab x-y plane; foot_prog_deg =
    degrees(atan2(s*vy, vx)), s=+1 RHP, -1 LHP (y mirrored for LHP; +x toward home), so toe-out (glove side for RHP) is positive.
    Pitch 1031_3 excluded; pitches with non-finite heel/toe at that frame are excluded and counted.
    Statistic 1: partial r(fp_lead_ankle_deg, foot_prog | stride_length) between/within.  Statistic 2: between ankle coefficient in
    speed ~ ankle + knee + stride + height (-1.121) then + foot_prog, on the same sample, ratio.
    Statistic 3: own speed link: speed ~ foot_prog + stride_length (+ height, between only), between and within.
Q2  Between-pitcher only, BK roster halves (seed 0).  Sample = pitches with peak_hand_m_s (403).  Per half: total = coef of br_glove_abd in
    speed ~ abd + mer_abd; a = coef of abd in peak_hand ~ abd + mer_abd; direct = coef of abd in speed ~ abd + mer_abd + peak_hand;
    ratio = direct/total.  Confirmed = half-2 total and a have the same sign as half 1 with CIs excluding 0, and half-2 |ratio| < 0.5.
Q3  d_tilt = torso_angle_y(BR_time) - torso_angle_y(MER_time) (glove side +).  Partial r(br_glove_abd, d_tilt | mer_glove_abd) between/within,
    and the q209 speed coefficient with d_tilt added (ratio), between/within.
"""
import numpy as np
import pandas as pd
import ezc3d

import analyze_pitching_batch_bk as bk
from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model, regression
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import BR, FP, ID, MER, PY, SPEED, load

OUT = PY / "pitching_batch_bo_outputs"
BL = bk.BIG.parent / "bl" / "per_pitch.csv"
BIG = bk.BIG.parent / "bo"
DATA = PY.parents[1] / "data"
ANK, KNEE = "fp_lead_ankle_deg", "fp_lead_knee_deg"


def rd(p, **kw):
    return pd.read_csv(p, dtype={ID: str}, **kw)


def foot_prog():
    poi = rd(DATA / "poi/poi_metrics.csv", usecols=[ID, "p_throws", "fp_poi_time"]).set_index(ID)
    meta = rd(DATA / "metadata.csv", usecols=[ID, "user", "filename_new"]).set_index(ID)
    rows, bad = [], []
    for key in poi.index:
        if key == "1031_3":
            continue
        hand = poi.at[key, "p_throws"]
        c = ezc3d.c3d(str(DATA / "c3d" / f"{int(meta.at[key, 'user']):06d}" / meta.at[key, "filename_new"]))
        assert c["parameters"]["POINT"]["UNITS"]["value"][0] == "m"
        lab = [str(s).strip() for s in c["parameters"]["POINT"]["LABELS"]["value"]]
        side = "L" if hand == "R" else "R"
        # 3 pitches carry a "Skeleton_001_" prefix on the same marker names; matched by suffix and counted in the printed note
        def find(n):
            hits = [i for i, l in enumerate(lab) if l == n or l.endswith("_" + n)]
            assert len(hits) == 1, (key, n, hits)
            return hits[0]
        h, t = find(f"{side}HEE"), find(f"{side}TOE")
        pts = c["data"]["points"][:3]
        s = 1.0 if hand == "R" else -1.0
        rec = {ID: key}
        for tag, off in (("", 1), ("_f0", 0)):
            i = int(round(poi.at[key, "fp_poi_time"] * 360)) + off
            v = pts[:, t, i] - pts[:, h, i]
            ok = np.isfinite(v).all() and np.isfinite(pts[:, [h, t], i]).all() and abs(v[:2]).sum() > 0
            rec["foot_prog_deg" + tag] = np.degrees(np.arctan2(s * v[1], v[0])) if ok else np.nan
        if np.isnan(rec["foot_prog_deg"]):
            bad.append(key)
        rows.append(rec)
    out = pd.DataFrame(rows).set_index(ID)
    print(f"Q1 foot markers: {len(out)} pitches, non-finite {len(bad)}", flush=True)
    return out


def prow(d, x, y, ctrl, mode, tag=""):
    s = d[["session", x, y, *ctrl]].dropna()
    r, lo, hi, npit, n = bk.r_row(s, x, y, ctrl, mode)
    return {"x": x, "y": y, "mode": mode, "r": r, "lo": lo, "hi": hi, "pitchers": npit, "pitches": n}


def ratios(d, target, base_preds, add_sets, term, mode):
    rows, ref = [], None
    for label, add in add_sets:
        preds = [*base_preds, *add]
        x = estimates(d[["session", target, *preds]], mode, model(target, *preds))
        x = x[x.term == term].iloc[0]
        ref = x.estimate if ref is None else ref
        rows.append({"model": label, "mode": mode, "term": term, "estimate": x.estimate, "low": x.low, "high": x.high,
                     "ratio_to_base": x.estimate / ref, "pitches": x.pitches, "pitchers": x.pitchers})
    return rows


def show(tag, rows):
    for r in rows:
        est, lo, hi = (r["r"], r["lo"], r["hi"]) if "r" in r else (r["estimate"], r["low"], r["high"])
        ex = f" ratio={r['ratio_to_base']:.2f}" if "ratio_to_base" in r else ""
        print(f"{tag} {r['mode']:7s} {r.get('y', r.get('model', ''))!s:30s} {r.get('x', r.get('term'))!s:18s} {est:+.3f} [{lo:+.3f},{hi:+.3f}]{ex}", flush=True)


def q1(d):
    f = foot_prog()
    f.to_csv(BIG / "foot_prog.csv")
    print(f"Q1 foot_prog: median {f.foot_prog_deg.median():+.1f} IQR [{f.foot_prog_deg.quantile(.25):+.1f},{f.foot_prog_deg.quantile(.75):+.1f}] "
          f"corr 0-frame vs +1-frame {f[['foot_prog_deg','foot_prog_deg_f0']].corr().iloc[0,1]:.3f}", flush=True)
    a = rd(PY / "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv", usecols=[ID, "session", SPEED, ANK, KNEE]).set_index(ID)
    x = a.join(d[["stride_length", "session_height_m"]]).join(f[["foot_prog_deg"]]).dropna()
    print(f"Q1 sample {len(x)}/{x.session.nunique()}", flush=True)
    rows = [prow(x, ANK, "foot_prog_deg", ("stride_length",), m) for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q1_foot_prog_ankle_r.csv", index=False)
    show("Q1r", rows)
    base = [ANK, KNEE, "stride_length", "session_height_m"]
    out = ratios(x, SPEED, base, [("base", []), ("plus_foot_prog", ["foot_prog_deg"])], ANK, "between")
    pd.DataFrame(out).to_csv(OUT / "q1_ankle_coef.csv", index=False)
    show("Q1c", out)
    own = []
    for mode, ctrl in (("between", ["stride_length", "session_height_m"]), ("within", ["stride_length"])):
        r = estimates(x[["session", SPEED, "foot_prog_deg", *ctrl]], mode, model(SPEED, "foot_prog_deg", *ctrl))
        r = r[r.term == "foot_prog_deg"].iloc[0]
        own.append({"model": "speed~foot_prog+controls", "mode": mode, "term": "foot_prog_deg", "estimate": r.estimate, "low": r.low,
                    "high": r.high, "pitches": r.pitches, "pitchers": r.pitchers})
    pd.DataFrame(own).to_csv(OUT / "q1_foot_prog_speed.csv", index=False)
    show("Q1s", own)


def q2(d):
    x = d[["session", SPEED, "br_glove_abd_deg", "mer_glove_abd_deg", "peak_hand_m_s"]].dropna()
    h1, h2 = bk.halves(d.session.unique())
    rows = []
    for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
        s = x if sel is None else x[x.session.isin(sel)]
        base = ["br_glove_abd_deg", "mer_glove_abd_deg"]
        res = {}
        for name, target, preds in (("total", SPEED, base), ("a_path", "peak_hand_m_s", base), ("direct", SPEED, [*base, "peak_hand_m_s"]),
                                    ("b_path", SPEED, [*base, "peak_hand_m_s"])):
            r = estimates(s[["session", target, *preds]], "between", model(target, *preds))
            t = "peak_hand_m_s" if name == "b_path" else "br_glove_abd_deg"
            r = r[r.term == t].iloc[0]
            res[name] = r
            rows.append({"sample": label, "quantity": name, "estimate": r.estimate, "low": r.low, "high": r.high, "pitchers": r.pitchers})
        ratio = res["direct"].estimate / res["total"].estimate
        rows.append({"sample": label, "quantity": "ratio_direct_total", "estimate": ratio, "low": np.nan, "high": np.nan, "pitchers": res["total"].pitchers})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "q2_glove_abd_hand_speed_split.csv", index=False)
    g = lambda s, q: r[(r["sample"] == s) & (r.quantity == q)].iloc[0]
    ok = all(np.sign(g("half1", q).estimate) == np.sign(g("half2", q).estimate) and (g("half2", q).low > 0 or g("half2", q).high < 0)
             for q in ("total", "a_path")) and abs(g("half2", "ratio_direct_total").estimate) < .5
    for s in ("all", "half1", "half2"):
        print("Q2 " + s + " " + " | ".join(f"{q}={g(s, q).estimate:+.3f}" + ("" if np.isnan(g(s, q).low) else f"[{g(s, q).low:+.3f},{g(s, q).high:+.3f}]")
                                         for q in ("total", "a_path", "direct", "b_path", "ratio_direct_total")), flush=True)
    print("Q2 CONFIRMED" if ok else "Q2 NOT confirmed", flush=True)


def q3(d):
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP).set_index(ID, verify_integrity=True)
    v = samples(poi, "joint_angles", (BR, MER), ("torso_angle_y", "torso_angle_y"), ("t_br", "t_mer"))
    x = d[["session", SPEED, "br_glove_abd_deg", "mer_glove_abd_deg"]].join(((v.t_br - v.t_mer).rename("d_tilt")))
    assert x.notna().all().all() and len(x) == 411
    print(f"Q3 d_tilt mean {x.d_tilt.mean():+.2f} sd {x.d_tilt.std():.2f} deg", flush=True)
    rows = [prow(x, "br_glove_abd_deg", "d_tilt", ("mer_glove_abd_deg",), m) for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q3_glove_abd_tilt_change_r.csv", index=False)
    show("Q3r", rows)
    out = []
    for m in ("between", "within"):
        out += ratios(x, SPEED, ["br_glove_abd_deg", "mer_glove_abd_deg"], [("base", []), ("plus_d_tilt", ["d_tilt"])], "br_glove_abd_deg", m)
    pd.DataFrame(out).to_csv(OUT / "q3_speed_coef.csv", index=False)
    show("Q3c", out)


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    d = rd(BL).set_index(ID)
    q2(d)
    q3(d)
    q1(d)


if __name__ == "__main__":
    main()
