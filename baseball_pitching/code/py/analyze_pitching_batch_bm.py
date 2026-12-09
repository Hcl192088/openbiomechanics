"""BM: Q1 ankle->lead-knee path; Q2 flexion->MER angle split-half; Q3 does torso lateral tilt / height absorb the glove-abduction speed
coefficient; Q5 lead braking & pelvis forward deceleration -> hand/pitch speed.

Pre-stated definitions (fixed before running)
Q1  Frozen BH q202 table (fp_lead_ankle_deg, fp_lead_knee_deg at fp_poi_time) + POI stride_length + metadata session_height_m.
    total  = coef of ankle in speed ~ ankle + stride (+ height, between only)         [knee omitted]
    direct = coef of ankle in speed ~ ankle + knee + stride (+ height, between only)
    a      = coef of ankle in knee ~ ankle + stride (+ height, between only); indirect = total - direct. Coefs per SD of the predictor.
    estimates(): between = pitcher means, within = centred; pitcher-cluster bootstrap 2000, seed 0.
Q2  Same definitions as BL Q1: x = landmark flexion rate (q47 window), y = POI max_shoulder_external_rotation, within partial r
    controlling mer_ms.  BK roster halves; confirmed = half1 and half2 same sign and half-2 95% CI excludes 0.
Q3  q209 model speed ~ br_glove_abd + mer_glove_abd (BJ).  Models: base; +torso_lat_br (torso_angle_y at BR, glove side +);
    +session_height_m (between only); +both (between only).  Report abduction coef and ratio to base on the identical sample.
    Split-half (BK roster) for the within base vs +tilt models only.
Q5  brake = brake_2 of q47_2_pose (2% onset definition, BK-confirmed), controls (onset_2_ms, mer_ms);
    pelvis forward deceleration = pelvis_slowing of q54, controls (mer_ms, pelvis_entry).
    outcomes: peak_hand_m_s, pitch_speed_mph.  Partial r between (pitcher means) and within; cluster bootstrap 2000 seed 0.
    Split-half (BK roster) for the within estimates; confirmed = same sign and half-2 CI excludes 0.
"""
import numpy as np
import pandas as pd

import analyze_pitching_batch_bk as bk
from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model, regression
from analyze_pitching_batch_t import ID, PY, SPEED

OUT = PY / "pitching_batch_bm_outputs"
BL = bk.BIG.parent / "bl" / "per_pitch.csv"
WORK = bk.BIG / "redo_work"
ANK, KNEE = "fp_lead_ankle_deg", "fp_lead_knee_deg"


def rd(p, **kw):
    return pd.read_csv(p, dtype={ID: str}, **kw)


def q1():
    a = rd(PY / "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv", usecols=[ID, "session", SPEED, ANK, KNEE])
    d = a.set_index(ID).join(rd(BL, usecols=[ID, "stride_length", "session_height_m"]).set_index(ID)).dropna()
    assert len(d) == 411
    rows = []
    for mode in ("between", "within"):
        ctrl = ["stride_length"] + (["session_height_m"] if mode == "between" else [])
        f = d[["session", SPEED, ANK, KNEE, *ctrl]]

        def metric(fr, ctrl=ctrl):
            tot = regression(fr, SPEED, [ANK, *ctrl])[ANK]
            dr = regression(fr, SPEED, [ANK, KNEE, *ctrl])
            ak = regression(fr, KNEE, [ANK, *ctrl])[ANK]
            return {"total": tot, "direct": dr[ANK], "a_ankle_to_knee": ak, "b_knee_to_speed": dr[KNEE], "indirect": tot - dr[ANK]}
        rows.append(estimates(f, mode, metric))
    r = pd.concat(rows, ignore_index=True)
    r.to_csv(OUT / "q1_ankle_knee_path.csv", index=False)
    for x in r.itertuples():
        print(f"Q1 {x.mode:7s} {x.term:16s} {x.estimate:+.3f} [{x.low:+.3f},{x.high:+.3f}] n={x.pitches}/{x.pitchers}", flush=True)


def split_r(d, a, b, controls, mode, h1, h2):
    rec = {}
    for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
        s = d if sel is None else d[d.session.isin(sel)]
        r, lo, hi, npit, n = bk.r_row(s, a, b, controls, mode)
        rec.update({f"{label}_r": r, f"{label}_lo": lo, f"{label}_hi": hi, f"{label}_pitchers": npit})
    rec["confirmed"] = bool(np.sign(rec["half1_r"]) == np.sign(rec["half2_r"]) and (rec["half2_lo"] > 0 or rec["half2_hi"] < 0))
    return rec


def q2(d, h1, h2):
    s = d[["session", "flexion", "mer_angle", "mer_ms"]].dropna()
    rec = {"question": "flexion->mer_angle", "mode": "within", **split_r(s, "flexion", "mer_angle", ("mer_ms",), "within", h1, h2)}
    pd.DataFrame([rec]).to_csv(OUT / "q2_flexion_mer_angle_split.csv", index=False)
    print(f"Q2 within r all={rec['all_r']:+.3f} [{rec['all_lo']:+.3f},{rec['all_hi']:+.3f}] h1={rec['half1_r']:+.3f} "
          f"h2={rec['half2_r']:+.3f} [{rec['half2_lo']:+.3f},{rec['half2_hi']:+.3f}] -> {'PASS' if rec['confirmed'] else 'FAIL'}", flush=True)


def q3(d, h1, h2):
    base = ["br_glove_abd_deg", "mer_glove_abd_deg"]
    specs = [("base", base, "between"), ("plus_tilt", [*base, "torso_lat_br"], "between"),
             ("plus_height", [*base, "session_height_m"], "between"),
             ("plus_tilt_height", [*base, "torso_lat_br", "session_height_m"], "between"),
             ("base", base, "within"), ("plus_tilt", [*base, "torso_lat_br"], "within")]
    dd = d[["session", SPEED, *dict.fromkeys(base + ["torso_lat_br", "session_height_m"])]].dropna()
    assert len(dd) == 411
    out, ref = [], {}
    for name, preds, mode in specs:
        for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
            if mode == "between" and label != "all":
                continue
            s = dd if sel is None else dd[dd.session.isin(sel)]
            r = estimates(s[["session", SPEED, *preds]], mode, model(SPEED, *preds))
            for t in ("br_glove_abd_deg", *[p for p in preds if p not in base]):
                x = r[r.term == t].iloc[0]
                out.append({"model": name, "mode": mode, "sample": label, "term": t, "estimate": x.estimate, "low": x.low,
                            "high": x.high, "pitchers": x.pitchers})
                if t == "br_glove_abd_deg":
                    ref[(mode, label, name)] = x.estimate
    res = pd.DataFrame(out)
    res["ratio_to_base"] = [ref[(m, s, n)] / ref[(m, s, "base")] if t == "br_glove_abd_deg" else np.nan
                            for m, s, n, t in zip(res["mode"], res["sample"], res.model, res.term)]
    res.to_csv(OUT / "q3_glove_abd_absorption.csv", index=False)
    for x in res.itertuples():
        ratio = "" if np.isnan(x.ratio_to_base) else f" ratio={x.ratio_to_base:.2f}"
        print(f"Q3 {x.mode:7s} {x.sample:5s} {x.model:16s} {x.term:18s} {x.estimate:+.3f} [{x.low:+.3f},{x.high:+.3f}]{ratio}", flush=True)


def q5(d, h1, h2):
    base = d[["session", SPEED, "peak_hand_m_s"]]
    b = rd(WORK / "ab/q47_2_pose_pitches.csv", usecols=[ID, "brake_2", "onset_2_ms", "mer_ms"]).set_index(ID)
    p = rd(WORK / "ac/q54_slowing_pitches.csv", usecols=[ID, "pelvis_slowing", "pelvis_entry", "mer_ms"]).set_index(ID)
    sets = {"brake_2": (base.join(b), ("onset_2_ms", "mer_ms")), "pelvis_slowing": (base.join(p), ("mer_ms", "pelvis_entry"))}
    rows = []
    for x, (frame, ctrl) in sets.items():
        for y in ("peak_hand_m_s", SPEED):
            s = frame[["session", x, y, *ctrl]].dropna()
            for mode in ("between", "within"):
                if mode == "between":
                    r, lo, hi, npit, n = bk.r_row(s, x, y, ctrl, mode)
                    rec = {"all_r": r, "all_lo": lo, "all_hi": hi, "all_pitchers": npit}
                else:
                    rec = split_r(s, x, y, ctrl, mode, h1, h2)
                rows.append({"x": x, "y": y, "mode": mode, "n_pitches": len(s), **rec})
                tail = (f" h1={rec['half1_r']:+.3f} h2={rec['half2_r']:+.3f} [{rec['half2_lo']:+.3f},{rec['half2_hi']:+.3f}]"
                        f"{' CONFIRMED' if rec['confirmed'] else ''}") if mode == "within" else ""
                print(f"Q5 {x:14s}->{y:15s} {mode:7s} r={rec['all_r']:+.3f} [{rec['all_lo']:+.3f},{rec['all_hi']:+.3f}] n={len(s)}{tail}",
                      flush=True)
    pd.DataFrame(rows).to_csv(OUT / "q5_braking_pelvis_decel_speed.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    d = rd(BL).set_index(ID)
    h1, h2 = bk.halves(d.session.unique())
    q1()
    q2(d, h1, h2)
    q3(d, h1, h2)
    q5(d, h1, h2)


if __name__ == "__main__":
    main()
