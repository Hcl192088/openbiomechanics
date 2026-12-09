"""BN: Q1 what the post-release shoulder absorption shares; Q3 source of the between-pitcher ankle-dorsiflexion link; Q4 downstream of glove abduction.

Pre-stated definitions (fixed before running)
Q1  y = post_br_shoulder_absorb_J_kg (q210).  Candidates, one definition each:
      mer_angle (POI max_shoulder_external_rotation), mer_br_ms (BR_time-MER_time), session_mass_kg (between only; constant within pitcher),
      arm_decel = (v_wrist(BR) - v_wrist(MIR)) / (MIR_time - BR_time) in m/s^2, v = |central-difference velocity| of landmark wrist_jc at the nearest frame.
    Statistic 1: partial r(absorption, candidate | br_mir_ms, br_wrist_m_s), between (pitcher means) and within; cluster bootstrap 2000 seed 0.
    Statistic 2: speed ~ absorb + br_mir_ms + br_wrist_m_s (BK model) vs the same + all candidates; ratio of the absorption coefficient
      (between: with mass; within: without mass).
Q3  Between-pitcher link is the BJ q211 model speed ~ ankle + knee + stride + height (ankle -0.95 total w/o knee, -1.12 with knee).
    Candidates at fp_poi_time: stride_angle (POI, + = cross-body), step_width = |lead_ankle_jc_y - rear_ankle_jc_y| (landmarks, mirror invariant, m),
    foot_axial = lead_ankle_angle_z (ankle joint axial rotation, the only foot-orientation quantity in the data: there are no toe/heel markers, so
    true foot progression angle is NOT derivable; this is a proxy relative to the shank).
    Statistic 1: partial r(ankle, candidate | stride_length), between and within.  Statistic 2: between ankle coefficient in
    speed ~ ankle + knee + stride + height, then + each candidate one at a time; ratio to the base -1.121.
Q4  x = br_glove_abd_deg (control mer_glove_abd_deg).  Downstream y: max_torso_rotational_velo (POI), avg_close (separation closing speed,
    pitching_batch_glove_outputs per_pitch), peak_hand_m_s.  Statistic 1: partial r(x, y | mer_glove_abd_deg) between and within.
    Statistic 2: q209 speed coefficient (speed ~ abd + mer_abd) vs + each y one at a time and + all three; ratio, between and within.
"""
import numpy as np
import pandas as pd

import analyze_pitching_batch_bk as bk
from analyze_pitching_batch_ae import WRIST, estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model, velocity
from analyze_pitching_batch_ar import samples
from analyze_pitching_batch_t import BR, FP, ID, MIR, PY, SPEED, groups, load

OUT = PY / "pitching_batch_bn_outputs"
BL = bk.BIG.parent / "bl" / "per_pitch.csv"
BIG = bk.BIG.parent / "bn"
ANK, KNEE = "fp_lead_ankle_deg", "fp_lead_knee_deg"


def rd(p, **kw):
    return pd.read_csv(p, dtype={ID: str}, **kw)


def arm_decel(index):
    rows = {}
    for key, g in groups("landmarks", MIR, BR, *WRIST).items():
        t = g.time.to_numpy()
        i, j = event_frames(t, g[[BR, MIR]].iloc[0].to_numpy())
        p = g[WRIST].to_numpy()
        a, b = np.linalg.norm(velocity(p, t, i)), np.linalg.norm(velocity(p, t, j))
        assert t[j] > t[i]
        rows[key] = (a - b) / (t[j] - t[i])
    s = pd.Series(rows, name="arm_decel")
    assert set(s.index) == set(index)
    return s


def prow(d, x, y, ctrl, mode):
    s = d[["session", x, y, *ctrl]].dropna()
    r, lo, hi, npit, n = bk.r_row(s, x, y, ctrl, mode)
    return {"x": x, "y": y, "mode": mode, "r": r, "lo": lo, "hi": hi, "pitchers": npit, "pitches": n}


def coef_ratio(d, target, base_preds, add_sets, term, mode):
    rows, ref = [], None
    for label, add in add_sets:
        preds = [*base_preds, *add]
        s = d[["session", target, *preds]]
        r = estimates(s, mode, model(target, *preds))
        x = r[r.term == term].iloc[0]
        ref = x.estimate if ref is None else ref
        rows.append({"model": label, "mode": mode, "term": term, "estimate": x.estimate, "low": x.low, "high": x.high,
                     "ratio_to_base": x.estimate / ref, "pitches": x.pitches, "pitchers": x.pitchers})
    return rows


def show(tag, rows):
    for r in rows:
        extra = f" ratio={r['ratio_to_base']:.2f}" if "ratio_to_base" in r else ""
        est = r["r"] if "r" in r else r["estimate"]
        lo = r["lo"] if "lo" in r else r["low"]
        hi = r["hi"] if "hi" in r else r["high"]
        name = r.get("y", r.get("model"))
        print(f"{tag} {r['mode']:7s} {str(r.get('x', r.get('term'))):18s} {name:34s} {est:+.3f} [{lo:+.3f},{hi:+.3f}]{extra}", flush=True)


def q1(d):
    mass = rd(PY.parents[1] / "data/metadata.csv", usecols=[ID, "session_mass_kg"]).set_index(ID)
    d = d.join(mass).join(arm_decel(d.index))
    y, ctrl = "post_br_shoulder_absorb_J_kg", ("br_mir_ms", "br_wrist_m_s")
    rows = []
    for cand in ("mer_angle", "mer_br_ms", "arm_decel", "session_mass_kg"):
        for mode in ("between", "within"):
            if cand == "session_mass_kg" and mode == "within":
                continue
            rows.append(prow(d, y, cand, ctrl, mode))
    pd.DataFrame(rows).to_csv(OUT / "q1_absorption_shared.csv", index=False)
    show("Q1r", rows)
    out = []
    base = [y, "br_mir_ms", "br_wrist_m_s"]
    for mode, add in (("between", ["mer_angle", "mer_br_ms", "arm_decel", "session_mass_kg"]),
                      ("within", ["mer_angle", "mer_br_ms", "arm_decel"])):
        out += coef_ratio(d, SPEED, base, [("base", []), ("plus_all_candidates", add)], y, mode)
    pd.DataFrame(out).to_csv(OUT / "q1_absorption_coef.csv", index=False)
    show("Q1c", out)


def q3(d):
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, "stride_angle", "stride_length").set_index(ID, verify_integrity=True)
    lm = samples(poi, "landmarks", (FP, FP), ("lead_ankle_jc_y", "rear_ankle_jc_y"), ("lead_y", "rear_y"))
    ja = samples(poi, "joint_angles", (FP,), ("lead_ankle_angle_z",), ("foot_axial",))
    a = rd(PY / "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv", usecols=[ID, ANK, KNEE]).set_index(ID)
    h = d[["session_height_m"]]
    x = poi[["session", SPEED, "stride_angle", "stride_length"]].join(a).join(h)
    x["step_width"] = (lm.lead_y - lm.rear_y).abs()
    x["foot_axial"] = ja.foot_axial
    x = x.dropna()
    assert len(x) == 411
    x.to_csv(BIG / "q3_pitches.csv")
    cands = ("stride_angle", "step_width", "foot_axial")
    rows = [prow(x, ANK, c, ("stride_length",), m) for c in cands for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q3_ankle_sources_r.csv", index=False)
    show("Q3r", rows)
    base = [ANK, KNEE, "stride_length", "session_height_m"]
    sets = [("base", []), *[(f"plus_{c}", [c]) for c in cands], ("plus_all", list(cands))]
    out = coef_ratio(x, SPEED, base, sets, ANK, "between")
    pd.DataFrame(out).to_csv(OUT / "q3_ankle_coef.csv", index=False)
    show("Q3c", out)


def q4(d):
    g = rd(PY / "pitching_batch_glove_outputs/per_pitch.csv", usecols=[ID, "avg_close", "max_torso_rotational_velo"]).set_index(ID)
    x = d[["session", SPEED, "br_glove_abd_deg", "mer_glove_abd_deg", "peak_hand_m_s"]].join(g)
    ys = ("max_torso_rotational_velo", "avg_close", "peak_hand_m_s")
    rows = [prow(x, "br_glove_abd_deg", y, ("mer_glove_abd_deg",), m) for y in ys for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q4_glove_abd_downstream_r.csv", index=False)
    show("Q4r", rows)
    xs = x.dropna()
    base = ["br_glove_abd_deg", "mer_glove_abd_deg"]
    sets = [("base", []), *[(f"plus_{y}", [y]) for y in ys], ("plus_all", list(ys))]
    out = []
    for mode in ("between", "within"):
        out += coef_ratio(xs, SPEED, base, sets, "br_glove_abd_deg", mode)
    pd.DataFrame(out).to_csv(OUT / "q4_glove_abd_speed_coef.csv", index=False)
    show("Q4c", out)


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    d = rd(BL).set_index(ID)
    q1(d)
    q3(d)
    q4(d)


if __name__ == "__main__":
    main()
