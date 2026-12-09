"""BP: Q0 C3D vs full_sig time alignment on all pitches; Q1 glove wrist position at MER vs glove abduction / peak hand speed;
Q2 lead ankle landing position relative to COM as the ankle-dorsiflexion source.

Pre-stated definitions (fixed before running)
Q0  Landmark frame i is at time t_i = i/360 (first_frame = 0 asserted; this equals the corrected C3D time (first_frame+index)/360).
    For each pitch and pair, lag s in -3..3 means C3D point index i+s is compared with landmark index i, over frames i in [pkh, MIR] (all lags use the
    same i range, shifted by the largest |lag|).  Score(s) = RMS of (marker[i+s] - landmark[i] - median offset over the range) (m), using POSITIONS.
    Pairs: (a) lead ankle: LANK (RHP) / RANK (LHP) marker vs lead_ankle_jc; (b) throwing wrist: mean(RWRA,RWRB) (RHP) / mean(LWRA,LWRB) (LHP)
    vs wrist_jc.  Combined lag = argmin of score(a)/min(a) + score(b)/min(b) (each normalised by its own min over lags).  Also report the
    position-only per-pair lag and a velocity-based lag (MSE of central-difference speeds).  Distribution overall, by handedness and by session
    tercile (session id as date proxy: no date column exists).  1031_3 excluded.
Q1  gw_x, gw_z = glove_wrist_jc - thorax_prox (lab x toward home, z up) at the MER_time frame.  (i) partial r(br_glove_abd, gw_x/gw_z | mer_glove_abd)
    between/within; (ii) coefficient of br_glove_abd in peak_hand ~ abd + mer_abd, then + gw_x + gw_z, ratio; (iii) partial r(gw, peak_hand | mer_abd).
Q2  ank_x = (lead_ankle_jc_x - centerofmass_x)/session_height_m at fp_poi_time frame (+ toward home), ank_z = lead_ankle_jc_z (m) at fp_poi_time.
    (i) partial r(fp_lead_ankle_deg, candidate | stride_length) between/within; (ii) between ankle coefficient in speed ~ ankle + knee + stride + height
    (-1.12), then + ank_x, + ank_z, + both; ratio.
"""
import numpy as np
import pandas as pd
import ezc3d

import analyze_pitching_batch_bk as bk
from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ah import event_frames
from analyze_pitching_batch_ao import model
from analyze_pitching_batch_t import FP, ID, MER, MIR, PY, SPEED, groups

OUT = PY / "pitching_batch_bp_outputs"
BL = bk.BIG.parent / "bl" / "per_pitch.csv"
BIG = bk.BIG.parent / "bp"
DATA = PY.parents[1] / "data"
ANK, KNEE = "fp_lead_ankle_deg", "fp_lead_knee_deg"
LAGS = range(-3, 4)
XYZ = "xyz"


def rd(p, **kw):
    return pd.read_csv(p, dtype={ID: str}, **kw)


def find(lab, n):
    hits = [i for i, l in enumerate(lab) if l == n or l.endswith("_" + n)]
    assert len(hits) == 1, (n, hits)
    return hits[0]


def lag_scores(marker, lm, i0, i1):
    """position and velocity misfit per lag over landmark frames i0..i1 (inclusive)."""
    pos, vel = [], []
    idx = np.arange(i0, i1 + 1)
    for s in LAGS:
        m, a = marker[idx + s], lm[idx]
        ok = np.isfinite(m).all(1) & np.isfinite(a).all(1)
        r = (m - a)[ok]
        pos.append(np.sqrt(np.mean(np.sum((r - np.median(r, axis=0)) ** 2, axis=1))))
        vm, va = np.gradient(marker, axis=0)[idx + s], np.gradient(lm, axis=0)[idx]
        ok = np.isfinite(vm).all(1) & np.isfinite(va).all(1)
        vel.append(np.mean(np.sum((vm - va)[ok] ** 2, axis=1)))
    return np.array(pos), np.array(vel)


def q0():
    poi = rd(DATA / "poi/poi_metrics.csv", usecols=[ID, "p_throws"]).set_index(ID)
    meta = rd(DATA / "metadata.csv", usecols=[ID, "user", "session", "filename_new"]).set_index(ID)
    lm = groups("landmarks", "pkh_time", MIR, "lead_ankle_jc_x", "lead_ankle_jc_y", "lead_ankle_jc_z", "wrist_jc_x", "wrist_jc_y", "wrist_jc_z")
    rows = []
    for key, g in lm.items():
        if key == "1031_3":
            continue
        hand = poi.at[key, "p_throws"]
        c = ezc3d.c3d(str(DATA / "c3d" / f"{int(meta.at[key, 'user']):06d}" / meta.at[key, "filename_new"]))
        assert int(c["header"]["points"]["first_frame"]) == 0 and float(c["header"]["points"]["frame_rate"]) == 360.0
        lab = [str(s).strip() for s in c["parameters"]["POINT"]["LABELS"]["value"]]
        pts = c["data"]["points"][:3].astype(float).transpose(2, 1, 0)  # frames, markers, xyz
        t = g.time.to_numpy()
        assert len(t) == pts.shape[0] and np.allclose(t, np.arange(len(t)) / 360, atol=6e-5), key
        ank = pts[:, find(lab, "LANK" if hand == "R" else "RANK")]
        side = "R" if hand == "R" else "L"
        wr = (pts[:, find(lab, side + "WRA")] + pts[:, find(lab, side + "WRB")]) / 2
        i0, i1 = int(round(g.pkh_time.iloc[0] * 360)), int(round(g[MIR].iloc[0] * 360))
        i0, i1 = max(i0, 3), min(i1, len(t) - 4)
        res = {}
        for name, mk, cols in (("ankle", ank, ["lead_ankle_jc_" + a for a in XYZ]), ("wrist", wr, ["wrist_jc_" + a for a in XYZ])):
            p, v = lag_scores(mk, g[cols].to_numpy(), i0, i1)
            res[name] = (p, v)
        comb = sum(res[n][0] / res[n][0].min() for n in res)
        rows.append({ID: key, "hand": hand, "session": int(meta.at[key, "session"]),
                     "lag_ankle_pos": list(LAGS)[res["ankle"][0].argmin()], "lag_wrist_pos": list(LAGS)[res["wrist"][0].argmin()],
                     "lag_ankle_vel": list(LAGS)[res["ankle"][1].argmin()], "lag_wrist_vel": list(LAGS)[res["wrist"][1].argmin()],
                     "lag_combined_pos": list(LAGS)[comb.argmin()],
                     "min_ankle_rms_mm": 1000 * res["ankle"][0].min(), "min_wrist_rms_mm": 1000 * res["wrist"][0].min(),
                     "ankle_rms_lag0_mm": 1000 * res["ankle"][0][3], "wrist_rms_lag0_mm": 1000 * res["wrist"][0][3]})
    d = pd.DataFrame(rows)
    d["session_tercile"] = pd.qcut(d.session.rank(method="dense"), 3, labels=["low", "mid", "high"])
    d.to_csv(BIG / "q0_lags.csv", index=False)
    out = []
    for col in ("lag_ankle_pos", "lag_wrist_pos", "lag_ankle_vel", "lag_wrist_vel", "lag_combined_pos"):
        for gname, grp in (("all", d), ("R", d[d.hand == "R"]), ("L", d[d.hand == "L"]),
                           *[(f"sess_{k}", d[d.session_tercile == k]) for k in ("low", "mid", "high")]):
            vc = grp[col].value_counts()
            out.append({"measure": col, "group": gname, "n": len(grp), **{f"lag{s:+d}": int(vc.get(s, 0)) for s in LAGS}})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "q0_lag_distribution.csv", index=False)
    for r in o[o.group.isin(["all", "R", "L"])].itertuples():
        print(f"Q0 {r.measure:18s} {r.group:4s} n={r.n} " + " ".join(f"{s:+d}:{getattr(r, 'lag' + format(s, '+d').replace('+', 'p').replace('-', 'm')) if False else o.loc[r.Index, 'lag' + format(s, '+d')]}" for s in LAGS), flush=True)
    for k in ("low", "mid", "high"):
        r = o[(o.measure == "lag_combined_pos") & (o.group == f"sess_{k}")].iloc[0]
        print(f"Q0 combined sess_{k} n={r.n} " + " ".join(f"{s:+d}:{r['lag' + format(s, '+d')]}" for s in LAGS), flush=True)
    print(f"Q0 median min rms (mm): ankle {d.min_ankle_rms_mm.median():.1f} wrist {d.min_wrist_rms_mm.median():.1f}; at lag0 ankle "
          f"{d.ankle_rms_lag0_mm.median():.1f} wrist {d.wrist_rms_lag0_mm.median():.1f}", flush=True)


def prow(d, x, y, ctrl, mode):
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
        rows.append({"model": label, "mode": mode, "term": term, "target": target, "estimate": x.estimate, "low": x.low, "high": x.high,
                     "ratio_to_base": x.estimate / ref, "pitches": x.pitches, "pitchers": x.pitchers})
    return rows


def show(tag, rows):
    for r in rows:
        est, lo, hi = (r["r"], r["lo"], r["hi"]) if "r" in r else (r["estimate"], r["low"], r["high"])
        ex = f" ratio={r['ratio_to_base']:.2f}" if "ratio_to_base" in r else ""
        print(f"{tag} {r['mode']:7s} {r.get('y', r.get('model', ''))!s:24s} {r.get('x', r.get('term'))!s:18s} {est:+.3f} [{lo:+.3f},{hi:+.3f}]{ex}", flush=True)


def at_event(name, event, cols, extra=()):
    rows = {}
    poi = rd(DATA / "poi/poi_metrics.csv", usecols=[ID, FP]).set_index(ID)
    for key, g in groups(name, event, *cols).items():
        t = g.time.to_numpy()
        ev = poi.at[key, FP] if event == FP else g[event].iat[0]
        i = event_frames(t, [ev])[0]
        rows[key] = g[cols].iloc[i].to_numpy(float)
    return pd.DataFrame(rows, index=cols).T


def q1(d):
    pts = ["glove_wrist_jc_x", "glove_wrist_jc_z", "thorax_prox_x", "thorax_prox_z"]
    v = at_event("landmarks", MER, pts)
    x = d[["session", "br_glove_abd_deg", "mer_glove_abd_deg", "peak_hand_m_s"]].copy()
    x["gw_x"] = v.glove_wrist_jc_x - v.thorax_prox_x
    x["gw_z"] = v.glove_wrist_jc_z - v.thorax_prox_z
    x = x.dropna()
    print(f"Q1 sample {len(x)}; gw_x mean {x.gw_x.mean():+.3f} sd {x.gw_x.std():.3f}; gw_z mean {x.gw_z.mean():+.3f} sd {x.gw_z.std():.3f}", flush=True)
    rows = [prow(x, "br_glove_abd_deg", c, ("mer_glove_abd_deg",), m) for c in ("gw_x", "gw_z") for m in ("between", "within")]
    rows += [prow(x, c, "peak_hand_m_s", ("mer_glove_abd_deg",), m) for c in ("gw_x", "gw_z") for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q1_glove_wrist_r.csv", index=False)
    show("Q1r", rows)
    out = []
    for m in ("between", "within"):
        out += ratios(x, "peak_hand_m_s", ["br_glove_abd_deg", "mer_glove_abd_deg"], [("base", []), ("plus_gw_xz", ["gw_x", "gw_z"])], "br_glove_abd_deg", m)
    pd.DataFrame(out).to_csv(OUT / "q1_glove_wrist_coef.csv", index=False)
    show("Q1c", out)


def q2(d):
    lmk = at_event("landmarks", FP, ["lead_ankle_jc_x", "lead_ankle_jc_z", "centerofmass_x"])
    a = rd(PY / "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv", usecols=[ID, "session", SPEED, ANK, KNEE]).set_index(ID)
    x = a.join(d[["stride_length", "session_height_m"]])
    x["ank_x"] = (lmk.lead_ankle_jc_x - lmk.centerofmass_x) / x.session_height_m
    x["ank_z"] = lmk.lead_ankle_jc_z
    x = x.dropna()
    print(f"Q2 sample {len(x)}; ank_x mean {x.ank_x.mean():+.3f} sd {x.ank_x.std():.3f}; ank_z mean {x.ank_z.mean():+.3f} sd {x.ank_z.std():.3f}; "
          f"corr(ank_x,stride)={x.ank_x.corr(x.stride_length):+.2f}", flush=True)
    rows = [prow(x, ANK, c, ("stride_length",), m) for c in ("ank_x", "ank_z") for m in ("between", "within")]
    pd.DataFrame(rows).to_csv(OUT / "q2_ankle_position_r.csv", index=False)
    show("Q2r", rows)
    base = [ANK, KNEE, "stride_length", "session_height_m"]
    out = ratios(x, SPEED, base, [("base", []), ("plus_ank_x", ["ank_x"]), ("plus_ank_z", ["ank_z"]), ("plus_both", ["ank_x", "ank_z"])], ANK, "between")
    pd.DataFrame(out).to_csv(OUT / "q2_ankle_coef.csv", index=False)
    show("Q2c", out)


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    q0()
    d = rd(BL).set_index(ID)
    q1(d)
    q2(d)


if __name__ == "__main__":
    main()
