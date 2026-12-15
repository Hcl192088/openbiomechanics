"""Test two Driveline claims (1.2 Pitching Mechanics, p12 / p22) in OBP.

Claim 1 (p12): "Shoulder laxity, which results in carrying the forearm in an
  externally rotated position for a longer period of time, is the other primary
  variable affecting extension. Delaying internal rotation means the throwing
  hand will be closer to the target when the arm finally unwinds." The text says
  these factors help release velocity and perceived velocity.
  Operationalised as:
  - hold{thr}_post_ms : time from MER until shoulder_angle_z first drops `thr`
                        deg below its MER value (linear-interpolated crossing).
                        = how long internal rotation is delayed after MER.
  - hold{thr}_total_ms: pre-MER rise above (MER - thr) to post-MER drop below it.
  - ir_before_br_deg  : ER(MER) - ER(BR), internal rotation already done at release.
  - mer_br_ms         : BR_time - MER_time.
  Mechanism check: extension_m = hand_jc_x(BR) - rear_ankle_jc_x(PKH) (same as
  analyze_release_extension.py) and arm reach E4 = hand_jc_x(BR) - shoulder_jc_x(BR).
  Arm-speed control: hold time is partly the inverse of how fast the arm
  internally rotates, so hold/IR-before-BR are also tested controlling POI
  max_shoulder_internal_rotational_velo.

Claim 2 (p12): "trunk flexion should be fairly consistent from external to
  internal rotation. A major difference in trunk flexion between the Driveline
  and Recovery Phases is a sign of an inefficient energy transfer."
  Driveline Phase ends at ball release; Recovery Phase follows it.
  - dflex_mer_br  : torso_angle_x(BR)  - torso_angle_x(MER)  (user's wording)
  - dflex_mer_mir : torso_angle_x(MIR) - torso_angle_x(MER)  (book's "external to internal rotation")
  - dflex_br_mir  : torso_angle_x(MIR) - torso_angle_x(BR)
  torso_angle_x is flexion (+), validated here against POI torso_anterior_tilt_mer/_br.
  Change scores are also tested controlling the start angle and the window
  duration (mer_br_ms / mer_mir_ms / br_mir_ms) to avoid start-level and
  slow-arm-more-time artefacts.
  Sensitivity: landmark sagittal angle of thorax_dist -> thorax_prox in lab x-z
  (atan2(dx, dz), 0 upright, + toward home plate; lab x/z unaffected by the
  left-hander y mirroring) - same definition as check_torso_velo_x_flexion.py.

Outcome: POI pitch_speed_mph. Between-pitcher = pitcher (POI `session`) means,
partial r controls session height and mass; within-pitcher = pitch values minus
pitcher mean. 95% CI = pitcher-cluster percentile bootstrap, 2,000 draws, seed 0.
Split-half confirmation for primary tests: pitchers shuffled with
np.random.default_rng(46); pass = both halves same sign and check-half CI excludes 0.

Events: MER_time, BR_time, MIR_time, pkh_time, fp_poi_time (FP only bounds the
MER sanity window). Missing MIR or non-crossing thresholds are excluded per test
and logged in excluded.csv; no fallback definitions.

Outputs: driveline_er_hold_flexion_outputs/{per_pitch,stats,split,validation,excluded}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FULL_SIG = ROOT / "data" / "full_sig"
POI_PATH = ROOT / "data" / "poi" / "poi_metrics.csv"
META_PATH = ROOT / "data" / "metadata.csv"
OUT = Path(__file__).resolve().parent / "driveline_er_hold_flexion_outputs"

FS = 360.0
N_BOOT = 2000
EVENTS = ["pkh_time", "fp_poi_time", "MER_time", "BR_time", "MIR_time"]
ANGLE_COLS = ["shoulder_angle_z", "torso_angle_x"]
LM_COLS = ["hand_jc_x", "shoulder_jc_x", "rear_ankle_jc_x",
           "thorax_dist_x", "thorax_dist_z", "thorax_prox_x", "thorax_prox_z"]


def nearest_idx(t: np.ndarray, ev: float) -> int | None:
    if not np.isfinite(ev):
        return None
    i = int(np.argmin(np.abs(t - ev)))
    if abs(t[i] - ev) > 0.75 / FS:
        return None
    return i


def crossing_time(t, y, start, level, step):
    """Walk from `start` in direction `step` until y < level; return interpolated time."""
    i = start
    n = len(y)
    while 0 <= i + step < n:
        j = i + step
        if not (np.isfinite(y[i]) and np.isfinite(y[j])):
            return np.nan
        if y[j] < level:
            frac = (y[i] - level) / (y[i] - y[j])
            return t[i] + frac * (t[j] - t[i])
        i = j
    return np.nan


def load(path: Path, cols: list[str]) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(path, usecols=["session_pitch", "time", *cols], dtype={"session_pitch": str})
    return {k: g.sort_values("time").reset_index(drop=True) for k, g in df.groupby("session_pitch")}


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def resid(y, Z):
    X = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _r_from(M: np.ndarray) -> float:
    """M columns: x, y, controls... -> (partial) Pearson r."""
    if M.shape[1] > 2:
        Z = M[:, 2:]
        return corr(resid(M[:, 0], Z), resid(M[:, 1], Z))
    return corr(M[:, 0], M[:, 1])


def stat_between(df, x, y, ctrl):
    """Pitcher-mean matrix; each bootstrap unit is one pitcher row."""
    g = df.groupby("pitcher")[[x, y, *ctrl]].mean().dropna()
    M = g.to_numpy(float)
    return M, [np.array([i]) for i in range(len(M))], len(g)


def stat_within(df, x, y, ctrl):
    """Pitcher-demeaned pitch matrix; a resampled pitcher keeps its own demeaned rows."""
    d = df[["pitcher", x, y, *ctrl]].dropna()
    cols = [x, y, *ctrl]
    dm = d[cols] - d.groupby("pitcher")[cols].transform("mean")
    M = dm.to_numpy(float)
    codes = d["pitcher"].to_numpy()
    units = [np.flatnonzero(codes == p) for p in pd.unique(codes)]
    return M, units, len(d)


def boot(df, fn, x, y, ctrl, seed=0):
    rng = np.random.default_rng(seed)
    M, units, n = fn(df, x, y, ctrl)
    est = _r_from(M)
    k = len(units)
    vals = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, k, size=k)
        vals[b] = _r_from(M[np.concatenate([units[i] for i in pick])])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi, n


def main() -> None:
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(POI_PATH, usecols=["session_pitch", "session", "p_throws", "pitch_speed_mph",
                                         "max_shoulder_external_rotation", "max_shoulder_internal_rotational_velo", "torso_anterior_tilt_mer",
                                         "torso_anterior_tilt_br"], dtype={"session_pitch": str, "session": str})
    meta = pd.read_csv(META_PATH, usecols=["session_pitch", "session_height_m", "session_mass_kg"],
                       dtype={"session_pitch": str})
    poi = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    if poi[["session_height_m", "session_mass_kg"]].isna().any().any():
        raise ValueError("Missing height/mass in metadata for some POI pitches")

    ang = load(FULL_SIG / "joint_angles.csv", ANGLE_COLS + EVENTS)
    lm = load(FULL_SIG / "landmarks.csv", LM_COLS)

    rows, excluded = [], []
    for _, r in poi.iterrows():
        pid = r["session_pitch"]
        if pid not in ang or pid not in lm:
            excluded.append({"session_pitch": pid, "reason": "missing full_sig table"})
            continue
        a, l = ang[pid], lm[pid]
        t = a["time"].to_numpy(float)
        if not np.array_equal(t, l["time"].to_numpy(float)):
            raise ValueError(f"{pid}: joint_angles and landmarks time grids differ")
        ev = {e: float(a[e].iloc[0]) for e in EVENTS}
        idx = {e: nearest_idx(t, ev[e]) for e in EVENTS}
        if any(idx[e] is None for e in ["pkh_time", "fp_poi_time", "MER_time", "BR_time"]):
            excluded.append({"session_pitch": pid, "reason": "missing/unmatched core event"})
            continue
        i_fp, i_mer, i_br, i_pkh = idx["fp_poi_time"], idx["MER_time"], idx["BR_time"], idx["pkh_time"]
        if not (i_pkh < i_fp < i_mer < i_br):
            excluded.append({"session_pitch": pid, "reason": "event order"})
            continue
        er = a["shoulder_angle_z"].to_numpy(float)
        fl = a["torso_angle_x"].to_numpy(float)
        mer_val = er[i_mer]
        row = {"session_pitch": pid, "pitcher": r["session"], "p_throws": r["p_throws"],
               "speed": r["pitch_speed_mph"], "height": r["session_height_m"], "mass": r["session_mass_kg"],
               "mer_deg": mer_val, "mer_poi": r["max_shoulder_external_rotation"],
               "ir_velo_max": r["max_shoulder_internal_rotational_velo"],
               "mer_window_max_minus_event": float(np.nanmax(er[i_fp:i_br + 1]) - mer_val),
               "mer_br_ms": (t[i_br] - t[i_mer]) * 1000.0,
               "ir_before_br_deg": mer_val - er[i_br],
               "flex_mer": fl[i_mer], "flex_br": fl[i_br],
               "flex_mer_poi": r["torso_anterior_tilt_mer"], "flex_br_poi": r["torso_anterior_tilt_br"]}
        for thr in (5.0, 10.0):
            lvl = mer_val - thr
            t_post = crossing_time(t, er, i_mer, lvl, +1)
            t_pre = crossing_time(t, er, i_mer, lvl, -1)
            row[f"hold{int(thr)}_post_ms"] = (t_post - t[i_mer]) * 1000.0
            row[f"hold{int(thr)}_pre_ms"] = (t[i_mer] - t_pre) * 1000.0
            row[f"hold{int(thr)}_total_ms"] = (t_post - t_pre) * 1000.0
        # Extension (analyze_release_extension.py definition)
        hx = l["hand_jc_x"].to_numpy(float)
        row["extension_m"] = hx[i_br] - l["rear_ankle_jc_x"].to_numpy(float)[i_pkh]
        row["arm_reach_m"] = hx[i_br] - l["shoulder_jc_x"].to_numpy(float)[i_br]
        # Landmark sagittal thorax angle
        vx = l["thorax_prox_x"].to_numpy(float) - l["thorax_dist_x"].to_numpy(float)
        vz = l["thorax_prox_z"].to_numpy(float) - l["thorax_dist_z"].to_numpy(float)
        sag = np.degrees(np.arctan2(vx, vz))
        row["sag_mer"], row["sag_br"] = sag[i_mer], sag[i_br]
        row["dflex_mer_br"] = fl[i_br] - fl[i_mer]
        row["dsag_mer_br"] = sag[i_br] - sag[i_mer]
        i_mir = idx["MIR_time"]
        if i_mir is None or not (i_br < i_mir):
            excluded.append({"session_pitch": pid, "reason": "missing/invalid MIR_time (MIR tests only)"})
            for c in ("dflex_mer_mir", "dflex_br_mir", "dsag_mer_mir", "mer_mir_ms", "br_mir_ms"):
                row[c] = np.nan
        else:
            row["dflex_mer_mir"] = fl[i_mir] - fl[i_mer]
            row["dflex_br_mir"] = fl[i_mir] - fl[i_br]
            row["dsag_mer_mir"] = sag[i_mir] - sag[i_mer]
            row["mer_mir_ms"] = (t[i_mir] - t[i_mer]) * 1000.0
            row["br_mir_ms"] = (t[i_mir] - t[i_br]) * 1000.0
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(excluded).to_csv(OUT / "excluded.csv", index=False)

    # Validation
    val = [
        {"check": "ER(MER) vs POI max_shoulder_external_rotation r", "value": corr(df.mer_deg.values, df.mer_poi.values)},
        {"check": "ER(MER) vs POI max abs diff deg", "value": float(np.nanmax(np.abs(df.mer_deg - df.mer_poi)))},
        {"check": "max(ER FP..BR) - ER(MER) max deg", "value": float(df.mer_window_max_minus_event.max())},
        {"check": "torso_angle_x(MER) vs POI torso_anterior_tilt_mer r", "value": corr(df.flex_mer.values, df.flex_mer_poi.values)},
        {"check": "torso_angle_x(BR) vs POI torso_anterior_tilt_br r", "value": corr(df.flex_br.values, df.flex_br_poi.values)},
        {"check": "torso_angle_x(BR) vs POI max abs diff deg", "value": float(np.nanmax(np.abs(df.flex_br - df.flex_br_poi)))},
        {"check": "dflex_mer_br vs dsag_mer_br r", "value": corr(df.dflex_mer_br.values, df.dsag_mer_br.values)},
        {"check": "extension_m median", "value": float(df.extension_m.median())},
        {"check": "n pitches / pitchers", "value": f"{len(df)} / {df.pitcher.nunique()}"},
    ]
    pd.DataFrame(val).to_csv(OUT / "validation.csv", index=False)

    tests = [
        # claim 1
        ("C1", "hold10_post_ms", "speed", []),
        ("C1", "hold10_total_ms", "speed", []),
        ("C1", "hold5_post_ms", "speed", []),
        ("C1", "ir_before_br_deg", "speed", []),
        ("C1", "mer_br_ms", "speed", []),
        ("C1", "hold10_post_ms", "speed", ["mer_deg"]),
        ("C1", "hold10_post_ms", "extension_m", ["height"]),
        ("C1", "hold10_post_ms", "arm_reach_m", ["height"]),
        ("C1", "mer_br_ms", "extension_m", ["height"]),
        ("C1", "mer_deg", "hold10_post_ms", []),
        ("C1", "hold10_post_ms", "ir_velo_max", []),
        ("C1", "hold10_post_ms", "speed", ["ir_velo_max"]),
        ("C1", "ir_before_br_deg", "speed", ["ir_velo_max"]),
        # claim 2
        ("C2", "dflex_mer_br", "speed", []),
        ("C2", "dflex_mer_br", "speed", ["flex_mer", "mer_br_ms"]),
        ("C2", "dflex_mer_mir", "speed", []),
        ("C2", "dflex_mer_mir", "speed", ["flex_mer", "mer_mir_ms"]),
        ("C2", "dflex_br_mir", "speed", []),
        ("C2", "dflex_br_mir", "speed", ["flex_br", "br_mir_ms"]),
        ("C2", "br_mir_ms", "speed", []),
        ("C2", "dsag_mer_br", "speed", []),
        ("C2", "dsag_mer_mir", "speed", []),
        ("C2", "dflex_mer_br", "extension_m", ["height"]),
        ("C2", "flex_br", "speed", []),
    ]
    out = []
    for claim, x, y, ctrl in tests:
        bctrl = ctrl + (["height", "mass"] if y == "speed" else [])
        bctrl = list(dict.fromkeys(bctrl))
        sub = df.dropna(subset=[x, y, *ctrl])
        b = boot(sub, stat_between, x, y, bctrl)
        wctrl = [c for c in ctrl if c not in ("height", "mass")]
        w = boot(sub, stat_within, x, y, wctrl)
        out.append({"claim": claim, "x": x, "y": y, "ctrl_between": "+".join(bctrl), "ctrl_within": "+".join(wctrl),
                    "between_r": b[0], "between_lo": b[1], "between_hi": b[2], "n_pitchers": b[3],
                    "within_r": w[0], "within_lo": w[1], "within_hi": w[2], "n_pitches": w[3],
                    "x_mean": sub[x].mean(), "x_sd": sub[x].std()})
    stats = pd.DataFrame(out)
    stats.to_csv(OUT / "stats.csv", index=False)

    # Split-half on primary tests
    pitchers = np.array(sorted(df.pitcher.unique()))
    perm = np.random.default_rng(46).permutation(pitchers)
    halves = {"explore": set(perm[: len(perm) // 2]), "check": set(perm[len(perm) // 2:])}
    prim = [("hold10_post_ms", "speed"), ("mer_br_ms", "speed"), ("dflex_mer_br", "speed"), ("dflex_mer_mir", "speed"), ("dflex_br_mir", "speed")]
    sp = []
    for x, y in prim:
        for lvl, fn, ctrl in (("between", stat_between, ["height", "mass"]), ("within", stat_within, [])):
            res = {}
            for h, ids in halves.items():
                sub = df[df.pitcher.isin(ids)].dropna(subset=[x, y])
                est, lo, hi, n = boot(sub, fn, x, y, ctrl)
                res[h] = (est, lo, hi)
                sp.append({"x": x, "y": y, "level": lvl, "half": h, "r": est, "lo": lo, "hi": hi, "n": n})
            same = np.sign(res["explore"][0]) == np.sign(res["check"][0])
            excl0 = res["check"][1] > 0 or res["check"][2] < 0
            sp.append({"x": x, "y": y, "level": lvl, "half": "PASS" if (same and excl0) else "fail",
                       "r": np.nan, "lo": np.nan, "hi": np.nan, "n": np.nan})
    pd.DataFrame(sp).to_csv(OUT / "split.csv", index=False)

    # Key lines only
    v = pd.DataFrame(val)
    for _, rr in v.iterrows():
        print(f"VAL {rr.check}: {rr.value if isinstance(rr.value, str) else round(rr.value, 3)}")
    print(f"excluded rows: {len(excluded)}")
    for _, s in stats.iterrows():
        print(f"{s.claim} {s.x}->{s.y} [{s.ctrl_between}] B {s.between_r:+.2f} [{s.between_lo:+.2f},{s.between_hi:+.2f}]"
              f" | W {s.within_r:+.2f} [{s.within_lo:+.2f},{s.within_hi:+.2f}] | mean {s.x_mean:.1f} sd {s.x_sd:.1f}")
    spd = pd.DataFrame(sp)
    for (x, lvl), g in spd.groupby(["x", "level"], sort=False):
        parts = [f"{r.half} {r.r:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]" if r.half != "PASS" and r.half != "fail" else r.half
                 for r in g.itertuples()]
        print(f"SPLIT {x} {lvl}: " + " | ".join(parts))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
