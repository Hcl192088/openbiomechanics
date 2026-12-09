"""Analyze the proximal-to-distal pitching kinematic sequence and pitch speed.

Per pitch, within FP (`fp_poi_time`; never `fp_10_time` / `fp_100_time`) to
`BR_time` (plus +30 ms after `BR_time` allowed for the throwing arm: elbow and
shoulder), extracts peak angular-velocity magnitudes and peak times from
`joint_velos.csv`:
  - pelvis      : +pelvis_velo_z   in [fp_poi_time, BR_time]
                  (Axial Rotation Towards (+) / Away (-) from home plate)
  - torso       : +torso_velo_z    in [fp_poi_time, BR_time]
                  (Axial Rotation Towards (+) / Away (-) from home plate)
  - elbow       : +elbow_velo_x    in [fp_poi_time, BR_time + 0.030 s]
                  (Extension (+) / Flexion (-) in joint_velos.csv; sign is
                  opposite to README.md Kinematics angle convention)
  - shoulder_ir : +shoulder_velo_z in [fp_poi_time, BR_time + 0.030 s]
                  (Internal (+) / External (-) Rotation in joint_velos.csv;
                  sign is opposite to README.md Kinematics angle convention)

Each extracted peak magnitude is validated against its matching POI max column
(`max_pelvis_rotational_velo`, `max_torso_rotational_velo`,
`max_elbow_extension_velo`, `max_shoulder_internal_rotational_velo`); any
segment with r < 0.99 is reported and excluded rather than guessed.

Analyses (session = prefix of `session_pitch` before '_'; pitcher bootstrap
N = 2000, seed = 0; split-half = sorted sessions shuffled with
`np.random.default_rng(9)`):
  1. Peak times relative to FP (ms) and BR (ms), % pitches in strict perfect
     order (pelvis < torso < elbow < shoulder_ir), and inter-segment gaps
     (pelvis->torso, torso->elbow, elbow->shoulder_ir; median & IQR), overall
     and by handedness (`p_throws`).
  2. `pitch_speed_mph` vs each gap and vs `in_perfect_order` (point-biserial):
     between pitchers (pitcher means, bootstrap CI), pitch-level point-biserial
     (pitcher-cluster bootstrap CI), within pitcher (pitcher-centred, cluster
     bootstrap CI), and split-half (`default_rng(9)` shuffle, r + 95% CI per
     half).
  3. Partial r of each gap with `pitch_speed_mph` controlling the two peak
     magnitudes it connects (pitcher means, bootstrap CI; plus within-pitcher
     and POI-peak sensitivity).

Outputs (5 CSVs) in:
  baseball_pitching/code/py/kinematic_sequence_outputs/
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_separation_closing_sources import r_pvalue
from analyze_separation_timing import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_ci,
    boot_r_ci,
    near,
    partial_r,
    pearson_r,
    require_cols,
    within_pitcher_r,
)

OUT_DIR = HERE / "kinematic_sequence_outputs"
SPLIT_SEED = 9
ARM_POST_BR_S = 0.030
MATCH_R_THRESHOLD = 0.99
ORDER_TOL_MS = 1e-3  # 0.001 ms << 360 Hz frame step (2.778 ms)

SEGMENTS = [
    dict(
        key="pelvis",
        short="P",
        vel_col="pelvis_velo_z",
        sign=1.0,
        poi_col="max_pelvis_rotational_velo",
        post_br_s=0.0,
        convention="Axial Rotation Towards (+)/Away (-) from home plate",
    ),
    dict(
        key="torso",
        short="T",
        vel_col="torso_velo_z",
        sign=1.0,
        poi_col="max_torso_rotational_velo",
        post_br_s=0.0,
        convention="Axial Rotation Towards (+)/Away (-) from home plate",
    ),
    dict(
        key="elbow",
        short="E",
        vel_col="elbow_velo_x",
        sign=1.0,
        poi_col="max_elbow_extension_velo",
        post_br_s=ARM_POST_BR_S,
        convention="Extension (+)/Flexion (-) in joint_velos.csv (opposite to README angle table)",
    ),
    dict(
        key="shoulder_ir",
        short="S",
        vel_col="shoulder_velo_z",
        sign=1.0,
        poi_col="max_shoulder_internal_rotational_velo",
        post_br_s=ARM_POST_BR_S,
        convention="Internal (+)/External (-) Rotation in joint_velos.csv (opposite to README angle table)",
    ),
]

GAP_SPECS = [
    ("gap_pelvis_to_torso_ms", "pelvis", "torso"),
    ("gap_torso_to_elbow_ms", "torso", "elbow"),
    ("gap_elbow_to_shoulder_ir_ms", "elbow", "shoulder_ir"),
]


def safe_boot_r_ci(
    x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None
) -> tuple[float, float, float, float]:
    """Run `boot_r_ci` with a small-sample guard."""
    min_n = 4 + (0 if z is None else (1 if z.ndim == 1 else z.shape[1]))
    if len(x) < min_n:
        return (np.nan, np.nan, np.nan, np.nan)
    return boot_r_ci(x, y, z)


def count_varying_pitchers(df: pd.DataFrame, col: str) -> int:
    """Count pitchers with >=2 non-NaN pitches and non-zero within-pitcher spread."""
    d = df.dropna(subset=[col])
    if d.empty:
        return 0
    spread = d.groupby("session", sort=False)[col].agg(lambda s: float(s.max() - s.min()))
    return int((spread > 1e-12).sum())


def safe_within_pitcher_r(
    df: pd.DataFrame, xcol: str, ycol: str
) -> tuple[float, float, float, int, int]:
    """Within-pitcher (pitcher-centred) r with cluster bootstrap CI and spread count."""
    d = df.dropna(subset=[xcol, ycol])
    n_var = count_varying_pitchers(d, xcol)
    if d.empty or n_var == 0:
        return (np.nan, np.nan, np.nan, 0, n_var)
    r, lo, hi, n_ge2 = within_pitcher_r(d, xcol, ycol)
    return r, lo, hi, n_ge2, n_var


def within_pitcher_partial_r_multi(
    df: pd.DataFrame, xcol: str, ycol: str, zcols: list[str]
) -> tuple[float, float, float, int]:
    """Within-pitcher partial r(x, y | zcols) with exact Schur-complement cluster bootstrap."""
    cols = [xcol, ycol] + list(zcols)
    d = df.dropna(subset=cols).copy()
    if d.empty:
        return (np.nan, np.nan, np.nan, 0)

    centred = {}
    for c in cols:
        centred[c] = d[c] - d.groupby("session")[c].transform("mean")
    xc = centred[xcol].to_numpy(dtype=float)
    yc = centred[ycol].to_numpy(dtype=float)
    zc = np.column_stack([centred[c].to_numpy(dtype=float) for c in zcols])
    r = partial_r(xc, yc, zc)

    c_names = [f"_c_{i}" for i in range(len(cols))]
    for cn, orig in zip(c_names, cols):
        d[cn] = centred[orig]

    grams = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        m = g[c_names].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        grams.append(m.T @ m)
    if not grams:
        return (r, np.nan, np.nan, n_ge2)
    grams_a = np.asarray(grams, dtype=float)

    def cluster_pr(idx: np.ndarray) -> float:
        s = grams_a[idx].sum(axis=0)
        s_zz = s[2:, 2:]
        s_z_xy = s[2:, :2]
        try:
            beta = np.linalg.solve(s_zz, s_z_xy)
        except np.linalg.LinAlgError:
            return np.nan
        s_xy_z = s[:2, :2] - s_z_xy.T @ beta
        sxx_z = float(s_xy_z[0, 0])
        syy_z = float(s_xy_z[1, 1])
        if sxx_z <= 0.0 or syy_z <= 0.0 or not np.isfinite(sxx_z) or not np.isfinite(syy_z):
            return np.nan
        return float(s_xy_z[0, 1] / np.sqrt(sxx_z * syy_z))

    lo, hi = boot_ci(cluster_pr, len(grams_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, n_ge2


def pitch_level_cluster_r_ci(
    df: pd.DataFrame, xcol: str, ycol: str
) -> tuple[float, float, float, float, int, int]:
    """Pitch-level Pearson/point-biserial r with pitcher-cluster bootstrap CI."""
    d = df.dropna(subset=[xcol, ycol]).copy()
    n_pitches = len(d)
    if n_pitches < 4:
        return (np.nan, np.nan, np.nan, np.nan, 0, n_pitches)

    x = d[xcol].to_numpy(dtype=float)
    y = d[ycol].to_numpy(dtype=float)
    r = pearson_r(x, y)
    p = r_pvalue(r, n_pitches - 2)

    # Shift by global mean before per-pitcher sums for numerical stability
    x0 = x - x.mean()
    y0 = y - y.mean()
    d = d.assign(_x0=x0, _y0=y0)

    n_l, sx_l, sy_l, sxx_l, syy_l, sxy_l = [], [], [], [], [], []
    for _, g in d.groupby("session", sort=True):
        xv = g["_x0"].to_numpy(dtype=float)
        yv = g["_y0"].to_numpy(dtype=float)
        n_l.append(float(len(g)))
        sx_l.append(float(xv.sum()))
        sy_l.append(float(yv.sum()))
        sxx_l.append(float(np.dot(xv, xv)))
        syy_l.append(float(np.dot(yv, yv)))
        sxy_l.append(float(np.dot(xv, yv)))

    n_a = np.asarray(n_l, dtype=float)
    sx_a = np.asarray(sx_l, dtype=float)
    sy_a = np.asarray(sy_l, dtype=float)
    sxx_a = np.asarray(sxx_l, dtype=float)
    syy_a = np.asarray(syy_l, dtype=float)
    sxy_a = np.asarray(sxy_l, dtype=float)

    def cluster_r(idx: np.ndarray) -> float:
        ntot = float(n_a[idx].sum())
        if ntot <= 1.0:
            return np.nan
        sx = float(sx_a[idx].sum())
        sy = float(sy_a[idx].sum())
        vxx = float(sxx_a[idx].sum() - (sx * sx) / ntot)
        vyy = float(syy_a[idx].sum() - (sy * sy) / ntot)
        if vxx <= 0.0 or vyy <= 0.0:
            return np.nan
        vxy = float(sxy_a[idx].sum() - (sx * sy) / ntot)
        return float(vxy / np.sqrt(vxx * vyy))

    lo, hi = boot_ci(cluster_r, len(n_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, p, len(n_a), n_pitches


def format_order_pattern(items: list[tuple[str, float]], tol_s: float = 1e-6) -> str:
    """Format observed temporal order of segments, joining ties within tol_s by '='."""
    if any(not np.isfinite(t_val) for _, t_val in items):
        return "NA"
    ordered = sorted(items, key=lambda kv: kv[1])
    parts = [ordered[0][0]]
    for prev, curr in zip(ordered[:-1], ordered[1:]):
        sep = "=" if abs(curr[1] - prev[1]) <= tol_s else "<"
        parts.append(f"{sep}{curr[0]}")
    return "".join(parts)


def summarize_metric(
    df: pd.DataFrame, level: str, handedness: str, col: str, unit: str, scale: float = 1.0
) -> dict:
    """Summarize one numeric metric (or scaled 0/1 indicator) with median & IQR."""
    vals = df[col].to_numpy(dtype=float) * scale
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return dict(
            level=level,
            handedness=handedness,
            metric=col,
            unit=unit,
            n=0,
            mean=np.nan,
            sd=np.nan,
            median=np.nan,
            q25=np.nan,
            q75=np.nan,
            iqr=np.nan,
            min=np.nan,
            max=np.nan,
            pct_gt_zero=np.nan,
        )
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    pct_gt = float(100.0 * np.mean(vals > (ORDER_TOL_MS if unit == "ms" else 0.0)))
    return dict(
        level=level,
        handedness=handedness,
        metric=col,
        unit=unit,
        n=n,
        mean=float(np.mean(vals)),
        sd=float(np.std(vals, ddof=1)) if n > 1 else np.nan,
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
        min=float(np.min(vals)),
        max=float(np.max(vals)),
        pct_gt_zero=pct_gt,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    # ---------------- Load data ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "timing_peak_torso_to_peak_pelvis_rot_velo",
    ] + [s["poi_col"] for s in SEGMENTS]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    vel_cols = [
        "session_pitch",
        "time",
        "pkh_time",
        "MER_time",
        "BR_time",
        "fp_poi_time",
    ] + [s["vel_col"] for s in SEGMENTS]
    vel = pd.read_csv(DATA_DIR / "full_sig" / "joint_velos.csv", usecols=lambda c: c in vel_cols)
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel["session_pitch"] = vel["session_pitch"].astype(str)
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_from_session_pitch_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    poi_pids = set(poi["session_pitch"])
    add_check("n_pitches_poi", len(poi), len(poi) == 411)
    add_check("n_pitches_joint_velos_matches_poi", len(vel_grp), set(vel_grp.keys()) == poi_pids)
    if set(vel_grp.keys()) != poi_pids:
        raise SystemExit("STOP: session_pitch mismatch between POI and joint_velos.")

    # ---------------- Per-pitch peak extraction ----------------
    rows = []
    max_fp_dt = 0.0
    max_br_dt = 0.0
    n_arm_window_truncated = 0
    n_nan_win = {s["key"]: 0 for s in SEGMENTS}
    n_hit_start = {s["key"]: 0 for s in SEGMENTS}
    n_hit_end = {s["key"]: 0 for s in SEGMENTS}

    for pid in poi["session_pitch"]:
        gv = vel_grp[pid]
        t = gv["time"].to_numpy(dtype=float)
        fp = float(gv["fp_poi_time"].iloc[0])
        br = float(gv["BR_time"].iloc[0])
        mer = float(gv["MER_time"].iloc[0])
        if np.isnan([fp, br]).any():
            raise SystemExit(f"STOP: NaN fp_poi_time or BR_time in joint_velos for {pid}")

        i_fp = near(t, fp)
        i_br = near(t, br)
        i_br_arm = near(t, br + ARM_POST_BR_S)
        if i_br < i_fp:
            raise SystemExit(f"STOP: BR_time precedes fp_poi_time for {pid}")

        max_fp_dt = max(max_fp_dt, float(abs(t[i_fp] - fp)))
        max_br_dt = max(max_br_dt, float(abs(t[i_br] - br)))
        if float(t[-1]) < (br + ARM_POST_BR_S - 0.5 / 360.0):
            n_arm_window_truncated += 1

        row = dict(
            session_pitch=pid,
            fp_poi_time_vel=fp,
            MER_time=mer,
            BR_time=br,
            fp_to_br_ms=1000.0 * (br - fp),
            arm_window_end_rel_br_ms=1000.0 * (float(t[i_br_arm]) - br),
        )

        for seg_cfg in SEGMENTS:
            key = seg_cfg["key"]
            i_end = i_br_arm if seg_cfg["post_br_s"] > 0.0 else i_br
            sig = seg_cfg["sign"] * gv[seg_cfg["vel_col"]].to_numpy(dtype=float)
            win = sig[i_fp : i_end + 1]
            n_nan_win[key] += int(np.isnan(win).sum())

            if np.isfinite(win).any():
                j = i_fp + int(np.nanargmax(win))
                t_pk = float(t[j])
                v_pk = float(sig[j])
                if j == i_fp:
                    n_hit_start[key] += 1
                if j == i_end:
                    n_hit_end[key] += 1
            else:
                t_pk = np.nan
                v_pk = np.nan

            row[f"t_{key}_s"] = t_pk
            row[f"t_{key}_rel_fp_ms"] = 1000.0 * (t_pk - fp) if np.isfinite(t_pk) else np.nan
            row[f"t_{key}_rel_br_ms"] = 1000.0 * (t_pk - br) if np.isfinite(t_pk) else np.nan
            row[f"peak_{key}_dps"] = v_pk

        rows.append(row)

    per_pitch = poi.merge(pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one")

    # ---------------- Event & POI peak-magnitude validation ----------------
    fp_poi_diff = float(np.nanmax(np.abs(per_pitch["fp_poi_time"] - per_pitch["fp_poi_time_vel"])))
    add_check("fp_poi_time_poi_vs_velos_max_abs_diff_s", f"{fp_poi_diff:.6f}", fp_poi_diff < 1e-6)
    add_check("fp_poi_time_max_dist_to_sample_s", f"{max_fp_dt:.6f}", max_fp_dt < 1.0 / 360.0)
    add_check("BR_time_max_dist_to_sample_s", f"{max_br_dt:.6f}", max_br_dt < 1.0 / 360.0)
    add_check("pitches_with_arm_window_truncated_before_BR_plus_30ms", n_arm_window_truncated, True)

    valid_segments: dict[str, bool] = {}
    val_summary: dict[str, dict] = {}
    for seg_cfg in SEGMENTS:
        key = seg_cfg["key"]
        pcol = f"peak_{key}_dps"
        poicol = seg_cfg["poi_col"]
        sub = per_pitch.dropna(subset=[pcol, poicol])
        a = sub[pcol].to_numpy(dtype=float)
        b = sub[poicol].to_numpy(dtype=float)
        r_all = pearson_r(a, b) if len(sub) >= 2 else np.nan
        med_abs = float(np.median(np.abs(a - b))) if len(sub) > 0 else np.nan
        max_abs = float(np.max(np.abs(a - b))) if len(sub) > 0 else np.nan

        hand_stats = {}
        for hand in ("R", "L"):
            sh = sub[sub["p_throws"] == hand]
            ah = sh[pcol].to_numpy(dtype=float)
            bh = sh[poicol].to_numpy(dtype=float)
            rh = pearson_r(ah, bh) if len(sh) >= 2 else np.nan
            mh = float(np.median(np.abs(ah - bh))) if len(sh) > 0 else np.nan
            hand_stats[hand] = (rh, mh, len(sh))

        matched = bool(np.isfinite(r_all) and r_all >= MATCH_R_THRESHOLD)
        valid_segments[key] = matched
        val_summary[key] = dict(
            r=r_all,
            med_abs=med_abs,
            max_abs=max_abs,
            r_R=hand_stats["R"][0],
            med_R=hand_stats["R"][1],
            r_L=hand_stats["L"][0],
            med_L=hand_stats["L"][1],
            matched=matched,
        )

        add_check(
            f"validate_peak_{key}_vs_{poicol}",
            (
                f"r={r_all:.6f}, med|d|={med_abs:.4f}, max|d|={max_abs:.2f} | "
                f"R(r={hand_stats['R'][0]:.6f}, med={hand_stats['R'][1]:.4f}) | "
                f"L(r={hand_stats['L'][0]:.6f}, med={hand_stats['L'][1]:.4f})"
            ),
            matched
            and np.isfinite(hand_stats["R"][0])
            and hand_stats["R"][0] >= MATCH_R_THRESHOLD
            and np.isfinite(hand_stats["L"][0])
            and hand_stats["L"][0] >= MATCH_R_THRESHOLD,
        )
        add_check(
            f"window_diagnostics_{key}",
            f"n_nan={n_nan_win[key]}, hit_start={n_hit_start[key]}, hit_end={n_hit_end[key]}",
            n_nan_win[key] == 0,
        )

        if not matched:
            per_pitch[f"t_{key}_s"] = np.nan
            per_pitch[f"t_{key}_rel_fp_ms"] = np.nan
            per_pitch[f"t_{key}_rel_br_ms"] = np.nan
            per_pitch[f"peak_{key}_dps"] = np.nan

    # ---------------- Gaps and sequence order ----------------
    active_gaps: list[tuple[str, str, str]] = []
    for gap_col, seg_a, seg_b in GAP_SPECS:
        if valid_segments[seg_a] and valid_segments[seg_b]:
            per_pitch[gap_col] = 1000.0 * (
                per_pitch[f"t_{seg_b}_s"] - per_pitch[f"t_{seg_a}_s"]
            )
            per_pitch[f"order_{seg_a}_lt_{seg_b}"] = np.where(
                per_pitch[gap_col].notna(),
                (per_pitch[gap_col] > ORDER_TOL_MS).astype(float),
                np.nan,
            )
            active_gaps.append((gap_col, seg_a, seg_b))
        else:
            per_pitch[gap_col] = np.nan
            per_pitch[f"order_{seg_a}_lt_{seg_b}"] = np.nan

    if valid_segments["pelvis"] and valid_segments["torso"]:
        sub_pt = per_pitch.dropna(
            subset=["gap_pelvis_to_torso_ms", "timing_peak_torso_to_peak_pelvis_rot_velo"]
        )
        poi_pt_ms = 1000.0 * sub_pt["timing_peak_torso_to_peak_pelvis_rot_velo"].to_numpy(dtype=float)
        our_pt_ms = sub_pt["gap_pelvis_to_torso_ms"].to_numpy(dtype=float)
        r_pt_poi = pearson_r(our_pt_ms, poi_pt_ms)
        med_pt_poi = float(np.median(np.abs(our_pt_ms - poi_pt_ms)))
        add_check(
            "gap_pelvis_to_torso_vs_poi_timing_ms",
            f"r={r_pt_poi:.6f}, med|d|={med_pt_poi:.4f}ms",
            np.isfinite(r_pt_poi) and med_pt_poi < 5.0,
        )

    all_four_valid = all(valid_segments[s["key"]] for s in SEGMENTS)
    if all_four_valid:
        g1 = per_pitch["gap_pelvis_to_torso_ms"]
        g2 = per_pitch["gap_torso_to_elbow_ms"]
        g3 = per_pitch["gap_elbow_to_shoulder_ir_ms"]
        ok_all = g1.notna() & g2.notna() & g3.notna()
        per_pitch["in_perfect_order"] = np.where(
            ok_all,
            ((g1 > ORDER_TOL_MS) & (g2 > ORDER_TOL_MS) & (g3 > ORDER_TOL_MS)).astype(float),
            np.nan,
        )
        per_pitch["in_nondecreasing_order"] = np.where(
            ok_all,
            ((g1 >= -ORDER_TOL_MS) & (g2 >= -ORDER_TOL_MS) & (g3 >= -ORDER_TOL_MS)).astype(float),
            np.nan,
        )
        per_pitch["gap_pelvis_to_shoulder_ir_ms"] = 1000.0 * (
            per_pitch["t_shoulder_ir_s"] - per_pitch["t_pelvis_s"]
        )
        per_pitch["order_pattern"] = [
            format_order_pattern(
                [
                    ("P", float(r_p)),
                    ("T", float(r_t)),
                    ("E", float(r_e)),
                    ("S", float(r_s)),
                ]
            )
            for r_p, r_t, r_e, r_s in zip(
                per_pitch["t_pelvis_s"],
                per_pitch["t_torso_s"],
                per_pitch["t_elbow_s"],
                per_pitch["t_shoulder_ir_s"],
            )
        ]
    else:
        per_pitch["in_perfect_order"] = np.nan
        per_pitch["in_nondecreasing_order"] = np.nan
        per_pitch["gap_pelvis_to_shoulder_ir_ms"] = np.nan
        per_pitch["order_pattern"] = "EXCLUDED"

    # ---------------- Pitcher means ----------------
    num_cols = (
        [SPEED_COL, "fp_to_br_ms"]
        + [f"t_{s['key']}_rel_fp_ms" for s in SEGMENTS]
        + [f"t_{s['key']}_rel_br_ms" for s in SEGMENTS]
        + [f"peak_{s['key']}_dps" for s in SEGMENTS]
        + [s["poi_col"] for s in SEGMENTS]
        + [g for g, _, _ in GAP_SPECS]
        + [f"order_{a}_lt_{b}" for _, a, b in GAP_SPECS]
        + ["in_perfect_order", "in_nondecreasing_order", "gap_pelvis_to_shoulder_ir_ms"]
    )
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = per_pitch.groupby("session", sort=True).size()

    if all_four_valid:
        ath["in_perfect_order_pitcher_binary"] = (
            (ath["gap_pelvis_to_torso_ms"] > ORDER_TOL_MS)
            & (ath["gap_torso_to_elbow_ms"] > ORDER_TOL_MS)
            & (ath["gap_elbow_to_shoulder_ir_ms"] > ORDER_TOL_MS)
        ).astype(float)
    else:
        ath["in_perfect_order_pitcher_binary"] = np.nan

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)
    if all_four_valid:
        n_var_ord = count_varying_pitchers(per_pitch, "in_perfect_order")
        add_check("n_pitchers_with_within_variation_in_perfect_order", n_var_ord, True)

    # ---------------- 1. Summary by handedness ----------------
    summary_specs: list[tuple[str, str, float]] = []
    if all_four_valid:
        summary_specs.append(("in_perfect_order", "pct", 100.0))
        summary_specs.append(("in_nondecreasing_order", "pct", 100.0))
    for _, seg_a, seg_b in active_gaps:
        summary_specs.append((f"order_{seg_a}_lt_{seg_b}", "pct", 100.0))
    for seg_cfg in SEGMENTS:
        k = seg_cfg["key"]
        if valid_segments[k]:
            summary_specs.append((f"t_{k}_rel_fp_ms", "ms", 1.0))
            summary_specs.append((f"t_{k}_rel_br_ms", "ms", 1.0))
    for gap_col, _, _ in active_gaps:
        summary_specs.append((gap_col, "ms", 1.0))
    if all_four_valid:
        summary_specs.append(("gap_pelvis_to_shoulder_ir_ms", "ms", 1.0))
    for seg_cfg in SEGMENTS:
        k = seg_cfg["key"]
        if valid_segments[k]:
            summary_specs.append((f"peak_{k}_dps", "deg/s", 1.0))

    summary_rows = []
    for lvl_name, df_src in [("pitch", per_pitch), ("pitcher_mean", ath)]:
        for hand in ("all", "R", "L"):
            sub = df_src if hand == "all" else df_src[df_src["p_throws"] == hand]
            for col, unit, scale in summary_specs:
                summary_rows.append(summarize_metric(sub, lvl_name, hand, col, unit, scale))
            if lvl_name == "pitcher_mean" and all_four_valid:
                summary_rows.append(
                    summarize_metric(
                        sub, lvl_name, hand, "in_perfect_order_pitcher_binary", "pct", 100.0
                    )
                )
    summary_df = pd.DataFrame(summary_rows)

    # ---------------- 2 & 3. Correlations ----------------
    corr_rows = []

    def add_corr_row(
        section: str,
        analysis_type: str,
        metric: str,
        controls: list[str] | None = None,
        between_col: str | None = None,
        include_within: bool = True,
        include_pitch_level: bool = False,
    ) -> dict:
        bcol = between_col if between_col is not None else metric
        ctrls = list(controls) if controls else []
        b_cols = [bcol, SPEED_COL] + ctrls
        sub_a = ath.dropna(subset=b_cols)
        z_arr = sub_a[ctrls].to_numpy(dtype=float) if ctrls else None
        r_b, lo_b, hi_b, p_b = safe_boot_r_ci(
            sub_a[bcol].to_numpy(dtype=float),
            sub_a[SPEED_COL].to_numpy(dtype=float),
            z_arr,
        )

        if include_within and metric in per_pitch.columns:
            p_cols = [metric, SPEED_COL] + ctrls
            n_pitches = int(per_pitch.dropna(subset=p_cols).shape[0])
            if not ctrls:
                r_w, lo_w, hi_w, n_ge2, n_var = safe_within_pitcher_r(
                    per_pitch, metric, SPEED_COL
                )
            else:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r_multi(
                    per_pitch, metric, SPEED_COL, ctrls
                )
                n_var = count_varying_pitchers(per_pitch.dropna(subset=p_cols), metric)
        else:
            n_pitches = int(per_pitch.dropna(subset=[SPEED_COL]).shape[0])
            r_w, lo_w, hi_w, n_ge2, n_var = np.nan, np.nan, np.nan, 0, 0

        row = dict(
            section=section,
            analysis_type=analysis_type,
            target=SPEED_COL,
            metric=metric,
            controls=",".join(ctrls) if ctrls else "none",
            n_pitchers=len(sub_a),
            n_pitches=n_pitches,
            r_between=r_b,
            ci_lo=lo_b,
            ci_hi=hi_b,
            p_value=p_b,
            r_within=r_w,
            r_within_lo=lo_w,
            r_within_hi=hi_w,
            n_pitchers_ge2=n_ge2,
            n_pitchers_varying_x=n_var,
        )
        corr_rows.append(row)

        if include_pitch_level and not ctrls and metric in per_pitch.columns:
            r_pl, lo_pl, hi_pl, p_pl, n_cl, n_pl = pitch_level_cluster_r_ci(
                per_pitch, metric, SPEED_COL
            )
            corr_rows.append(
                dict(
                    section=section,
                    analysis_type="pitch_level_point_biserial_cluster_ci",
                    target=SPEED_COL,
                    metric=metric,
                    controls="none",
                    n_pitchers=n_cl,
                    n_pitches=n_pl,
                    r_between=r_pl,
                    ci_lo=lo_pl,
                    ci_hi=hi_pl,
                    p_value=p_pl,
                    r_within=np.nan,
                    r_within_lo=np.nan,
                    r_within_hi=np.nan,
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=n_var,
                )
            )
        return row

    # Part 2: pitch_speed_mph vs each gap and vs in_perfect_order
    for gap_col, _, _ in active_gaps:
        add_corr_row("part2_primary", "bivariate", gap_col)
    if all_four_valid:
        add_corr_row(
            "part2_primary",
            "point_biserial_pitcher_prop",
            "in_perfect_order",
            include_within=True,
            include_pitch_level=True,
        )
        add_corr_row(
            "part2_primary",
            "point_biserial_pitcher_binary",
            "in_perfect_order_pitcher_binary",
            include_within=False,
            include_pitch_level=False,
        )

    # Part 3: partial r for each gap controlling the two peak magnitudes it connects
    poi_map = {s["key"]: s["poi_col"] for s in SEGMENTS}
    for gap_col, seg_a, seg_b in active_gaps:
        add_corr_row(
            "part3_partial_peaks",
            "partial",
            gap_col,
            controls=[f"peak_{seg_a}_dps", f"peak_{seg_b}_dps"],
        )
        add_corr_row(
            "part3_partial_poi_peaks",
            "partial",
            gap_col,
            controls=[poi_map[seg_a], poi_map[seg_b]],
        )

    # Context: peak magnitudes and peak times rel FP / BR vs pitch speed
    for seg_cfg in SEGMENTS:
        k = seg_cfg["key"]
        if valid_segments[k]:
            add_corr_row("context_peaks", "bivariate", f"peak_{k}_dps")
            add_corr_row("context_times", "bivariate", f"t_{k}_rel_fp_ms")
            add_corr_row("context_times", "bivariate", f"t_{k}_rel_br_ms")

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 2. Split-half (sorted sessions, default_rng(9)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check("split_half_sizes_seed9", f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}", True)

    split_metrics: list[tuple[str, list[str]]] = [(g, []) for g, _, _ in active_gaps]
    if all_four_valid:
        split_metrics.append(("in_perfect_order", []))
    for gap_col, seg_a, seg_b in active_gaps:
        split_metrics.append((gap_col, [f"peak_{seg_a}_dps", f"peak_{seg_b}_dps"]))

    split_rows = []
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for metric, ctrls in split_metrics:
            cols = [metric, SPEED_COL] + ctrls
            s_a = sub_a.dropna(subset=cols)
            z_a = s_a[ctrls].to_numpy(dtype=float) if ctrls else None
            r_b, lo_b, hi_b, p_b = safe_boot_r_ci(
                s_a[metric].to_numpy(dtype=float),
                s_a[SPEED_COL].to_numpy(dtype=float),
                z_a,
            )
            split_rows.append(
                dict(
                    level="between",
                    half=half_name,
                    target=SPEED_COL,
                    metric=metric,
                    controls=",".join(ctrls) if ctrls else "none",
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=p_b,
                )
            )

            if not ctrls:
                r_w, lo_w, hi_w, n_ge2, n_var = safe_within_pitcher_r(sub_p, metric, SPEED_COL)
            else:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r_multi(
                    sub_p, metric, SPEED_COL, ctrls
                )
                n_var = count_varying_pitchers(sub_p.dropna(subset=cols), metric)
            split_rows.append(
                dict(
                    level="within",
                    half=half_name,
                    target=SPEED_COL,
                    metric=metric,
                    controls=",".join(ctrls) if ctrls else "none",
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=n_ge2,
                    n_pitchers_varying_x=n_var,
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                )
            )

        if all_four_valid:
            r_pl, lo_pl, hi_pl, p_pl, n_cl, n_pl = pitch_level_cluster_r_ci(
                sub_p, "in_perfect_order", SPEED_COL
            )
            split_rows.append(
                dict(
                    level="pitch_level_pb",
                    half=half_name,
                    target=SPEED_COL,
                    metric="in_perfect_order",
                    controls="none",
                    n_pitchers=n_cl,
                    n_pitches=n_pl,
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=count_varying_pitchers(sub_p, "in_perfect_order"),
                    r=r_pl,
                    ci_lo=lo_pl,
                    ci_hi=hi_pl,
                    p_value=p_pl,
                )
            )

    split_df = pd.DataFrame(split_rows)

    # ---------------- Save CSVs (5 files) ----------------
    per_pitch_out = per_pitch.drop(columns=["fp_poi_time_vel"])
    per_pitch_out.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_DIR / "summary_by_handedness.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- Concise stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | Data: {len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L)"
    )
    for seg_cfg in SEGMENTS:
        k = seg_cfg["key"]
        vs = val_summary[k]
        status_txt = "MATCHED" if vs["matched"] else "EXCLUDED (r < 0.99)"
        print(
            f"Validate {k:11s} ({seg_cfg['vel_col']:15s}, sign={seg_cfg['sign']:+.0f}) vs {seg_cfg['poi_col']}: "
            f"r={vs['r']:.6f}, med|d|={vs['med_abs']:.4f} deg/s "
            f"[R r={vs['r_R']:.5f}, L r={vs['r_L']:.5f}] -> {status_txt}"
        )

    def get_sum(lvl: str, hand: str, m: str) -> pd.Series:
        return summary_df[
            (summary_df["level"] == lvl)
            & (summary_df["handedness"] == hand)
            & (summary_df["metric"] == m)
        ].iloc[0]

    for seg_cfg in SEGMENTS:
        k = seg_cfg["key"]
        if not valid_segments[k]:
            continue
        fp_all = get_sum("pitch", "all", f"t_{k}_rel_fp_ms")
        br_all = get_sum("pitch", "all", f"t_{k}_rel_br_ms")
        fp_r = get_sum("pitch", "R", f"t_{k}_rel_fp_ms")
        fp_l = get_sum("pitch", "L", f"t_{k}_rel_fp_ms")
        print(
            f"PeakTime {k:11s}: relFP={fp_all['median']:+.1f} (IQR {fp_all['iqr']:.1f}) ms "
            f"[R {fp_r['median']:+.1f} / L {fp_l['median']:+.1f}] | "
            f"relBR={br_all['median']:+.1f} (IQR {br_all['iqr']:.1f}) ms"
        )

    for hand in ("all", "R", "L"):
        parts = []
        if all_four_valid:
            ord_s = get_sum("pitch", hand, "in_perfect_order")
            parts.append(f"perfect={ord_s['mean']:.1f}% (n={int(ord_s['n'])})")
        for gap_col, seg_a, seg_b in active_gaps:
            gs = get_sum("pitch", hand, gap_col)
            parts.append(f"{seg_a}->{seg_b}={gs['median']:+.1f} (IQR {gs['iqr']:.1f})ms")
        print(f"Order&Gaps(pitch {hand:3s}): " + " | ".join(parts))

    for gap_col, seg_a, seg_b in active_gaps:
        b = corr_df[
            (corr_df["section"] == "part2_primary") & (corr_df["metric"] == gap_col)
        ].iloc[0]
        p = corr_df[
            (corr_df["section"] == "part3_partial_peaks") & (corr_df["metric"] == gap_col)
        ].iloc[0]
        print(
            f"Speed vs {gap_col:27s}: btw={b['r_between']:+.3f} [{b['ci_lo']:+.3f},{b['ci_hi']:+.3f}] | "
            f"within={b['r_within']:+.3f} [{b['r_within_lo']:+.3f},{b['r_within_hi']:+.3f}] | "
            f"part|{seg_a},{seg_b}_pk={p['r_between']:+.3f} [{p['ci_lo']:+.3f},{p['ci_hi']:+.3f}]"
        )

    if all_four_valid:
        b_prop = corr_df[
            (corr_df["section"] == "part2_primary")
            & (corr_df["analysis_type"] == "point_biserial_pitcher_prop")
        ].iloc[0]
        b_pl = corr_df[
            (corr_df["section"] == "part2_primary")
            & (corr_df["analysis_type"] == "pitch_level_point_biserial_cluster_ci")
        ].iloc[0]
        print(
            f"Speed vs in_perfect_order           : btw_prop={b_prop['r_between']:+.3f} "
            f"[{b_prop['ci_lo']:+.3f},{b_prop['ci_hi']:+.3f}] | "
            f"pitch_pb={b_pl['r_between']:+.3f} [{b_pl['ci_lo']:+.3f},{b_pl['ci_hi']:+.3f}] | "
            f"within={b_prop['r_within']:+.3f} [{b_prop['r_within_lo']:+.3f},{b_prop['r_within_hi']:+.3f}] "
            f"(n_var={int(b_prop['n_pitchers_varying_x'])})"
        )

    for lvl in ("within", "between"):
        for metric, ctrls in split_metrics:
            if ctrls:
                continue
            h1 = split_df[
                (split_df["level"] == lvl)
                & (split_df["half"] == "half_1")
                & (split_df["metric"] == metric)
                & (split_df["controls"] == "none")
            ].iloc[0]
            h2 = split_df[
                (split_df["level"] == lvl)
                & (split_df["half"] == "half_2")
                & (split_df["metric"] == metric)
                & (split_df["controls"] == "none")
            ].iloc[0]
            print(
                f"SplitHalf({lvl:7s}) {metric:27s}: "
                f"H1={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] | "
                f"H2={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
            )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
