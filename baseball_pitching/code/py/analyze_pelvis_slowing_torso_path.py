"""Within- and between-pitcher mediation path: pelvis_slowing -> max_torso_rotational_velo -> pitch_speed_mph.

Pre-stated definitions (fixed before running):
- Pelvis forward (+x) linear deceleration `pelvis_slowing`, `pelvis_entry`, and `mer_ms` are imported
  EXACTLY from q54 in `analyze_pitching_batch_ac.py` (mid-hip +x OLS `ac.slope` over 3 frames before
  `fp_poi_time` minus 3 frames ending before `lo = (fp + (fp + mer) // 2) // 2`), verified against
  `pitching_batch_ac_outputs/q54_slowing_pitches.csv` (< 1e-10) and `pitching_batch_bm_outputs/
  q5_braking_pelvis_decel_speed.csv` (< 1e-6).
- Controls: `mer_ms` and `pelvis_entry` (same as q54 / batch BM Q5).
- Mediator: POI `max_torso_rotational_velo` (deg/s); timing located as argmax of `torso_velo_z`
  over `[fp_poi_time, BR_time]` relative to `fp_poi_time`.
- Inference: pitcher-cluster bootstrap (2,000 draws, `np.random.default_rng(0)`), pitcher-centred
  (within) and pitcher means (between), reporting partial correlations (`r_total`, `r_a`, `r_b`,
  `r_direct`) and standardised OLS path coefficients (`beta_total`, `beta_a`, `beta_b`,
  `beta_direct`, `beta_indirect = beta_a * beta_b`).
- Reverse check: `max_torso_rotational_velo -> pelvis_slowing -> pitch_speed_mph` plus temporal
  ordering of `pelvis_slowing` post-window end vs torso rotational velocity peak relative to FP.
- Split-half: sorted sessions permuted with `np.random.default_rng(47)`, split into 2 halves,
  confirming within `beta_indirect` (same sign in both halves and half-2 95% CI excludes 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analyze_pitching_batch_ac as ac
import analyze_pitching_batch_bk as bk
import analyze_pitching_batch_bm as bm

ID = ac.ID
SPEED = ac.SPEED
FP, MER, BR = ac.FP, ac.MER, ac.BR
TORSO = "max_torso_rotational_velo"
SLOWING = "pelvis_slowing"
CONTROLS = ("mer_ms", "pelvis_entry")
N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 47
OUT = ac.PY / "pelvis_slowing_torso_path_outputs"


def build_per_pitch() -> tuple[pd.DataFrame, dict[str, float]]:
    """Build 411-pitch dataset using q54's exact `ac.slope` / event indexing and verify against q54 CSV."""
    poi = ac.load(
        "poi/poi_metrics.csv", "session", "p_throws", SPEED, FP, TORSO
    ).set_index(ID, verify_integrity=True)
    markers = ac.groups("landmarks", FP, MER, BR, "lead_hip_x", "rear_hip_x")
    velos = ac.groups("joint_velos", "torso_velo_z")
    assert set(markers) == set(velos) == set(poi.index), "Pitch-set mismatch across source tables"

    rows = []
    for key in poi.index:
        g = markers[key]
        gv = velos[key]
        t = g["time"].to_numpy(dtype=float)
        np.testing.assert_array_equal(t, gv["time"].to_numpy(dtype=float))

        fp, mer, br = [ac.z.w.prior.event_index(t, g[c].iloc[0]) for c in (FP, MER, BR)]
        cut = (fp + mer) // 2
        lo = (fp + cut) // 2
        pelvis_x = (g["lead_hip_x"].to_numpy(dtype=float) + g["rear_hip_x"].to_numpy(dtype=float)) / 2.0
        pre = slice(fp - 3, fp)
        post = slice(lo - 3, lo)
        assert fp >= 3 and post.start >= fp and t[post.stop - 1] < t[lo], key

        entry = ac.slope(t[pre], pelvis_x[pre])
        slowing = entry - ac.slope(t[post], pelvis_x[post])
        mer_ms = 1000.0 * (t[mer] - t[fp])
        pre_start_ms = 1000.0 * (t[pre.start] - t[fp])
        pre_end_ms = 1000.0 * (t[pre.stop - 1] - t[fp])
        post_start_ms = 1000.0 * (t[post.start] - t[fp])
        post_mid_ms = 1000.0 * (float(t[post].mean()) - t[fp])
        post_end_ms = 1000.0 * (t[lo - 1] - t[fp])

        vz = gv["torso_velo_z"].to_numpy(dtype=float)
        seg = vz[fp : br + 1]
        assert np.isfinite(seg).any(), f"All-NaN torso_velo_z in FP..BR for {key}"
        peak_idx = fp + int(np.nanargmax(seg))
        torso_peak_ms = 1000.0 * (t[peak_idx] - t[fp])
        torso_peak_fp_br = float(vz[peak_idx])
        poi_torso = float(poi.at[key, TORSO])

        finite_idx = np.flatnonzero(np.isfinite(vz))
        best_all_idx = int(finite_idx[int(np.argmin(np.abs(vz[finite_idx] - poi_torso)))])
        torso_peak_poi_match_ms = 1000.0 * (t[best_all_idx] - t[fp])

        rows.append(
            {
                ID: key,
                "session": int(poi.at[key, "session"]),
                "p_throws": str(poi.at[key, "p_throws"]),
                SPEED: float(poi.at[key, SPEED]),
                TORSO: poi_torso,
                "pelvis_entry": float(entry),
                SLOWING: float(slowing),
                "mer_ms": float(mer_ms),
                "pre_pelvis_start_ms": float(pre_start_ms),
                "pre_pelvis_end_ms": float(pre_end_ms),
                "post_pelvis_start_ms": float(post_start_ms),
                "post_pelvis_mid_ms": float(post_mid_ms),
                "post_pelvis_end_ms": float(post_end_ms),
                "torso_peak_ms": float(torso_peak_ms),
                "torso_peak_fp_br_deg_s": torso_peak_fp_br,
                "torso_peak_poi_diff_deg_s": float(abs(torso_peak_fp_br - poi_torso)),
                "torso_peak_poi_match_ms": float(torso_peak_poi_match_ms),
                "gap_torso_minus_slowing_end_ms": float(torso_peak_ms - post_end_ms),
                "slowing_before_torso_peak": bool(post_end_ms < torso_peak_ms),
            }
        )

    df = pd.DataFrame(rows).set_index(ID, verify_integrity=True)
    req_cols = [SPEED, TORSO, SLOWING, *CONTROLS]
    assert np.isfinite(df[req_cols].to_numpy(dtype=float)).all(), "Non-finite values in analysis columns"
    assert len(df) == 411 and df["session"].nunique() == 100

    # Verify exact match with q54 output produced by analyze_pitching_batch_ac.py
    q54_ref = pd.read_csv(
        ac.OUT / "q54_slowing_pitches.csv",
        usecols=[ID, "pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms"],
        dtype={ID: str},
    ).set_index(ID, verify_integrity=True)
    assert set(q54_ref.index) == set(df.index)
    q54_aligned = q54_ref.loc[df.index]
    q54_errs = {}
    for col in ("pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms"):
        err = float(np.max(np.abs(df[col].to_numpy() - q54_aligned[col].to_numpy())))
        assert err < 1e-10, f"q54 mismatch on {col}: max_abs_err={err}"
        q54_errs[col] = err

    return df, q54_errs


def fast_partial_r(arr: np.ndarray, ia: int, ib: int, ctrl_idx: list[int]) -> float:
    """Partial Pearson r between columns ia and ib controlling ctrl_idx (OLS with intercept, matching bk.partial_r)."""
    y = arr[:, [ia, ib]]
    if ctrl_idx:
        x = np.column_stack([np.ones(len(arr)), arr[:, ctrl_idx]])
        y = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.corrcoef(y[:, 0], y[:, 1])[0, 1])


def ols_betas(std_arr: np.ndarray, target_idx: int, pred_idx: list[int]) -> np.ndarray:
    """Standardised OLS coefficients on zero-mean unit-SD columns."""
    x = std_arr[:, pred_idx]
    y = std_arr[:, target_idx]
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == len(pred_idx), "Rank-deficient design matrix in standardised OLS"
    return coef


def path_metrics(arr: np.ndarray, n_controls: int) -> tuple[dict[str, float], float]:
    """Compute partial correlations and standardised OLS mediation terms for columns [X, M, Y, *C]."""
    ix, im, iy = 0, 1, 2
    ic = list(range(3, 3 + n_controls))

    r_total = fast_partial_r(arr, ix, iy, ic)
    r_a = fast_partial_r(arr, ix, im, ic)
    r_b = fast_partial_r(arr, im, iy, [ix, *ic])
    r_direct = fast_partial_r(arr, ix, iy, [im, *ic])
    r_m_y_raw = fast_partial_r(arr, im, iy, [])

    centered = arr - arr.mean(axis=0)
    scales = centered.std(axis=0, ddof=0)
    assert np.all(scales > 0), "Zero variance column in path_metrics"
    s = centered / scales

    beta_total = float(ols_betas(s, iy, [ix, *ic])[0])
    beta_a = float(ols_betas(s, im, [ix, *ic])[0])
    joint = ols_betas(s, iy, [ix, im, *ic])
    beta_direct = float(joint[0])
    beta_b = float(joint[1])
    beta_indirect = float(beta_a * beta_b)
    identity_err = float(abs((beta_total - beta_direct) - beta_indirect))

    metrics = {
        "r_total": r_total,
        "r_a": r_a,
        "r_b": r_b,
        "r_direct": r_direct,
        "r_m_y_raw": r_m_y_raw,
        "beta_total": beta_total,
        "beta_a": beta_a,
        "beta_b": beta_b,
        "beta_direct": beta_direct,
        "beta_indirect": beta_indirect,
    }
    return metrics, identity_err


def bootstrap_path(
    data: pd.DataFrame,
    x_col: str,
    m_col: str,
    y_col: str,
    controls: tuple[str, ...],
    mode: str,
    direction: str,
    sample: str,
) -> tuple[pd.DataFrame, float]:
    """Pitcher-cluster bootstrap (2,000 draws, seed 0) matching bk.r_row session grouping."""
    cols = [x_col, m_col, y_col, *controls]
    groups = [g[cols].to_numpy(dtype=float) for _, g in data.groupby("session", sort=True)]
    means = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - m for g, m in zip(groups, means)]
    n_pitchers = len(groups)
    n_pitches = len(data)
    n_ctrl = len(controls)

    def evaluate(idx: np.ndarray) -> tuple[dict[str, float], float]:
        arr = means[idx] if mode == "between" else np.concatenate([centered[i] for i in idx])
        return path_metrics(arr, n_ctrl)

    point, point_err = evaluate(np.arange(n_pitchers))
    assert point_err < 1e-10, f"OLS mediation identity failed: err={point_err}"

    draws = np.random.default_rng(BOOT_SEED).integers(n_pitchers, size=(N_BOOT, n_pitchers))
    keys = list(point.keys())
    boot_mat = np.empty((N_BOOT, len(keys)), dtype=float)
    max_err = point_err
    for i, d in enumerate(draws):
        res, err = evaluate(d)
        boot_mat[i] = [res[k] for k in keys]
        if err > max_err:
            max_err = err
    assert max_err < 1e-10, f"OLS mediation identity failed in bootstrap: max_err={max_err}"

    lows, highs = np.quantile(boot_mat, [0.025, 0.975], axis=0)
    rows = []
    for k, lo, hi in zip(keys, lows, highs):
        rows.append(
            {
                "direction": direction,
                "mode": mode,
                "sample": sample,
                "term": k,
                "estimate": point[k],
                "low": float(lo),
                "high": float(hi),
                "ci_excludes_0": bool(lo > 0.0 or hi < 0.0),
                "pitches": n_pitches,
                "pitchers": n_pitchers,
            }
        )
    return pd.DataFrame(rows), max_err


def split_halves(sessions: np.ndarray, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Sort unique sessions, permute with default_rng(seed), split into 2 halves."""
    roster = np.sort(np.unique(sessions))
    order = np.random.default_rng(seed).permutation(roster)
    h1, h2 = np.array_split(order, 2)
    return h1, h2


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df, q54_errs = build_per_pitch()

    h1, h2 = split_halves(df["session"].to_numpy(), seed=SPLIT_SEED)
    assert set(h1) | set(h2) == set(df["session"].unique()) and set(h1).isdisjoint(h2)
    df["split_half_seed47"] = np.where(df["session"].isin(h1), "half1", "half2")
    df.reset_index().to_csv(OUT / "per_pitch.csv", index=False)

    # 1. Reproduce batch BM Q5 within & between r(pelvis_slowing, speed | mer_ms, pelvis_entry)
    bm_ref = pd.read_csv(bm.OUT / "q5_braking_pelvis_decel_speed.csv")
    ref_w = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "within")].iloc[0]
    ref_b = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "between")].iloc[0]

    bk_w = bk.r_row(df[["session", SLOWING, SPEED, *CONTROLS]], SLOWING, SPEED, CONTROLS, "within")
    bk_b = bk.r_row(df[["session", SLOWING, SPEED, *CONTROLS]], SLOWING, SPEED, CONTROLS, "between")

    # 2-5. Forward & Reverse path analyses (within all/half1/half2, between all)
    frames = []
    max_ols_err = 0.0
    specs = [
        ("forward", SLOWING, TORSO),
        ("reverse", TORSO, SLOWING),
    ]
    for direction, x_col, m_col in specs:
        for mode in ("within", "between"):
            samples = (("all", None), ("half1", h1), ("half2", h2)) if mode == "within" else (("all", None),)
            for label, sel in samples:
                sub = df if sel is None else df[df["session"].isin(sel)]
                res, err = bootstrap_path(sub, x_col, m_col, SPEED, CONTROLS, mode, direction, label)
                frames.append(res)
                if err > max_ols_err:
                    max_ols_err = err

    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(OUT / "path_summary.csv", index=False)

    def get_row(direction: str, mode: str, sample: str, term: str) -> pd.Series:
        sub = summary[
            (summary["direction"] == direction)
            & (summary["mode"] == mode)
            & (summary["sample"] == sample)
            & (summary["term"] == term)
        ]
        assert len(sub) == 1
        return sub.iloc[0]

    fw_w_tot = get_row("forward", "within", "all", "r_total")
    fw_b_tot = get_row("forward", "between", "all", "r_total")
    repro_w_diff = abs(float(fw_w_tot["estimate"]) - float(ref_w["all_r"]))
    repro_b_diff = abs(float(fw_b_tot["estimate"]) - float(ref_b["all_r"]))
    repro_w_bk_diff = abs(float(fw_w_tot["estimate"]) - float(bk_w[0]))
    repro_b_bk_diff = abs(float(fw_b_tot["estimate"]) - float(bk_b[0]))
    repro_w_ci_diff = max(
        abs(float(fw_w_tot["low"]) - float(ref_w["all_lo"])),
        abs(float(fw_w_tot["high"]) - float(ref_w["all_hi"])),
    )
    repro_b_ci_diff = max(
        abs(float(fw_b_tot["low"]) - float(ref_b["all_lo"])),
        abs(float(fw_b_tot["high"]) - float(ref_b["all_hi"])),
    )
    assert repro_w_diff < 1e-6, f"Within r reproduction diff {repro_w_diff} >= 1e-6"
    assert repro_b_diff < 1e-6, f"Between r reproduction diff {repro_b_diff} >= 1e-6"
    assert repro_w_bk_diff < 1e-12 and repro_b_bk_diff < 1e-12
    assert repro_w_ci_diff < 1e-6 and repro_b_ci_diff < 1e-6

    # Build timing_and_checks.csv
    checks: list[dict[str, object]] = [
        {"section": "repro", "metric": "n_pitches", "value": len(df), "detail": "411 expected"},
        {"section": "repro", "metric": "n_pitchers", "value": int(df["session"].nunique()), "detail": "100 expected"},
        {"section": "repro", "metric": "q54_max_abs_diff_pelvis_slowing", "value": q54_errs[SLOWING], "detail": "vs pitching_batch_ac_outputs/q54_slowing_pitches.csv"},
        {"section": "repro", "metric": "q54_max_abs_diff_pelvis_entry", "value": q54_errs["pelvis_entry"], "detail": "vs pitching_batch_ac_outputs/q54_slowing_pitches.csv"},
        {"section": "repro", "metric": "q54_max_abs_diff_mer_ms", "value": q54_errs["mer_ms"], "detail": "vs pitching_batch_ac_outputs/q54_slowing_pitches.csv"},
        {"section": "repro", "metric": "repro_within_r", "value": float(fw_w_tot["estimate"]), "detail": f"ref={float(ref_w['all_r']):.12f}"},
        {"section": "repro", "metric": "repro_within_abs_diff", "value": repro_w_diff, "detail": "PASS (<1e-6)"},
        {"section": "repro", "metric": "repro_within_ci_max_diff", "value": repro_w_ci_diff, "detail": f"bk.r_row diff={repro_w_bk_diff:.3e}"},
        {"section": "repro", "metric": "repro_between_r", "value": float(fw_b_tot["estimate"]), "detail": f"ref={float(ref_b['all_r']):.12f}"},
        {"section": "repro", "metric": "repro_between_abs_diff", "value": repro_b_diff, "detail": "PASS (<1e-6)"},
        {"section": "repro", "metric": "ols_mediation_identity_max_err", "value": max_ols_err, "detail": "max |(beta_total - beta_direct) - beta_a*beta_b|"},
    ]

    timing_cols = [
        "pre_pelvis_start_ms",
        "pre_pelvis_end_ms",
        "post_pelvis_start_ms",
        "post_pelvis_mid_ms",
        "post_pelvis_end_ms",
        "torso_peak_ms",
        "torso_peak_poi_match_ms",
        "mer_ms",
        "gap_torso_minus_slowing_end_ms",
    ]
    for col in timing_cols:
        q25, med, q75 = np.quantile(df[col].to_numpy(dtype=float), [0.25, 0.50, 0.75])
        mn, mx = float(df[col].min()), float(df[col].max())
        checks.append(
            {
                "section": "timing",
                "metric": f"{col}_median",
                "value": float(med),
                "detail": f"IQR=[{q25:.2f}, {q75:.2f}], range=[{mn:.2f}, {mx:.2f}]",
            }
        )

    n_before = int(df["slowing_before_torso_peak"].sum())
    n_poi_exact = int((df["torso_peak_poi_diff_deg_s"] <= 1e-3).sum())
    max_poi_diff = float(df["torso_peak_poi_diff_deg_s"].max())
    checks.extend(
        [
            {
                "section": "timing",
                "metric": "n_slowing_strictly_before_torso_peak",
                "value": n_before,
                "detail": f"{n_before}/{len(df)} ({100.0 * n_before / len(df):.1f}%)",
            },
            {
                "section": "timing",
                "metric": "n_torso_peak_fp_br_matches_poi_1e3",
                "value": n_poi_exact,
                "detail": f"{n_poi_exact}/{len(df)}, max_abs_diff={max_poi_diff:.4f} deg/s",
            },
        ]
    )

    for direction in ("forward", "reverse"):
        for term in ("beta_indirect", "r_a", "r_b", "r_direct", "r_total"):
            r1 = get_row(direction, "within", "half1", term)
            r2 = get_row(direction, "within", "half2", term)
            same = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]))
            h2_ok = bool(r2["ci_excludes_0"])
            checks.append(
                {
                    "section": f"split_seed{SPLIT_SEED}_{direction}",
                    "metric": f"{term}_confirmed",
                    "value": int(same and h2_ok),
                    "detail": (
                        f"h1={r1['estimate']:+.4f} [{r1['low']:+.4f},{r1['high']:+.4f}] | "
                        f"h2={r2['estimate']:+.4f} [{r2['low']:+.4f},{r2['high']:+.4f}] | "
                        f"same_sign={same}, h2_ci_excl_0={h2_ok}"
                    ),
                }
            )

    pd.DataFrame(checks).to_csv(OUT / "timing_and_checks.csv", index=False)

    # Compact console output only
    print(
        f"REPRO  n={len(df)}/{df['session'].nunique()} q54_err={max(q54_errs.values()):.2e} "
        f"within_r={fw_w_tot['estimate']:+.6f} (ref={ref_w['all_r']:+.6f}, diff={repro_w_diff:.2e}, PASS) "
        f"between_r={fw_b_tot['estimate']:+.6f} (diff={repro_b_diff:.2e}) ols_id_err={max_ols_err:.2e}",
        flush=True,
    )
    med_post_end = float(df["post_pelvis_end_ms"].median())
    q25_pe, q75_pe = np.quantile(df["post_pelvis_end_ms"].to_numpy(dtype=float), [0.25, 0.75])
    med_tp = float(df["torso_peak_ms"].median())
    q25_tp, q75_tp = np.quantile(df["torso_peak_ms"].to_numpy(dtype=float), [0.25, 0.75])
    med_gap = float(df["gap_torso_minus_slowing_end_ms"].median())
    q25_g, q75_g = np.quantile(df["gap_torso_minus_slowing_end_ms"].to_numpy(dtype=float), [0.25, 0.75])
    print(
        f"TIMING post_pelvis_end={med_post_end:.1f}ms [{q25_pe:.1f},{q75_pe:.1f}] "
        f"torso_peak={med_tp:.1f}ms [{q25_tp:.1f},{q75_tp:.1f}] "
        f"gap={med_gap:.1f}ms [{q25_g:.1f},{q75_g:.1f}] "
        f"before={n_before}/{len(df)} ({100.0 * n_before / len(df):.1f}%) poi_exact={n_poi_exact}/{len(df)}",
        flush=True,
    )

    def fmt(r: pd.Series) -> str:
        return f"{r['estimate']:+.4f} [{r['low']:+.4f},{r['high']:+.4f}]"

    for direction in ("forward", "reverse"):
        for mode in ("within", "between"):
            rt = get_row(direction, mode, "all", "r_total")
            ra = get_row(direction, mode, "all", "r_a")
            rb = get_row(direction, mode, "all", "r_b")
            rd = get_row(direction, mode, "all", "r_direct")
            bt = get_row(direction, mode, "all", "beta_total")
            ba = get_row(direction, mode, "all", "beta_a")
            bb = get_row(direction, mode, "all", "beta_b")
            bd = get_row(direction, mode, "all", "beta_direct")
            bi = get_row(direction, mode, "all", "beta_indirect")
            share = float(bi["estimate"] / bt["estimate"]) if abs(float(bt["estimate"])) > 1e-12 else np.nan
            print(
                f"{direction.upper():7s} {mode:7s} r: tot={fmt(rt)} a={fmt(ra)} b={fmt(rb)} dir={fmt(rd)}",
                flush=True,
            )
            print(
                f"{direction.upper():7s} {mode:7s} B: tot={fmt(bt)} a={fmt(ba)} b={fmt(bb)} "
                f"dir={fmt(bd)} ind={fmt(bi)} share={share:+.2%}",
                flush=True,
            )

    for term in ("beta_indirect", "r_a", "r_b", "beta_direct"):
        ra_all = get_row("forward", "within", "all", term)
        r1 = get_row("forward", "within", "half1", term)
        r2 = get_row("forward", "within", "half2", term)
        ok = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]) and r2["ci_excludes_0"])
        print(
            f"SPLIT47 within {term:13s}: all={fmt(ra_all)} | h1={fmt(r1)} | h2={fmt(r2)} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
