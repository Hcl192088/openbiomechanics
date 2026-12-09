"""Downstream mediation screen for pelvis forward (+x) slowing -> pitch_speed_mph.

Context:
- `analyze_pelvis_slowing_torso_path.py` showed that q54 `pelvis_slowing` relates to
  `pitch_speed_mph` within pitcher independently of `max_torso_rotational_velo`.
- This script tests four pre-stated downstream candidates between the end of the q54
  pelvis-slowing window (`post_pelvis_end_ms`, frame `lo - 1`) and `MER_time`
  (except C4, pre-stated over `fp_poi_time -> MER_time`):
  * C1 (`c1_flex_rate_peak`, `c1_flex_rate_mean`): landmark sagittal pitch rate
    (`thorax_dist -> thorax_prox` in lab x-z plane, deg/s, + = forward flexion;
    does NOT use `torso_velo_x`). Note: `check_torso_velo_x_flexion.py` computes
    this formula inline inside `main()` (L182-189) without exporting a standalone
    function; we import the project's exported implementation `sagittal_rates`
    from `analyze_trunk_flexion_rate_redo.py` (identical formula (b)) and verify
    FP->BR mean agreement against `check_torso_velo_x_flexion.py` output
    (`torso_velo_x_check_outputs/per_pitch.csv`, `mean_b_fp_br`).
  * C2 (`c2_thorax_vx_change`): thorax centre (`(thorax_prox + thorax_dist) / 2`)
    forward (+x, toward home plate) velocity change from `post_pelvis_end_ms` to
    `MER_time` (m/s), computed with 360 Hz `arm.gradient`.
  * C3 (`c3_shoulder_vx_mer`): throwing-shoulder joint-centre (`shoulder_jc`)
    forward (+x, toward home plate) velocity at `MER_time` (m/s), computed with
    360 Hz `arm.gradient`.
  * C4 (`c4_thorax_distal_transfer_fp_mer`): thorax distal (to throwing shoulder)
    positive energy transfer over `fp_poi_time -> MER_time` (J), integrated from
    `energy_flow.csv` `thorax_dist_seg_pwr` via `bt.positive(t, -thorax_dist_seg_pwr)`
    and validated over `fp_poi_time -> BR_time` against POI
    `thorax_distal_transfer_fp_br`.

Handedness note (AGENTS.md):
- `landmarks.csv` is not mirrored for left-handers; lab +x is toward home plate and
  +z is up for all pitchers (R and L), and `shoulder_jc` is always the throwing
  shoulder. All C1/C2/C3 coordinates use x/z only, and C4 uses scalar dot-product
  segment power (`thorax_dist_seg_pwr`), invariant to handedness.

Inference:
- Controls: `mer_ms`, `pelvis_entry` (matching q54 / batch BM Q5).
- Within (pitcher-centred) and between (pitcher means), pitcher-cluster bootstrap
  (2,000 draws, `np.random.default_rng(0)`):
    `r_a = r(slowing, C | mer_ms, pelvis_entry)`
    `r_b = r(C, speed | slowing, mer_ms, pelvis_entry)`
    standardised OLS `beta_a`, `beta_b`, `beta_direct`, `beta_indirect = beta_a * beta_b`
    with 95% bootstrap percentile CI.
- Split-half confirmation (sorted unique sessions, `np.random.default_rng(48)`,
  2 halves): within-pitcher bootstrap on the single candidate with largest
  `|within beta_indirect|`.

Outputs (`pelvis_slowing_downstream_outputs/`, 3 CSVs):
- `per_pitch.csv`
- `mediation_summary.csv`
- `validation_and_split.csv`
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analyze_pitching_batch_ac as ac
import analyze_pitching_batch_s as arm
import analyze_pitching_batch_t as bt
import analyze_trunk_flexion_rate_redo as flex_redo
import check_torso_velo_x_flexion as flex_chk

ID = ac.ID
SPEED = ac.SPEED
FP, MER, BR = ac.FP, ac.MER, ac.BR
SLOWING = "pelvis_slowing"
CONTROLS = ("mer_ms", "pelvis_entry")
POI_THORAX_DISTAL = "thorax_distal_transfer_fp_br"
PWR_COL = "thorax_dist_seg_pwr"

CANDIDATES = (
    "c1_flex_rate_peak",
    "c1_flex_rate_mean",
    "c2_thorax_vx_change",
    "c3_shoulder_vx_mer",
    "c4_thorax_distal_transfer_fp_mer",
)

N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 48
OUT = ac.PY / "pelvis_slowing_downstream_outputs"


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def fast_partial_r(arr: np.ndarray, ia: int, ib: int, ctrl_idx: list[int]) -> float:
    """Partial Pearson r between columns ia and ib controlling ctrl_idx (OLS with intercept)."""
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
    """Compute partial correlations and standardised OLS mediation terms for [X, M, Y, *C]."""
    ix, im, iy = 0, 1, 2
    ic = list(range(3, 3 + n_controls))

    r_total = fast_partial_r(arr, ix, iy, ic)
    r_a = fast_partial_r(arr, ix, im, ic)
    r_b = fast_partial_r(arr, im, iy, [ix, *ic])
    r_direct = fast_partial_r(arr, ix, iy, [im, *ic])
    r_m_y_raw = fast_partial_r(arr, im, iy, [])

    centered = arr - arr.mean(axis=0)
    scales = centered.std(axis=0, ddof=0)
    assert np.all(scales > 0.0), "Zero variance column in path_metrics"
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
    candidate: str,
    mode: str,
    sample: str,
    selected_for_split: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Pitcher-cluster bootstrap (2,000 draws, seed 0) matching batch_bk / torso_path."""
    cols = [SLOWING, candidate, SPEED, *CONTROLS]
    groups = [g[cols].to_numpy(dtype=float) for _, g in data.groupby("session", sort=True)]
    means = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - m for g, m in zip(groups, means)]
    n_pitchers = len(groups)
    n_pitches = len(data)
    n_ctrl = len(CONTROLS)

    def evaluate(idx: np.ndarray) -> tuple[dict[str, float], float]:
        arr = means[idx] if mode == "between" else np.concatenate([centered[i] for i in idx])
        return path_metrics(arr, n_ctrl)

    point, point_err = evaluate(np.arange(n_pitchers))
    assert point_err < 1e-10, f"OLS mediation identity failed ({candidate}, {mode}): err={point_err}"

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
                "candidate": candidate,
                "mode": mode,
                "sample": sample,
                "term": k,
                "estimate": point[k],
                "low": float(lo),
                "high": float(hi),
                "ci_excludes_0": bool(lo > 0.0 or hi < 0.0),
                "pitches": n_pitches,
                "pitchers": n_pitchers,
                "selected_for_split": bool(selected_for_split),
            }
        )
    return pd.DataFrame(rows), max_err


def split_halves(sessions: np.ndarray, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Sort unique sessions, permute with default_rng(seed), split into 2 halves."""
    roster = np.sort(np.unique(sessions))
    order = np.random.default_rng(seed).permutation(roster)
    h1, h2 = np.array_split(order, 2)
    return h1, h2


def build_per_pitch() -> tuple[pd.DataFrame, dict[str, float]]:
    """Build 411-pitch dataset with q54 slowing + C1..C4 candidates and validate all sources."""
    poi = ac.load(
        "poi/poi_metrics.csv",
        "session",
        "p_throws",
        SPEED,
        FP,
        POI_THORAX_DISTAL,
    ).set_index(ID, verify_integrity=True)
    assert set(poi["p_throws"]).issubset({"R", "L"}), f"Unexpected p_throws: {set(poi['p_throws'])}"

    markers = ac.groups(
        "landmarks",
        FP,
        MER,
        BR,
        "lead_hip_x",
        "rear_hip_x",
        "thorax_prox_x",
        "thorax_dist_x",
        "shoulder_jc_x",
    )
    energy = ac.groups("energy_flow", FP, MER, BR, PWR_COL)
    sag_rates = flex_redo.sagittal_rates()

    assert set(poi.index) == set(markers) == set(energy) == set(sag_rates), (
        "Pitch-set mismatch across poi, landmarks, energy_flow, and sagittal_rates"
    )

    rows = []
    for key in poi.index:
        g = markers[key]
        ge = energy[key]
        t = g["time"].to_numpy(dtype=float)
        t_sag, rate_b = sag_rates[key]
        np.testing.assert_array_equal(t, ge["time"].to_numpy(dtype=float))
        np.testing.assert_array_equal(t, t_sag)
        assert np.all(np.diff(t) > 0.0), f"{key}: non-increasing time grid"

        fp_t, mer_t, br_t = (float(g[c].iloc[0]) for c in (FP, MER, BR))
        assert abs(fp_t - float(poi.at[key, FP])) <= flex_chk.EVENT_TOL_S, f"{key}: FP mismatch vs POI"
        for col, ref_val in ((FP, fp_t), (MER, mer_t), (BR, br_t)):
            assert abs(float(ge[col].iloc[0]) - ref_val) <= flex_chk.EVENT_TOL_S, (
                f"{key}: {col} mismatch between landmarks and energy_flow"
            )

        fp, mer, br = [ac.z.w.prior.event_index(t, val) for val in (fp_t, mer_t, br_t)]
        cut = (fp + mer) // 2
        lo = (fp + cut) // 2
        w0 = lo - 1  # Exact frame of post_pelvis_end_ms
        pre = slice(fp - 3, fp)
        post = slice(lo - 3, lo)
        assert fp >= 3 and post.start >= fp and t[post.stop - 1] < t[lo], key
        assert 0 < w0 < mer < br < len(t) - 1, f"{key}: invalid window indices ({w0}, {mer}, {br})"

        pelvis_x = (
            g["lead_hip_x"].to_numpy(dtype=float) + g["rear_hip_x"].to_numpy(dtype=float)
        ) / 2.0
        entry = ac.slope(t[pre], pelvis_x[pre])
        slowing = entry - ac.slope(t[post], pelvis_x[post])
        mer_ms = 1000.0 * (t[mer] - t[fp])
        post_end_ms = 1000.0 * (t[w0] - t[fp])
        win = slice(w0, mer + 1)

        # C1: landmark sagittal pitch rate (deg/s, + = forward flexion) over [post_pelvis_end_ms, MER]
        seg_flex = rate_b[win]
        assert np.isfinite(seg_flex).all(), f"{key}: non-finite sagittal pitch rate in window"
        c1_peak = float(np.max(seg_flex))
        c1_mean = float(np.mean(seg_flex))
        c1_check_fp_br = float(np.mean(rate_b[fp : br + 1]))

        # C2: thorax centre forward (+x) velocity change over [post_pelvis_end_ms, MER]
        thorax_x = (
            g["thorax_prox_x"].to_numpy(dtype=float) + g["thorax_dist_x"].to_numpy(dtype=float)
        ) / 2.0
        assert np.isfinite(thorax_x[w0 - 1 : mer + 2]).all(), f"{key}: non-finite thorax_x around window"
        v_thorax_x = arm.gradient(thorax_x)
        c2_start = float(v_thorax_x[w0])
        c2_mer = float(v_thorax_x[mer])
        c2_change = float(c2_mer - c2_start)

        # C3: throwing-shoulder joint-centre forward (+x) velocity at MER
        shoulder_x = g["shoulder_jc_x"].to_numpy(dtype=float)
        assert np.isfinite(shoulder_x[mer - 1 : mer + 2]).all(), f"{key}: non-finite shoulder_jc_x around MER"
        v_shoulder_x = arm.gradient(shoulder_x)
        c3_mer = float(v_shoulder_x[mer])

        # C4: thorax distal (to throwing shoulder) positive energy transfer over FP -> MER
        # CMO.v3s: RTA_DIST_SP is energy flow INTO thorax at shoulder; outflow to shoulder is -PWR_COL.
        t_fm, p_fm = bt.window(ge, t[fp], t[mer], [PWR_COL])
        t_fb, p_fb = bt.window(ge, t[fp], t[br], [PWR_COL])
        c4_fp_mer = float(bt.positive(t_fm, -p_fm[:, 0]))
        c4_recon_fp_br = float(bt.positive(t_fb, -p_fb[:, 0]))
        c4_net_fp_br = float(bt.signed(t_fb, -p_fb[:, 0]))

        rows.append(
            {
                ID: key,
                "session": int(poi.at[key, "session"]),
                "p_throws": str(poi.at[key, "p_throws"]),
                SPEED: float(poi.at[key, SPEED]),
                "pelvis_entry": float(entry),
                SLOWING: float(slowing),
                "mer_ms": float(mer_ms),
                "post_pelvis_end_ms": float(post_end_ms),
                "window_ms": float(mer_ms - post_end_ms),
                "window_n_frames": int(mer - w0 + 1),
                "c1_flex_rate_peak": c1_peak,
                "c1_flex_rate_mean": c1_mean,
                "c2_thorax_vx_start": c2_start,
                "c2_thorax_vx_mer": c2_mer,
                "c2_thorax_vx_change": c2_change,
                "c3_shoulder_vx_mer": c3_mer,
                "c4_thorax_distal_transfer_fp_mer": c4_fp_mer,
                "c4_recon_fp_br": c4_recon_fp_br,
                "c4_net_fp_br": c4_net_fp_br,
                POI_THORAX_DISTAL: float(poi.at[key, POI_THORAX_DISTAL]),
                "c1_check_mean_b_fp_br": c1_check_fp_br,
            }
        )

    df = pd.DataFrame(rows).set_index(ID, verify_integrity=True)
    req_cols = [SPEED, SLOWING, *CONTROLS, *CANDIDATES, "c4_recon_fp_br", POI_THORAX_DISTAL]
    assert np.isfinite(df[req_cols].to_numpy(dtype=float)).all(), "Non-finite values in analysis columns"
    assert len(df) == 411 and df["session"].nunique() == 100

    # Verification 1: exact match against pelvis_slowing_torso_path_outputs/per_pitch.csv & q54 CSV
    ref_tp = pd.read_csv(
        ac.PY / "pelvis_slowing_torso_path_outputs" / "per_pitch.csv",
        usecols=[ID, "pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms"],
        dtype={ID: str},
    ).set_index(ID, verify_integrity=True).loc[df.index]
    q54_max_err = max(
        float(np.max(np.abs(df[c].to_numpy() - ref_tp[c].to_numpy())))
        for c in ("pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms")
    )
    assert q54_max_err < 1e-10, f"Mismatch vs torso_path/q54 per_pitch: max_abs_err={q54_max_err}"

    # Verification 2: C1 sagittal pitch rate matches check_torso_velo_x_flexion.py output
    ref_flex = pd.read_csv(
        flex_chk.OUT_DIR / "per_pitch.csv",
        usecols=[ID, "mean_b_fp_br"],
        dtype={ID: str},
    ).set_index(ID, verify_integrity=True).loc[df.index]
    c1_ref_max_err = float(
        np.max(np.abs(df["c1_check_mean_b_fp_br"].to_numpy() - ref_flex["mean_b_fp_br"].to_numpy()))
    )
    assert c1_ref_max_err < 1e-8, f"C1 sagittal rate mismatch vs check_torso_velo_x_flexion: {c1_ref_max_err}"

    # Verification 3: C4 FP->BR reconstruction matches POI thorax_distal_transfer_fp_br (ALL, R, L)
    c4_r_all = pearson_r(df["c4_recon_fp_br"].to_numpy(), df[POI_THORAX_DISTAL].to_numpy())
    c4_mae_all = float(np.mean(np.abs(df["c4_recon_fp_br"].to_numpy() - df[POI_THORAX_DISTAL].to_numpy())))
    c4_net_r_all = pearson_r(df["c4_net_fp_br"].to_numpy(), df[POI_THORAX_DISTAL].to_numpy())
    c4_net_mae_all = float(np.mean(np.abs(df["c4_net_fp_br"].to_numpy() - df[POI_THORAX_DISTAL].to_numpy())))
    mask_r = df["p_throws"] == "R"
    mask_l = df["p_throws"] == "L"
    c4_r_r = pearson_r(df.loc[mask_r, "c4_recon_fp_br"].to_numpy(), df.loc[mask_r, POI_THORAX_DISTAL].to_numpy())
    c4_r_l = pearson_r(df.loc[mask_l, "c4_recon_fp_br"].to_numpy(), df.loc[mask_l, POI_THORAX_DISTAL].to_numpy())
    if not (c4_r_all > 0.95 and c4_r_r > 0.95 and c4_r_l > 0.95):
        raise ValueError(
            f"C4 FP->BR reconstruction failed POI validation: "
            f"r_all={c4_r_all:.4f}, r_R={c4_r_r:.4f}, r_L={c4_r_l:.4f}, "
            f"mae_pos={c4_mae_all:.2f} J, net_r={c4_net_r_all:.4f}, mae_net={c4_net_mae_all:.2f} J"
        )

    checks = {
        "q54_max_abs_err": q54_max_err,
        "c1_ref_max_abs_err": c1_ref_max_err,
        "c4_fp_br_r_all": c4_r_all,
        "c4_fp_br_r_R": c4_r_r,
        "c4_fp_br_r_L": c4_r_l,
        "c4_fp_br_mae_pos_J": c4_mae_all,
        "c4_fp_br_r_net_all": c4_net_r_all,
        "c4_fp_br_mae_net_J": c4_net_mae_all,
        "c4_mer_share_median": float(np.median(df["c4_thorax_distal_transfer_fp_mer"] / df["c4_recon_fp_br"])),
    }
    return df, checks


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df, val = build_per_pitch()

    h1, h2 = split_halves(df["session"].to_numpy(), seed=SPLIT_SEED)
    assert set(h1) | set(h2) == set(df["session"].unique()) and set(h1).isdisjoint(h2)
    df["split_half_seed48"] = np.where(df["session"].isin(h1), "half1", "half2")
    per_pitch_path = OUT / "per_pitch.csv"
    df.reset_index().to_csv(per_pitch_path, index=False)

    # Full-sample mediation for all candidates (within and between)
    frames: list[pd.DataFrame] = []
    max_ols_err = 0.0
    for cand in CANDIDATES:
        for mode in ("within", "between"):
            res, err = bootstrap_path(df, cand, mode, "all", selected_for_split=False)
            frames.append(res)
            if err > max_ols_err:
                max_ols_err = err

    full_summary = pd.concat(frames, ignore_index=True)

    # Select single candidate with largest |within beta_indirect| for split-half (seed 48)
    within_ind = full_summary[
        (full_summary["mode"] == "within")
        & (full_summary["sample"] == "all")
        & (full_summary["term"] == "beta_indirect")
    ].copy()
    assert len(within_ind) == len(CANDIDATES)
    top_cand = str(within_ind.iloc[int(np.argmax(np.abs(within_ind["estimate"].to_numpy())))]["candidate"])

    full_summary.loc[full_summary["candidate"] == top_cand, "selected_for_split"] = True
    split_frames = [full_summary]
    for label, sel in (("half1", h1), ("half2", h2)):
        sub = df[df["session"].isin(sel)]
        res, err = bootstrap_path(sub, top_cand, "within", label, selected_for_split=True)
        split_frames.append(res)
        if err > max_ols_err:
            max_ols_err = err

    summary = pd.concat(split_frames, ignore_index=True)
    summary_path = OUT / "mediation_summary.csv"
    summary.to_csv(summary_path, index=False)

    def get_row(candidate: str, mode: str, sample: str, term: str) -> pd.Series:
        sub = summary[
            (summary["candidate"] == candidate)
            & (summary["mode"] == mode)
            & (summary["sample"] == sample)
            & (summary["term"] == term)
        ]
        assert len(sub) == 1
        return sub.iloc[0]

    # Verify total effect matches batch BM Q5 exactly
    bm_ref = pd.read_csv(ac.PY / "pitching_batch_bm_outputs" / "q5_braking_pelvis_decel_speed.csv")
    ref_w = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "within")].iloc[0]
    ref_b = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "between")].iloc[0]
    tot_w = get_row(CANDIDATES[0], "within", "all", "r_total")
    tot_b = get_row(CANDIDATES[0], "between", "all", "r_total")
    repro_w_diff = abs(float(tot_w["estimate"]) - float(ref_w["all_r"]))
    repro_b_diff = abs(float(tot_b["estimate"]) - float(ref_b["all_r"]))
    assert repro_w_diff < 1e-6 and repro_b_diff < 1e-6, (
        f"BM Q5 reproduction mismatch: within={repro_w_diff}, between={repro_b_diff}"
    )

    # Build validation_and_split.csv
    checks_rows: list[dict[str, object]] = [
        {"section": "repro", "metric": "n_pitches", "value": int(len(df)), "detail": "411 expected"},
        {"section": "repro", "metric": "n_pitchers", "value": int(df["session"].nunique()), "detail": "100 expected"},
        {"section": "repro", "metric": "q54_max_abs_err", "value": val["q54_max_abs_err"], "detail": "vs pelvis_slowing_torso_path_outputs/per_pitch.csv"},
        {"section": "repro", "metric": "c1_ref_max_abs_err", "value": val["c1_ref_max_abs_err"], "detail": "vs torso_velo_x_check_outputs/per_pitch.csv mean_b_fp_br"},
        {"section": "repro", "metric": "bm_q5_within_r_diff", "value": repro_w_diff, "detail": f"est={tot_w['estimate']:+.6f} ref={ref_w['all_r']:+.6f}"},
        {"section": "repro", "metric": "bm_q5_between_r_diff", "value": repro_b_diff, "detail": f"est={tot_b['estimate']:+.6f} ref={ref_b['all_r']:+.6f}"},
        {"section": "repro", "metric": "ols_mediation_identity_max_err", "value": max_ols_err, "detail": "max |(beta_total - beta_direct) - beta_a*beta_b|"},
        {"section": "c4_validation", "metric": "fp_br_pos_r_all", "value": val["c4_fp_br_r_all"], "detail": f"R={val['c4_fp_br_r_R']:.4f}, L={val['c4_fp_br_r_L']:.4f}, MAE={val['c4_fp_br_mae_pos_J']:.2f} J"},
        {"section": "c4_validation", "metric": "fp_br_net_r_all", "value": val["c4_fp_br_r_net_all"], "detail": f"MAE_net={val['c4_fp_br_mae_net_J']:.2f} J"},
        {"section": "c4_validation", "metric": "fp_mer_share_of_fp_br_median", "value": val["c4_mer_share_median"], "detail": "median c4_fp_mer / c4_recon_fp_br"},
    ]

    for col in ("post_pelvis_end_ms", "mer_ms", "window_ms", "window_n_frames"):
        q25, med, q75 = np.quantile(df[col].to_numpy(dtype=float), [0.25, 0.50, 0.75])
        checks_rows.append(
            {
                "section": "window",
                "metric": f"{col}_median",
                "value": float(med),
                "detail": f"IQR=[{q25:.2f}, {q75:.2f}], range=[{df[col].min():.2f}, {df[col].max():.2f}]",
            }
        )

    mask_r = df["p_throws"] == "R"
    mask_l = df["p_throws"] == "L"
    for cand in CANDIDATES:
        vals = df[cand].to_numpy(dtype=float)
        checks_rows.append(
            {
                "section": "candidate_desc",
                "metric": f"{cand}_mean",
                "value": float(np.mean(vals)),
                "detail": (
                    f"SD={float(np.std(vals, ddof=1)):.3f}, "
                    f"R_mean={float(df.loc[mask_r, cand].mean()):.3f}, "
                    f"L_mean={float(df.loc[mask_l, cand].mean()):.3f}"
                ),
            }
        )

    checks_rows.append(
        {
            "section": f"split_seed{SPLIT_SEED}",
            "metric": "selected_candidate",
            "value": float(abs(get_row(top_cand, "within", "all", "beta_indirect")["estimate"])),
            "detail": f"candidate={top_cand}, half1_pitchers={len(h1)}, half2_pitchers={len(h2)}",
        }
    )
    for term in ("beta_indirect", "r_a", "r_b", "beta_direct", "r_total"):
        r_all = get_row(top_cand, "within", "all", term)
        r1 = get_row(top_cand, "within", "half1", term)
        r2 = get_row(top_cand, "within", "half2", term)
        same = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]))
        h2_ok = bool(r2["ci_excludes_0"])
        checks_rows.append(
            {
                "section": f"split_seed{SPLIT_SEED}_{top_cand}",
                "metric": f"{term}_confirmed",
                "value": int(same and h2_ok),
                "detail": (
                    f"all={r_all['estimate']:+.4f} [{r_all['low']:+.4f},{r_all['high']:+.4f}] | "
                    f"h1={r1['estimate']:+.4f} [{r1['low']:+.4f},{r1['high']:+.4f}] | "
                    f"h2={r2['estimate']:+.4f} [{r2['low']:+.4f},{r2['high']:+.4f}] | "
                    f"same_sign={same}, h2_ci_excl_0={h2_ok}"
                ),
            }
        )

    checks_path = OUT / "validation_and_split.csv"
    pd.DataFrame(checks_rows).to_csv(checks_path, index=False)

    # Compact console output only
    def fmt(row: pd.Series) -> str:
        return f"{row['estimate']:+.4f} [{row['low']:+.4f},{row['high']:+.4f}]"

    print(
        f"REPRO  n={len(df)}/{df['session'].nunique()} q54_err={val['q54_max_abs_err']:.2e} "
        f"c1_err={val['c1_ref_max_abs_err']:.2e} bm_diff=({repro_w_diff:.2e},{repro_b_diff:.2e}) "
        f"c4_fp_br_r={val['c4_fp_br_r_all']:.4f} (R={val['c4_fp_br_r_R']:.4f},L={val['c4_fp_br_r_L']:.4f},"
        f"MAE={val['c4_fp_br_mae_pos_J']:.2f}J) ols_err={max_ols_err:.2e}",
        flush=True,
    )
    med_pe, med_mer, med_win = (float(df[c].median()) for c in ("post_pelvis_end_ms", "mer_ms", "window_ms"))
    print(
        f"WINDOW post_end={med_pe:.1f}ms -> mer={med_mer:.1f}ms (dur={med_win:.1f}ms, "
        f"med_frames={int(df['window_n_frames'].median())}) | "
        f"total within r={fmt(tot_w)} between r={fmt(tot_b)}",
        flush=True,
    )
    for cand in CANDIDATES:
        for mode in ("within", "between"):
            ra = get_row(cand, mode, "all", "r_a")
            rb = get_row(cand, mode, "all", "r_b")
            bi = get_row(cand, mode, "all", "beta_indirect")
            bd = get_row(cand, mode, "all", "beta_direct")
            tag = "*" if (cand == top_cand and mode == "within") else " "
            print(
                f"{tag}{cand:32s} {mode:7s} r_a={fmt(ra)} r_b={fmt(rb)} "
                f"ind={fmt(bi)} dir={fmt(bd)}",
                flush=True,
            )

    for term in ("beta_indirect", "r_a", "r_b", "beta_direct"):
        r_all = get_row(top_cand, "within", "all", term)
        r1 = get_row(top_cand, "within", "half1", term)
        r2 = get_row(top_cand, "within", "half2", term)
        ok = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]) and r2["ci_excludes_0"])
        print(
            f"SPLIT48 {top_cand} {term:13s}: all={fmt(r_all)} | h1={fmt(r1)} | h2={fmt(r2)} -> "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    print(f"OUT {per_pitch_path.name}, {summary_path.name}, {checks_path.name} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
