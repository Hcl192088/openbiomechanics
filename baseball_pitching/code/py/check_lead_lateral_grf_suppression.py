"""Decompose the suppression between lead-foot lateral GRF impulse (L1) and pitch speed.

Context (`結論/細節/前腳側向地面反力與球速.md`):
  - Between pitchers, L1 (`lat_impulse_per_mass`, FP->MER signed lateral impulse / mass,
    + = toward glove side) alone has r ~= +0.045 with `pitch_speed_mph`, whereas
    partial r controlling both braking impulse / mass (`braking_impulse_per_mass`)
    and `stride_angle` rises to +0.338 [+0.159, +0.495].
  - This script decomposes that suppression across both between-pitcher (pitcher
    means) and within-pitcher (pitcher-centred) levels using exact pitcher /
    pitcher-cluster bootstrap (N = 2000, seed = 0):
      1. r(L1, speed); partial | braking only; partial | stride_angle only;
         partial | both (verifies reproduction of +0.338 within 1e-3).
      2. Pairwise correlations: r(L1, braking), r(L1, stride_angle),
         r(braking, speed), r(stride_angle, speed), and r(braking, stride_angle).
      3. Standardised OLS `pitch_speed_mph ~ L1 + braking + stride_angle` with
         bootstrap 95% CIs (plus raw slopes, R^2, and VIFs).
      4. Identical 1-3 within pitcher (pitcher-centred).

Reuse & sign handling:
  - Imports window/integration helpers, column constants, labels, and bootstrap/OLS
    functions directly from `analyze_lead_lateral_grf.py` (without modifying it).
  - Because `analyze_lead_lateral_grf.py` runs per-pitch data loading and FP->MER
    feature extraction inline inside `main()` rather than as a standalone importable
    function, `load_per_pitch_features()` copies that exact per-pitch computation
    verbatim (native 1,080 Hz `[fp_poi_time, MER_time]` with linear endpoint
    interpolation; `lead_force_y` already mirrored for left-handers, so
    `mult_to_glove = +1` for both R and L, + = toward glove side).

Outputs (2 new CSVs only) in `baseball_pitching/code/py/lead_lateral_grf_outputs/`:
  1. `suppression.csv`
  2. `per_pitch.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_lead_lateral_grf import (
    BOOT_SEED,
    BRAKE_COL,
    DATA_DIR,
    L1_COL,
    MASS_COL,
    METRIC_LABELS,
    N_BOOT,
    OUT_DIR,
    SPEED_COL,
    STRIDE_ANG_COL,
    _trapz,
    between_pitcher_ols_target,
    ci_excludes_zero,
    extract_window,
    integrate_positive,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_partial_r,
    within_pitcher_ols_target,
)
from analyze_separation_closing_sources import r_pvalue

REF_PARTIAL_R_BOTH = 0.33843898647942994
REF_TARGET_ROUND = 0.338
REPRO_TOL = 1e-3

OLS_XCOLS = [L1_COL, BRAKE_COL, STRIDE_ANG_COL]
OLS_UNITS = {
    L1_COL: "mph/Ns/kg",
    BRAKE_COL: "mph/Ns/kg",
    STRIDE_ANG_COL: "mph/deg",
}
OLS_ITEMS = {
    L1_COL: "ols_L1",
    BRAKE_COL: "ols_braking",
    STRIDE_ANG_COL: "ols_stride_angle",
}


def load_per_pitch_features() -> pd.DataFrame:
    """Compute per-pitch L1, braking impulse/mass, stride_angle, speed, and session.

    Copied verbatim from the inline per-pitch loading and FP->MER extraction block
    in `analyze_lead_lateral_grf.main()` because `analyze_lead_lateral_grf.py` does
    not expose that pipeline as a standalone importable function. Reuses `_trapz`,
    `integrate_positive`, `extract_window`, and `require_cols` directly from
    `analyze_lead_lateral_grf.py`.

    Sign convention (verified via single-support Newton's 2nd law in
    `analyze_lead_lateral_grf.py` / `checks.csv`):
      - `lead_force_y` is already mirrored for left-handers (`p_throws == "L"`),
        so `sign_to_glove = +1.0` for both R and L (+ = toward glove side).
      - `L1` (`lat_impulse_per_mass`) = integral of `lead_force_y` over
        `[fp_poi_time, MER_time]` / `session_mass_kg` (N*s/kg).
      - `braking_impulse_per_mass` = integral of `max(lead_force_x, 0)` over
        `[fp_poi_time, MER_time]` / `session_mass_kg` (N*s/kg).
    """
    # --- Copied verbatim (scoped to L1/braking/stride_angle/speed) from analyze_lead_lateral_grf.main() ---
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        STRIDE_ANG_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    if int(poi["session_pitch"].duplicated().sum()) != 0:
        raise SystemExit("STOP: duplicate session_pitch in poi_metrics.csv.")

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    if not bool((poi["session"].astype(str) == poi["session_from_id"]).all()):
        raise SystemExit("STOP: session prefix does not match poi_metrics.csv session.")
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_nonnull = bool(poi["fp_poi_time"].notna().all())
    fp_range_ok = bool(fp_nonnull and (poi["fp_poi_range_ms"].dropna() == 0.0).all())
    if not fp_range_ok:
        raise SystemExit("STOP: fp_poi_time incomplete or fp_poi_range_ms != 0.")

    meta_cols = ["session_pitch", "session", MASS_COL, SPEED_COL]
    meta = pd.read_csv(
        DATA_DIR / "metadata.csv",
        usecols=lambda c: c in meta_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(meta, meta_cols, "metadata.csv")
    if int(meta["session_pitch"].duplicated().sum()) != 0:
        raise SystemExit("STOP: duplicate session_pitch in metadata.csv.")
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_pitch_speed_mph"})

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    meta_ok = bool(df[MASS_COL].notna().all() and (df[MASS_COL] > 0).all())
    sess_match_meta = bool((df["session"].astype(str) == df["meta_session"].astype(str)).all())
    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_pitch_speed_mph"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    hand_valid = bool(df["p_throws"].isin(["R", "L"]).all())
    if not (meta_ok and sess_match_meta and speed_match_meta and hand_unique and hand_valid):
        raise SystemExit("STOP: metadata, speed, session, or handedness integrity check failed.")

    fp_cols = [
        "session_pitch",
        "time",
        "lead_force_x",
        "lead_force_y",
        "fp_poi_time",
        "MER_time",
    ]
    fp_sig = pd.read_csv(
        DATA_DIR / "full_sig" / "force_plate.csv",
        usecols=lambda c: c in fp_cols,
        dtype={"session_pitch": str},
    )
    require_cols(fp_sig, fp_cols, "force_plate.csv")
    if int(fp_sig.duplicated(["session_pitch", "time"]).sum()) != 0:
        raise SystemExit("STOP: duplicate (session_pitch, time) in force_plate.csv.")
    fp_sig = fp_sig.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    fp_grp = {k: g for k, g in fp_sig.groupby("session_pitch", sort=False)}

    poi_pids = set(df["session_pitch"])
    fp_pids = set(fp_grp.keys())
    if not fp_pids.issubset(poi_pids) or len(fp_pids) == 0:
        raise SystemExit("STOP: unexpected session_pitch coverage in force_plate.csv.")

    poi_idx = df.set_index("session_pitch", drop=False)
    rows: list[dict[str, object]] = []
    max_fp_time_diff = 0.0
    n_nonmono_fp = 0
    n_invalid_fp_mer = 0

    for pid in df["session_pitch"]:
        if pid not in fp_grp:
            continue
        prow = poi_idx.loc[pid]
        mass_kg = float(prow[MASS_COL])
        fp_poi = float(prow["fp_poi_time"])

        gf = fp_grp[pid]
        tf = gf["time"].to_numpy(dtype=float)
        if not (np.diff(tf) > 0.0).all():
            n_nonmono_fp += 1

        fp_f = float(gf["fp_poi_time"].iloc[0])
        mer_f = float(gf["MER_time"].iloc[0])
        max_fp_time_diff = max(max_fp_time_diff, abs(fp_f - fp_poi))

        lfx = gf["lead_force_x"].to_numpy(dtype=float)
        lfy = gf["lead_force_y"].to_numpy(dtype=float)

        win = extract_window(tf, [lfx, lfy], fp_poi, mer_f)
        if win is None:
            n_invalid_fp_mer += 1
            continue

        tw, (lfx_w, lfy_w) = win
        lat_imp_raw_ns = _trapz(lfy_w, tw)
        lat_imp_raw_per_mass = lat_imp_raw_ns / mass_kg
        brk_pos_ns = integrate_positive(tw, lfx_w)
        brk_per_mass = brk_pos_ns / mass_kg

        # Verified sign handling from analyze_lead_lateral_grf.py:
        # lead_force_y is already mirrored for LHP; mult_to_glove = +1 for both R and L.
        sign_to_glove = 1.0
        rows.append(
            {
                "session_pitch": str(pid),
                "session": str(prow["session"]),
                "p_throws": str(prow["p_throws"]),
                L1_COL: sign_to_glove * lat_imp_raw_per_mass,
                BRAKE_COL: brk_per_mass,
                STRIDE_ANG_COL: float(prow[STRIDE_ANG_COL]),
                SPEED_COL: float(prow[SPEED_COL]),
            }
        )

    if n_nonmono_fp != 0 or n_invalid_fp_mer != 0 or max_fp_time_diff >= 1e-4:
        raise SystemExit(
            f"STOP: force_plate timing/window check failed "
            f"(nonmono={n_nonmono_fp}, invalid={n_invalid_fp_mer}, max_fp_diff={max_fp_time_diff:.6f}s)."
        )

    return pd.DataFrame(rows)


def compute_vifs(X: np.ndarray, centre: bool) -> np.ndarray:
    """Compute variance inflation factors (diag of inverse correlation matrix)."""
    X0 = X - X.mean(axis=0) if centre else X
    sd = np.sqrt(np.mean(X0 * X0, axis=0))
    if np.any(sd <= 0.0) or not np.all(np.isfinite(sd)):
        return np.full(X.shape[1], np.nan, dtype=float)
    Z = X0 / sd
    corr = (Z.T @ Z) / float(len(X0))
    try:
        return np.diag(np.linalg.inv(corr)).astype(float)
    except np.linalg.LinAlgError:
        return np.full(X.shape[1], np.nan, dtype=float)


def eval_between_corr(
    ath: pd.DataFrame,
    df_fp: pd.DataFrame,
    block: str,
    item: str,
    xcol: str,
    ycol: str,
    zcols: list[str],
) -> dict[str, object]:
    """Between-pitcher Pearson or partial r with pitcher bootstrap 95% CI."""
    cols = [xcol, ycol] + list(zcols)
    sa = ath.dropna(subset=cols)
    xv = sa[xcol].to_numpy(dtype=float)
    yv = sa[ycol].to_numpy(dtype=float)
    zv = sa[zcols].to_numpy(dtype=float) if zcols else None
    r, lo, hi, p_val = safe_boot_r_ci(xv, yv, zv)
    n_pitches = int(df_fp.dropna(subset=cols).shape[0])
    return dict(
        level="between_pitchers",
        block=block,
        item=item,
        x_var=xcol,
        x_label=METRIC_LABELS[xcol],
        y_var=ycol,
        y_label=METRIC_LABELS[ycol],
        controls=" + ".join(zcols) if zcols else "none",
        stat_type="partial_r" if zcols else "pearson_r",
        n_pitchers=int(len(sa)),
        n_pitches=n_pitches,
        n_pitchers_ge2=np.nan,
        estimate=float(r),
        ci_lo=float(lo),
        ci_hi=float(hi),
        ci_excl_0=ci_excludes_zero(lo, hi),
        analytic_p=float(p_val),
        raw_slope=np.nan,
        raw_slope_ci_lo=np.nan,
        raw_slope_ci_hi=np.nan,
        raw_slope_unit="",
        r2=np.nan,
        vif=np.nan,
        max_orth_err=np.nan,
    )


def eval_within_corr(
    df_fp: pd.DataFrame,
    block: str,
    item: str,
    xcol: str,
    ycol: str,
    zcols: list[str],
) -> dict[str, object]:
    """Within-pitcher (pitcher-centred) Pearson or partial r with cluster bootstrap 95% CI."""
    cols = [xcol, ycol] + list(zcols)
    d = df_fp.dropna(subset=cols + ["session"])
    n_pitches = int(len(d))
    n_pitchers = int(d["session"].nunique())
    r, lo, hi, n_ge2 = safe_within_pitcher_partial_r(df_fp, xcol, ycol, zcols)
    dfree = n_pitches - n_pitchers - 1 - len(zcols)
    p_val = r_pvalue(r, dfree)
    return dict(
        level="within_pitcher",
        block=block,
        item=item,
        x_var=xcol,
        x_label=METRIC_LABELS[xcol],
        y_var=ycol,
        y_label=METRIC_LABELS[ycol],
        controls=" + ".join(zcols) if zcols else "none",
        stat_type="partial_r" if zcols else "pearson_r",
        n_pitchers=n_pitchers,
        n_pitches=n_pitches,
        n_pitchers_ge2=int(n_ge2),
        estimate=float(r),
        ci_lo=float(lo),
        ci_hi=float(hi),
        ci_excl_0=ci_excludes_zero(lo, hi),
        analytic_p=float(p_val),
        raw_slope=np.nan,
        raw_slope_ci_lo=np.nan,
        raw_slope_ci_hi=np.nan,
        raw_slope_unit="",
        r2=np.nan,
        vif=np.nan,
        max_orth_err=np.nan,
    )


def eval_between_ols_all(ath: pd.DataFrame, df_fp: pd.DataFrame) -> list[dict[str, object]]:
    """Between-pitcher standardised OLS: speed ~ L1 + braking + stride_angle."""
    sa = ath.dropna(subset=[SPEED_COL] + OLS_XCOLS)
    vifs = compute_vifs(sa[OLS_XCOLS].to_numpy(dtype=float), centre=True)
    n_pitches = int(df_fp.dropna(subset=[SPEED_COL] + OLS_XCOLS).shape[0])

    rows: list[dict[str, object]] = []
    for idx, xcol in enumerate(OLS_XCOLS):
        fit = between_pitcher_ols_target(ath, SPEED_COL, OLS_XCOLS, target_idx=idx)
        others = [c for c in OLS_XCOLS if c != xcol]
        lo = float(fit["std_beta_ci_lo"])
        hi = float(fit["std_beta_ci_hi"])
        rows.append(
            dict(
                level="between_pitchers",
                block="3_std_ols",
                item=OLS_ITEMS[xcol],
                x_var=xcol,
                x_label=METRIC_LABELS[xcol],
                y_var=SPEED_COL,
                y_label=METRIC_LABELS[SPEED_COL],
                controls=" + ".join(others),
                stat_type="std_beta",
                n_pitchers=int(fit["n_pitchers"]),
                n_pitches=n_pitches,
                n_pitchers_ge2=np.nan,
                estimate=float(fit["std_beta"]),
                ci_lo=lo,
                ci_hi=hi,
                ci_excl_0=ci_excludes_zero(lo, hi),
                analytic_p=float(fit["analytic_p"]),
                raw_slope=float(fit["slope"]),
                raw_slope_ci_lo=float(fit["slope_ci_lo"]),
                raw_slope_ci_hi=float(fit["slope_ci_hi"]),
                raw_slope_unit=OLS_UNITS[xcol],
                r2=float(fit["r2"]),
                vif=float(vifs[idx]),
                max_orth_err=float(fit["max_orth_err"]),
            )
        )
    return rows


def eval_within_ols_all(df_fp: pd.DataFrame) -> list[dict[str, object]]:
    """Within-pitcher (pitcher-centred) standardised OLS: speed ~ L1 + braking + stride_angle."""
    d = df_fp.dropna(subset=[SPEED_COL] + OLS_XCOLS + ["session"]).copy()
    xc_mat = np.column_stack(
        [
            (d[c] - d.groupby("session")[c].transform("mean")).to_numpy(dtype=float)
            for c in OLS_XCOLS
        ]
    )
    vifs = compute_vifs(xc_mat, centre=False)

    rows: list[dict[str, object]] = []
    for idx, xcol in enumerate(OLS_XCOLS):
        fit = within_pitcher_ols_target(df_fp, SPEED_COL, OLS_XCOLS, target_idx=idx)
        others = [c for c in OLS_XCOLS if c != xcol]
        lo = float(fit["std_beta_ci_lo"])
        hi = float(fit["std_beta_ci_hi"])
        rows.append(
            dict(
                level="within_pitcher",
                block="3_std_ols",
                item=OLS_ITEMS[xcol],
                x_var=xcol,
                x_label=METRIC_LABELS[xcol],
                y_var=SPEED_COL,
                y_label=METRIC_LABELS[SPEED_COL],
                controls=" + ".join(others),
                stat_type="std_beta",
                n_pitchers=int(fit["n_pitchers"]),
                n_pitches=int(fit["n_pitches"]),
                n_pitchers_ge2=int(fit["n_pitchers_ge2"]),
                estimate=float(fit["std_beta"]),
                ci_lo=lo,
                ci_hi=hi,
                ci_excl_0=ci_excludes_zero(lo, hi),
                analytic_p=float(fit["analytic_p"]),
                raw_slope=float(fit["slope"]),
                raw_slope_ci_lo=float(fit["slope_ci_lo"]),
                raw_slope_ci_hi=float(fit["slope_ci_hi"]),
                raw_slope_unit=OLS_UNITS[xcol],
                r2=float(fit["r2"]),
                vif=float(vifs[idx]),
                max_orth_err=float(fit["max_orth_err"]),
            )
        )
    return rows


def _fmt_est(row: pd.Series) -> str:
    star = "*" if bool(row["ci_excl_0"]) else ""
    return f"{float(row['estimate']):+.3f}[{float(row['ci_lo']):+.3f},{float(row['ci_hi']):+.3f}]{star}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_fp = load_per_pitch_features()

    # Save per-pitch dataset (L1, braking, stride_angle, speed, session + keys)
    per_pitch_path = OUT_DIR / "per_pitch.csv"
    df_fp.to_csv(per_pitch_path, index=False, encoding="utf-8-sig")

    # Pitcher-mean table (matched force-plate pitches, sorted by session)
    mean_cols = [L1_COL, BRAKE_COL, STRIDE_ANG_COL, SPEED_COL]
    ath = df_fp.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df_fp.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df_fp.groupby("session", sort=True).size().astype(int)

    partial_specs: list[tuple[str, str, str, list[str]]] = [
        ("r_L1_speed", L1_COL, SPEED_COL, []),
        ("partial_r_L1_speed_given_braking", L1_COL, SPEED_COL, [BRAKE_COL]),
        ("partial_r_L1_speed_given_stride_angle", L1_COL, SPEED_COL, [STRIDE_ANG_COL]),
        ("partial_r_L1_speed_given_both", L1_COL, SPEED_COL, [BRAKE_COL, STRIDE_ANG_COL]),
    ]
    pairwise_specs: list[tuple[str, str, str]] = [
        ("r_L1_braking", L1_COL, BRAKE_COL),
        ("r_L1_stride_angle", L1_COL, STRIDE_ANG_COL),
        ("r_braking_speed", BRAKE_COL, SPEED_COL),
        ("r_stride_angle_speed", STRIDE_ANG_COL, SPEED_COL),
        ("r_braking_stride_angle", BRAKE_COL, STRIDE_ANG_COL),
    ]

    rows: list[dict[str, object]] = []
    # Between-pitcher blocks 1-3
    for item, xcol, ycol, zcols in partial_specs:
        rows.append(eval_between_corr(ath, df_fp, "1_partial_decomp", item, xcol, ycol, zcols))
    for item, xcol, ycol in pairwise_specs:
        rows.append(eval_between_corr(ath, df_fp, "2_pairwise_r", item, xcol, ycol, []))
    rows.extend(eval_between_ols_all(ath, df_fp))

    # Within-pitcher (centred) blocks 1-3
    for item, xcol, ycol, zcols in partial_specs:
        rows.append(eval_within_corr(df_fp, "1_partial_decomp", item, xcol, ycol, zcols))
    for item, xcol, ycol in pairwise_specs:
        rows.append(eval_within_corr(df_fp, "2_pairwise_r", item, xcol, ycol, []))
    rows.extend(eval_within_ols_all(df_fp))

    res_df = pd.DataFrame(rows)
    supp_path = OUT_DIR / "suppression.csv"
    res_df.to_csv(supp_path, index=False, encoding="utf-8-sig")

    # Verify reproduction of between-pitcher partial r | both (+0.338 within 1e-3) & OLS orthogonality
    def _row(level: str, item: str) -> pd.Series:
        return res_df[(res_df["level"] == level) & (res_df["item"] == item)].iloc[0]

    pr_both_btw = float(_row("between_pitchers", "partial_r_L1_speed_given_both")["estimate"])
    repro_err_round = abs(pr_both_btw - REF_TARGET_ROUND)
    repro_err_exact = abs(pr_both_btw - REF_PARTIAL_R_BOTH)
    repro_ok = bool(np.isfinite(pr_both_btw) and repro_err_round < REPRO_TOL and repro_err_exact < REPRO_TOL)
    max_orth = float(np.nanmax(res_df["max_orth_err"].to_numpy(dtype=float)))
    orth_ok = bool(np.isfinite(max_orth) and max_orth < 1e-7)

    # Compact stdout summary
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    n_ge2 = int((ath["n_pitches"] >= 2).sum())
    print(
        f"Data: n={len(df_fp)} pitches, {len(ath)} pitchers ({n_r}R/{n_l}L, ge2={n_ge2}) | "
        f"boot={N_BOOT} seed={BOOT_SEED} | "
        f"Repro partial_r|both={pr_both_btw:+.4f} (vs {REF_TARGET_ROUND:+.3f} diff={repro_err_round:.4f}, "
        f"exact_diff={repro_err_exact:.2e}, {'PASS' if repro_ok else 'FAIL'}) | "
        f"orth={max_orth:.2e} ({'PASS' if orth_ok else 'FAIL'})"
    )

    for lvl, tag in [("between_pitchers", "BETWEEN"), ("within_pitcher", "WITHIN ")]:
        r0 = _row(lvl, "r_L1_speed")
        rb = _row(lvl, "partial_r_L1_speed_given_braking")
        rs = _row(lvl, "partial_r_L1_speed_given_stride_angle")
        r2 = _row(lvl, "partial_r_L1_speed_given_both")
        print(
            f"[{tag}] 1.L1-spd | raw={_fmt_est(r0)} | |brk={_fmt_est(rb)} | "
            f"|str={_fmt_est(rs)} | |both={_fmt_est(r2)}"
        )
        p_lb = _row(lvl, "r_L1_braking")
        p_ls = _row(lvl, "r_L1_stride_angle")
        p_bs = _row(lvl, "r_braking_speed")
        p_ss = _row(lvl, "r_stride_angle_speed")
        p_bstr = _row(lvl, "r_braking_stride_angle")
        print(
            f"[{tag}] 2.Pairs  | L1-brk={_fmt_est(p_lb)} | L1-str={_fmt_est(p_ls)} | "
            f"brk-spd={_fmt_est(p_bs)} | str-spd={_fmt_est(p_ss)} | brk-str={_fmt_est(p_bstr)}"
        )
        o_l1 = _row(lvl, "ols_L1")
        o_bk = _row(lvl, "ols_braking")
        o_st = _row(lvl, "ols_stride_angle")
        print(
            f"[{tag}] 3.StdOLS (R2={float(o_l1['r2']):.3f}) | "
            f"L1={_fmt_est(o_l1)}(VIF={float(o_l1['vif']):.2f}) | "
            f"brk={_fmt_est(o_bk)}(VIF={float(o_bk['vif']):.2f}) | "
            f"str={_fmt_est(o_st)}(VIF={float(o_st['vif']):.2f})"
        )

    print(f"Saved: {supp_path.name}, {per_pitch_path.name} in {OUT_DIR}")
    if not (repro_ok and orth_ok):
        raise SystemExit("STOP: reproduction or OLS orthogonality check failed.")


if __name__ == "__main__":
    main()
