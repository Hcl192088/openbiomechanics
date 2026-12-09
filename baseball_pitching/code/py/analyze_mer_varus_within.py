"""Analyze within- and between-pitcher MER vs elbow varus moment, timing, and split-half.

Reuses helpers, constants, and data conventions from
`analyze_elbow_varus_efficiency.py` (and `analyze_separation_timing.py`):
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata)
  - Foot plant (FP) = `fp_poi_time` strictly (never `fp_10_time` / `fp_100_time`)
  - Bootstrap CI = 2000 pitcher / pitcher-cluster resamples, `seed = 0`
  - Split-half = sorted sessions shuffled with `np.random.default_rng(12)`

Analyses:
  1. Within pitcher (pitcher-centred):
     - Joint OLS: `elbow_varus_moment` (raw Nm) ~ `pitch_speed_mph` +
       `max_shoulder_external_rotation` (MER, deg); reports `b_mer` (Nm/deg) and
       `b_speed` (Nm/mph) with pitcher-cluster bootstrap 95% CIs.
     - Within-pitcher `r(MER, varus)` and `r(MER, varus | speed)` with
       pitcher-cluster bootstrap 95% CIs.
  2. Between pitchers (pitcher means):
     - Joint OLS: `elbow_varus_moment` ~ `pitch_speed_mph` +
       `max_shoulder_external_rotation` + `session_height_m` + `session_mass_kg`
       (plus 2-predictor `speed + MER` comparison); reports `b_mer` (Nm/deg) and
       other coefficients with pitcher bootstrap 95% CIs, plus `r(MER, varus)`,
       `r(MER, varus | speed)`, and `r(MER, varus | speed, height, mass)`.
  3. Timing:
     - Checks `full_sig/forces_moments.csv` for throwing elbow varus moment
       (`elbow_moment_y`: Varus (+)/Valgus (-), Nm per README.md) and validates
       its FP-to-BR peak against POI `elbow_varus_moment` (`r > 0.99` overall,
       R, and L; skips timing cleanly without silent fallback if missing/failed).
     - Compares varus peak time to MER time (`argmax(shoulder_angle_z)` in
       `[fp_poi_time, BR_time]`, validated vs POI `max_shoulder_external_rotation`
       and cross-checked vs `joint_angles.csv` `MER_time`):
       `lag_ms = 1000 * (t_varus_peak - t_mer)`.
  4. Split-half (`np.random.default_rng(12)` shuffle of sorted sessions):
     - Re-estimates Item-1 within-pitcher joint OLS `b_mer` (+ cluster bootstrap
       95% CI, plus `b_speed`, within `r`, and partial `r`) in each half
       (with Item-2 between-pitcher `b_mer` logged as a companion sensitivity).

Outputs (4 CSVs) in:
  baseball_pitching/code/py/mer_varus_within_outputs/
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_elbow_varus_efficiency import (
    BOOT_SEED,
    DATA_DIR,
    METRIC_LABELS,
    N_BOOT,
    SPEED_COL,
    VARUS_COL,
    boot_ci,
    match_stats,
    near,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)
from analyze_separation_timing import within_pitcher_partial_r

OUT_DIR = HERE / "mer_varus_within_outputs"
MER_COL = "max_shoulder_external_rotation"
HEIGHT_COL = "session_height_m"
MASS_COL = "session_mass_kg"
SPLIT_SEED = 12
PEAK_MATCH_R_THRESHOLD = 0.99
LAG_ZERO_TOL_MS = 1e-6

LOCAL_LABELS: dict[str, str] = {
    **METRIC_LABELS,
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
    "elbow_moment_y": "Elbow Moment Y (Varus (+)/Valgus (-), Nm)",
    "shoulder_angle_z": "Shoulder Angle Z (External (+)/Internal (-), deg)",
}

COEF_UNITS: dict[str, str] = {
    MER_COL: "Nm per deg",
    SPEED_COL: "Nm per mph",
    HEIGHT_COL: "Nm per m",
    MASS_COL: "Nm per kg",
}


def safe_within_pitcher_partial_r(
    df: pd.DataFrame, xcol: str, ycol: str, zcol: str
) -> tuple[float, float, float, int]:
    """Run `within_pitcher_partial_r` with a small-sample guard."""
    d = df.dropna(subset=[xcol, ycol, zcol, "session"])
    if len(d) < 5 or int(d["session"].nunique()) < 4:
        return (np.nan, np.nan, np.nan, 0)
    return within_pitcher_partial_r(d, xcol, ycol, zcol)


def _solve_centred_scaled_slopes(
    X: np.ndarray, y: np.ndarray, centre: bool
) -> np.ndarray | None:
    """Solve OLS slopes on optionally centred X using SD-scaling for conditioning."""
    if centre:
        X0 = X - X.mean(axis=0)
        y0 = y - y.mean()
    else:
        X0 = X
        y0 = y
    sd = np.sqrt(np.mean(X0 * X0, axis=0))
    if not np.all(np.isfinite(sd)) or np.any(sd <= 0.0):
        return None
    Z = X0 / sd
    ztz = Z.T @ Z
    if not np.all(np.isfinite(ztz)) or float(np.linalg.cond(ztz)) > 1e10:
        return None
    try:
        beta_z = np.linalg.solve(ztz, Z.T @ y0)
    except np.linalg.LinAlgError:
        return None
    beta = beta_z / sd
    return beta if np.all(np.isfinite(beta)) else None


def within_pitcher_joint_ols_ci(
    df: pd.DataFrame, ycol: str, xcols: list[str]
) -> dict[str, object]:
    """Within-pitcher (pitcher-centred) joint OLS with exact pitcher-cluster bootstrap CI."""
    cols = [ycol] + list(xcols)
    d = df.dropna(subset=cols + ["session"]).copy()
    k = len(xcols)
    empty = dict(
        n_pitches=0,
        n_pitchers=0,
        n_pitchers_ge2=0,
        dfree=0,
        r2=np.nan,
        max_orth_err=np.nan,
        coefs={
            c: dict(beta=np.nan, ci_lo=np.nan, ci_hi=np.nan, se=np.nan, p_value=np.nan)
            for c in xcols
        },
    )
    if d.empty:
        return empty

    c_names = [f"_c_{i}" for i in range(len(cols))]
    for cn, orig in zip(c_names, cols):
        d[cn] = d[orig] - d.groupby("session")[orig].transform("mean")

    yc = d[c_names[0]].to_numpy(dtype=float)
    Xc = d[c_names[1:]].to_numpy(dtype=float)
    n_pitches = len(d)
    n_pitchers = int(d["session"].nunique())
    dfree = n_pitches - n_pitchers - k

    beta = _solve_centred_scaled_slopes(Xc, yc, centre=False)
    if beta is None:
        empty["n_pitches"] = n_pitches
        empty["n_pitchers"] = n_pitchers
        empty["dfree"] = dfree
        return empty

    resid = yc - Xc @ beta
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(yc, yc))
    r2 = float(1.0 - rss / tss) if tss > 0.0 else np.nan
    max_orth_err = float(np.max(np.abs(Xc.T @ resid))) if len(resid) > 0 else np.nan

    # Analytic OLS SEs (supplementary; primary uncertainty is pitcher-cluster bootstrap CI)
    se = np.full(k, np.nan, dtype=float)
    pvals = np.full(k, np.nan, dtype=float)
    if dfree > 0:
        try:
            inv_xtx = np.linalg.inv(Xc.T @ Xc)
            s2 = rss / dfree
            se = np.sqrt(np.maximum(np.diag(inv_xtx) * s2, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                t_stat = beta / se
            pvals = 2.0 * sps.t.sf(np.abs(t_stat), dfree)
        except np.linalg.LinAlgError:
            pass

    # Exact pitcher-cluster sufficient statistics (sorted by session for determinism)
    xtx_list: list[np.ndarray] = []
    xty_list: list[np.ndarray] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        xg = g[c_names[1:]].to_numpy(dtype=float)
        yg = g[c_names[0]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        xtx_list.append(xg.T @ xg)
        xty_list.append(xg.T @ yg)

    xtx_a = np.asarray(xtx_list, dtype=float)
    xty_a = np.asarray(xty_list, dtype=float)
    can_boot = (len(xtx_a) >= max(4, k + 2)) and (n_ge2 >= max(2, k + 1))

    coefs: dict[str, dict[str, float]] = {}
    for j, col in enumerate(xcols):
        if can_boot:

            def _cluster_beta(idx: np.ndarray, col_idx: int = j) -> float:
                s_xtx = xtx_a[idx].sum(axis=0)
                s_xty = xty_a[idx].sum(axis=0)
                diag = np.diag(s_xtx)
                if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
                    return np.nan
                scale = np.sqrt(diag)
                corr = s_xtx / np.outer(scale, scale)
                if not np.all(np.isfinite(corr)) or float(np.linalg.cond(corr)) > 1e10:
                    return np.nan
                try:
                    b_scaled = np.linalg.solve(corr, s_xty / scale)
                except np.linalg.LinAlgError:
                    return np.nan
                val = float(b_scaled[col_idx] / scale[col_idx])
                return val if np.isfinite(val) else np.nan

            lo, hi = boot_ci(_cluster_beta, len(xtx_a), n_boot=N_BOOT, seed=BOOT_SEED)
        else:
            lo, hi = (np.nan, np.nan)

        coefs[col] = dict(
            beta=float(beta[j]),
            ci_lo=lo,
            ci_hi=hi,
            se=float(se[j]) if np.isfinite(se[j]) else np.nan,
            p_value=float(pvals[j]) if np.isfinite(pvals[j]) else np.nan,
        )

    return dict(
        n_pitches=n_pitches,
        n_pitchers=n_pitchers,
        n_pitchers_ge2=n_ge2,
        dfree=dfree,
        r2=r2,
        max_orth_err=max_orth_err,
        coefs=coefs,
    )


def between_pitcher_joint_ols_ci(
    ath: pd.DataFrame, ycol: str, xcols: list[str]
) -> dict[str, object]:
    """Between-pitcher (pitcher-mean) joint OLS with pitcher bootstrap 95% CI."""
    cols = [ycol] + list(xcols)
    sa = ath.dropna(subset=cols)
    n = len(sa)
    k = len(xcols)
    dfree = n - k - 1
    empty = dict(
        n_pitchers=n,
        dfree=dfree,
        r2=np.nan,
        adj_r2=np.nan,
        intercept=np.nan,
        max_orth_err=np.nan,
        coefs={
            c: dict(beta=np.nan, ci_lo=np.nan, ci_hi=np.nan, se=np.nan, p_value=np.nan)
            for c in xcols
        },
    )
    if n < k + 3:
        return empty

    y = sa[ycol].to_numpy(dtype=float)
    X = np.column_stack([sa[c].to_numpy(dtype=float) for c in xcols])
    beta = _solve_centred_scaled_slopes(X, y, centre=True)
    if beta is None:
        return empty

    intercept = float(y.mean() - float(np.dot(X.mean(axis=0), beta)))
    resid = y - (intercept + X @ beta)
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = float(1.0 - rss / tss) if tss > 0.0 else np.nan
    adj_r2 = (
        float(1.0 - (1.0 - r2) * (n - 1) / dfree)
        if np.isfinite(r2) and dfree > 0
        else np.nan
    )
    X0 = X - X.mean(axis=0)
    max_orth_err = float(np.max(np.abs(X0.T @ resid)))

    se = np.full(k, np.nan, dtype=float)
    pvals = np.full(k, np.nan, dtype=float)
    if dfree > 0:
        try:
            inv_x0 = np.linalg.inv(X0.T @ X0)
            s2 = rss / dfree
            se = np.sqrt(np.maximum(np.diag(inv_x0) * s2, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                t_stat = beta / se
            pvals = 2.0 * sps.t.sf(np.abs(t_stat), dfree)
        except np.linalg.LinAlgError:
            pass

    coefs: dict[str, dict[str, float]] = {}
    for j, col in enumerate(xcols):

        def _btw_beta(idx: np.ndarray, col_idx: int = j) -> float:
            b = _solve_centred_scaled_slopes(X[idx], y[idx], centre=True)
            return float(b[col_idx]) if b is not None else np.nan

        lo, hi = boot_ci(_btw_beta, n, n_boot=N_BOOT, seed=BOOT_SEED)
        coefs[col] = dict(
            beta=float(beta[j]),
            ci_lo=lo,
            ci_hi=hi,
            se=float(se[j]) if np.isfinite(se[j]) else np.nan,
            p_value=float(pvals[j]) if np.isfinite(pvals[j]) else np.nan,
        )

    return dict(
        n_pitchers=n,
        dfree=dfree,
        r2=r2,
        adj_r2=adj_r2,
        intercept=intercept,
        max_orth_err=max_orth_err,
        coefs=coefs,
    )


def find_elbow_varus_sig_col(fm_header: list[str]) -> tuple[str | None, list[str]]:
    """Locate throwing-elbow Y-axis moment column per README.md (Varus (+)/Valgus (-))."""
    if "elbow_moment_y" in fm_header:
        return "elbow_moment_y", ["elbow_moment_y"]
    matches = [
        c
        for c in fm_header
        if "elbow" in c.lower()
        and "moment" in c.lower()
        and "glove" not in c.lower()
        and c.lower().endswith("_y")
    ]
    if len(matches) == 1:
        return matches[0], matches
    return None, matches


def summarize_lag(
    sub: pd.DataFrame,
    lag_col: str,
    varus_pct_col: str,
    mer_pct_col: str,
    level: str,
    subset: str,
    mer_ref: str,
    varus_sig_col: str,
) -> dict[str, object]:
    """Summarize varus-peak minus MER timing lag (ms) and FP-BR normalized phase."""
    valid = sub[np.isfinite(sub[lag_col].to_numpy(dtype=float))].copy()
    lag = valid[lag_col].to_numpy(dtype=float)
    n = len(lag)
    if n == 0:
        return dict(
            status="EMPTY",
            level=level,
            subset=subset,
            mer_ref=mer_ref,
            varus_sig_col=varus_sig_col,
            n=0,
            n_pitchers=0,
            lag_median_ms=np.nan,
            lag_median_ci_lo_ms=np.nan,
            lag_median_ci_hi_ms=np.nan,
            lag_q25_ms=np.nan,
            lag_q75_ms=np.nan,
            lag_iqr_ms=np.nan,
            pct_within_5ms=np.nan,
            pct_within_10ms=np.nan,
            varus_peak_pct_fp_br_med=np.nan,
            mer_pct_fp_br_med=np.nan,
        )

    q25, med, q75 = np.percentile(lag, [25.0, 50.0, 75.0])
    if level == "pitch" and "session" in valid.columns:
        lag_groups = [
            g.to_numpy(dtype=float)
            for _, g in valid.groupby("session", sort=True)[lag_col]
        ]
        n_clusters = len(lag_groups)
        if n_clusters >= 4:
            med_lo, med_hi = boot_ci(
                lambda idx: float(np.median(np.concatenate([lag_groups[i] for i in idx]))),
                n_clusters,
                n_boot=N_BOOT,
                seed=BOOT_SEED,
            )
        else:
            med_lo, med_hi = (np.nan, np.nan)
    else:
        n_clusters = n
        if n >= 4:
            med_lo, med_hi = boot_ci(
                lambda idx: float(np.median(lag[idx])),
                n,
                n_boot=N_BOOT,
                seed=BOOT_SEED,
            )
        else:
            med_lo, med_hi = (np.nan, np.nan)

    n_before = int(np.sum(lag < -LAG_ZERO_TOL_MS))
    n_at = int(np.sum(np.abs(lag) <= LAG_ZERO_TOL_MS))
    n_after = int(np.sum(lag > LAG_ZERO_TOL_MS))
    pct_w5 = float(100.0 * np.mean(np.abs(lag) <= 5.0))
    pct_w10 = float(100.0 * np.mean(np.abs(lag) <= 10.0))

    def _med_iqr(col: str) -> tuple[float, float, float]:
        arr = valid[col].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return (np.nan, np.nan, np.nan)
        a, b, c = np.percentile(arr, [25.0, 50.0, 75.0])
        return (float(b), float(a), float(c))

    vp_med, vp_q25, vp_q75 = _med_iqr(varus_pct_col)
    mp_med, mp_q25, mp_q75 = _med_iqr(mer_pct_col)

    return dict(
        status="OK",
        level=level,
        subset=subset,
        mer_ref=mer_ref,
        varus_sig_col=varus_sig_col,
        n=n,
        n_pitchers=n_clusters,
        lag_median_ms=float(med),
        lag_median_ci_lo_ms=med_lo,
        lag_median_ci_hi_ms=med_hi,
        lag_q25_ms=float(q25),
        lag_q75_ms=float(q75),
        lag_iqr_ms=float(q75 - q25),
        lag_mean_ms=float(np.mean(lag)),
        lag_sd_ms=float(np.std(lag, ddof=1)) if n > 1 else np.nan,
        lag_min_ms=float(np.min(lag)),
        lag_max_ms=float(np.max(lag)),
        pct_before_mer=float(100.0 * n_before / n),
        pct_at_mer=float(100.0 * n_at / n),
        pct_after_mer=float(100.0 * n_after / n),
        pct_within_5ms=pct_w5,
        pct_within_10ms=pct_w10,
        varus_peak_pct_fp_br_med=vp_med,
        varus_peak_pct_fp_br_q25=vp_q25,
        varus_peak_pct_fp_br_q75=vp_q75,
        mer_pct_fp_br_med=mp_med,
        mer_pct_fp_br_q25=mp_q25,
        mer_pct_fp_br_q75=mp_q75,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        MER_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    meta_cols = ["session_pitch", "session", HEIGHT_COL, MASS_COL, SPEED_COL]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_bool_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_speed"})

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    sess_match_meta = bool((df["session"] == df["meta_session"].astype(str)).all())
    add_bool_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)

    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_speed"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_bool_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    hm_ok = bool(
        df[HEIGHT_COL].notna().all()
        and df[MASS_COL].notna().all()
        and (df[HEIGHT_COL] > 0).all()
        and (df[MASS_COL] > 0).all()
    )
    add_bool_check("meta_height_mass_complete_positive", hm_ok, hm_ok)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    add_bool_check("height_mass_constant_within_session", h_const and m_const, h_const and m_const)

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_unique_per_session", hand_unique, hand_unique)

    # Handedness sign consistency for varus and MER
    varus_med_r = float(df.loc[df["p_throws"] == "R", VARUS_COL].median())
    varus_med_l = float(df.loc[df["p_throws"] == "L", VARUS_COL].median())
    varus_sign_ok = bool(
        np.isfinite(varus_med_r)
        and np.isfinite(varus_med_l)
        and varus_med_r > 0.0
        and varus_med_l > 0.0
    )
    add_bool_check(
        "varus_sign_positive_R_L",
        f"R={varus_med_r:.2f}, L={varus_med_l:.2f} Nm",
        varus_sign_ok,
    )

    mer_med_r = float(df.loc[df["p_throws"] == "R", MER_COL].median())
    mer_med_l = float(df.loc[df["p_throws"] == "L", MER_COL].median())
    mer_sign_ok = bool(
        np.isfinite(mer_med_r)
        and np.isfinite(mer_med_l)
        and mer_med_r > 0.0
        and mer_med_l > 0.0
    )
    add_bool_check(
        "mer_sign_positive_R_L",
        f"R={mer_med_r:.2f}, L={mer_med_l:.2f} deg",
        mer_sign_ok,
    )
    if not (varus_sign_ok and mer_sign_ok):
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(
            f"STOP: sign inconsistency by handedness (varus R={varus_med_r}, L={varus_med_l}; "
            f"MER R={mer_med_r}, L={mer_med_l})."
        )

    # Pitcher-mean table
    mean_cols = [VARUS_COL, SPEED_COL, MER_COL, HEIGHT_COL, MASS_COL]
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    # ---------------- 2. Items 1 & 2: Within- and between-pitcher regressions ----------------
    reg_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        # Item 1: Within pitcher joint OLS: varus ~ speed + MER
        w_fit = within_pitcher_joint_ols_ci(sub_df, VARUS_COL, [SPEED_COL, MER_COL])
        r_w_mv, r_w_mv_lo, r_w_mv_hi, n_ge2_r, _ = safe_within_pitcher_r(
            sub_df, MER_COL, VARUS_COL
        )
        pr_w_mv, pr_w_mv_lo, pr_w_mv_hi, n_ge2_pr = safe_within_pitcher_partial_r(
            sub_df, MER_COL, VARUS_COL, SPEED_COL
        )
        for term in (MER_COL, SPEED_COL):
            cinfo = w_fit["coefs"][term]
            reg_rows.append(
                dict(
                    item="item1_within",
                    level="within_pitcher",
                    model="varus ~ speed + MER (pitcher-centred)",
                    subset=subset_name,
                    term=term,
                    term_label=LOCAL_LABELS[term],
                    units=COEF_UNITS[term],
                    stat_type="ols_coef",
                    estimate=cinfo["beta"],
                    ci_lo=cinfo["ci_lo"],
                    ci_hi=cinfo["ci_hi"],
                    analytic_se=cinfo["se"],
                    analytic_p=cinfo["p_value"],
                    r2=w_fit["r2"],
                    n_pitches=w_fit["n_pitches"],
                    n_pitchers=w_fit["n_pitchers"],
                    n_pitchers_ge2=w_fit["n_pitchers_ge2"],
                )
            )
        reg_rows.append(
            dict(
                item="item1_within",
                level="within_pitcher",
                model="r(MER, varus) within",
                subset=subset_name,
                term=MER_COL,
                term_label=LOCAL_LABELS[MER_COL],
                units="r",
                stat_type="pearson_r",
                estimate=r_w_mv,
                ci_lo=r_w_mv_lo,
                ci_hi=r_w_mv_hi,
                analytic_se=np.nan,
                analytic_p=np.nan,
                r2=np.nan,
                n_pitches=int(sub_df.dropna(subset=[MER_COL, VARUS_COL]).shape[0]),
                n_pitchers=int(sub_df.dropna(subset=[MER_COL, VARUS_COL])["session"].nunique()),
                n_pitchers_ge2=n_ge2_r,
            )
        )
        reg_rows.append(
            dict(
                item="item1_within",
                level="within_pitcher",
                model="r(MER, varus | speed) within",
                subset=subset_name,
                term=MER_COL,
                term_label=LOCAL_LABELS[MER_COL],
                units="partial_r",
                stat_type="partial_r",
                estimate=pr_w_mv,
                ci_lo=pr_w_mv_lo,
                ci_hi=pr_w_mv_hi,
                analytic_se=np.nan,
                analytic_p=np.nan,
                r2=np.nan,
                n_pitches=int(sub_df.dropna(subset=[MER_COL, VARUS_COL, SPEED_COL]).shape[0]),
                n_pitchers=int(
                    sub_df.dropna(subset=[MER_COL, VARUS_COL, SPEED_COL])["session"].nunique()
                ),
                n_pitchers_ge2=n_ge2_pr,
            )
        )

        # Item 2: Between pitchers joint OLS: varus ~ speed + MER + height + mass
        b_full = between_pitcher_joint_ols_ci(
            sub_ath, VARUS_COL, [SPEED_COL, MER_COL, HEIGHT_COL, MASS_COL]
        )
        for term in (MER_COL, SPEED_COL, HEIGHT_COL, MASS_COL):
            cinfo = b_full["coefs"][term]
            reg_rows.append(
                dict(
                    item="item2_between",
                    level="between_pitchers",
                    model="varus ~ speed + MER + height + mass",
                    subset=subset_name,
                    term=term,
                    term_label=LOCAL_LABELS[term],
                    units=COEF_UNITS[term],
                    stat_type="ols_coef",
                    estimate=cinfo["beta"],
                    ci_lo=cinfo["ci_lo"],
                    ci_hi=cinfo["ci_hi"],
                    analytic_se=cinfo["se"],
                    analytic_p=cinfo["p_value"],
                    r2=b_full["r2"],
                    n_pitches=int(sub_df.dropna(subset=mean_cols).shape[0]),
                    n_pitchers=b_full["n_pitchers"],
                    n_pitchers_ge2=np.nan,
                )
            )

        # Companion between-pitcher 2-predictor OLS & correlations
        b_2p = between_pitcher_joint_ols_ci(sub_ath, VARUS_COL, [SPEED_COL, MER_COL])
        for term in (MER_COL, SPEED_COL):
            cinfo = b_2p["coefs"][term]
            reg_rows.append(
                dict(
                    item="item2_between_comparison",
                    level="between_pitchers",
                    model="varus ~ speed + MER",
                    subset=subset_name,
                    term=term,
                    term_label=LOCAL_LABELS[term],
                    units=COEF_UNITS[term],
                    stat_type="ols_coef",
                    estimate=cinfo["beta"],
                    ci_lo=cinfo["ci_lo"],
                    ci_hi=cinfo["ci_hi"],
                    analytic_se=cinfo["se"],
                    analytic_p=cinfo["p_value"],
                    r2=b_2p["r2"],
                    n_pitches=int(sub_df.dropna(subset=[VARUS_COL, SPEED_COL, MER_COL]).shape[0]),
                    n_pitchers=b_2p["n_pitchers"],
                    n_pitchers_ge2=np.nan,
                )
            )

        sa_b = sub_ath.dropna(subset=mean_cols)
        if len(sa_b) >= 6:
            mer_b = sa_b[MER_COL].to_numpy(dtype=float)
            var_b = sa_b[VARUS_COL].to_numpy(dtype=float)
            spd_b = sa_b[SPEED_COL].to_numpy(dtype=float)
            z_shm = sa_b[[SPEED_COL, HEIGHT_COL, MASS_COL]].to_numpy(dtype=float)
            r_b, r_b_lo, r_b_hi, r_b_p = safe_boot_r_ci(mer_b, var_b)
            pr_b_s, pr_b_s_lo, pr_b_s_hi, pr_b_s_p = safe_boot_r_ci(mer_b, var_b, spd_b)
            pr_b_shm, pr_b_shm_lo, pr_b_shm_hi, pr_b_shm_p = safe_boot_r_ci(
                mer_b, var_b, z_shm
            )
        else:
            r_b = r_b_lo = r_b_hi = r_b_p = np.nan
            pr_b_s = pr_b_s_lo = pr_b_s_hi = pr_b_s_p = np.nan
            pr_b_shm = pr_b_shm_lo = pr_b_shm_hi = pr_b_shm_p = np.nan

        for model_name, stype, units, est, lo, hi, pv in (
            ("r(MER, varus) between", "pearson_r", "r", r_b, r_b_lo, r_b_hi, r_b_p),
            (
                "r(MER, varus | speed) between",
                "partial_r",
                "partial_r",
                pr_b_s,
                pr_b_s_lo,
                pr_b_s_hi,
                pr_b_s_p,
            ),
            (
                "r(MER, varus | speed, height, mass) between",
                "partial_r",
                "partial_r",
                pr_b_shm,
                pr_b_shm_lo,
                pr_b_shm_hi,
                pr_b_shm_p,
            ),
        ):
            reg_rows.append(
                dict(
                    item="item2_between_comparison",
                    level="between_pitchers",
                    model=model_name,
                    subset=subset_name,
                    term=MER_COL,
                    term_label=LOCAL_LABELS[MER_COL],
                    units=units,
                    stat_type=stype,
                    estimate=est,
                    ci_lo=lo,
                    ci_hi=hi,
                    analytic_se=np.nan,
                    analytic_p=pv,
                    r2=np.nan,
                    n_pitches=int(sub_df.dropna(subset=mean_cols).shape[0]),
                    n_pitchers=len(sa_b),
                    n_pitchers_ge2=np.nan,
                )
            )

        if subset_name == "all":
            sign_agree_w = bool(
                np.isfinite(w_fit["coefs"][MER_COL]["beta"])
                and np.isfinite(pr_w_mv)
                and (np.sign(w_fit["coefs"][MER_COL]["beta"]) == np.sign(pr_w_mv))
            )
            add_bool_check(
                "within_ols_orthogonality",
                f"max|X'e|={w_fit['max_orth_err']:.2e}",
                np.isfinite(w_fit["max_orth_err"]) and w_fit["max_orth_err"] < 1e-7,
            )
            add_bool_check(
                "within_b_mer_sign_matches_partial_r",
                f"b_mer={w_fit['coefs'][MER_COL]['beta']:+.5f}, pr={pr_w_mv:+.5f}",
                sign_agree_w,
            )
            add_bool_check(
                "between_ols_orthogonality",
                f"max|X0'e|={b_full['max_orth_err']:.2e}",
                np.isfinite(b_full["max_orth_err"]) and b_full["max_orth_err"] < 1e-7,
            )

    reg_df = pd.DataFrame(reg_rows)

    # ---------------- 3. Item 4: Split-half (seed=12) for Item-1 MER coef ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_bool_check(
        "split_half_sizes_seed12",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict[str, object]] = []
    for half_name, sess_arr in split_groups:
        sub_df = df[df["session"].isin(sess_arr)]
        sub_ath = ath.loc[sess_arr]

        w_h = within_pitcher_joint_ols_ci(sub_df, VARUS_COL, [SPEED_COL, MER_COL])
        r_h, r_h_lo, r_h_hi, _, _ = safe_within_pitcher_r(sub_df, MER_COL, VARUS_COL)
        pr_h, pr_h_lo, pr_h_hi, _ = safe_within_pitcher_partial_r(
            sub_df, MER_COL, VARUS_COL, SPEED_COL
        )
        split_rows.append(
            dict(
                item="item4_split_half_within",
                level="within_pitcher",
                model="varus ~ speed + MER (pitcher-centred)",
                split_seed=SPLIT_SEED,
                half=half_name,
                n_pitchers=w_h["n_pitchers"],
                n_pitchers_ge2=w_h["n_pitchers_ge2"],
                n_pitches=w_h["n_pitches"],
                b_mer_nm_per_deg=w_h["coefs"][MER_COL]["beta"],
                b_mer_ci_lo=w_h["coefs"][MER_COL]["ci_lo"],
                b_mer_ci_hi=w_h["coefs"][MER_COL]["ci_hi"],
                b_speed_nm_per_mph=w_h["coefs"][SPEED_COL]["beta"],
                b_speed_ci_lo=w_h["coefs"][SPEED_COL]["ci_lo"],
                b_speed_ci_hi=w_h["coefs"][SPEED_COL]["ci_hi"],
                r_mer_varus=r_h,
                r_mer_varus_ci_lo=r_h_lo,
                r_mer_varus_ci_hi=r_h_hi,
                partial_r_mer_varus_given_speed=pr_h,
                partial_r_ci_lo=pr_h_lo,
                partial_r_ci_hi=pr_h_hi,
                r2=w_h["r2"],
            )
        )

        # Companion between-pitcher split-half (item 2 model)
        b_h = between_pitcher_joint_ols_ci(
            sub_ath, VARUS_COL, [SPEED_COL, MER_COL, HEIGHT_COL, MASS_COL]
        )
        sa_h = sub_ath.dropna(subset=mean_cols)
        if len(sa_h) >= 6:
            r_bh, r_bh_lo, r_bh_hi, _ = safe_boot_r_ci(
                sa_h[MER_COL].to_numpy(dtype=float),
                sa_h[VARUS_COL].to_numpy(dtype=float),
            )
            pr_bh, pr_bh_lo, pr_bh_hi, _ = safe_boot_r_ci(
                sa_h[MER_COL].to_numpy(dtype=float),
                sa_h[VARUS_COL].to_numpy(dtype=float),
                sa_h[[SPEED_COL, HEIGHT_COL, MASS_COL]].to_numpy(dtype=float),
            )
        else:
            r_bh = r_bh_lo = r_bh_hi = np.nan
            pr_bh = pr_bh_lo = pr_bh_hi = np.nan
        split_rows.append(
            dict(
                item="item4_split_half_between_sensitivity",
                level="between_pitchers",
                model="varus ~ speed + MER + height + mass",
                split_seed=SPLIT_SEED,
                half=half_name,
                n_pitchers=b_h["n_pitchers"],
                n_pitchers_ge2=np.nan,
                n_pitches=int(sub_df.dropna(subset=mean_cols).shape[0]),
                b_mer_nm_per_deg=b_h["coefs"][MER_COL]["beta"],
                b_mer_ci_lo=b_h["coefs"][MER_COL]["ci_lo"],
                b_mer_ci_hi=b_h["coefs"][MER_COL]["ci_hi"],
                b_speed_nm_per_mph=b_h["coefs"][SPEED_COL]["beta"],
                b_speed_ci_lo=b_h["coefs"][SPEED_COL]["ci_lo"],
                b_speed_ci_hi=b_h["coefs"][SPEED_COL]["ci_hi"],
                r_mer_varus=r_bh,
                r_mer_varus_ci_lo=r_bh_lo,
                r_mer_varus_ci_hi=r_bh_hi,
                partial_r_mer_varus_given_speed=pr_bh,
                partial_r_ci_lo=pr_bh_lo,
                partial_r_ci_hi=pr_bh_hi,
                r2=b_h["r2"],
            )
        )

    split_df = pd.DataFrame(split_rows)

    # ---------------- 4. Item 3: Timing (varus peak vs MER) ----------------
    # Step 4a: Extract MER time (argmax of shoulder_angle_z in [fp_poi_time, BR_time])
    # and cross-check with joint_angles.csv MER_time & POI max_shoulder_external_rotation
    ang_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "shoulder_angle_z",
    ]
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang["session_pitch"] = ang["session_pitch"].astype(str)
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    mer_rows: list[dict[str, object]] = []
    fp_mismatch = 0
    for row in df[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp.get(sp)
        if g is None or g.empty:
            mer_rows.append(
                dict(
                    session_pitch=sp,
                    fp_sig_time=np.nan,
                    BR_time=np.nan,
                    mer_time_official=np.nan,
                    mer_time_argmax=np.nan,
                    mer_angle_sig=np.nan,
                )
            )
            continue

        t = g["time"].to_numpy(dtype=float)
        shz = g["shoulder_angle_z"].to_numpy(dtype=float)
        fp_vals = g["fp_poi_time"].dropna().unique()
        br_vals = g["BR_time"].dropna().unique()
        mer_vals = g["MER_time"].dropna().unique()
        fp_t = float(fp_vals[0]) if len(fp_vals) > 0 else np.nan
        br_t = float(br_vals[0]) if len(br_vals) > 0 else np.nan
        mer_t_off = float(mer_vals[0]) if len(mer_vals) > 0 else np.nan

        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            fp_mismatch += 1

        rec: dict[str, object] = dict(
            session_pitch=sp,
            fp_sig_time=fp_t,
            BR_time=br_t,
            mer_time_official=mer_t_off,
            mer_time_argmax=np.nan,
            mer_angle_sig=np.nan,
        )
        if np.isfinite(fp_t) and np.isfinite(br_t) and br_t > fp_t:
            i_fp = near(t, fp_t)
            i_br = near(t, br_t)
            if i_br > i_fp:
                t_win = t[i_fp : i_br + 1]
                s_win = shz[i_fp : i_br + 1]
                fin = np.isfinite(s_win)
                if fin.any():
                    idx_max = int(np.argmax(s_win[fin]))
                    rec["mer_time_argmax"] = float(t_win[fin][idx_max])
                    rec["mer_angle_sig"] = float(s_win[fin][idx_max])
        mer_rows.append(rec)

    mer_df = pd.DataFrame(mer_rows)
    df = df.merge(mer_df, on="session_pitch", how="left", validate="one_to_one")
    add_bool_check("fp_poi_time_matches_joint_angles", fp_mismatch == 0, fp_mismatch == 0)

    r_mer_all, mad_mer_all, n_mer_all = match_stats(df["mer_angle_sig"], df[MER_COL])
    r_mer_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "mer_angle_sig"],
        df.loc[df["p_throws"] == "R", MER_COL],
    )
    r_mer_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "mer_angle_sig"],
        df.loc[df["p_throws"] == "L", MER_COL],
    )
    mer_val_ok = bool(
        np.isfinite(r_mer_all)
        and r_mer_all > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_r)
        and r_mer_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_mer_l)
        and r_mer_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "mer_sig_vs_poi",
        f"r={r_mer_all:.6f} (R={r_mer_r:.6f}, L={r_mer_l:.6f}), med|d|={mad_mer_all:.4f} deg (n={n_mer_all})",
        mer_val_ok,
    )

    mer_diff_ms = (df["mer_time_argmax"] - df["mer_time_official"]).dropna() * 1000.0
    mer_time_med_diff = float(np.median(np.abs(mer_diff_ms))) if len(mer_diff_ms) else np.nan
    mer_time_max_diff = float(np.max(np.abs(mer_diff_ms))) if len(mer_diff_ms) else np.nan
    mer_time_exact_pct = (
        float(100.0 * np.mean(np.abs(mer_diff_ms) < 1e-3)) if len(mer_diff_ms) else np.nan
    )
    add_bool_check(
        "mer_time_argmax_vs_official",
        f"med|d|={mer_time_med_diff:.3f} ms, max|d|={mer_time_max_diff:.3f} ms, exact={mer_time_exact_pct:.1f}%",
        np.isfinite(mer_time_med_diff) and mer_time_med_diff < 5.0,
    )

    # Step 4b: Inspect forces_moments.csv for elbow varus moment & validate peak vs POI
    fm_path = DATA_DIR / "full_sig" / "forces_moments.csv"
    timing_rows: list[dict[str, object]] = []
    timing_status = "SKIPPED"
    timing_reason = ""
    varus_sig_col: str | None = None
    varus_val_str = "not_checked"

    if not fm_path.exists():
        timing_reason = f"missing_file: {fm_path}"
        add_check("forces_moments_file_exists", timing_reason, "SKIP")
    else:
        add_bool_check("forces_moments_file_exists", True, True)
        fm_header = pd.read_csv(fm_path, nrows=0).columns.tolist()
        varus_sig_col, candidates = find_elbow_varus_sig_col(fm_header)
        if varus_sig_col is None:
            timing_reason = f"no_unique_elbow_y_moment_col (candidates={candidates})"
            add_check("elbow_varus_sig_col_found", timing_reason, "SKIP")
        elif "session_pitch" not in fm_header or "time" not in fm_header:
            timing_reason = "missing_session_pitch_or_time_in_forces_moments"
            add_check("forces_moments_key_cols", timing_reason, "FAIL")
        else:
            add_bool_check("elbow_varus_sig_col_found", varus_sig_col, True)
            fm = pd.read_csv(fm_path, usecols=["session_pitch", "time", varus_sig_col])
            fm["session_pitch"] = fm["session_pitch"].astype(str)
            fm = fm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
            fm_grp = {k: g for k, g in fm.groupby("session_pitch", sort=False)}

            vp_rows: list[dict[str, object]] = []
            fm_fp_snaps_ms: list[float] = []
            fm_br_snaps_ms: list[float] = []

            for row in df[["session_pitch", "fp_poi_time", "BR_time"]].itertuples(index=False):
                sp = row.session_pitch
                fp_t = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
                br_t = float(row.BR_time) if pd.notna(row.BR_time) else np.nan
                g_fm = fm_grp.get(sp)
                if g_fm is None or g_fm.empty or not (np.isfinite(fp_t) and np.isfinite(br_t) and br_t > fp_t):
                    vp_rows.append(
                        dict(
                            session_pitch=sp,
                            varus_peak_sig_pos=np.nan,
                            varus_peak_time_pos=np.nan,
                            varus_peak_sig_neg_diag=np.nan,
                        )
                    )
                    continue

                t_fm = g_fm["time"].to_numpy(dtype=float)
                v_fm = g_fm[varus_sig_col].to_numpy(dtype=float)
                i_fp = near(t_fm, fp_t)
                i_br = near(t_fm, br_t)
                fm_fp_snaps_ms.append(abs(float(t_fm[i_fp]) - fp_t) * 1000.0)
                fm_br_snaps_ms.append(abs(float(t_fm[i_br]) - br_t) * 1000.0)

                rec_v: dict[str, object] = dict(
                    session_pitch=sp,
                    varus_peak_sig_pos=np.nan,
                    varus_peak_time_pos=np.nan,
                    varus_peak_sig_neg_diag=np.nan,
                )
                if i_br > i_fp:
                    t_win = t_fm[i_fp : i_br + 1]
                    v_win = v_fm[i_fp : i_br + 1]
                    fin = np.isfinite(v_win)
                    if fin.any():
                        v_fin = v_win[fin]
                        t_fin = t_win[fin]
                        idx_pos = int(np.argmax(v_fin))
                        rec_v["varus_peak_sig_pos"] = float(v_fin[idx_pos])
                        rec_v["varus_peak_time_pos"] = float(t_fin[idx_pos])
                        # Diagnostic only (never silently substituted)
                        idx_neg = int(np.argmax(-v_fin))
                        rec_v["varus_peak_sig_neg_diag"] = float(-v_fin[idx_neg])
                vp_rows.append(rec_v)

            vp_df = pd.DataFrame(vp_rows)
            df = df.merge(vp_df, on="session_pitch", how="left", validate="one_to_one")

            max_fm_fp_ms = float(np.max(fm_fp_snaps_ms)) if fm_fp_snaps_ms else np.nan
            max_fm_br_ms = float(np.max(fm_br_snaps_ms)) if fm_br_snaps_ms else np.nan
            add_bool_check(
                "forces_moments_fp_br_snap_ms",
                f"fp_max={max_fm_fp_ms:.4f}, br_max={max_fm_br_ms:.4f}",
                np.isfinite(max_fm_fp_ms)
                and np.isfinite(max_fm_br_ms)
                and max_fm_fp_ms < 2.0
                and max_fm_br_ms < 2.0,
            )

            r_vp_all, mad_vp_all, n_vp_all = match_stats(
                df["varus_peak_sig_pos"], df[VARUS_COL]
            )
            r_vp_r, mad_vp_r, _ = match_stats(
                df.loc[df["p_throws"] == "R", "varus_peak_sig_pos"],
                df.loc[df["p_throws"] == "R", VARUS_COL],
            )
            r_vp_l, mad_vp_l, _ = match_stats(
                df.loc[df["p_throws"] == "L", "varus_peak_sig_pos"],
                df.loc[df["p_throws"] == "L", VARUS_COL],
            )
            varus_val_str = (
                f"r={r_vp_all:.6f} (R={r_vp_r:.6f}, L={r_vp_l:.6f}), "
                f"med|d|={mad_vp_all:.4f} Nm (R={mad_vp_r:.4f}, L={mad_vp_l:.4f}, n={n_vp_all})"
            )
            varus_sig_ok = bool(
                np.isfinite(r_vp_all)
                and r_vp_all > PEAK_MATCH_R_THRESHOLD
                and np.isfinite(r_vp_r)
                and r_vp_r > PEAK_MATCH_R_THRESHOLD
                and np.isfinite(r_vp_l)
                and r_vp_l > PEAK_MATCH_R_THRESHOLD
            )
            add_check(
                "varus_sig_peak_vs_poi",
                varus_val_str,
                "PASS" if varus_sig_ok else "SKIP",
            )

            if not varus_sig_ok:
                r_neg_all, mad_neg_all, _ = match_stats(
                    df["varus_peak_sig_neg_diag"], df[VARUS_COL]
                )
                r_neg_r, _, _ = match_stats(
                    df.loc[df["p_throws"] == "R", "varus_peak_sig_neg_diag"],
                    df.loc[df["p_throws"] == "R", VARUS_COL],
                )
                r_neg_l, _, _ = match_stats(
                    df.loc[df["p_throws"] == "L", "varus_peak_sig_neg_diag"],
                    df.loc[df["p_throws"] == "L", VARUS_COL],
                )
                add_check(
                    "varus_sig_neg_diagnostic_only",
                    f"r={r_neg_all:.6f} (R={r_neg_r:.6f}, L={r_neg_l:.6f}), med|d|={mad_neg_all:.4f} Nm",
                    "SKIP",
                )
                timing_reason = f"validation_r_below_{PEAK_MATCH_R_THRESHOLD}: {varus_val_str}"
            elif not mer_val_ok:
                timing_reason = f"mer_sig_validation_failed: r={r_mer_all:.6f}"
            else:
                timing_status = "OK"
                dur_fp_br = df["BR_time"] - df["fp_poi_time"]
                valid_dur = dur_fp_br > 0.0
                df["lag_vs_mer_argmax_ms"] = (
                    df["varus_peak_time_pos"] - df["mer_time_argmax"]
                ) * 1000.0
                df["lag_vs_mer_official_ms"] = (
                    df["varus_peak_time_pos"] - df["mer_time_official"]
                ) * 1000.0
                df["varus_peak_pct_fp_br"] = np.where(
                    valid_dur,
                    100.0 * (df["varus_peak_time_pos"] - df["fp_poi_time"]) / dur_fp_br,
                    np.nan,
                )
                df["mer_argmax_pct_fp_br"] = np.where(
                    valid_dur,
                    100.0 * (df["mer_time_argmax"] - df["fp_poi_time"]) / dur_fp_br,
                    np.nan,
                )
                df["mer_official_pct_fp_br"] = np.where(
                    valid_dur,
                    100.0 * (df["mer_time_official"] - df["fp_poi_time"]) / dur_fp_br,
                    np.nan,
                )

                t_cols = [
                    "lag_vs_mer_argmax_ms",
                    "lag_vs_mer_official_ms",
                    "varus_peak_pct_fp_br",
                    "mer_argmax_pct_fp_br",
                    "mer_official_pct_fp_br",
                ]
                ath_t = df.groupby("session", sort=True)[t_cols].mean()
                ath_t["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()

                # Primary: MER = argmax(shoulder_angle_z) in [fp_poi_time, BR_time]
                for sname, sub_p, sub_a in (
                    ("all", df, ath_t),
                    ("R", df[df["p_throws"] == "R"], ath_t[ath_t["p_throws"] == "R"]),
                    ("L", df[df["p_throws"] == "L"], ath_t[ath_t["p_throws"] == "L"]),
                ):
                    timing_rows.append(
                        summarize_lag(
                            sub_p,
                            "lag_vs_mer_argmax_ms",
                            "varus_peak_pct_fp_br",
                            "mer_argmax_pct_fp_br",
                            level="pitch",
                            subset=sname,
                            mer_ref="argmax_shoulder_angle_z_fp_br",
                            varus_sig_col=varus_sig_col,
                        )
                    )
                    timing_rows.append(
                        summarize_lag(
                            sub_a,
                            "lag_vs_mer_argmax_ms",
                            "varus_peak_pct_fp_br",
                            "mer_argmax_pct_fp_br",
                            level="pitcher_mean",
                            subset=sname,
                            mer_ref="argmax_shoulder_angle_z_fp_br",
                            varus_sig_col=varus_sig_col,
                        )
                    )

                # Cross-check: official MER_time column in joint_angles.csv
                timing_rows.append(
                    summarize_lag(
                        df,
                        "lag_vs_mer_official_ms",
                        "varus_peak_pct_fp_br",
                        "mer_official_pct_fp_br",
                        level="pitch",
                        subset="all",
                        mer_ref="official_MER_time",
                        varus_sig_col=varus_sig_col,
                    )
                )
                timing_rows.append(
                    summarize_lag(
                        ath_t,
                        "lag_vs_mer_official_ms",
                        "varus_peak_pct_fp_br",
                        "mer_official_pct_fp_br",
                        level="pitcher_mean",
                        subset="all",
                        mer_ref="official_MER_time",
                        varus_sig_col=varus_sig_col,
                    )
                )

    if timing_status != "OK":
        timing_rows.append(
            dict(
                status="SKIPPED",
                reason=timing_reason,
                varus_sig_col=varus_sig_col or "",
            )
        )
    timing_df = pd.DataFrame(timing_rows)

    # ---------------- 5. Save CSVs (4 files) ----------------
    checks_df = pd.DataFrame(checks)
    reg_df.to_csv(
        OUT_DIR / "regressions_within_between.csv", index=False, encoding="utf-8-sig"
    )
    split_df.to_csv(OUT_DIR / "split_half_within.csv", index=False, encoding="utf-8-sig")
    timing_df.to_csv(
        OUT_DIR / "timing_varus_vs_mer.csv", index=False, encoding="utf-8-sig"
    )
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 6. Concise stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L)"
    )
    print(
        f"Validate: POI varus med R={varus_med_r:.2f} L={varus_med_l:.2f} Nm | "
        f"MER sig vs POI r={r_mer_all:.6f} (med|d|={mad_mer_all:.4f} deg, "
        f"t_argmax vs MER_time med|d|={mer_time_med_diff:.3f} ms) | "
        f"varus sig ({varus_sig_col}) {varus_val_str} -> {timing_status}"
    )

    def _get_reg(item: str, model: str, term: str) -> pd.Series:
        return reg_df[
            (reg_df["item"] == item)
            & (reg_df["model"] == model)
            & (reg_df["subset"] == "all")
            & (reg_df["term"] == term)
        ].iloc[0]

    w_mer = _get_reg("item1_within", "varus ~ speed + MER (pitcher-centred)", MER_COL)
    w_spd = _get_reg("item1_within", "varus ~ speed + MER (pitcher-centred)", SPEED_COL)
    w_r = _get_reg("item1_within", "r(MER, varus) within", MER_COL)
    w_pr = _get_reg("item1_within", "r(MER, varus | speed) within", MER_COL)
    print(
        f"Item 1 Within (n={int(w_mer['n_pitches'])} pitches, {int(w_mer['n_pitchers'])} pitchers, "
        f"n_ge2={int(w_mer['n_pitchers_ge2'])}): "
        f"b_MER={w_mer['estimate']:+.4f} [{w_mer['ci_lo']:+.4f}, {w_mer['ci_hi']:+.4f}] Nm/deg, "
        f"b_speed={w_spd['estimate']:+.4f} [{w_spd['ci_lo']:+.4f}, {w_spd['ci_hi']:+.4f}] Nm/mph "
        f"(R2={w_mer['r2']:.4f})"
    )
    print(
        f"Item 1 Within r: r(MER, varus)={w_r['estimate']:+.4f} [{w_r['ci_lo']:+.4f}, {w_r['ci_hi']:+.4f}] | "
        f"r(MER, varus | speed)={w_pr['estimate']:+.4f} [{w_pr['ci_lo']:+.4f}, {w_pr['ci_hi']:+.4f}]"
    )

    b_mer = _get_reg("item2_between", "varus ~ speed + MER + height + mass", MER_COL)
    b_spd = _get_reg("item2_between", "varus ~ speed + MER + height + mass", SPEED_COL)
    b_h = _get_reg("item2_between", "varus ~ speed + MER + height + mass", HEIGHT_COL)
    b_m = _get_reg("item2_between", "varus ~ speed + MER + height + mass", MASS_COL)
    b2_mer = _get_reg("item2_between_comparison", "varus ~ speed + MER", MER_COL)
    b_pr_shm = _get_reg(
        "item2_between_comparison", "r(MER, varus | speed, height, mass) between", MER_COL
    )
    print(
        f"Item 2 Between (+height,+mass, n={int(b_mer['n_pitchers'])}): "
        f"b_MER={b_mer['estimate']:+.4f} [{b_mer['ci_lo']:+.4f}, {b_mer['ci_hi']:+.4f}] Nm/deg (p={b_mer['analytic_p']:.4f}), "
        f"b_speed={b_spd['estimate']:+.4f} [{b_spd['ci_lo']:+.4f}, {b_spd['ci_hi']:+.4f}], "
        f"b_h={b_h['estimate']:+.2f} [{b_h['ci_lo']:+.2f}, {b_h['ci_hi']:+.2f}], "
        f"b_m={b_m['estimate']:+.3f} [{b_m['ci_lo']:+.3f}, {b_m['ci_hi']:+.3f}] (R2={b_mer['r2']:.4f})"
    )
    print(
        f"Item 2 Between cmp: speed+MER only b_MER={b2_mer['estimate']:+.4f} "
        f"[{b2_mer['ci_lo']:+.4f}, {b2_mer['ci_hi']:+.4f}] Nm/deg | "
        f"r(MER, varus | spd,h,m)={b_pr_shm['estimate']:+.4f} "
        f"[{b_pr_shm['ci_lo']:+.4f}, {b_pr_shm['ci_hi']:+.4f}]"
    )

    if timing_status == "OK":
        tp = timing_df[
            (timing_df["mer_ref"] == "argmax_shoulder_angle_z_fp_br")
            & (timing_df["level"] == "pitch")
            & (timing_df["subset"] == "all")
        ].iloc[0]
        ta = timing_df[
            (timing_df["mer_ref"] == "argmax_shoulder_angle_z_fp_br")
            & (timing_df["level"] == "pitcher_mean")
            & (timing_df["subset"] == "all")
        ].iloc[0]
        to = timing_df[
            (timing_df["mer_ref"] == "official_MER_time")
            & (timing_df["level"] == "pitch")
            & (timing_df["subset"] == "all")
        ].iloc[0]
        print(
            f"Item 3 Timing (varus_peak - MER_argmax, n={int(tp['n'])} pitches / {int(ta['n'])} pitchers): "
            f"pitch med={tp['lag_median_ms']:+.2f} ms [{tp['lag_median_ci_lo_ms']:+.2f}, {tp['lag_median_ci_hi_ms']:+.2f}] "
            f"(IQR {tp['lag_q25_ms']:+.2f}..{tp['lag_q75_ms']:+.2f}, <=5ms={tp['pct_within_5ms']:.1f}%, <=10ms={tp['pct_within_10ms']:.1f}%) | "
            f"pitcher-mean med={ta['lag_median_ms']:+.2f} ms | "
            f"phase varus={tp['varus_peak_pct_fp_br_med']:.1f}% vs MER={tp['mer_pct_fp_br_med']:.1f}% FP-BR | "
            f"vs official MER_time pitch med={to['lag_median_ms']:+.2f} ms"
        )
    else:
        print(f"Item 3 Timing: SKIPPED ({timing_reason})")

    sh1 = split_df[
        (split_df["level"] == "within_pitcher") & (split_df["half"] == "half_1")
    ].iloc[0]
    sh2 = split_df[
        (split_df["level"] == "within_pitcher") & (split_df["half"] == "half_2")
    ].iloc[0]
    print(
        f"Item 4 SplitHalf(seed={SPLIT_SEED}) Within b_MER: "
        f"H1(n={int(sh1['n_pitches'])}/{int(sh1['n_pitchers'])}p)={sh1['b_mer_nm_per_deg']:+.4f} "
        f"[{sh1['b_mer_ci_lo']:+.4f}, {sh1['b_mer_ci_hi']:+.4f}] Nm/deg "
        f"(pr={sh1['partial_r_mer_varus_given_speed']:+.4f}) | "
        f"H2(n={int(sh2['n_pitches'])}/{int(sh2['n_pitchers'])}p)={sh2['b_mer_nm_per_deg']:+.4f} "
        f"[{sh2['b_mer_ci_lo']:+.4f}, {sh2['b_mer_ci_hi']:+.4f}] Nm/deg "
        f"(pr={sh2['partial_r_mer_varus_given_speed']:+.4f})"
    )
    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
