"""Within- and between-pitcher COM forward velocity vs pitch speed analysis.

Motivated by the exploratory negative within-pitcher PLS loading of POI
`max_cog_velo_x` in `同投手內變異與預測上限.md` and the weak negative within-pitcher
rear-leg push impulse association in `跨步後腳推進衝量與球速.md`.

Data sources & conventions (per AGENTS.md):
  - Event window: `pkh_time`, `fp_poi_time`, `BR_time` (never `fp_10_time` / `fp_100_time`).
  - COM forward (+x toward home plate, lab frame, not mirrored by handedness):
    `full_sig/linear_kinematics.csv` has no COM column (`shoulder_linear_velocity`,
    `pelvis_linear_velocity`, `thorax_linear_velocity` only). Therefore full-signal
    COM forward velocity is computed as `np.gradient(centerofmass_x, time)` from
    `full_sig/landmarks.csv` (360 Hz), validated per pitch and by handedness
    against POI `max_cog_velo_x` in `data/poi/poi_metrics.csv`.

Pre-stated per-pitch variables:
  - V1 `v1_max_cog_velo_x`: POI `max_cog_velo_x` (m/s).
  - V2 `v2_com_vx_fp`: full-signal COM x-velocity at `fp_poi_time` (m/s).
  - V3 `v3_com_vx_br`: full-signal COM x-velocity at `BR_time` (m/s).
  - V4 `v4_com_decel_fp_br`: COM forward deceleration FP->BR = V2 - V3 (m/s).
  - V5 `v5_t_peak_com_vx_rel_fp_ms`: time of peak COM x-velocity in `[pkh_time, BR_time]`
       relative to `fp_poi_time` (ms; negative = peak before FP).

Analyses (pitcher bootstrap = 2000, seed 0; split-half = sorted sessions,
`np.random.default_rng(46)`):
  1. Between-pitcher (pitcher means) and within-pitcher (pitcher-centred) r
     with `pitch_speed_mph` for V1..V5.
  2. Within-pitcher (and between-pitcher) partial r:
       - V1 with `pitch_speed_mph` controlling V4
       - V4 with `pitch_speed_mph` controlling V2
  3. Split-half within-pitcher r for V1 and V4 (plus the two partial specs).

Outputs (3 CSVs) in `baseball_pitching/code/py/within_com_velocity_speed_outputs/`:
  - `per_pitch.csv`
  - `correlations.csv`
  - `split_half.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_separation_closing_sources import (
    BOOT_SEED,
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

DATA_DIR = HERE.parents[1] / "data"
OUT_DIR = HERE / "within_com_velocity_speed_outputs"
SPLIT_SEED = 46

VARS = [
    "v1_max_cog_velo_x",
    "v2_com_vx_fp",
    "v3_com_vx_br",
    "v4_com_decel_fp_br",
    "v5_t_peak_com_vx_rel_fp_ms",
]

VAR_LABELS = {
    "v1_max_cog_velo_x": "V1 max_cog_velo_x (POI, m/s)",
    "v2_com_vx_fp": "V2 COM vx at FP (m/s)",
    "v3_com_vx_br": "V3 COM vx at BR (m/s)",
    "v4_com_decel_fp_br": "V4 COM decel FP->BR = V2-V3 (m/s)",
    "v5_t_peak_com_vx_rel_fp_ms": "V5 peak COM vx time rel FP (ms)",
}


def within_pitcher_partial_r(
    df: pd.DataFrame, xcol: str, ycol: str, ctrl_cols: list[str]
) -> tuple[float, float, float, int, int, int]:
    """Within-pitcher partial r with pitcher-cluster bootstrap 95% CI.

    Reuses `partial_r` and `boot_ci` (N_BOOT=2000, seed=0) from
    `analyze_separation_closing_sources.py`.
    """
    cols = [xcol, ycol] + list(ctrl_cols)
    d = df.dropna(subset=cols).copy()
    c_cols = []
    for k, col in enumerate(cols):
        cname = f"_c{k}"
        d[cname] = d[col] - d.groupby("session")[col].transform("mean")
        c_cols.append(cname)

    arr_all = d[c_cols].to_numpy(dtype=float)
    r = partial_r(arr_all[:, 0], arr_all[:, 1], arr_all[:, 2:])

    # Per-pitcher centred cross-product matrices: exact cluster bootstrap.
    mats = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        if len(g) >= 2:
            n_ge2 += 1
        v = g[c_cols].to_numpy(dtype=float)
        mats.append(v.T @ v)
    mats_a = np.asarray(mats, dtype=float)

    def cluster_partial_r(idx: np.ndarray) -> float:
        s_mat = mats_a[idx].sum(axis=0)
        s_zz = s_mat[2:, 2:]
        s_z_xy = s_mat[2:, :2]
        coef = np.linalg.lstsq(s_zz, s_z_xy, rcond=None)[0]
        s_cond = s_mat[:2, :2] - s_z_xy.T @ coef
        vxx = float(s_cond[0, 0])
        vyy = float(s_cond[1, 1])
        if vxx <= 0.0 or vyy <= 0.0 or not np.isfinite(s_cond).all():
            return np.nan
        return float(np.clip(s_cond[0, 1] / np.sqrt(vxx * vyy), -1.0, 1.0))

    r_mat = cluster_partial_r(np.arange(len(mats_a)))
    if np.isfinite(r) and np.isfinite(r_mat) and abs(r - r_mat) > 1e-9:
        raise SystemExit(
            f"STOP: within partial r matrix check failed for {xcol} vs {ycol} | {ctrl_cols}: "
            f"{r:.12f} vs {r_mat:.12f}"
        )

    lo, hi = boot_ci(cluster_partial_r, len(mats_a), n_boot=N_BOOT, seed=BOOT_SEED)
    return r, lo, hi, len(mats_a), len(d), n_ge2


def pooled_within_sd(df: pd.DataFrame, col: str) -> float:
    d = df.dropna(subset=[col])
    xc = (d[col] - d.groupby("session")[col].transform("mean")).to_numpy(dtype=float)
    dfree = len(d) - int(d["session"].nunique())
    return float(np.sqrt(np.dot(xc, xc) / dfree)) if dfree > 0 else np.nan


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value: str, ok: bool) -> None:
        checks.append((name, value, ok))

    # ---------------- Load POI & landmarks ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "max_cog_velo_x",
        "fp_poi_time",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match = bool((poi["session"] == poi["session_from_id"]).all())
    add_check("session_matches_session_pitch_prefix", str(sess_match), sess_match)
    if not sess_match:
        raise SystemExit("STOP: poi session column disagrees with session_pitch prefix.")
    poi = poi.drop(columns=["session_from_id"])

    lm_cols = ["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time", "centerofmass_x"]
    lm = pd.read_csv(
        DATA_DIR / "full_sig" / "landmarks.csv",
        usecols=lambda c: c in lm_cols,
        dtype={"session_pitch": str},
    )
    require_cols(lm, lm_cols, "landmarks.csv")
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    poi_pids = set(poi["session_pitch"])
    add_check("n_pitches_poi", str(len(poi)), len(poi) == 411)
    add_check("landmarks_matches_poi_pitches", str(len(lm_grp)), set(lm_grp.keys()) == poi_pids)
    if set(lm_grp.keys()) != poi_pids:
        raise SystemExit("STOP: session_pitch mismatch between poi_metrics.csv and landmarks.csv.")

    # ---------------- Per-pitch extraction ----------------
    rows = []
    max_fp_dt = 0.0
    max_br_dt = 0.0
    n_peak_after_fp = 0

    for pid in poi["session_pitch"]:
        g = lm_grp[pid]
        if not g[["pkh_time", "fp_poi_time", "BR_time"]].nunique(dropna=False).eq(1).all():
            raise SystemExit(f"STOP: non-constant event times in landmarks.csv for {pid}")

        t = g["time"].to_numpy(dtype=float)
        com_x = g["centerofmass_x"].to_numpy(dtype=float)
        if not np.all(np.diff(t) > 0):
            raise SystemExit(f"STOP: non-increasing time in landmarks.csv for {pid}")

        pkh = float(g["pkh_time"].iloc[0])
        fp = float(g["fp_poi_time"].iloc[0])
        br = float(g["BR_time"].iloc[0])
        if np.isnan([pkh, fp, br]).any():
            raise SystemExit(f"STOP: NaN event time in landmarks.csv for {pid}")
        if not (t[0] - 1e-4 <= pkh < fp < br <= t[-1] + 1e-4):
            raise SystemExit(f"STOP: invalid event order/bounds for {pid}: {pkh}, {fp}, {br}")
        if not (t[0] <= fp <= t[-1] and t[0] <= br <= t[-1]):
            raise SystemExit(f"STOP: FP or BR outside landmark time range for {pid}: {fp}, {br}")

        vx = np.gradient(com_x, t)

        i_pkh = near(t, pkh)
        i_fp = near(t, fp)
        i_br = near(t, br)
        if i_br <= i_pkh:
            raise SystemExit(f"STOP: BR sample does not follow PKH sample for {pid}")
        max_fp_dt = max(max_fp_dt, float(abs(t[i_fp] - fp)))
        max_br_dt = max(max_br_dt, float(abs(t[i_br] - br)))

        seg = np.arange(i_pkh, i_br + 1)
        if not np.isfinite(vx[seg]).all():
            raise SystemExit(f"STOP: non-finite COM vx in [pkh_time, BR_time] for {pid}")

        v2 = float(np.interp(fp, t, vx))
        v3 = float(np.interp(br, t, vx))
        if not np.isfinite([v2, v3]).all():
            raise SystemExit(f"STOP: non-finite COM vx at FP/BR for {pid}")

        j = int(seg[np.argmax(vx[seg])])
        t_peak = float(t[j])
        peak_vx = float(vx[j])
        v5_ms = 1000.0 * (t_peak - fp)
        if v5_ms > 0.0:
            n_peak_after_fp += 1

        rows.append(
            dict(
                session_pitch=pid,
                pkh_time=pkh,
                fp_poi_time_lm=fp,
                BR_time=br,
                v2_com_vx_fp=v2,
                v3_com_vx_br=v3,
                v4_com_decel_fp_br=v2 - v3,
                v5_t_peak_com_vx_rel_fp_ms=v5_ms,
                peak_com_vx_fullsig=peak_vx,
            )
        )

    per_pitch = poi.rename(columns={"max_cog_velo_x": "v1_max_cog_velo_x"}).merge(
        pd.DataFrame(rows), on="session_pitch", how="inner", validate="one_to_one"
    )

    # ---------------- Validation checks ----------------
    fp_diff = float(np.nanmax(np.abs(per_pitch["fp_poi_time"] - per_pitch["fp_poi_time_lm"])))
    add_check("fp_poi_time_poi_vs_landmarks_max_diff_s", f"{fp_diff:.6f}", fp_diff < 1e-6)
    add_check("fp_poi_time_max_dist_to_sample_s", f"{max_fp_dt:.6f}", max_fp_dt < 1.0 / 360.0)
    add_check("BR_time_max_dist_to_sample_s", f"{max_br_dt:.6f}", max_br_dt < 1.0 / 360.0)

    n_na_v1 = int(per_pitch["v1_max_cog_velo_x"].isna().sum())
    add_check("v1_poi_missing_count", str(n_na_v1), n_na_v1 == 0)

    ok_v1 = per_pitch.dropna(subset=["v1_max_cog_velo_x", "peak_com_vx_fullsig"])
    r_v1_chk = pearson_r(
        ok_v1["peak_com_vx_fullsig"].to_numpy(dtype=float),
        ok_v1["v1_max_cog_velo_x"].to_numpy(dtype=float),
    )
    med_v1_diff = float(np.median(np.abs(ok_v1["peak_com_vx_fullsig"] - ok_v1["v1_max_cog_velo_x"])))
    add_check(
        "fullsig_peak_vx_vs_poi_max_cog_velo_x",
        f"r={r_v1_chk:.5f}, med|diff|={med_v1_diff:.4f} m/s, n_peak_after_fp={n_peak_after_fp}",
        r_v1_chk > 0.99 and med_v1_diff < 0.05,
    )
    if r_v1_chk < 0.95 or med_v1_diff > 0.1:
        raise SystemExit(
            f"STOP: full-signal COM vx does not reproduce POI max_cog_velo_x "
            f"(r={r_v1_chk:.4f}, med|diff|={med_v1_diff:.4f} m/s)"
        )

    for hand in ("R", "L"):
        sub = ok_v1[ok_v1["p_throws"] == hand]
        rh = pearson_r(
            sub["peak_com_vx_fullsig"].to_numpy(dtype=float),
            sub["v1_max_cog_velo_x"].to_numpy(dtype=float),
        )
        med_v2 = float(sub["v2_com_vx_fp"].median())
        add_check(
            f"handedness_{hand}_com_vx_sign_and_poi_match",
            f"n={len(sub)}, r={rh:.5f}, med_v2={med_v2:.3f}",
            rh > 0.99 and med_v2 > 1.0,
        )

    # ---------------- Pitcher means ----------------
    ath = per_pitch.groupby("session", sort=True)[[SPEED_COL] + VARS + ["peak_com_vx_fullsig"]].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", str(int((ath_hand == 1).sum())), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- Bivariate & partial correlations ----------------
    corr_rows = []
    for m in VARS:
        sub_a = ath.dropna(subset=[m, SPEED_COL])
        rb, blo, bhi, bp = boot_r_ci(
            sub_a[m].to_numpy(dtype=float),
            sub_a[SPEED_COL].to_numpy(dtype=float),
        )
        rw, wlo, whi, n_ge2 = within_pitcher_r(per_pitch, m, SPEED_COL)
        corr_rows.append(
            dict(
                analysis_type="bivariate",
                x_var=m,
                y_var=SPEED_COL,
                controls="none",
                label=VAR_LABELS[m],
                n_pitchers=len(sub_a),
                n_pitches=int(per_pitch.dropna(subset=[m, SPEED_COL]).shape[0]),
                n_pitchers_ge2=n_ge2,
                mean_between=float(sub_a[m].mean()),
                sd_between=float(sub_a[m].std(ddof=1)),
                sd_within_pooled=pooled_within_sd(per_pitch, m),
                r_between=rb,
                between_ci_lo=blo,
                between_ci_hi=bhi,
                between_p=bp,
                r_within=rw,
                within_ci_lo=wlo,
                within_ci_hi=whi,
            )
        )

    partial_specs = [
        ("v1_max_cog_velo_x", ["v4_com_decel_fp_br"]),
        ("v4_com_decel_fp_br", ["v2_com_vx_fp"]),
    ]
    for m, ctrls in partial_specs:
        sub_a = ath.dropna(subset=[m, SPEED_COL] + ctrls)
        rb, blo, bhi, bp = boot_r_ci(
            sub_a[m].to_numpy(dtype=float),
            sub_a[SPEED_COL].to_numpy(dtype=float),
            sub_a[ctrls].to_numpy(dtype=float),
        )
        rw, wlo, whi, _n_p, n_rows, n_ge2 = within_pitcher_partial_r(
            per_pitch, m, SPEED_COL, ctrls
        )
        ctrl_str = "+".join(ctrls)
        corr_rows.append(
            dict(
                analysis_type="partial",
                x_var=m,
                y_var=SPEED_COL,
                controls=ctrl_str,
                label=f"{m} vs {SPEED_COL} | {ctrl_str}",
                n_pitchers=len(sub_a),
                n_pitches=n_rows,
                n_pitchers_ge2=n_ge2,
                mean_between=np.nan,
                sd_between=np.nan,
                sd_within_pooled=np.nan,
                r_between=rb,
                between_ci_lo=blo,
                between_ci_hi=bhi,
                between_p=bp,
                r_within=rw,
                within_ci_lo=wlo,
                within_ci_hi=whi,
            )
        )

    # Diagnostic predictor pairs (helps interpret V1|V4 and V4|V2)
    pair_specs = [
        ("v1_max_cog_velo_x", "v2_com_vx_fp"),
        ("v1_max_cog_velo_x", "v3_com_vx_br"),
        ("v1_max_cog_velo_x", "v4_com_decel_fp_br"),
        ("v2_com_vx_fp", "v4_com_decel_fp_br"),
    ]
    for xcol, ycol in pair_specs:
        sub_a = ath.dropna(subset=[xcol, ycol])
        rb, blo, bhi, bp = boot_r_ci(
            sub_a[xcol].to_numpy(dtype=float),
            sub_a[ycol].to_numpy(dtype=float),
        )
        rw, wlo, whi, n_ge2 = within_pitcher_r(per_pitch, xcol, ycol)
        corr_rows.append(
            dict(
                analysis_type="predictor_pair",
                x_var=xcol,
                y_var=ycol,
                controls="none",
                label=f"{xcol} vs {ycol}",
                n_pitchers=len(sub_a),
                n_pitches=int(per_pitch.dropna(subset=[xcol, ycol]).shape[0]),
                n_pitchers_ge2=n_ge2,
                mean_between=np.nan,
                sd_between=np.nan,
                sd_within_pooled=np.nan,
                r_between=rb,
                between_ci_lo=blo,
                between_ci_hi=bhi,
                between_p=bp,
                r_within=rw,
                within_ci_lo=wlo,
                within_ci_hi=whi,
            )
        )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- Split-half within-pitcher (sorted sessions, seed 46) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    split_specs = [
        ("v1_max_cog_velo_x", []),
        ("v4_com_decel_fp_br", []),
        ("v1_max_cog_velo_x", ["v4_com_decel_fp_br"]),
        ("v4_com_decel_fp_br", ["v2_com_vx_fp"]),
    ]
    split_rows = []
    for half_name, sess_arr in split_groups:
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for m, ctrls in split_specs:
            if not ctrls:
                rw, wlo, whi, n_ge2 = within_pitcher_r(sub_p, m, SPEED_COL)
                n_rows = int(sub_p.dropna(subset=[m, SPEED_COL]).shape[0])
                n_p = int(sub_p.dropna(subset=[m, SPEED_COL])["session"].nunique())
            else:
                rw, wlo, whi, n_p, n_rows, n_ge2 = within_pitcher_partial_r(
                    sub_p, m, SPEED_COL, ctrls
                )
            split_rows.append(
                dict(
                    half=half_name,
                    metric=m,
                    controls="+".join(ctrls) if ctrls else "none",
                    n_pitchers=n_p,
                    n_pitchers_ge2=n_ge2,
                    n_pitches=n_rows,
                    r_within=rw,
                    within_ci_lo=wlo,
                    within_ci_hi=whi,
                )
            )
    split_df = pd.DataFrame(split_rows)

    # ---------------- Save CSVs (<= 3 files) ----------------
    per_pitch.drop(columns=["fp_poi_time_lm"]).to_csv(
        OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig"
    )
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    failed = [name for name, _val, ok in checks if not ok]
    n_pass = sum(1 for _n, _v, ok in checks if ok)
    print(f"Checks: {n_pass}/{len(checks)} PASS (failed: {failed})")
    print(
        f"Data: {len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) "
        f"| fullsig peak vx vs POI max_cog_velo_x: r={r_v1_chk:.4f}, med|diff|={med_v1_diff:.4f} m/s, "
        f"peak_after_fp={n_peak_after_fp}"
    )

    for m in VARS:
        row = corr_df[(corr_df["analysis_type"] == "bivariate") & (corr_df["x_var"] == m)].iloc[0]
        print(
            f"{m:26s}: mean={row['mean_between']:6.2f} (SDb={row['sd_between']:.2f}, SDw={row['sd_within_pooled']:.2f}) "
            f"| between r={row['r_between']:+.3f} [{row['between_ci_lo']:+.3f},{row['between_ci_hi']:+.3f}] "
            f"| within r={row['r_within']:+.3f} [{row['within_ci_lo']:+.3f},{row['within_ci_hi']:+.3f}]"
        )

    for m, ctrl in [("v1_max_cog_velo_x", "v4_com_decel_fp_br"), ("v4_com_decel_fp_br", "v2_com_vx_fp")]:
        row = corr_df[
            (corr_df["analysis_type"] == "partial")
            & (corr_df["x_var"] == m)
            & (corr_df["controls"] == ctrl)
        ].iloc[0]
        print(
            f"Within partial {m} | {ctrl}: r={row['r_within']:+.3f} "
            f"[{row['within_ci_lo']:+.3f},{row['within_ci_hi']:+.3f}] "
            f"(between r={row['r_between']:+.3f} [{row['between_ci_lo']:+.3f},{row['between_ci_hi']:+.3f}])"
        )

    for xcol, ycol in [("v1_max_cog_velo_x", "v4_com_decel_fp_br"), ("v2_com_vx_fp", "v4_com_decel_fp_br")]:
        row = corr_df[
            (corr_df["analysis_type"] == "predictor_pair")
            & (corr_df["x_var"] == xcol)
            & (corr_df["y_var"] == ycol)
        ].iloc[0]
        print(
            f"Pair {xcol} vs {ycol}: within r={row['r_within']:+.3f} "
            f"[{row['within_ci_lo']:+.3f},{row['within_ci_hi']:+.3f}] "
            f"| between r={row['r_between']:+.3f}"
        )

    for m, ctrl in [("v1_max_cog_velo_x", "none"), ("v4_com_decel_fp_br", "none")]:
        h1 = split_df[(split_df["half"] == "half_1") & (split_df["metric"] == m) & (split_df["controls"] == ctrl)].iloc[0]
        h2 = split_df[(split_df["half"] == "half_2") & (split_df["metric"] == m) & (split_df["controls"] == ctrl)].iloc[0]
        print(
            f"SplitHalf(seed={SPLIT_SEED}) within {m:20s}: "
            f"H1(n={int(h1['n_pitchers'])}/{int(h1['n_pitches'])})={h1['r_within']:+.3f} [{h1['within_ci_lo']:+.3f},{h1['within_ci_hi']:+.3f}] "
            f"| H2(n={int(h2['n_pitchers'])}/{int(h2['n_pitches'])})={h2['r_within']:+.3f} [{h2['within_ci_lo']:+.3f},{h2['within_ci_hi']:+.3f}]"
        )
    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
