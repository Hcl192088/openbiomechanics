"""Test whether peak shoulder horizontal abduction (vs HA at t_maxsep) explains peak hip-shoulder separation.

Context:
  In `結論/細節/肩髖分離大小的來源.md`, pitching-shoulder horizontal abduction measured at FP
  relates to a more closed torso given pelvis at FP (partial r -0.22 between, -0.42 within),
  but not at the max-separation instant (`t_maxsep`). This script tests whether MAXIMUM
  shoulder horizontal abduction or shoulder horizontal abduction at `t_maxsep` relates to
  peak hip-shoulder separation (`sep_max`), torso rotation given pelvis at `t_maxsep`,
  pelvis rotation at `t_maxsep`, and pitch speed.

Definitions (reusing per-pitch table from `separation_sources_outputs/per_pitch.csv` and
statistical helpers from `analyze_separation_sources.py`):
  - Event times: PKH = `pkh_time`, FP = `fp_poi_time` (never `fp_10_time`/`fp_100_time`),
    BR = `BR_time`, peak separation = `t_maxsep`; 360 Hz nearest-sample alignment.
  - Shoulder horizontal abduction = `shoulder_angle_x` in `joint_angles.csv`
    (Horizontal Ab (+)/Adduction (-), deg; left-handers already mirrored).
  - Primary max HA = max(`shoulder_angle_x`) in `[pkh_time, BR_time]`; validated against POI
    `max_shoulder_horizontal_abduction` (require r > 0.99; if r <= 0.99, report failure and
    retry `[fp_poi_time, BR_time]`, stopping if neither window reaches r > 0.99).
  - Timing lags: `t_max_ha - t_maxsep` and `t_max_ha - fp_poi_time` (ms; negative = earlier).
  - `shoulder_ha_at_maxsep` = `shoulder_angle_x` at nearest sample to `t_maxsep`.
  - Between (pitcher means) & within (pitcher-centred) r and partial r with pitcher-cluster
    bootstrap (N=2000, seed=0); split-half on sorted sessions shuffled with `default_rng(36)`.

Outputs (3 CSVs) in:
  baseball_pitching/code/py/max_horizontal_abduction_separation_outputs/
    1. per_pitch.csv
    2. correlations.csv
    3. split_half.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_separation_sources import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_r_ci,
    fmt_ci,
    fmt_val,
    near,
    pearson_r,
    require_cols,
    within_pitcher_partial_r,
    within_pitcher_r,
)

BASE_PER_PITCH_PATH = HERE / "separation_sources_outputs" / "per_pitch.csv"
OUT_DIR = HERE / "max_horizontal_abduction_separation_outputs"
SPLIT_SEED = 36
POI_R_THRESHOLD = 0.99
LAG_ZERO_TOL_MS = 1e-6


def build_metric_conventions(active_window: str) -> dict[str, str]:
    return {
        "max_shoulder_ha": (
            f"Max Shoulder Angle X ({active_window}): Horizontal Ab (+)/Adduction (-) (deg)"
        ),
        "shoulder_ha_at_maxsep": (
            "Shoulder Angle X at t_maxsep: Horizontal Ab (+)/Adduction (-) (deg)"
        ),
        "shoulder_ha_fp": "Shoulder Angle X at FP: Horizontal Ab (+)/Adduction (-) (deg)",
        "sep_max": (
            "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)"
        ),
        "pelvis_at_maxsep": (
            "Pelvis Angle Z at t_maxsep: Axial Rotation Toward (+)/Away (-) from Home Plate (deg)"
        ),
        "torso_at_maxsep": (
            "Torso Angle Z at t_maxsep: Axial Rotation Toward (+)/Away (-) from Home Plate (deg)"
        ),
        SPEED_COL: "Pitch Speed (mph)",
    }


def eval_vs_poi(
    df: pd.DataFrame,
    fs_col: str,
    poi_col: str = "max_shoulder_horizontal_abduction",
) -> dict:
    sub = df[[fs_col, poi_col, "p_throws"]].dropna()
    x = sub[fs_col].to_numpy(dtype=float)
    y = sub[poi_col].to_numpy(dtype=float)
    diff = np.abs(x - y)
    r_all = pearson_r(x, y) if len(sub) > 1 else np.nan
    med_d = float(np.median(diff)) if len(diff) else np.nan
    max_d = float(np.max(diff)) if len(diff) else np.nan

    hand_r: dict[str, float] = {}
    for hand in ("R", "L"):
        sh = sub[sub["p_throws"] == hand]
        hand_r[hand] = (
            pearson_r(sh[fs_col].to_numpy(dtype=float), sh[poi_col].to_numpy(dtype=float))
            if len(sh) > 1
            else np.nan
        )

    return dict(
        n_valid=len(sub),
        r=r_all,
        r_R=hand_r["R"],
        r_L=hand_r["L"],
        med_abs_diff=med_d,
        max_abs_diff=max_d,
    )


def summarize_dist(values: np.ndarray, zero_tol: float = LAG_ZERO_TOL_MS) -> dict:
    v = values[np.isfinite(values)]
    n = len(v)
    if n == 0:
        return dict(
            n=0,
            median=np.nan,
            q25=np.nan,
            q75=np.nan,
            iqr=np.nan,
            mean=np.nan,
            sd=np.nan,
            pct_neg=np.nan,
            pct_zero=np.nan,
            pct_pos=np.nan,
        )
    q25, med, q75 = np.percentile(v, [25.0, 50.0, 75.0])
    n_neg = int(np.sum(v < -zero_tol))
    n_zero = int(np.sum(np.abs(v) <= zero_tol))
    n_pos = int(np.sum(v > zero_tol))
    return dict(
        n=n,
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
        mean=float(np.mean(v)),
        sd=float(np.std(v, ddof=1)) if n > 1 else np.nan,
        pct_neg=float(100.0 * n_neg / n),
        pct_zero=float(100.0 * n_zero / n),
        pct_pos=float(100.0 * n_pos / n),
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool]] = []

    def add_check(name: str, value, ok: bool) -> None:
        checks.append((name, str(value), bool(ok)))

    # ---------------- Load base per-pitch table, POI, and joint_angles ----------------
    if not BASE_PER_PITCH_PATH.exists():
        raise SystemExit(f"STOP: missing base per-pitch file: {BASE_PER_PITCH_PATH}")

    base_req_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "pkh_time",
        "BR_time",
        "t_maxsep",
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
        "pelvis_fp",
        "torso_fp",
        "shoulder_ha_fp",
    ]
    base = pd.read_csv(
        BASE_PER_PITCH_PATH,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(base, base_req_cols, str(BASE_PER_PITCH_PATH))

    sess_from_id = base["session_pitch"].astype(str).str.split("_").str[0]
    sess_ok = bool((base["session"].astype(str) == sess_from_id).all())
    add_check("session_matches_id", sess_ok, sess_ok)
    if not sess_ok:
        raise SystemExit("STOP: session column disagrees with session_pitch prefix.")

    poi_cols = ["session_pitch", "max_shoulder_horizontal_abduction"]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv",
        usecols=lambda c: c in poi_cols,
        dtype={"session_pitch": str},
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")

    ang_cols = ["session_pitch", "time", "shoulder_angle_x"]
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv",
        usecols=lambda c: c in ang_cols,
        dtype={"session_pitch": str},
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}

    base_pids = set(base["session_pitch"])
    poi_pids = set(poi["session_pitch"])
    ang_pids = set(ang_grp.keys())
    add_check("n_pitches_base", len(base), len(base) == 411)
    add_check("poi_matches_base", len(poi_pids), poi_pids == base_pids)
    add_check("angles_matches_base", len(ang_pids), ang_pids == base_pids)
    if poi_pids != base_pids or ang_pids != base_pids:
        raise SystemExit("STOP: session_pitch mismatch across per_pitch.csv, POI, and joint_angles.")

    # ---------------- Per-pitch extraction ----------------
    ext_rows = []
    max_dt_fp = 0.0
    max_dt_maxsep = 0.0
    max_ha_fp_diff = 0.0

    for row in base[
        ["session_pitch", "pkh_time", "fp_poi_time", "BR_time", "t_maxsep", "shoulder_ha_fp"]
    ].itertuples(index=False):
        pid, pkh, fp, br, t_maxsep, sh_fp_ref = row
        if np.isnan([pkh, fp, br, t_maxsep]).any():
            raise SystemExit(f"STOP: NaN event time for {pid}")

        ga = ang_grp[pid]
        t = ga["time"].to_numpy(dtype=float)
        sh_x = ga["shoulder_angle_x"].to_numpy(dtype=float)

        i_pkh = near(t, float(pkh))
        i_fp = near(t, float(fp))
        i_br = near(t, float(br))
        i_maxsep = near(t, float(t_maxsep))

        if i_br < i_pkh or i_br < i_fp:
            raise SystemExit(f"STOP: invalid event order (PKH/FP after BR) for {pid}")

        max_dt_fp = max(max_dt_fp, float(abs(t[i_fp] - fp)))
        max_dt_maxsep = max(max_dt_maxsep, float(abs(t[i_maxsep] - t_maxsep)))
        max_ha_fp_diff = max(max_ha_fp_diff, float(abs(sh_x[i_fp] - sh_fp_ref)))

        seg_pkh = np.arange(i_pkh, i_br + 1)
        seg_fp = np.arange(i_fp, i_br + 1)
        if np.isnan(sh_x[seg_pkh]).any() or np.isnan(sh_x[seg_fp]).any():
            raise SystemExit(f"STOP: NaN shoulder_angle_x in PKH->BR or FP->BR for {pid}")

        j_pkh = int(seg_pkh[np.argmax(sh_x[seg_pkh])])
        j_fp = int(seg_fp[np.argmax(sh_x[seg_fp])])

        ext_rows.append(
            dict(
                session_pitch=pid,
                max_shoulder_ha_pkh_br=float(sh_x[j_pkh]),
                t_max_ha_pkh_br=float(t[j_pkh]),
                max_shoulder_ha_fp_br=float(sh_x[j_fp]),
                t_max_ha_fp_br=float(t[j_fp]),
                shoulder_ha_at_maxsep=float(sh_x[i_maxsep]),
            )
        )

    per_pitch = (
        base.merge(poi, on="session_pitch", how="inner", validate="one_to_one")
        .merge(pd.DataFrame(ext_rows), on="session_pitch", how="inner", validate="one_to_one")
    )

    add_check("fp_align_angles_s", f"{max_dt_fp:.6f}", max_dt_fp < 1.0 / 360.0)
    add_check("maxsep_align_angles_s", f"{max_dt_maxsep:.6f}", max_dt_maxsep < 1.0 / 360.0)
    add_check("shoulder_ha_fp_repro", f"{max_ha_fp_diff:.6f}deg", max_ha_fp_diff < 1e-4)

    n_poi_nan = int(per_pitch["max_shoulder_horizontal_abduction"].isna().sum())
    add_check("poi_max_ha_nans", n_poi_nan, n_poi_nan == 0)

    # ---------------- Validate max HA vs POI (PKH->BR first; retry FP->BR if r <= 0.99) ----------------
    val_pkh = eval_vs_poi(per_pitch, "max_shoulder_ha_pkh_br")
    val_fp = eval_vs_poi(per_pitch, "max_shoulder_ha_fp_br")

    if np.isfinite(val_pkh["r"]) and val_pkh["r"] > POI_R_THRESHOLD:
        active_window = "PKH->BR"
        per_pitch["max_shoulder_ha"] = per_pitch["max_shoulder_ha_pkh_br"]
        per_pitch["t_max_ha"] = per_pitch["t_max_ha_pkh_br"]
        active_val = val_pkh
    else:
        print(
            f"POI check PKH->BR FAILED (r<={POI_R_THRESHOLD:.2f}): r={val_pkh['r']:.6f} "
            f"(R={val_pkh['r_R']:.6f}, L={val_pkh['r_L']:.6f}), "
            f"med|d|={val_pkh['med_abs_diff']:.4f}deg, max|d|={val_pkh['max_abs_diff']:.4f}deg"
        )
        print(
            f"POI check FP->BR retry: r={val_fp['r']:.6f} "
            f"(R={val_fp['r_R']:.6f}, L={val_fp['r_L']:.6f}), "
            f"med|d|={val_fp['med_abs_diff']:.4f}deg, max|d|={val_fp['max_abs_diff']:.4f}deg"
        )
        if np.isfinite(val_fp["r"]) and val_fp["r"] > POI_R_THRESHOLD:
            active_window = "FP->BR"
            per_pitch["max_shoulder_ha"] = per_pitch["max_shoulder_ha_fp_br"]
            per_pitch["t_max_ha"] = per_pitch["t_max_ha_fp_br"]
            active_val = val_fp
        else:
            raise SystemExit(
                "STOP: max_shoulder_horizontal_abduction failed POI validation (r<=0.99) "
                "in both PKH->BR and FP->BR windows."
            )

    add_check(
        f"poi_max_ha_valid_{active_window}",
        f"r={active_val['r']:.6f}, med|d|={active_val['med_abs_diff']:.4f}deg",
        np.isfinite(active_val["r"]) and active_val["r"] > POI_R_THRESHOLD,
    )

    per_pitch["max_ha_window"] = active_window
    per_pitch["t_max_ha_minus_fp_ms"] = 1000.0 * (per_pitch["t_max_ha"] - per_pitch["fp_poi_time"])
    per_pitch["t_max_ha_minus_maxsep_ms"] = 1000.0 * (per_pitch["t_max_ha"] - per_pitch["t_maxsep"])
    per_pitch["ha_diff_max_minus_fp"] = per_pitch["max_shoulder_ha"] - per_pitch["shoulder_ha_fp"]
    per_pitch["ha_diff_max_minus_maxsep"] = (
        per_pitch["max_shoulder_ha"] - per_pitch["shoulder_ha_at_maxsep"]
    )

    min_diff_fp = float(per_pitch["ha_diff_max_minus_fp"].min())
    add_check("max_ha_ge_ha_fp", f"min_diff={min_diff_fp:.6f}deg", min_diff_fp >= -1e-9)
    if active_window == "PKH->BR":
        min_diff_ms = float(per_pitch["ha_diff_max_minus_maxsep"].min())
        add_check("max_ha_ge_ha_maxsep", f"min_diff={min_diff_ms:.6f}deg", min_diff_ms >= -1e-9)

    metric_conventions = build_metric_conventions(active_window)

    # ---------------- Pitcher means ----------------
    num_cols = [
        SPEED_COL,
        "sep_max",
        "pelvis_at_maxsep",
        "torso_at_maxsep",
        "shoulder_ha_fp",
        "max_shoulder_ha",
        "shoulder_ha_at_maxsep",
        "t_max_ha_minus_fp_ms",
        "t_max_ha_minus_maxsep_ms",
        "ha_diff_max_minus_fp",
        "ha_diff_max_minus_maxsep",
    ]
    ath = per_pitch.groupby("session", sort=True)[num_cols].mean()
    ath_hand = per_pitch.groupby("session", sort=True)["p_throws"].nunique()
    add_check("pitcher_single_handedness", int((ath_hand == 1).sum()), bool((ath_hand == 1).all()))
    ath["p_throws"] = per_pitch.groupby("session", sort=True)["p_throws"].first()
    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check("n_pitchers_total_R_L", f"{n_pitchers} ({n_r}R/{n_l}L)", n_pitchers == 100 and n_l == 22)

    # ---------------- 1. Timing summary ----------------
    t_vs_maxsep_pitch = summarize_dist(per_pitch["t_max_ha_minus_maxsep_ms"].to_numpy(dtype=float))
    t_vs_fp_pitch = summarize_dist(per_pitch["t_max_ha_minus_fp_ms"].to_numpy(dtype=float))
    t_vs_maxsep_ath = summarize_dist(ath["t_max_ha_minus_maxsep_ms"].to_numpy(dtype=float))
    t_vs_fp_ath = summarize_dist(ath["t_max_ha_minus_fp_ms"].to_numpy(dtype=float))

    ha_max_dist = summarize_dist(per_pitch["max_shoulder_ha"].to_numpy(dtype=float))
    ha_ms_dist = summarize_dist(per_pitch["shoulder_ha_at_maxsep"].to_numpy(dtype=float))
    ha_fp_dist = summarize_dist(per_pitch["shoulder_ha_fp"].to_numpy(dtype=float))

    # ---------------- 2. Between & within correlations (boot N=2000, seed=0) ----------------
    corr_rows = []

    def add_corr(
        section: str,
        metric: str,
        target: str,
        control: str | None = None,
    ) -> dict:
        cols = [metric, target] + ([control] if control else [])
        sub_a = ath.dropna(subset=cols)
        z_arr = sub_a[[control]].to_numpy(dtype=float) if control else None
        r_b, lo_b, hi_b, p_b = boot_r_ci(
            sub_a[metric].to_numpy(dtype=float),
            sub_a[target].to_numpy(dtype=float),
            z_arr,
        )
        if control is None:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(per_pitch, metric, target)
            atype = "bivariate"
            ctrl_lbl = "none"
        else:
            r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r(per_pitch, metric, target, control)
            atype = "partial"
            ctrl_lbl = control

        row = dict(
            section=section,
            max_ha_window=active_window,
            analysis_type=atype,
            metric=metric,
            target=target,
            controls=ctrl_lbl,
            metric_convention=metric_conventions.get(metric, ""),
            target_convention=metric_conventions.get(target, ""),
            control_convention=metric_conventions.get(control, "") if control else "",
            n_pitchers=len(sub_a),
            n_pitches=int(per_pitch.dropna(subset=cols).shape[0]),
            r_between=r_b,
            ci_lo=lo_b,
            ci_hi=hi_b,
            p_value=p_b,
            r_within=r_w,
            r_within_lo=lo_w,
            r_within_hi=hi_w,
            n_pitchers_ge2=n_ge2,
            n_boot=N_BOOT,
            boot_seed=BOOT_SEED,
        )
        corr_rows.append(row)
        return row

    primary_specs: list[tuple[str, str, str | None]] = [
        ("max_shoulder_ha", "sep_max", None),
        ("max_shoulder_ha", "torso_at_maxsep", "pelvis_at_maxsep"),
        ("max_shoulder_ha", "pelvis_at_maxsep", None),
        ("max_shoulder_ha", SPEED_COL, None),
        ("max_shoulder_ha", SPEED_COL, "sep_max"),
        ("shoulder_ha_at_maxsep", "sep_max", None),
        ("shoulder_ha_at_maxsep", "torso_at_maxsep", "pelvis_at_maxsep"),
        ("shoulder_ha_at_maxsep", "pelvis_at_maxsep", None),
        ("shoulder_ha_at_maxsep", SPEED_COL, None),
    ]
    for m, tgt, ctrl in primary_specs:
        add_corr("primary", m, tgt, ctrl)

    context_specs: list[tuple[str, str, str | None]] = [
        ("max_shoulder_ha", "torso_at_maxsep", None),
        ("shoulder_ha_at_maxsep", "torso_at_maxsep", None),
        ("shoulder_ha_at_maxsep", SPEED_COL, "sep_max"),
        ("shoulder_ha_fp", "sep_max", None),
        ("shoulder_ha_fp", "torso_at_maxsep", "pelvis_at_maxsep"),
        ("shoulder_ha_fp", "pelvis_at_maxsep", None),
        ("shoulder_ha_fp", SPEED_COL, None),
        ("shoulder_ha_fp", SPEED_COL, "sep_max"),
        ("max_shoulder_ha", "shoulder_ha_fp", None),
        ("max_shoulder_ha", "shoulder_ha_at_maxsep", None),
    ]
    for m, tgt, ctrl in context_specs:
        add_corr("context", m, tgt, ctrl)

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 3. Split-half (sorted sessions, default_rng(36)) ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    split_specs: list[tuple[str, str, str | None]] = [
        ("max_shoulder_ha", "sep_max", None),
        ("max_shoulder_ha", "torso_at_maxsep", "pelvis_at_maxsep"),
    ]

    split_rows = []
    for half_name, sess_arr in split_groups:
        sub_a = ath.loc[sess_arr]
        sub_p = per_pitch[per_pitch["session"].isin(sess_arr)]
        for m, tgt, ctrl in split_specs:
            cols = [m, tgt] + ([ctrl] if ctrl else [])
            s_a = sub_a.dropna(subset=cols)
            z_a = s_a[[ctrl]].to_numpy(dtype=float) if ctrl else None
            r_b, lo_b, hi_b, p_b = boot_r_ci(
                s_a[m].to_numpy(dtype=float),
                s_a[tgt].to_numpy(dtype=float),
                z_a,
            )
            split_rows.append(
                dict(
                    split_seed=SPLIT_SEED,
                    max_ha_window=active_window,
                    level="between",
                    half=half_name,
                    metric=m,
                    target=tgt,
                    controls=ctrl if ctrl else "none",
                    metric_convention=metric_conventions.get(m, ""),
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=p_b,
                )
            )

            if ctrl is None:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_r(sub_p, m, tgt)
            else:
                r_w, lo_w, hi_w, n_ge2 = within_pitcher_partial_r(sub_p, m, tgt, ctrl)
            split_rows.append(
                dict(
                    split_seed=SPLIT_SEED,
                    max_ha_window=active_window,
                    level="within",
                    half=half_name,
                    metric=m,
                    target=tgt,
                    controls=ctrl if ctrl else "none",
                    metric_convention=metric_conventions.get(m, ""),
                    n_pitchers=len(s_a),
                    n_pitches=int(sub_p.dropna(subset=cols).shape[0]),
                    n_pitchers_ge2=n_ge2,
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                )
            )

    split_df = pd.DataFrame(split_rows)

    # ---------------- Save CSVs (3 files) ----------------
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    n_pass = sum(1 for _, _, ok in checks if ok)
    failed = [name for name, _, ok in checks if not ok]
    print(
        f"Sanity: {n_pass}/{len(checks)} PASS (failed={failed}) | "
        f"n={len(per_pitch)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | window={active_window}"
    )
    alt_lbl, alt_r = (
        ("FP->BR", val_fp["r"]) if active_window == "PKH->BR" else ("PKH->BR", val_pkh["r"])
    )
    print(
        f"POI check ({active_window}): r={active_val['r']:.6f} "
        f"(R={active_val['r_R']:.6f}, L={active_val['r_L']:.6f}) "
        f"med|d|={active_val['med_abs_diff']:.4f}deg max|d|={active_val['max_abs_diff']:.4f}deg | "
        f"alt {alt_lbl} r={alt_r:.6f}"
    )
    print(
        f"Timing (t_maxHA - t_maxsep): pitch med={t_vs_maxsep_pitch['median']:+.1f}ms "
        f"IQR={t_vs_maxsep_pitch['iqr']:.1f} [{t_vs_maxsep_pitch['q25']:+.1f},{t_vs_maxsep_pitch['q75']:+.1f}] "
        f"(<0:{t_vs_maxsep_pitch['pct_neg']:.1f}% =0:{t_vs_maxsep_pitch['pct_zero']:.1f}% >0:{t_vs_maxsep_pitch['pct_pos']:.1f}%) | "
        f"pitcher med={t_vs_maxsep_ath['median']:+.1f}ms IQR={t_vs_maxsep_ath['iqr']:.1f}"
    )
    print(
        f"Timing (t_maxHA - FP)      : pitch med={t_vs_fp_pitch['median']:+.1f}ms "
        f"IQR={t_vs_fp_pitch['iqr']:.1f} [{t_vs_fp_pitch['q25']:+.1f},{t_vs_fp_pitch['q75']:+.1f}] "
        f"(<0:{t_vs_fp_pitch['pct_neg']:.1f}% =0:{t_vs_fp_pitch['pct_zero']:.1f}% >0:{t_vs_fp_pitch['pct_pos']:.1f}%) | "
        f"pitcher med={t_vs_fp_ath['median']:+.1f}ms IQR={t_vs_fp_ath['iqr']:.1f}"
    )
    r_max_fp = corr_df[
        (corr_df["metric"] == "max_shoulder_ha") & (corr_df["target"] == "shoulder_ha_fp")
    ].iloc[0]
    r_max_ms = corr_df[
        (corr_df["metric"] == "max_shoulder_ha") & (corr_df["target"] == "shoulder_ha_at_maxsep")
    ].iloc[0]
    print(
        f"HA levels med[IQR] deg: max={ha_max_dist['median']:.1f}[{ha_max_dist['iqr']:.1f}] "
        f"@maxsep={ha_ms_dist['median']:.1f}[{ha_ms_dist['iqr']:.1f}] "
        f"@FP={ha_fp_dist['median']:.1f}[{ha_fp_dist['iqr']:.1f}] | "
        f"r(max,FP) btw={fmt_val(r_max_fp['r_between'])} win={fmt_val(r_max_fp['r_within'])} | "
        f"r(max,@ms) btw={fmt_val(r_max_ms['r_between'])} win={fmt_val(r_max_ms['r_within'])}"
    )

    print("Primary correlations (between [95% CI] | within [95% CI]):")
    for _, r in corr_df[corr_df["section"] == "primary"].iterrows():
        tgt_lbl = r["target"] if r["controls"] == "none" else f"{r['target']}|{r['controls']}"
        print(
            f"  {r['metric']:21s} vs {tgt_lbl:34s}: "
            f"btw={fmt_ci(r['r_between'], r['ci_lo'], r['ci_hi'])} | "
            f"win={fmt_ci(r['r_within'], r['r_within_lo'], r['r_within_hi'])}"
        )

    print(f"SplitHalf (sorted sessions, seed={SPLIT_SEED}):")
    for m, tgt, ctrl in split_specs:
        ctrl_lbl = ctrl if ctrl else "none"
        tgt_lbl = tgt if ctrl is None else f"{tgt}|{ctrl}"
        for lvl in ("between", "within"):
            sub_s = split_df[
                (split_df["metric"] == m)
                & (split_df["target"] == tgt)
                & (split_df["controls"] == ctrl_lbl)
                & (split_df["level"] == lvl)
            ]
            h1 = sub_s[sub_s["half"] == "half_1"].iloc[0]
            h2 = sub_s[sub_s["half"] == "half_2"].iloc[0]
            print(
                f"  {m:15s} vs {tgt_lbl:32s} ({lvl:7s}): "
                f"H1={fmt_ci(h1['r'], h1['ci_lo'], h1['ci_hi'])} | "
                f"H2={fmt_ci(h2['r'], h2['ci_lo'], h2['ci_hi'])}"
            )

    print(f"Outputs saved to: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
