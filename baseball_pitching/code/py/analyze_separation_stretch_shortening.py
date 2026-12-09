"""Test whether hip-shoulder separation acts as a stretch-shortening "spring" at the lumbar joint.

Power source & validation basis:
- README.md lists Forces/Moments for Pelvis, Torso, and Torso-Pelvis as NA, and POI contains
  only pelvis_lumbar_transfer_fp_br (no official lumbar generation/absorption column).
- CMO.v3s defines the two segment-end powers flanking the pelvis/thorax (lumbar) junction:
    pelvis_thorax_seg_pwr (RPV_RTA_SP): net power entering pelvis from thorax (W, + into pelvis)
    thorax_prox_seg_pwr   (RTA_PROX_SP): net power entering thorax from pelvis (W, + into thorax)
- Existing validated scripts in baseball_pitching/code/py/:
    * analyze_pitching_batch_r.py, analyze_pitching_batch_t.py, validate_shoulder_stp_decomposition.py:
      validate the Robertson & Winter (1980) joint-power identity on this dataset
      (thorax_dist_seg_pwr + upper_arm_prox_seg_pwr == shoulder_energy_generated, MAE ~ 3e-5 W;
      positive = energy generation / concentric, negative = energy absorption / eccentric).
    * analyze_pelvis_energy_vs_speed.py, analyze_pitching_batch_q.py, analyze_external_hss_claims.py:
      validate -pelvis_thorax_seg_pwr positive FP->BR integral vs POI pelvis_lumbar_transfer_fp_br.
    * analyze_pitching_batch_u.py, analyze_pitching_batch_v.py,
      validate_arm_limited_during_trunk_acceleration.py:
      use thorax_prox_seg_pwr (+ into thorax) and pelvis_thorax_seg_pwr (+ into pelvis).
- At runtime this script checks energy_flow.csv headers for any official lumbar joint-power column;
  if absent, it uses the Robertson & Winter segment-end sum:
      P_lumbar = thorax_prox_seg_pwr + pelvis_thorax_seg_pwr
  (note: thorax_prox_seg_pwr is solved top-down and pelvis_thorax_seg_pwr bottom-up from force plates,
  so dynamic inconsistency is audited in validation.csv, and pitches missing force-plate-derived
  pelvis_thorax_seg_pwr are excluded cleanly).

Window: start = fp_poi_time (FP), MS = argmax(torso_pelvis_angle_z) in [FP, BR], end = BR_time (BR).
Outputs (<= 5 CSVs) -> separation_stretch_shortening_outputs/:
  1. validation.csv
  2. per_pitch.csv
  3. excluded.csv
  4. summary_work_timing.csv
  5. correlations_and_splithalf.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
FULL_SIG = DATA / "full_sig"
POI_PATH = DATA / "poi" / "poi_metrics.csv"
META_PATH = DATA / "metadata.csv"
OUT = HERE / "separation_stretch_shortening_outputs"

N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 5
TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


def integrate_positive(t: np.ndarray, p: np.ndarray) -> float:
    """Trapezoidal integral of max(p, 0) with exact linear zero-crossing interpolation."""
    if len(t) < 2:
        return 0.0
    a, b = p[:-1], p[1:]
    dt = np.diff(t)
    same = (a >= 0.0) == (b >= 0.0)
    pieces = np.empty_like(dt)
    pieces[same] = (np.maximum(a[same], 0.0) + np.maximum(b[same], 0.0)) * dt[same] / 2.0
    pieces[~same] = (
        np.maximum(a[~same], b[~same]) ** 2
        * dt[~same]
        / (2.0 * np.abs(b[~same] - a[~same]))
    )
    return float(pieces.sum())


def integrate_signed(t: np.ndarray, p: np.ndarray) -> float:
    """Signed trapezoidal integral of p over t."""
    if len(t) < 2:
        return 0.0
    return float(TRAPEZOID(p, t))


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = np.sqrt(np.dot(dx, dx) * np.dot(dy, dy))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(dx, dy) / denom)


def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan"), float("nan")
    r_val, p_val = stats.pearsonr(x, y)
    return float(r_val), float(p_val)


def detect_lumbar_power_source(ef_columns: list[str]) -> tuple[str, list[str]]:
    """Return (source_mode, required_power_columns) from energy_flow.csv headers."""
    official_candidates = [
        c
        for c in ef_columns
        if (
            "energy_generated" in c.lower()
            or "joint_pwr" in c.lower()
            or "joint_power" in c.lower()
        )
        and any(
            k in c.lower()
            for k in ("lumbar", "pelvis_thorax", "thorax_pelvis", "torso_pelvis", "trunk")
        )
    ]
    if official_candidates:
        col = official_candidates[0]
        extra = [c for c in ("thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr") if c in ef_columns]
        return f"official:{col}", [col] + [c for c in extra if c != col]

    seg_cols = ["thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr"]
    if all(c in ef_columns for c in seg_cols):
        return "segment_end_sum:thorax_prox_seg_pwr+pelvis_thorax_seg_pwr", seg_cols

    return "none", []


def extract_window_grid(
    t: np.ndarray, fp: float, br: float
) -> tuple[np.ndarray, int, int]:
    """Return (window_times, bracket_lo_idx, bracket_hi_idx) for exact [fp, br] interpolation."""
    if not (t[0] - 1.5e-4 <= fp < br <= t[-1] + 1.5e-4):
        raise ValueError(f"event times outside signal bounds: fp={fp}, br={br}, range=[{t[0]}, {t[-1]}]")
    i_lo = max(0, int(np.searchsorted(t, fp, side="right")) - 1)
    i_hi = min(len(t) - 1, int(np.searchsorted(t, br, side="left")))
    inside = (t > fp + 1e-9) & (t < br - 1e-9)
    tw = np.concatenate(([fp], t[inside], [br]))
    return tw, i_lo, i_hi


def bootstrap_corr(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    level: str,
    split_label: str = "full",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """Compute between- or within-pitcher Pearson r with pitcher cluster bootstrap 95% CI."""
    sub = df[["session", x_col, y_col]].dropna()
    grouped = list(sub.groupby("session", sort=True))

    if level == "between":
        means = np.array([g[[x_col, y_col]].to_numpy(float).mean(axis=0) for _, g in grouped])
        n_pitchers = len(means)
        n_pitches = len(sub)
        if n_pitchers < 3:
            return dict(
                pair=f"{x_col}__vs__{y_col}",
                x=x_col,
                y=y_col,
                level=level,
                split=split_label,
                n_pitches=n_pitches,
                n_pitchers=n_pitchers,
                r=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                p_value=np.nan,
            )
        xv, yv = means[:, 0], means[:, 1]
        r_est, p_val = safe_pearsonr(xv, yv)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_pitchers, size=(n_boot, n_pitchers))
        boots = np.array([pearson_r(xv[i], yv[i]) for i in idx], dtype=float)
        boots = boots[np.isfinite(boots)]
        ci_lo, ci_hi = (
            (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
            if len(boots) >= 20
            else (np.nan, np.nan)
        )
    elif level == "within":
        blocks = []
        for _, g in grouped:
            if len(g) >= 2:
                arr = g[[x_col, y_col]].to_numpy(float)
                blocks.append(arr - arr.mean(axis=0, keepdims=True))
        n_pitchers = len(blocks)
        n_pitches = int(sum(len(b) for b in blocks))
        if n_pitchers < 3 or n_pitches < 6:
            return dict(
                pair=f"{x_col}__vs__{y_col}",
                x=x_col,
                y=y_col,
                level=level,
                split=split_label,
                n_pitches=n_pitches,
                n_pitchers=n_pitchers,
                r=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                p_value=np.nan,
            )
        all_c = np.vstack(blocks)
        r_est, p_val = safe_pearsonr(all_c[:, 0], all_c[:, 1])
        # Exact sufficient-statistic cluster bootstrap (each block has mean 0)
        sxx = np.array([float(np.dot(b[:, 0], b[:, 0])) for b in blocks])
        syy = np.array([float(np.dot(b[:, 1], b[:, 1])) for b in blocks])
        sxy = np.array([float(np.dot(b[:, 0], b[:, 1])) for b in blocks])
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_pitchers, size=(n_boot, n_pitchers))
        sxy_b = sxy[idx].sum(axis=1)
        denom = np.sqrt(sxx[idx].sum(axis=1) * syy[idx].sum(axis=1))
        boots = np.divide(sxy_b, denom, out=np.full(n_boot, np.nan, dtype=float), where=denom > 0.0)
        boots = boots[np.isfinite(boots)]
        ci_lo, ci_hi = (
            (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
            if len(boots) >= 20
            else (np.nan, np.nan)
        )
    else:
        raise ValueError(f"Unknown level: {level}")

    return dict(
        pair=f"{x_col}__vs__{y_col}",
        x=x_col,
        y=y_col,
        level=level,
        split=split_label,
        n_pitches=n_pitches,
        n_pitchers=n_pitchers,
        r=r_est,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        p_value=p_val,
    )


def summarize_series(s: pd.Series, name: str, unit: str, level: str) -> dict:
    v = s.dropna().to_numpy(dtype=float)
    q25, med, q75 = np.quantile(v, [0.25, 0.50, 0.75]) if len(v) else (np.nan, np.nan, np.nan)
    return dict(
        metric=name,
        unit=unit,
        level=level,
        n=int(len(v)),
        mean=float(np.mean(v)) if len(v) else np.nan,
        sd=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
    )


def main() -> None:
    ef_path = FULL_SIG / "energy_flow.csv"
    ja_path = FULL_SIG / "joint_angles.csv"
    for p in (ef_path, ja_path, POI_PATH, META_PATH):
        if not p.exists():
            print(f"ERROR: required data file missing: {p}")
            sys.exit(1)

    ef_header = list(pd.read_csv(ef_path, nrows=0).columns)
    source_mode, pwr_cols = detect_lumbar_power_source(ef_header)
    if source_mode == "none":
        lumbar_like = [
            c
            for c in ef_header
            if any(k in c.lower() for k in ("lumbar", "pelvis", "thorax", "torso", "trunk"))
        ]
        print("NO USABLE LUMBAR POWER OR MOMENT SOURCE FOUND in energy_flow.csv.")
        print("Matching columns found:", lumbar_like)
        sys.exit(1)

    shoulder_val_cols = [
        c
        for c in ("thorax_dist_seg_pwr", "upper_arm_prox_seg_pwr", "shoulder_energy_generated")
        if c in ef_header
    ]
    ef_usecols = list(
        dict.fromkeys(["session_pitch", "time", "fp_poi_time", "BR_time"] + pwr_cols + shoulder_val_cols)
    )

    ef = pd.read_csv(ef_path, usecols=ef_usecols, dtype={"session_pitch": str})
    ja = pd.read_csv(
        ja_path,
        usecols=["session_pitch", "time", "torso_pelvis_angle_z"],
        dtype={"session_pitch": str},
    )
    poi = pd.read_csv(
        POI_PATH,
        usecols=[
            "session_pitch",
            "p_throws",
            "pitch_speed_mph",
            "fp_poi_time",
            "rotation_hip_shoulder_separation_fp",
            "max_rotation_hip_shoulder_separation",
            "pelvis_lumbar_transfer_fp_br",
        ],
        dtype={"session_pitch": str},
    )
    meta = pd.read_csv(
        META_PATH,
        usecols=["session_pitch", "session_mass_kg"],
        dtype={"session_pitch": str},
    )

    if ef.duplicated(["session_pitch", "time"]).any() or ja.duplicated(["session_pitch", "time"]).any():
        raise ValueError("Duplicate (session_pitch, time) keys in full_sig files")

    poi = poi.merge(meta, on="session_pitch", validate="one_to_one")
    poi["session"] = poi["session_pitch"].str.split("_").str[0]
    if not np.isfinite(poi["session_mass_kg"]).all() or not (poi["session_mass_kg"] > 0).all():
        raise ValueError("Invalid session_mass_kg in metadata.csv")

    merged = ef.merge(ja, on=["session_pitch", "time"], validate="one_to_one")
    if len(merged) != len(ef):
        raise ValueError(f"Exact time-key merge lost rows: ef={len(ef)} vs merged={len(merged)}")
    merged = merged.sort_values(["session_pitch", "time"]).reset_index(drop=True)

    poi_idx = poi.set_index("session_pitch", verify_integrity=True)
    if set(merged["session_pitch"].unique()) != set(poi_idx.index):
        raise ValueError("Mismatch between session_pitch sets in full_sig and poi_metrics.csv")

    use_official = source_mode.startswith("official:")
    official_col = source_mode.split(":", 1)[1] if use_official else None
    has_both_seg = all(c in merged.columns for c in ("thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr"))
    has_shoulder_val = len(shoulder_val_cols) == 3

    rows = []
    excluded = []
    val_frames = []

    for sp, g in merged.groupby("session_pitch", sort=True):
        prow = poi_idx.loc[sp]
        hand = str(prow["p_throws"])
        if hand not in ("R", "L"):
            raise ValueError(f"Unexpected p_throws={hand} for {sp}")
        mass = float(prow["session_mass_kg"])
        fp = float(g["fp_poi_time"].iloc[0])
        br = float(g["BR_time"].iloc[0])
        poi_fp = float(prow["fp_poi_time"])

        if not (np.isfinite(fp) and np.isfinite(br) and fp < br):
            excluded.append(dict(session_pitch=sp, reason="invalid fp_poi_time or BR_time"))
            continue
        if abs(fp - poi_fp) > 1.5e-4:
            raise ValueError(f"{sp}: energy_flow fp_poi_time ({fp}) != POI ({poi_fp})")

        t = g["time"].to_numpy(dtype=float)
        if not np.all(np.diff(t) > 0):
            raise ValueError(f"{sp}: non-monotonic time vector")

        tw, i_lo, i_hi = extract_window_grid(t, fp, br)
        sl = slice(i_lo, i_hi + 1)

        # Check completeness strictly before interpolating (no silent fillna)
        req_check = ["torso_pelvis_angle_z"] + ([official_col] if use_official else ["thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr"])
        missing_cols = [c for c in req_check if not np.isfinite(g[c].to_numpy(dtype=float)[sl]).all()]
        if missing_cols:
            excluded.append(dict(session_pitch=sp, reason=f"missing FP-BR data: {','.join(missing_cols)}"))
            continue

        sep = np.interp(tw, t, g["torso_pelvis_angle_z"].to_numpy(dtype=float))
        if has_both_seg:
            p_thx = np.interp(tw, t, g["thorax_prox_seg_pwr"].to_numpy(dtype=float))
            p_pel = np.interp(tw, t, g["pelvis_thorax_seg_pwr"].to_numpy(dtype=float))
        else:
            p_thx = np.full_like(tw, np.nan)
            p_pel = np.full_like(tw, np.nan)

        if use_official:
            p_lumbar = np.interp(tw, t, g[official_col].to_numpy(dtype=float))
        else:
            p_lumbar = p_thx + p_pel

        # Shoulder Robertson & Winter identity check on the same FP->BR grid
        sh_sq_err = np.nan
        sh_n = 0
        if has_shoulder_val:
            sh_ok = all(np.isfinite(g[c].to_numpy(dtype=float)[sl]).all() for c in shoulder_val_cols)
            if sh_ok:
                sh_sum = np.interp(tw, t, g["thorax_dist_seg_pwr"].to_numpy(float)) + np.interp(
                    tw, t, g["upper_arm_prox_seg_pwr"].to_numpy(float)
                )
                sh_off = np.interp(tw, t, g["shoulder_energy_generated"].to_numpy(float))
                sh_sq_err = float(np.sum((sh_sum - sh_off) ** 2))
                sh_n = len(tw)

        # MS = time of max torso_pelvis_angle_z between FP and BR
        i_ms = int(np.argmax(sep))
        t_ms = float(tw[i_ms])
        sep_fp_deg = float(sep[0])
        max_sep_deg = float(sep[i_ms])
        ms_at_fp = int(i_ms == 0)

        # Pre-MS (FP -> MS) and Post-MS (MS -> BR) lumbar mechanical work (J/kg)
        tw_pre, p_pre = tw[: i_ms + 1], p_lumbar[: i_ms + 1]
        tw_post, p_post = tw[i_ms:], p_lumbar[i_ms:]

        pre_ms_abs = integrate_positive(tw_pre, -p_pre) / mass
        pre_ms_pos = integrate_positive(tw_pre, p_pre) / mass
        pre_ms_net = integrate_signed(tw_pre, p_pre) / mass

        post_ms_pos = integrate_positive(tw_post, p_post) / mass
        post_ms_abs = integrate_positive(tw_post, -p_post) / mass
        post_ms_net = integrate_signed(tw_post, p_post) / mass

        fp_br_net = integrate_signed(tw, p_lumbar) / mass
        if abs((pre_ms_pos - pre_ms_abs) - pre_ms_net) > 1e-8:
            raise AssertionError(f"{sp}: pre-MS work conservation failed")
        if abs((post_ms_pos - post_ms_abs) - post_ms_net) > 1e-8:
            raise AssertionError(f"{sp}: post-MS work conservation failed")
        if abs((pre_ms_net + post_ms_net) - fp_br_net) > 1e-8:
            raise AssertionError(f"{sp}: FP->BR split conservation failed")

        # Timing: lag from MS to lumbar power peak in [FP, BR]
        i_peak = int(np.argmax(p_lumbar))
        t_peak = float(tw[i_peak])
        i_min = int(np.argmin(p_lumbar))
        t_min = float(tw[i_min])

        pelvis_outflow_pos_J = integrate_positive(tw, -p_pel) if has_both_seg else np.nan
        thx_in_net_J_kg = integrate_signed(tw, p_thx) / mass if has_both_seg else np.nan
        pel_in_net_J_kg = integrate_signed(tw, p_pel) / mass if has_both_seg else np.nan

        val_frames.append(
            dict(
                session_pitch=sp,
                p_throws=hand,
                sh_sq_err=sh_sq_err,
                sh_n=sh_n,
                sep_fp_abs_diff=abs(sep_fp_deg - float(prow["rotation_hip_shoulder_separation_fp"])),
                pelvis_outflow_pos_J=pelvis_outflow_pos_J,
                poi_pelvis_lumbar_transfer_J=float(prow["pelvis_lumbar_transfer_fp_br"]),
                thx_mean_W=float(np.mean(p_thx)) if has_both_seg else np.nan,
                pel_mean_W=float(np.mean(p_pel)) if has_both_seg else np.nan,
                lumbar_mean_W=float(np.mean(p_lumbar)),
                r_thx_vs_neg_pel=pearson_r(p_thx, -p_pel) if has_both_seg else np.nan,
            )
        )

        rows.append(
            dict(
                session_pitch=sp,
                session=str(prow["session"]),
                p_throws=hand,
                session_mass_kg=mass,
                pitch_speed_mph=float(prow["pitch_speed_mph"]),
                fp_time=fp,
                ms_time=t_ms,
                br_time=br,
                fp_br_ms=(br - fp) * 1000.0,
                ms_rel_fp_ms=(t_ms - fp) * 1000.0,
                ms_pct_fp_br=100.0 * (t_ms - fp) / (br - fp),
                ms_at_fp=ms_at_fp,
                sep_fp_deg=sep_fp_deg,
                max_sep_deg=max_sep_deg,
                poi_max_sep_deg=float(prow["max_rotation_hip_shoulder_separation"]),
                pre_ms_abs_J_kg=pre_ms_abs,
                pre_ms_neg_signed_J_kg=-pre_ms_abs,
                pre_ms_pos_J_kg=pre_ms_pos,
                pre_ms_net_J_kg=pre_ms_net,
                has_pre_ms_neg=int(pre_ms_abs > 1e-9),
                pre_ms_net_neg=int(pre_ms_net < -1e-9),
                post_ms_pos_J_kg=post_ms_pos,
                post_ms_abs_J_kg=post_ms_abs,
                post_ms_net_J_kg=post_ms_net,
                fp_br_net_J_kg=fp_br_net,
                thorax_prox_fp_br_J_kg=thx_in_net_J_kg,
                pelvis_thorax_fp_br_J_kg=pel_in_net_J_kg,
                lumbar_peak_W=float(p_lumbar[i_peak]),
                lumbar_peak_W_kg=float(p_lumbar[i_peak]) / mass,
                lumbar_peak_positive=int(p_lumbar[i_peak] > 0.0),
                lumbar_peak_rel_fp_ms=(t_peak - fp) * 1000.0,
                lumbar_peak_pct_fp_br=100.0 * (t_peak - fp) / (br - fp),
                lag_ms_to_peak_ms=(t_peak - t_ms) * 1000.0,
                lumbar_min_W_kg=float(p_lumbar[i_min]) / mass,
                lumbar_min_rel_fp_ms=(t_min - fp) * 1000.0,
            )
        )

    pitch_df = pd.DataFrame(rows)
    excl_df = pd.DataFrame(excluded, columns=["session_pitch", "reason"])
    val_df = pd.DataFrame(val_frames)

    if pitch_df.empty:
        print("ERROR: no valid pitches remained after filtering.")
        sys.exit(1)

    # Deterministic split-half across pitchers: sort sessions, rng(5).shuffle, halves
    sorted_sessions = np.array(sorted(pitch_df["session"].unique()))
    np.random.default_rng(SPLIT_SEED).shuffle(sorted_sessions)
    mid = len(sorted_sessions) // 2
    half1_sessions = set(sorted_sessions[:mid])
    pitch_df["split_half"] = np.where(pitch_df["session"].isin(half1_sessions), "half1", "half2")

    # Build validation table (overall, R, L)
    val_rows = []
    val_rows.append(dict(group="all", check="power_source", value=source_mode, status="INFO"))
    val_rows.append(dict(group="all", check="total_poi_pitches", value=len(poi_idx), status="INFO"))
    val_rows.append(dict(group="all", check="valid_pitches", value=len(pitch_df), status="PASS" if len(pitch_df) > 350 else "WARN"))
    val_rows.append(dict(group="all", check="excluded_pitches", value=len(excl_df), status="INFO"))
    val_rows.append(dict(group="all", check="valid_pitchers", value=int(pitch_df["session"].nunique()), status="INFO"))
    val_rows.append(dict(group="all", check="split_half1_sessions", value=int(mid), status="INFO"))
    val_rows.append(dict(group="all", check="split_half2_sessions", value=int(len(sorted_sessions) - mid), status="INFO"))
    val_rows.append(dict(group="all", check="pitches_ms_at_fp", value=int(pitch_df["ms_at_fp"].sum()), status="INFO"))

    for grp_name, sub_v, sub_p in (
        ("all", val_df, pitch_df),
        ("R", val_df[val_df["p_throws"] == "R"], pitch_df[pitch_df["p_throws"] == "R"]),
        ("L", val_df[val_df["p_throws"] == "L"], pitch_df[pitch_df["p_throws"] == "L"]),
    ):
        val_rows.append(dict(group=grp_name, check="n_pitches", value=len(sub_p), status="INFO"))
        max_sep_fp_diff = float(sub_v["sep_fp_abs_diff"].max())
        val_rows.append(
            dict(
                group=grp_name,
                check="sep_at_fp_vs_poi_max_abs_diff_deg",
                value=round(max_sep_fp_diff, 4),
                status="PASS" if max_sep_fp_diff < 0.5 else "FAIL",
            )
        )
        r_max_sep, _ = safe_pearsonr(sub_p["max_sep_deg"].to_numpy(), sub_p["poi_max_sep_deg"].to_numpy())
        val_rows.append(
            dict(
                group=grp_name,
                check="max_sep_fp_br_vs_poi_max_sep_r",
                value=round(r_max_sep, 4),
                status="INFO",
            )
        )
        if has_shoulder_val and sub_v["sh_n"].sum() > 0:
            sh_rmse = float(np.sqrt(sub_v["sh_sq_err"].sum() / sub_v["sh_n"].sum()))
            val_rows.append(
                dict(
                    group=grp_name,
                    check="shoulder_seg_sum_vs_generated_rmse_W",
                    value=round(sh_rmse, 6),
                    status="PASS" if sh_rmse < 0.05 else "FAIL",
                )
            )
        if has_both_seg:
            po_sub = sub_v[["pelvis_outflow_pos_J", "poi_pelvis_lumbar_transfer_J"]].dropna()
            r_pel_poi, _ = safe_pearsonr(
                po_sub["pelvis_outflow_pos_J"].to_numpy(),
                po_sub["poi_pelvis_lumbar_transfer_J"].to_numpy(),
            )
            val_rows.append(
                dict(
                    group=grp_name,
                    check="neg_pelvis_thorax_posint_vs_poi_lumbar_transfer_r",
                    value=round(r_pel_poi, 4),
                    status="PASS" if r_pel_poi > 0.95 else "FAIL",
                )
            )
            thx_m = float(sub_v["thx_mean_W"].mean())
            pel_m = float(sub_v["pel_mean_W"].mean())
            lum_m = float(sub_v["lumbar_mean_W"].mean())
            r_opp = float(sub_v["r_thx_vs_neg_pel"].median())
            val_rows.append(
                dict(
                    group=grp_name,
                    check="thorax_prox_mean_W_fp_br",
                    value=round(thx_m, 2),
                    status="PASS" if thx_m > 0 else "WARN",
                )
            )
            val_rows.append(
                dict(
                    group=grp_name,
                    check="pelvis_thorax_mean_W_fp_br",
                    value=round(pel_m, 2),
                    status="PASS" if pel_m < 0 else "WARN",
                )
            )
            val_rows.append(
                dict(
                    group=grp_name,
                    check="lumbar_sum_mean_W_fp_br",
                    value=round(lum_m, 2),
                    status="INFO",
                )
            )
            val_rows.append(
                dict(
                    group=grp_name,
                    check="median_pitch_r_thorax_prox_vs_neg_pelvis_thorax",
                    value=round(r_opp, 4),
                    status="INFO",
                )
            )

    val_table = pd.DataFrame(val_rows)

    # Q1 & Q4 summaries (both pitcher-mean level and pitch level)
    pitcher_means = pitch_df.groupby("session", sort=True)[
        [
            "pre_ms_abs_J_kg",
            "pre_ms_pos_J_kg",
            "pre_ms_net_J_kg",
            "post_ms_pos_J_kg",
            "post_ms_abs_J_kg",
            "post_ms_net_J_kg",
            "fp_br_net_J_kg",
            "thorax_prox_fp_br_J_kg",
            "pelvis_thorax_fp_br_J_kg",
            "max_sep_deg",
            "ms_rel_fp_ms",
            "lumbar_peak_rel_fp_ms",
            "lag_ms_to_peak_ms",
            "fp_br_ms",
        ]
    ].mean()

    sum_specs = [
        ("pre_ms_abs_J_kg", "J/kg"),
        ("pre_ms_pos_J_kg", "J/kg"),
        ("pre_ms_net_J_kg", "J/kg"),
        ("post_ms_pos_J_kg", "J/kg"),
        ("post_ms_abs_J_kg", "J/kg"),
        ("post_ms_net_J_kg", "J/kg"),
        ("fp_br_net_J_kg", "J/kg"),
        ("thorax_prox_fp_br_J_kg", "J/kg"),
        ("pelvis_thorax_fp_br_J_kg", "J/kg"),
        ("max_sep_deg", "deg"),
        ("ms_rel_fp_ms", "ms"),
        ("lumbar_peak_rel_fp_ms", "ms"),
        ("lag_ms_to_peak_ms", "ms"),
        ("fp_br_ms", "ms"),
    ]
    sum_rows = []
    for col, unit in sum_specs:
        sum_rows.append(summarize_series(pitcher_means[col], col, unit, "pitcher_mean"))
        sum_rows.append(summarize_series(pitch_df[col], col, unit, "pitch"))

    # Proportions for Q1 & Q4
    ms_gt_fp = pitch_df[pitch_df["ms_at_fp"] == 0]
    prop_specs = [
        ("pct_pitches_with_pre_ms_neg_work", 100.0 * pitch_df["has_pre_ms_neg"].mean(), len(pitch_df)),
        (
            "pct_pitches_with_pre_ms_neg_work_given_ms_gt_fp",
            100.0 * ms_gt_fp["has_pre_ms_neg"].mean() if len(ms_gt_fp) else np.nan,
            len(ms_gt_fp),
        ),
        ("pct_pitches_with_pre_ms_net_negative", 100.0 * pitch_df["pre_ms_net_neg"].mean(), len(pitch_df)),
        ("pct_pitches_ms_at_fp", 100.0 * pitch_df["ms_at_fp"].mean(), len(pitch_df)),
        ("pct_pitches_lumbar_peak_positive", 100.0 * pitch_df["lumbar_peak_positive"].mean(), len(pitch_df)),
        ("pct_pitches_peak_after_ms", 100.0 * (pitch_df["lag_ms_to_peak_ms"] > 0.0).mean(), len(pitch_df)),
    ]
    for pname, pval, pn in prop_specs:
        sum_rows.append(
            dict(
                metric=pname,
                unit="%",
                level="pitch",
                n=int(pn),
                mean=float(pval),
                sd=np.nan,
                median=np.nan,
                q25=np.nan,
                q75=np.nan,
                iqr=np.nan,
            )
        )
    summary_df = pd.DataFrame(sum_rows)

    # Q2 & Q3 correlations (between, within full, within half1, within half2)
    # Note: pre_ms_abs_J_kg is positive magnitude of negative work (absorbed energy >= 0);
    # higher value = more pre-MS negative work (stretch).
    corr_pairs = [
        ("pre_ms_abs_J_kg", "post_ms_pos_J_kg"),
        ("pre_ms_abs_J_kg", "pitch_speed_mph"),
        ("post_ms_pos_J_kg", "pitch_speed_mph"),
        ("max_sep_deg", "pitch_speed_mph"),
    ]
    corr_rows = []
    for x_col, y_col in corr_pairs:
        corr_rows.append(bootstrap_corr(pitch_df, x_col, y_col, level="between", split_label="full"))
        corr_rows.append(bootstrap_corr(pitch_df, x_col, y_col, level="within", split_label="full"))
        for half in ("half1", "half2"):
            sub_h = pitch_df[pitch_df["split_half"] == half]
            corr_rows.append(bootstrap_corr(sub_h, x_col, y_col, level="within", split_label=half))

    corr_df = pd.DataFrame(corr_rows)

    # Save <= 5 CSVs
    OUT.mkdir(parents=True, exist_ok=True)
    val_table.to_csv(OUT / "validation.csv", index=False)
    pitch_df.to_csv(OUT / "per_pitch.csv", index=False)
    excl_df.to_csv(OUT / "excluded.csv", index=False)
    summary_df.to_csv(OUT / "summary_work_timing.csv", index=False)
    corr_df.to_csv(OUT / "correlations_and_splithalf.csv", index=False)

    # Token-efficient stdout summary
    fails = val_table[val_table["status"] == "FAIL"]
    print(f"Power source: {source_mode}")
    print(
        f"Validation: {'PASS' if fails.empty else 'FAIL'} "
        f"(valid={len(pitch_df)}/{len(poi_idx)} pitches, {pitch_df['session'].nunique()} pitchers, "
        f"excluded={len(excl_df)}, MS==FP={int(pitch_df['ms_at_fp'].sum())})"
    )
    if not fails.empty:
        for r_ in fails.itertuples():
            print(f"  FAIL [{r_.group}] {r_.check} = {r_.value}")
    if has_shoulder_val:
        sh_row = val_table[(val_table["group"] == "all") & (val_table["check"] == "shoulder_seg_sum_vs_generated_rmse_W")]
        pel_row = val_table[(val_table["group"] == "all") & (val_table["check"] == "neg_pelvis_thorax_posint_vs_poi_lumbar_transfer_r")]
        opp_row = val_table[(val_table["group"] == "all") & (val_table["check"] == "median_pitch_r_thorax_prox_vs_neg_pelvis_thorax")]
        if not sh_row.empty and not pel_row.empty:
            print(
                f"Checks: shoulder_sum_RMSE={sh_row['value'].iloc[0]}W, "
                f"pelvis_outflow_vs_POI_r={pel_row['value'].iloc[0]}, "
                f"median_r(thx_in,-pel_in)={opp_row['value'].iloc[0]}"
            )

    pm_pre = pitcher_means["pre_ms_abs_J_kg"].mean()
    pm_post = pitcher_means["post_ms_pos_J_kg"].mean()
    p_pre = pitch_df["pre_ms_abs_J_kg"].mean()
    p_post = pitch_df["post_ms_pos_J_kg"].mean()
    pct_neg = 100.0 * pitch_df["has_pre_ms_neg"].mean()
    pct_neg_gt = 100.0 * ms_gt_fp["has_pre_ms_neg"].mean() if len(ms_gt_fp) else np.nan
    pct_net_neg = 100.0 * pitch_df["pre_ms_net_neg"].mean()
    print(
        f"Q1 Work (J/kg): pre-MS abs mean={pm_pre:.3f} (pitch {p_pre:.3f}), "
        f"post-MS pos mean={pm_post:.3f} (pitch {p_post:.3f}); "
        f"pre-MS neg>0: {pct_neg:.1f}% all ({pct_neg_gt:.1f}% MS>FP), net<0: {pct_net_neg:.1f}%"
    )

    for r_ in corr_df.itertuples():
        print(
            f"  {r_.x:17s} vs {r_.y:16s} [{r_.level:7s}/{r_.split:5s}] "
            f"r={r_.r:+.3f} [{r_.ci_lo:+.3f}, {r_.ci_hi:+.3f}] "
            f"(n={r_.n_pitches}p/{r_.n_pitchers}s)"
        )

    lag_pm = pitcher_means["lag_ms_to_peak_ms"]
    lag_p = pitch_df["lag_ms_to_peak_ms"]
    print(
        f"Q4 Lag MS->peak (ms): pitcher med={lag_pm.median():+.1f} "
        f"[IQR {lag_pm.quantile(0.25):+.1f}..{lag_pm.quantile(0.75):+.1f}]; "
        f"pitch med={lag_p.median():+.1f} [IQR {lag_p.quantile(0.25):+.1f}..{lag_p.quantile(0.75):+.1f}]; "
        f"peak>MS={(lag_p > 0).mean() * 100:.1f}%"
    )
    print(f"Outputs written to: {OUT}")


if __name__ == "__main__":
    main()
