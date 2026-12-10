"""Decompose FP->BR duration vs pitch speed into FP->MER, MER->BR, and speed-scaling artifact checks.

Context & prior overlaps (baseball_pitching/結論/細節):
  1. `加速弧長與球速.md` (`analyze_acceleration_arc.py`, `check_acceleration_arc_duration.py`):
     - Overlap: established between-pitcher partial `r(fp_br_ms, pitch_speed_mph | height, mass) = -0.24`
       and 3D `hand_jc` acceleration arc `ARC` (`arc_m`, FP->BR), noting `ARC = mean_hand_speed * duration`.
     - New here: decomposes `FP->BR` into `FP->MER`, `MER->BR`, and `MER share`; adds within-pitcher
       tests, explicit `mean_hand_speed = ARC / duration` control, body-scaled time `duration / sqrt(height/g)`,
       and split-half validation (`seed=57`).
  2. `上弦時長分配與球速.md` (`analyze_pitching_batch_ax.py`, `q155_cocking_duration_speed_*`):
     - Overlap: regressed `pitch_speed_mph` on `MER_time - fp_poi_time` controlling `MER_time - pkh_time`
       (PKH->FP vs FP->MER allocation at fixed PKH->MER duration; within -0.071 mph/SD, between CI crossed 0).
     - New here: does not condition on `PKH->MER`; instead decomposes `FP->BR` into `FP->MER` vs `MER->BR`
       and `MER share` with `MER` defined as time of max `shoulder_angle_z` within `[fp_poi_time, BR_time]`,
       controlling height/mass and FP->BR mean hand speed, plus body-scaled time and split-half (`seed=57`).
  3. `最大肩外旋至放球時長與放球腕速.md` (`analyze_pitching_batch_ak.py`, `q94_release_timing_*`):
     - Overlap: correlated `BR_time - MER_time` with release wrist +x velocity (within r = -0.385,
       between r = +0.071), not pitch speed.
     - New here: tests `MER->BR` (alongside `FP->MER`, `FP->BR`, `MER share`) directly against
       `pitch_speed_mph`, with size, mean-hand-speed, body-scaled-time, and split-half checks.

Pre-stated analyses (100 pitchers, 411 pitches; pitcher / cluster bootstrap N=2000, seed=0):
  1. Sub-phase decomposition: split `[fp_poi_time, BR_time]` at `MER` (time of max `shoulder_angle_z`
     within `[fp_poi_time, BR_time]` in `joint_angles.csv`; verified against POI
     `max_shoulder_external_rotation` and official `MER_time`). Evaluate total `fp_br_ms`, `fp_mer_ms`,
     `mer_br_ms`, and `mer_share = fp_mer_ms / fp_br_ms` against `pitch_speed_mph`:
       - Between pitchers (pitcher means): partial `| height, mass` (plus unadjusted companion).
       - Within pitcher (pitcher-centred).
  2. Speed-scaling artifact check: repeat Test 1 controlling `mean_hand_speed_mps = ARC / fp_br_s`
     (recomputing `ARC` identically to `analyze_acceleration_arc.py` from `landmarks.csv` `hand_jc`).
     State explicitly if duration has no effect beyond mean hand speed.
  3. Body-scaled time: `duration_s / sqrt(session_height_m / g)` (`g = 9.80665 m/s^2`) for total,
     FP->MER, and MER->BR; repeat between-pitcher partial `| height, mass` (plus unadjusted and
     `| height, mass, mean_hand_speed_mps` companions; note `mer_share` is scale-invariant).
  4. Split-half validation (sorted sessions, `np.random.default_rng(57)`) for:
       - the strongest between-pitcher sub-phase partial (`| height, mass`), and
       - the within-pitcher total (`fp_br_ms`).

Data & convention rules (per AGENTS.md):
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`).
  - Left-handers (`p_throws == "L"`): `joint_angles.csv` is already mirrored to right-handed convention
    (`shoulder_angle_z` = External (+)/Internal (-), verified separately for R and L vs POI
    `max_shoulder_external_rotation`); `landmarks.csv` is NOT mirrored, and 3D step lengths
    `||Delta hand_jc||` are invariant under y-reflection `M = diag(1, -1, 1)` (verified in `checks.csv`).
  - `session` = prefix of `session_pitch` before '_' (validated vs POI & metadata).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/fp_br_duration_speed_outputs/
    1. `per_pitch.csv`
    2. `fp_br_duration_speed_models.csv`
    3. `checks.csv`
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_acceleration_arc import (
    ARC_COL,
    DATA_DIR,
    FP_BR_MS_COL,
    G_ACCEL,
    HEIGHT_COL,
    LAYBACK_COL,
    MASS_COL,
    MODEL_ROW_COLS,
    SPEED_COL,
    _blank_row,
    _both_halves_pass,
    _desc_row,
    _med_iqr,
    ci_excludes_zero,
    eval_between_pair,
    eval_within_pair,
    near,
    pearson_r,
    require_cols,
    within_pitcher_ols_target,
)
from analyze_arm_path_compactness import safe_within_pitcher_partial_r

OUT_DIR = HERE / "fp_br_duration_speed_outputs"
SPLIT_SEED = 57

# Primary duration & sub-phase columns
FP_MER_MS_COL = "fp_mer_ms"
MER_BR_MS_COL = "mer_br_ms"
MER_SHARE_COL = "mer_share"

# Artifact check & body-scaled time columns
MEAN_HAND_SPEED_COL = "mean_hand_speed_mps"
FP_BR_BS_COL = "fp_br_body_scaled"
FP_MER_BS_COL = "fp_mer_body_scaled"
MER_BR_BS_COL = "mer_br_body_scaled"

DURATION_METRICS: list[dict[str, str]] = [
    dict(key="fp_br", col=FP_BR_MS_COL, unit="ms", slope_unit="mph/ms"),
    dict(key="fp_mer", col=FP_MER_MS_COL, unit="ms", slope_unit="mph/ms"),
    dict(key="mer_br", col=MER_BR_MS_COL, unit="ms", slope_unit="mph/ms"),
    dict(key="mer_share", col=MER_SHARE_COL, unit="share", slope_unit="mph/share"),
]

BODY_SCALED_METRICS: list[dict[str, str]] = [
    dict(key="fp_br_bs", col=FP_BR_BS_COL, unit="dimless", slope_unit="mph/unit"),
    dict(key="fp_mer_bs", col=FP_MER_BS_COL, unit="dimless", slope_unit="mph/unit"),
    dict(key="mer_br_bs", col=MER_BR_BS_COL, unit="dimless", slope_unit="mph/unit"),
]

METRIC_LABELS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    HEIGHT_COL: "Pitcher Height (m)",
    MASS_COL: "Pitcher Mass (kg)",
    LAYBACK_COL: (
        "Max Shoulder External Rotation (External (+)/Internal (-), POI, deg)"
    ),
    FP_BR_MS_COL: "Total FP-to-BR Duration (BR_time - fp_poi_time, ms)",
    FP_MER_MS_COL: (
        "FP-to-MER Duration (time of max shoulder_angle_z in [FP, BR] - fp_poi_time, ms)"
    ),
    MER_BR_MS_COL: (
        "MER-to-BR Duration (BR_time - time of max shoulder_angle_z in [FP, BR], ms)"
    ),
    MER_SHARE_COL: (
        "MER Share of FP-to-BR Duration (FP->MER / FP->BR; higher = later MER, proportion)"
    ),
    ARC_COL: "Acceleration Arc Hand Path FP-to-BR (3D sum |Delta hand_jc|, m)",
    MEAN_HAND_SPEED_COL: (
        "Mean 3D Hand Speed FP-to-BR (ARC / (BR_time - fp_poi_time), m/s)"
    ),
    FP_BR_BS_COL: (
        "Body-Scaled FP-to-BR Duration ((BR_time - fp_poi_time) / sqrt(height/g), dimensionless)"
    ),
    FP_MER_BS_COL: (
        "Body-Scaled FP-to-MER Duration ((MER_time_ja - fp_poi_time) / sqrt(height/g), dimensionless)"
    ),
    MER_BR_BS_COL: (
        "Body-Scaled MER-to-BR Duration ((BR_time - MER_time_ja) / sqrt(height/g), dimensionless)"
    ),
}


def _desc(
    series: pd.Series,
    col: str,
    level: str,
    subset: str,
    n_pitchers: int,
    n_pitches: int,
) -> dict[str, object]:
    """Wrap `analyze_acceleration_arc._desc_row` with local section & labels."""
    row = _desc_row(series, col, level, subset, n_pitchers, n_pitches)
    row["section"] = "test0_descriptives"
    row["predictor_label"] = METRIC_LABELS.get(col, col)
    return row


def _eval_between(
    sub_ath: pd.DataFrame,
    sub_df: pd.DataFrame,
    ycol: str,
    xcol: str,
    zcols: list[str],
    *,
    section: str,
    model_id: str,
    subset: str,
    slope_unit: str,
) -> dict[str, object]:
    """Wrap `analyze_acceleration_arc.eval_between_pair` with local labels."""
    row = eval_between_pair(
        sub_ath,
        sub_df,
        ycol,
        xcol,
        zcols,
        section=section,
        model_id=model_id,
        subset=subset,
        slope_unit=slope_unit,
    )
    row["predictor_label"] = METRIC_LABELS.get(xcol, xcol)
    return row


def _eval_within(
    sub_df: pd.DataFrame,
    ycol: str,
    xcol: str,
    zcols: list[str] | None = None,
    *,
    section: str,
    model_id: str,
    subset: str,
    slope_unit: str,
) -> dict[str, object]:
    """Evaluate within-pitcher (pitcher-centred) model with optional covariates.

    Delegates directly to `analyze_acceleration_arc.eval_within_pair` when `zcols`
    is empty, and reuses `within_pitcher_ols_target` + `safe_within_pitcher_partial_r`
    (exact pitcher-cluster bootstrap, N=2000, seed=0) when controlling covariates.
    """
    ctrl = list(zcols) if zcols else []
    if not ctrl:
        row = eval_within_pair(
            sub_df,
            ycol,
            xcol,
            section=section,
            model_id=model_id,
            subset=subset,
            slope_unit=slope_unit,
        )
        row["predictor_label"] = METRIC_LABELS.get(xcol, xcol)
        return row

    xcols = [xcol] + ctrl
    fit = within_pitcher_ols_target(sub_df, ycol, xcols, target_idx=0)
    r_val, r_lo, r_hi, n_ge2 = safe_within_pitcher_partial_r(sub_df, xcol, ycol, ctrl)
    return _blank_row(
        section=section,
        subset=subset,
        level="within_pitcher",
        model_id=model_id,
        outcome=ycol,
        predictor=xcol,
        predictor_label=METRIC_LABELS.get(xcol, xcol),
        controls="pitcher_centred + " + " + ".join(ctrl),
        model_formula=f"{ycol} ~ {' + '.join(xcols)} (pitcher-centred)",
        n_pitchers=int(fit["n_pitchers"]),
        n_pitches=int(fit["n_pitches"]),
        n_pitchers_ge2=int(n_ge2),
        r=float(r_val),
        r_ci_lo=float(r_lo),
        r_ci_hi=float(r_hi),
        r_ci_excl_0=ci_excludes_zero(r_lo, r_hi),
        r_analytic_p=float(fit["analytic_p"]),
        slope=float(fit["slope"]),
        slope_ci_lo=float(fit["slope_ci_lo"]),
        slope_ci_hi=float(fit["slope_ci_hi"]),
        slope_ci_excl_0=ci_excludes_zero(
            float(fit["slope_ci_lo"]), float(fit["slope_ci_hi"])
        ),
        slope_unit=slope_unit,
        std_beta=float(fit["std_beta"]),
        std_beta_ci_lo=float(fit["std_beta_ci_lo"]),
        std_beta_ci_hi=float(fit["std_beta_ci_hi"]),
        std_beta_ci_excl_0=ci_excludes_zero(
            float(fit["std_beta_ci_lo"]), float(fit["std_beta_ci_hi"])
        ),
        ols_analytic_p=float(fit["analytic_p"]),
        r2=float(fit["r2"]),
        max_orth_err=float(fit["max_orth_err"]),
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(
            dict(check=name, value=str(value), status="PASS" if ok else "FAIL")
        )

    # ---------------- 1. Load POI & metadata ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        LAYBACK_COL,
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

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].astype(str).str.split("_").str[0]
    sess_match_poi = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_check("session_prefix_matches_poi_session", sess_match_poi, sess_match_poi)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_nonnull = bool(poi["fp_poi_time"].notna().all())
    fp_range_ok = bool(fp_nonnull and (poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_check("fp_poi_time_complete_and_range_zero", fp_range_ok, fp_range_ok)

    meta_cols = ["session_pitch", "session", MASS_COL, HEIGHT_COL, SPEED_COL]
    meta = pd.read_csv(
        DATA_DIR / "metadata.csv",
        usecols=lambda c: c in meta_cols,
        dtype={"session_pitch": str, "session": str},
    )
    require_cols(meta, meta_cols, "metadata.csv")
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(
        columns={"session": "meta_session", SPEED_COL: "meta_pitch_speed_mph"}
    )

    df = poi.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    meta_ok = bool(
        df[MASS_COL].notna().all()
        and df[HEIGHT_COL].notna().all()
        and (df[MASS_COL] > 0).all()
        and (df[HEIGHT_COL] > 0).all()
    )
    add_check("meta_mass_height_complete_positive", meta_ok, meta_ok)
    sess_match_meta = bool(
        (df["session"].astype(str) == df["meta_session"].astype(str)).all()
    )
    add_check("session_prefix_matches_meta_session", sess_match_meta, sess_match_meta)
    speed_match_meta = bool(
        np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_pitch_speed_mph"].to_numpy(dtype=float),
            equal_nan=True,
        )
    )
    add_check("poi_speed_matches_meta_speed", speed_match_meta, speed_match_meta)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    hand_unique = bool(
        (df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all()
    )
    add_check("height_constant_within_session", h_const, h_const)
    add_check("mass_constant_within_session", m_const, m_const)
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    poi_pids = set(df["session_pitch"])
    poi_fp_map = dict(
        zip(df["session_pitch"], df["fp_poi_time"].to_numpy(dtype=float))
    )
    hand_map = dict(zip(df["session_pitch"], df["p_throws"].astype(str)))

    # ---------------- 2. Load joint_angles.csv (360 Hz): MER from max shoulder_angle_z in [FP, BR] ----------------
    ja_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "shoulder_angle_z",
    ]
    ja = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv",
        usecols=lambda c: c in ja_cols,
        dtype={"session_pitch": str},
    )
    require_cols(ja, ja_cols, "joint_angles.csv")
    ja_dup_t = int(ja.duplicated(["session_pitch", "time"]).sum())
    add_check("joint_angles_unique_pitch_time", ja_dup_t == 0, ja_dup_t == 0)
    ja = ja.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ja_grp = {k: g for k, g in ja.groupby("session_pitch", sort=False)}
    ja_match_poi = set(ja_grp.keys()) == poi_pids
    add_check(
        "joint_angles_pitches_match_poi", f"{len(ja_grp)}/{len(poi_pids)}", ja_match_poi
    )
    if not ja_match_poi:
        pd.DataFrame(checks).to_csv(
            OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig"
        )
        raise SystemExit(
            "STOP: session_pitch mismatch between POI and joint_angles.csv."
        )

    ja_rows: list[dict[str, object]] = []
    max_ja_fp_diff = 0.0
    max_ja_event_dt_ms = 0.0
    n_invalid_ja_win = 0
    n_ja_nan_win = 0
    n_mer_boundary = 0

    for pid in df["session_pitch"]:
        gj = ja_grp[pid]
        fp_poi = float(poi_fp_map[pid])

        t_ja = gj["time"].to_numpy(dtype=float)
        fp_ja = float(gj["fp_poi_time"].iloc[0])
        mer_off = float(gj["MER_time"].iloc[0])
        br_ja = float(gj["BR_time"].iloc[0])

        if np.isfinite(fp_ja) and np.isfinite(fp_poi):
            max_ja_fp_diff = max(max_ja_fp_diff, abs(fp_ja - fp_poi))

        if not (np.isfinite(fp_poi) and np.isfinite(br_ja) and fp_poi < br_ja):
            n_invalid_ja_win += 1
            ja_rows.append(
                dict(
                    session_pitch=pid,
                    BR_time=br_ja,
                    mer_time_official=mer_off,
                    mer_time_ja=np.nan,
                    max_sh_er_ja=np.nan,
                    fp_br_s=np.nan,
                    fp_mer_s=np.nan,
                    mer_br_s=np.nan,
                    fp_br_ms=np.nan,
                    fp_mer_ms=np.nan,
                    mer_br_ms=np.nan,
                    mer_share=np.nan,
                    n_frames_fp_br_ja=0,
                )
            )
            continue

        i_fp = near(t_ja, fp_poi)
        i_br = near(t_ja, br_ja)
        max_ja_event_dt_ms = max(
            max_ja_event_dt_ms,
            1000.0 * abs(t_ja[i_fp] - fp_poi),
            1000.0 * abs(t_ja[i_br] - br_ja),
        )

        if i_br <= i_fp:
            n_invalid_ja_win += 1
            ja_rows.append(
                dict(
                    session_pitch=pid,
                    BR_time=br_ja,
                    mer_time_official=mer_off,
                    mer_time_ja=np.nan,
                    max_sh_er_ja=np.nan,
                    fp_br_s=br_ja - fp_poi,
                    fp_mer_s=np.nan,
                    mer_br_s=np.nan,
                    fp_br_ms=1000.0 * (br_ja - fp_poi),
                    fp_mer_ms=np.nan,
                    mer_br_ms=np.nan,
                    mer_share=np.nan,
                    n_frames_fp_br_ja=0,
                )
            )
            continue

        sl = slice(i_fp, i_br + 1)
        t_win = t_ja[sl]
        sh_z = gj["shoulder_angle_z"].to_numpy(dtype=float)[sl]

        if not np.all(np.isfinite(sh_z)):
            n_ja_nan_win += 1

        if np.any(np.isfinite(sh_z)):
            rel_mer = int(np.nanargmax(sh_z))
            mer_t = float(t_win[rel_mer])
            max_er = float(sh_z[rel_mer])
            if rel_mer == 0 or rel_mer == len(sh_z) - 1:
                n_mer_boundary += 1
        else:
            mer_t = np.nan
            max_er = np.nan

        fp_br_s = float(br_ja - fp_poi)
        fp_mer_s = float(mer_t - fp_poi) if np.isfinite(mer_t) else np.nan
        mer_br_s = float(br_ja - mer_t) if np.isfinite(mer_t) else np.nan
        share = (
            float(fp_mer_s / fp_br_s)
            if (np.isfinite(fp_mer_s) and np.isfinite(fp_br_s) and fp_br_s > 0.0)
            else np.nan
        )

        ja_rows.append(
            dict(
                session_pitch=pid,
                BR_time=br_ja,
                mer_time_official=mer_off,
                mer_time_ja=mer_t,
                max_sh_er_ja=max_er,
                fp_br_s=fp_br_s,
                fp_mer_s=fp_mer_s,
                mer_br_s=mer_br_s,
                fp_br_ms=1000.0 * fp_br_s,
                fp_mer_ms=1000.0 * fp_mer_s if np.isfinite(fp_mer_s) else np.nan,
                mer_br_ms=1000.0 * mer_br_s if np.isfinite(mer_br_s) else np.nan,
                mer_share=share,
                n_frames_fp_br_ja=int(i_br - i_fp + 1),
            )
        )

    df = df.merge(
        pd.DataFrame(ja_rows), on="session_pitch", how="left", validate="one_to_one"
    )

    add_check(
        "ja_fp_matches_poi",
        f"max|diff|={max_ja_fp_diff:.6f} s",
        max_ja_fp_diff < 1e-4,
    )
    add_check(
        "ja_nearest_event_dt_ms",
        f"max={max_ja_event_dt_ms:.3f} ms",
        max_ja_event_dt_ms < 2.0,
    )
    add_check("ja_fp_br_windows_valid", f"invalid={n_invalid_ja_win}", n_invalid_ja_win == 0)
    add_check("ja_shoulder_z_no_nans", f"n_pitches_with_nan={n_ja_nan_win}", n_ja_nan_win == 0)

    order_ok = bool(
        (df["fp_poi_time"] < df["mer_time_ja"]).all()
        and (df["mer_time_ja"] < df["BR_time"]).all()
    )
    add_check(
        "event_order_fp_lt_mer_lt_br",
        f"all_strict={order_ok}, mer_at_boundary={n_mer_boundary}",
        order_ok and n_mer_boundary == 0,
    )

    max_add_err = float(
        np.nanmax(np.abs((df[FP_MER_MS_COL] + df[MER_BR_MS_COL]) - df[FP_BR_MS_COL]))
    )
    add_check(
        "subphase_duration_additive",
        f"max|diff|={max_add_err:.2e} ms",
        np.isfinite(max_add_err) and max_add_err < 1e-9,
    )

    # Verify max shoulder_angle_z in [FP, BR] vs POI max_shoulder_external_rotation (ALL, R, L)
    sub_er = df.dropna(subset=["max_sh_er_ja", LAYBACK_COL])
    er_diff = np.abs(
        sub_er["max_sh_er_ja"].to_numpy(dtype=float)
        - sub_er[LAYBACK_COL].to_numpy(dtype=float)
    )
    r_er_all = pearson_r(
        sub_er["max_sh_er_ja"].to_numpy(dtype=float),
        sub_er[LAYBACK_COL].to_numpy(dtype=float),
    )
    sub_er_r = sub_er[sub_er["p_throws"] == "R"]
    sub_er_l = sub_er[sub_er["p_throws"] == "L"]
    r_er_r = pearson_r(
        sub_er_r["max_sh_er_ja"].to_numpy(dtype=float),
        sub_er_r[LAYBACK_COL].to_numpy(dtype=float),
    )
    r_er_l = pearson_r(
        sub_er_l["max_sh_er_ja"].to_numpy(dtype=float),
        sub_er_l[LAYBACK_COL].to_numpy(dtype=float),
    )
    er_med_diff = float(np.median(er_diff)) if len(er_diff) > 0 else np.nan
    er_max_diff = float(np.max(er_diff)) if len(er_diff) > 0 else np.nan
    add_check(
        "mer_max_shoulder_z_vs_poi_er",
        (
            f"r(all/R/L)={r_er_all:.5f}/{r_er_r:.5f}/{r_er_l:.5f}, "
            f"med|diff|={er_med_diff:.4f} deg, max|diff|={er_max_diff:.4f} deg"
        ),
        np.isfinite(r_er_all)
        and r_er_all > 0.999
        and r_er_r > 0.999
        and r_er_l > 0.999
        and er_med_diff < 0.05,
    )

    # Cross-check extracted mer_time_ja against joint_angles.csv MER_time
    sub_mt = df.dropna(subset=["mer_time_ja", "mer_time_official"])
    mt_diff_ms = 1000.0 * np.abs(
        sub_mt["mer_time_ja"].to_numpy(dtype=float)
        - sub_mt["mer_time_official"].to_numpy(dtype=float)
    )
    mt_med_ms = float(np.median(mt_diff_ms)) if len(mt_diff_ms) > 0 else np.nan
    mt_max_ms = float(np.max(mt_diff_ms)) if len(mt_diff_ms) > 0 else np.nan
    n_mt_exact = int(np.sum(mt_diff_ms < 0.1))
    n_mt_gt1f = int(np.sum(mt_diff_ms > 3.0))
    add_check(
        "mer_time_ja_vs_official_mer_time",
        (
            f"exact={n_mt_exact}/{len(sub_mt)}, >1frame={n_mt_gt1f}, "
            f"med|diff|={mt_med_ms:.3f} ms, max|diff|={mt_max_ms:.3f} ms"
        ),
        np.isfinite(mt_med_ms) and mt_med_ms < 1.0,
    )

    # Anchor check vs AGENTS.md MER timing (median 77.1%, IQR 74.5-79.0%)
    sh_q25, sh_med, sh_q75 = [
        float(v) for v in np.percentile(df[MER_SHARE_COL].dropna(), [25.0, 50.0, 75.0])
    ]
    add_check(
        "mer_share_vs_agents_anchor",
        f"med={100.0*sh_med:.2f}%, IQR={100.0*sh_q25:.2f}-{100.0*sh_q75:.2f}% (anchor 77.1%, 74.5-79.0%)",
        abs(100.0 * sh_med - 77.1) < 1.0,
    )

    # ---------------- 3. Load landmarks.csv (360 Hz): recompute ARC as in analyze_acceleration_arc.py ----------------
    lm_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "BR_time",
        "hand_jc_x",
        "hand_jc_y",
        "hand_jc_z",
    ]
    lm = pd.read_csv(
        DATA_DIR / "full_sig" / "landmarks.csv",
        usecols=lambda c: c in lm_cols,
        dtype={"session_pitch": str},
    )
    require_cols(lm, lm_cols, "landmarks.csv")
    lm_dup_t = int(lm.duplicated(["session_pitch", "time"]).sum())
    add_check("landmarks_unique_pitch_time", lm_dup_t == 0, lm_dup_t == 0)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}
    lm_match_poi = set(lm_grp.keys()) == poi_pids
    add_check(
        "landmarks_pitches_match_poi", f"{len(lm_grp)}/{len(poi_pids)}", lm_match_poi
    )
    if not lm_match_poi:
        pd.DataFrame(checks).to_csv(
            OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig"
        )
        raise SystemExit("STOP: session_pitch mismatch between POI and landmarks.csv.")

    br_ja_map = dict(zip(df["session_pitch"], df["BR_time"].to_numpy(dtype=float)))
    lm_rows: list[dict[str, object]] = []
    max_lm_fp_diff = 0.0
    max_lm_br_diff = 0.0
    max_lm_event_dt_ms = 0.0
    max_win_vs_event_dt_ms = 0.0
    n_lm_nan_win = 0
    max_lh_mirror_err = 0.0

    for pid in df["session_pitch"]:
        gl = lm_grp[pid]
        fp_poi = float(poi_fp_map[pid])
        br_ref = float(br_ja_map[pid])
        p_hand = hand_map[pid]

        t_lm = gl["time"].to_numpy(dtype=float)
        fp_lm = float(gl["fp_poi_time"].iloc[0])
        br_lm = float(gl["BR_time"].iloc[0])

        if np.isfinite(fp_lm) and np.isfinite(fp_poi):
            max_lm_fp_diff = max(max_lm_fp_diff, abs(fp_lm - fp_poi))
        if np.isfinite(br_lm) and np.isfinite(br_ref):
            max_lm_br_diff = max(max_lm_br_diff, abs(br_lm - br_ref))

        if not (np.isfinite(fp_poi) and np.isfinite(br_lm) and fp_poi < br_lm):
            lm_rows.append(dict(session_pitch=pid, arc_m=np.nan, n_frames_fp_br_lm=0))
            continue

        i_fp = near(t_lm, fp_poi)
        i_br = near(t_lm, br_lm)
        max_lm_event_dt_ms = max(
            max_lm_event_dt_ms,
            1000.0 * abs(t_lm[i_fp] - fp_poi),
            1000.0 * abs(t_lm[i_br] - br_lm),
        )
        if i_br <= i_fp:
            lm_rows.append(dict(session_pitch=pid, arc_m=np.nan, n_frames_fp_br_lm=0))
            continue

        max_win_vs_event_dt_ms = max(
            max_win_vs_event_dt_ms,
            1000.0 * abs((t_lm[i_br] - t_lm[i_fp]) - (br_lm - fp_poi)),
        )

        hnd = gl[["hand_jc_x", "hand_jc_y", "hand_jc_z"]].to_numpy(dtype=float)[
            i_fp : i_br + 1
        ]
        if not np.all(np.isfinite(hnd)):
            n_lm_nan_win += 1

        step_h = np.linalg.norm(np.diff(hnd, axis=0), axis=1)
        arc_val = float(np.sum(step_h)) if np.all(np.isfinite(step_h)) else np.nan

        # Explicit left-hander y-reflection invariance check: M = diag(1, -1, 1)
        if p_hand == "L" and np.isfinite(arc_val):
            hnd_m = hnd.copy()
            hnd_m[:, 1] *= -1.0
            arc_m_ref = float(np.sum(np.linalg.norm(np.diff(hnd_m, axis=0), axis=1)))
            max_lh_mirror_err = max(max_lh_mirror_err, abs(arc_val - arc_m_ref))

        lm_rows.append(
            dict(
                session_pitch=pid,
                arc_m=arc_val,
                n_frames_fp_br_lm=int(i_br - i_fp + 1),
            )
        )

    df = df.merge(
        pd.DataFrame(lm_rows), on="session_pitch", how="left", validate="one_to_one"
    )

    add_check(
        "landmarks_fp_br_match_poi_ja",
        f"max|fp|={max_lm_fp_diff:.6f} s, max|br|={max_lm_br_diff:.6f} s, nearest_dt={max_lm_event_dt_ms:.3f} ms",
        max_lm_fp_diff < 1e-4 and max_lm_br_diff < 1e-6 and max_lm_event_dt_ms < 2.0,
    )
    add_check(
        "landmarks_frame_span_matches_event_dur",
        f"max|diff|={max_win_vs_event_dt_ms:.4f} ms",
        max_win_vs_event_dt_ms < 2.0,
    )
    add_check("landmarks_hand_no_nans", f"n_pitches_with_nan={n_lm_nan_win}", n_lm_nan_win == 0)
    add_check(
        "lh_arc_path_mirror_invariant",
        f"max|diff|={max_lh_mirror_err:.2e} m",
        max_lh_mirror_err < 1e-12,
    )

    # Optional cross-check against existing acceleration_arc_outputs/per_pitch.csv if present
    arc_ref_path = HERE / "acceleration_arc_outputs" / "per_pitch.csv"
    if arc_ref_path.exists():
        arc_ref = pd.read_csv(
            arc_ref_path,
            usecols=["session_pitch", ARC_COL, FP_BR_MS_COL],
            dtype={"session_pitch": str},
        ).rename(columns={ARC_COL: "arc_ref", FP_BR_MS_COL: "fp_br_ms_ref"})
        chk_m = df[["session_pitch", ARC_COL, FP_BR_MS_COL]].merge(
            arc_ref, on="session_pitch", how="inner"
        )
        max_arc_ref_diff = float(np.nanmax(np.abs(chk_m[ARC_COL] - chk_m["arc_ref"])))
        max_dur_ref_diff = float(
            np.nanmax(np.abs(chk_m[FP_BR_MS_COL] - chk_m["fp_br_ms_ref"]))
        )
        add_check(
            "recomputed_arc_dur_matches_arc_outputs",
            f"n={len(chk_m)}, max|arc|={max_arc_ref_diff:.2e} m, max|dur|={max_dur_ref_diff:.2e} ms",
            len(chk_m) == len(df) and max_arc_ref_diff < 1e-12 and max_dur_ref_diff < 1e-9,
        )

    # ---------------- 4. Derived metrics: mean hand speed & body-scaled times ----------------
    df[MEAN_HAND_SPEED_COL] = np.where(
        df["fp_br_s"] > 0.0, df[ARC_COL] / df["fp_br_s"], np.nan
    )
    df["t_scale_s"] = np.sqrt(df[HEIGHT_COL] / G_ACCEL)
    df[FP_BR_BS_COL] = df["fp_br_s"] / df["t_scale_s"]
    df[FP_MER_BS_COL] = df["fp_mer_s"] / df["t_scale_s"]
    df[MER_BR_BS_COL] = df["mer_br_s"] / df["t_scale_s"]

    max_bs_add_err = float(
        np.nanmax(
            np.abs((df[FP_MER_BS_COL] + df[MER_BR_BS_COL]) - df[FP_BR_BS_COL])
        )
    )
    add_check(
        "body_scaled_duration_additive",
        f"max|diff|={max_bs_add_err:.2e}",
        np.isfinite(max_bs_add_err) and max_bs_add_err < 1e-12,
    )

    # ---------------- 5. Pitcher-mean table ----------------
    mean_cols = [
        MASS_COL,
        HEIGHT_COL,
        SPEED_COL,
        LAYBACK_COL,
        "fp_br_s",
        "fp_mer_s",
        "mer_br_s",
        FP_BR_MS_COL,
        FP_MER_MS_COL,
        MER_BR_MS_COL,
        MER_SHARE_COL,
        ARC_COL,
        MEAN_HAND_SPEED_COL,
        "t_scale_s",
        FP_BR_BS_COL,
        FP_MER_BS_COL,
        MER_BR_BS_COL,
    ]
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check(
        "sample_sizes",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L)",
        len(df) == 411 and n_pitchers == 100,
    )

    # Aggregation consistency checks (mean-of-ratios vs ratio-of-means)
    r_hs_agg = pearson_r(
        ath[MEAN_HAND_SPEED_COL].to_numpy(dtype=float),
        (ath[ARC_COL] / ath["fp_br_s"]).to_numpy(dtype=float),
    )
    r_sh_agg = pearson_r(
        ath[MER_SHARE_COL].to_numpy(dtype=float),
        (ath[FP_MER_MS_COL] / ath[FP_BR_MS_COL]).to_numpy(dtype=float),
    )
    add_check(
        "pitcher_ratio_aggregation_consistency",
        f"r(mean_hs, ratio_hs)={r_hs_agg:.6f}, r(mean_share, ratio_share)={r_sh_agg:.6f}",
        np.isfinite(r_hs_agg) and r_hs_agg > 0.999 and np.isfinite(r_sh_agg) and r_sh_agg > 0.999,
    )

    # ---------------- 6. Run Pre-Stated Statistical Models ----------------
    model_rows: list[dict[str, object]] = []

    # --- Test 0: Descriptives ---
    desc_cols = [
        FP_BR_MS_COL,
        FP_MER_MS_COL,
        MER_BR_MS_COL,
        MER_SHARE_COL,
        ARC_COL,
        MEAN_HAND_SPEED_COL,
        FP_BR_BS_COL,
        FP_MER_BS_COL,
        MER_BR_BS_COL,
        SPEED_COL,
    ]
    for col in desc_cols:
        model_rows.append(_desc(df[col], col, "pitch", "all", n_pitchers, len(df)))
        model_rows.append(_desc(ath[col], col, "pitcher_mean", "all", n_pitchers, len(df)))
    for m in DURATION_METRICS:
        col = m["col"]
        for hand in ("R", "L"):
            sd_h = df[df["p_throws"] == hand]
            sa_h = ath[ath["p_throws"] == hand]
            model_rows.append(
                _desc(sd_h[col], col, "pitch", hand, len(sa_h), len(sd_h))
            )

    # --- Test 1: Sub-phase decomposition vs pitch speed ---
    for m in DURATION_METRICS:
        key, col, sunit = m["key"], m["col"], m["slope_unit"]
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [HEIGHT_COL, MASS_COL],
                section="test1_subphase_speed",
                model_id=f"t1_{key}_btw_ctrl_hm",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [],
                section="test1_subphase_speed",
                model_id=f"t1_{key}_btw_unadj",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_within(
                df,
                SPEED_COL,
                col,
                [],
                section="test1_subphase_speed",
                model_id=f"t1_{key}_wtn",
                subset="all",
                slope_unit=sunit,
            )
        )

    # Companion: both sub-phases entered simultaneously (each controlling the other)
    for key, col, other in (
        ("fp_mer", FP_MER_MS_COL, MER_BR_MS_COL),
        ("mer_br", MER_BR_MS_COL, FP_MER_MS_COL),
    ):
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [other, HEIGHT_COL, MASS_COL],
                section="test1_subphase_joint",
                model_id=f"t1_joint_{key}_btw_ctrl_other_hm",
                subset="all",
                slope_unit="mph/ms",
            )
        )
        model_rows.append(
            _eval_within(
                df,
                SPEED_COL,
                col,
                [other],
                section="test1_subphase_joint",
                model_id=f"t1_joint_{key}_wtn_ctrl_other",
                subset="all",
                slope_unit="mph/ms",
            )
        )

    # --- Test 2: Artifact check controlling mean hand speed (= ARC / duration) ---
    for m in DURATION_METRICS:
        key, col, sunit = m["key"], m["col"], m["slope_unit"]
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [HEIGHT_COL, MASS_COL, MEAN_HAND_SPEED_COL],
                section="test2_artifact_hand_speed",
                model_id=f"t2_{key}_btw_ctrl_hm_hs",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [MEAN_HAND_SPEED_COL],
                section="test2_artifact_hand_speed",
                model_id=f"t2_{key}_btw_ctrl_hs",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_within(
                df,
                SPEED_COL,
                col,
                [MEAN_HAND_SPEED_COL],
                section="test2_artifact_hand_speed",
                model_id=f"t2_{key}_wtn_ctrl_hs",
                subset="all",
                slope_unit=sunit,
            )
        )

    # Diagnostic context for Test 2: hand speed -> pitch speed, and durations -> hand speed
    model_rows.append(
        _eval_between(
            ath,
            df,
            SPEED_COL,
            MEAN_HAND_SPEED_COL,
            [HEIGHT_COL, MASS_COL],
            section="test2_artifact_context",
            model_id="t2_ctx_hs_speed_btw_ctrl_hm",
            subset="all",
            slope_unit="mph/(m/s)",
        )
    )
    model_rows.append(
        _eval_between(
            ath,
            df,
            SPEED_COL,
            MEAN_HAND_SPEED_COL,
            [],
            section="test2_artifact_context",
            model_id="t2_ctx_hs_speed_btw_unadj",
            subset="all",
            slope_unit="mph/(m/s)",
        )
    )
    model_rows.append(
        _eval_within(
            df,
            SPEED_COL,
            MEAN_HAND_SPEED_COL,
            [],
            section="test2_artifact_context",
            model_id="t2_ctx_hs_speed_wtn",
            subset="all",
            slope_unit="mph/(m/s)",
        )
    )
    for m in DURATION_METRICS:
        key, col = m["key"], m["col"]
        model_rows.append(
            _eval_between(
                ath,
                df,
                MEAN_HAND_SPEED_COL,
                col,
                [HEIGHT_COL, MASS_COL],
                section="test2_artifact_context",
                model_id=f"t2_ctx_{key}_vs_hs_btw_ctrl_hm",
                subset="all",
                slope_unit=f"(m/s)/{m['unit']}",
            )
        )
        model_rows.append(
            _eval_within(
                df,
                MEAN_HAND_SPEED_COL,
                col,
                [],
                section="test2_artifact_context",
                model_id=f"t2_ctx_{key}_vs_hs_wtn",
                subset="all",
                slope_unit=f"(m/s)/{m['unit']}",
            )
        )

    # --- Test 3: Body-scaled time (duration / sqrt(height / g)), repeat between partial ---
    # Note: mer_share = fp_mer / fp_br is unchanged by dividing both numerator & denominator by sqrt(height/g).
    for m in BODY_SCALED_METRICS:
        key, col, sunit = m["key"], m["col"], m["slope_unit"]
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [HEIGHT_COL, MASS_COL],
                section="test3_body_scaled_time",
                model_id=f"t3_{key}_btw_ctrl_hm",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [],
                section="test3_body_scaled_time",
                model_id=f"t3_{key}_btw_unadj",
                subset="all",
                slope_unit=sunit,
            )
        )
        model_rows.append(
            _eval_between(
                ath,
                df,
                SPEED_COL,
                col,
                [HEIGHT_COL, MASS_COL, MEAN_HAND_SPEED_COL],
                section="test3_body_scaled_time",
                model_id=f"t3_{key}_btw_ctrl_hm_hs",
                subset="all",
                slope_unit=sunit,
            )
        )

    # --- Test 4: Split-half (sorted sessions, np.random.default_rng(57)) ---
    # Pre-stated targets: (1) strongest between sub-phase partial (| height, mass), (2) within total (fp_br_ms).
    tmp_models = pd.DataFrame(model_rows)
    r_fp_mer_btw = float(
        tmp_models.loc[tmp_models["model_id"] == "t1_fp_mer_btw_ctrl_hm", "r"].iloc[0]
    )
    r_mer_br_btw = float(
        tmp_models.loc[tmp_models["model_id"] == "t1_mer_br_btw_ctrl_hm", "r"].iloc[0]
    )
    if np.isfinite(r_mer_br_btw) and (
        not np.isfinite(r_fp_mer_btw) or abs(r_mer_br_btw) > abs(r_fp_mer_btw)
    ):
        strongest_sub_key, strongest_sub_col = "mer_br", MER_BR_MS_COL
        other_sub_key, other_sub_col = "fp_mer", FP_MER_MS_COL
    else:
        strongest_sub_key, strongest_sub_col = "fp_mer", FP_MER_MS_COL
        other_sub_key, other_sub_col = "mer_br", MER_BR_MS_COL

    add_check(
        "split_half_strongest_between_subphase",
        f"selected={strongest_sub_col} (r_fp_mer={r_fp_mer_btw:+.4f}, r_mer_br={r_mer_br_btw:+.4f})",
        np.isfinite(r_fp_mer_btw) and np.isfinite(r_mer_br_btw),
    )

    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed57",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) == 50 and len(split_groups[1][1]) == 50,
    )

    split_summary: dict[str, tuple[dict[str, object], dict[str, object]]] = {}

    def _run_split(
        key: str,
        fn,
        est_key: str,
        excl_key: str,
        is_prestated: bool,
    ) -> None:
        h_recs: list[dict[str, object]] = []
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr]
            sub_d = df[df["session"].isin(sess_arr)]
            rec = fn(half_name, sub_a, sub_d)
            rec["section"] = "test4_split_half"
            rec["is_prestated_split_half"] = is_prestated
            h_recs.append(rec)
        passed = _both_halves_pass(h_recs[0], h_recs[1], est_key, excl_key)
        for rec in h_recs:
            rec["both_halves_excl_0_same_sign"] = passed
            model_rows.append(rec)
        split_summary[key] = (h_recs[0], h_recs[1])

    # Pre-stated 1: strongest between sub-phase partial (| height, mass)
    _run_split(
        "prestated_strongest_sub_btw_hm",
        lambda hn, sa, sd: _eval_between(
            sa,
            sd,
            SPEED_COL,
            strongest_sub_col,
            [HEIGHT_COL, MASS_COL],
            section="test4_split_half",
            model_id=f"split_prestated_{strongest_sub_key}_btw_hm",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        True,
    )
    # Pre-stated 2: within total (fp_br_ms)
    _run_split(
        "prestated_fp_br_wtn",
        lambda hn, sa, sd: _eval_within(
            sd,
            SPEED_COL,
            FP_BR_MS_COL,
            [],
            section="test4_split_half",
            model_id="split_prestated_fp_br_wtn",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        True,
    )
    # Companion split-halves (not pre-stated) for context
    _run_split(
        "comp_other_sub_btw_hm",
        lambda hn, sa, sd: _eval_between(
            sa,
            sd,
            SPEED_COL,
            other_sub_col,
            [HEIGHT_COL, MASS_COL],
            section="test4_split_half",
            model_id=f"split_comp_{other_sub_key}_btw_hm",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        False,
    )
    _run_split(
        "comp_fp_br_btw_hm",
        lambda hn, sa, sd: _eval_between(
            sa,
            sd,
            SPEED_COL,
            FP_BR_MS_COL,
            [HEIGHT_COL, MASS_COL],
            section="test4_split_half",
            model_id="split_comp_fp_br_btw_hm",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        False,
    )
    _run_split(
        "comp_fp_mer_wtn",
        lambda hn, sa, sd: _eval_within(
            sd,
            SPEED_COL,
            FP_MER_MS_COL,
            [],
            section="test4_split_half",
            model_id="split_comp_fp_mer_wtn",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        False,
    )
    _run_split(
        "comp_mer_br_wtn",
        lambda hn, sa, sd: _eval_within(
            sd,
            SPEED_COL,
            MER_BR_MS_COL,
            [],
            section="test4_split_half",
            model_id="split_comp_mer_br_wtn",
            subset=hn,
            slope_unit="mph/ms",
        ),
        "r",
        "r_ci_excl_0",
        False,
    )

    models_df = pd.DataFrame(model_rows)[MODEL_ROW_COLS]

    # OLS orthogonality check across all OLS fits
    orth_vals = models_df["max_orth_err"].to_numpy(dtype=float)
    orth_fin = orth_vals[np.isfinite(orth_vals)]
    max_orth_all = float(np.max(orth_fin)) if len(orth_fin) > 0 else np.nan
    add_check(
        "ols_normal_eq_orthogonality",
        f"max|X^T r|={max_orth_all:.2e}",
        np.isfinite(max_orth_all) and max_orth_all < 1e-7,
    )

    # Evaluate explicit artifact verdict (Test 2)
    def _row(mid: str, subset: str = "all") -> pd.Series:
        m = (models_df["model_id"] == mid) & (models_df["subset"] == subset)
        return models_df[m].iloc[0]

    retained_btw = [
        m["key"]
        for m in DURATION_METRICS
        if bool(_row(f"t2_{m['key']}_btw_ctrl_hm_hs")["r_ci_excl_0"])
    ]
    retained_wtn = [
        m["key"]
        for m in DURATION_METRICS
        if bool(_row(f"t2_{m['key']}_wtn_ctrl_hs")["r_ci_excl_0"])
    ]
    if not retained_btw and not retained_wtn:
        artifact_verdict = (
            "NO duration metric retains a speed effect beyond mean hand speed "
            "(all between | H,M,HS and within | HS 95% CIs include 0)."
        )
    else:
        btw_txt = ",".join(retained_btw) if retained_btw else "NONE (no effect beyond hand speed)"
        wtn_txt = ",".join(retained_wtn) if retained_wtn else "NONE (no effect beyond hand speed)"
        artifact_verdict = f"btw|H,M,HS retained={btw_txt}; wtn|HS retained={wtn_txt}"
    add_check("artifact_hand_speed_verdict", artifact_verdict, True)

    # ---------------- 7. Save 3 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        HEIGHT_COL,
        MASS_COL,
        LAYBACK_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
        "mer_time_official",
        "mer_time_ja",
        "max_sh_er_ja",
        "BR_time",
        "n_frames_fp_br_ja",
        "n_frames_fp_br_lm",
        "fp_br_s",
        "fp_mer_s",
        "mer_br_s",
        FP_BR_MS_COL,
        FP_MER_MS_COL,
        MER_BR_MS_COL,
        MER_SHARE_COL,
        ARC_COL,
        MEAN_HAND_SPEED_COL,
        "t_scale_s",
        FP_BR_BS_COL,
        FP_MER_BS_COL,
        MER_BR_BS_COL,
    ]
    checks_df = pd.DataFrame(checks)
    df[per_pitch_cols].to_csv(
        OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig"
    )
    models_df.to_csv(
        OUT_DIR / "fp_br_duration_speed_models.csv", index=False, encoding="utf-8-sig"
    )
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {int((checks_df['status'] == 'PASS').sum())}/{len(checks_df)} PASS "
        f"(failed={failed}) | N={len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"MER_ER r(all/R/L)={r_er_all:.5f}/{r_er_r:.5f}/{r_er_l:.5f} max|d|={er_max_diff:.3f}deg | "
        f"MER_t vs off max|d|={mt_max_ms:.2f}ms (exact={n_mt_exact}/{len(sub_mt)}) | "
        f"LH_mirror={max_lh_mirror_err:.1e}m"
    )

    m_tot, i_tot = _med_iqr(df[FP_BR_MS_COL])
    m_fm, i_fm = _med_iqr(df[FP_MER_MS_COL])
    m_mb, i_mb = _med_iqr(df[MER_BR_MS_COL])
    m_sh, i_sh = _med_iqr(df[MER_SHARE_COL])
    m_arc, i_arc = _med_iqr(df[ARC_COL])
    m_hs, i_hs = _med_iqr(df[MEAN_HAND_SPEED_COL])
    print(
        f"Desc med[IQR]: FP->BR={m_tot:.1f}[{i_tot:.1f}]ms | FP->MER={m_fm:.1f}[{i_fm:.1f}]ms | "
        f"MER->BR={m_mb:.1f}[{i_mb:.1f}]ms | MER_share={100*m_sh:.1f}%[{100*i_sh:.1f}%] | "
        f"ARC={m_arc:.3f}[{i_arc:.3f}]m | hand_spd={m_hs:.2f}[{i_hs:.2f}]m/s"
    )

    for m in DURATION_METRICS:
        key = m["key"]
        bc = _row(f"t1_{key}_btw_ctrl_hm")
        bu = _row(f"t1_{key}_btw_unadj")
        wt = _row(f"t1_{key}_wtn")
        f1 = "*" if bc["r_ci_excl_0"] else " "
        f2 = "*" if bu["r_ci_excl_0"] else " "
        f3 = "*" if wt["r_ci_excl_0"] else " "
        print(
            f"T1 {key:9s} | btw|HM{f1} pr={bc['r']:+.3f}[{bc['r_ci_lo']:+.3f},{bc['r_ci_hi']:+.3f}] | "
            f"btw{f2} r={bu['r']:+.3f}[{bu['r_ci_lo']:+.3f},{bu['r_ci_hi']:+.3f}] | "
            f"wtn{f3} r={wt['r']:+.3f}[{wt['r_ci_lo']:+.3f},{wt['r_ci_hi']:+.3f}] b={wt['slope']:+.3f}"
        )

    for key in ("fp_mer", "mer_br"):
        jb = _row(f"t1_joint_{key}_btw_ctrl_other_hm")
        jw = _row(f"t1_joint_{key}_wtn_ctrl_other")
        f1 = "*" if jb["r_ci_excl_0"] else " "
        f2 = "*" if jw["r_ci_excl_0"] else " "
        print(
            f"T1 joint {key:6s}| btw|oth+HM{f1} pr={jb['r']:+.3f}[{jb['r_ci_lo']:+.3f},{jb['r_ci_hi']:+.3f}] | "
            f"wtn|oth{f2} pr={jw['r']:+.3f}[{jw['r_ci_lo']:+.3f},{jw['r_ci_hi']:+.3f}]"
        )

    for m in DURATION_METRICS:
        key = m["key"]
        bc = _row(f"t2_{key}_btw_ctrl_hm_hs")
        wt = _row(f"t2_{key}_wtn_ctrl_hs")
        f1 = "*" if bc["r_ci_excl_0"] else " "
        f2 = "*" if wt["r_ci_excl_0"] else " "
        print(
            f"T2 {key:9s} | btw|HM+HS{f1} pr={bc['r']:+.3f}[{bc['r_ci_lo']:+.3f},{bc['r_ci_hi']:+.3f}] | "
            f"wtn|HS{f2} pr={wt['r']:+.3f}[{wt['r_ci_lo']:+.3f},{wt['r_ci_hi']:+.3f}]"
        )

    hs_b = _row("t2_ctx_hs_speed_btw_ctrl_hm")
    hs_w = _row("t2_ctx_hs_speed_wtn")
    print(
        f"T2 HandSpd   | btw|HM r={hs_b['r']:+.3f}[{hs_b['r_ci_lo']:+.3f},{hs_b['r_ci_hi']:+.3f}] | "
        f"wtn r={hs_w['r']:+.3f}[{hs_w['r_ci_lo']:+.3f},{hs_w['r_ci_hi']:+.3f}] | Verdict: {artifact_verdict}"
    )

    for m in BODY_SCALED_METRICS:
        key = m["key"]
        bc = _row(f"t3_{key}_btw_ctrl_hm")
        bu = _row(f"t3_{key}_btw_unadj")
        bh = _row(f"t3_{key}_btw_ctrl_hm_hs")
        f1 = "*" if bc["r_ci_excl_0"] else " "
        f2 = "*" if bu["r_ci_excl_0"] else " "
        f3 = "*" if bh["r_ci_excl_0"] else " "
        print(
            f"T3 {key:9s} | btw|HM{f1} pr={bc['r']:+.3f}[{bc['r_ci_lo']:+.3f},{bc['r_ci_hi']:+.3f}] | "
            f"btw{f2} r={bu['r']:+.3f}[{bu['r_ci_lo']:+.3f},{bu['r_ci_hi']:+.3f}] | "
            f"btw|HM+HS{f3} pr={bh['r']:+.3f}[{bh['r_ci_lo']:+.3f},{bh['r_ci_hi']:+.3f}]"
        )

    for key, label in (
        ("prestated_strongest_sub_btw_hm", f"Pre-stated btw|HM {strongest_sub_col}"),
        ("prestated_fp_br_wtn", "Pre-stated wtn    fp_br_ms"),
    ):
        h1, h2 = split_summary[key]
        print(
            f"T4 SplitHalf(seed={SPLIT_SEED}) {label:32s}: "
            f"H1(n={int(h1['n_pitchers'])})={h1['r']:+.3f}[{h1['r_ci_lo']:+.3f},{h1['r_ci_hi']:+.3f}] | "
            f"H2(n={int(h2['n_pitchers'])})={h2['r']:+.3f}[{h2['r_ci_lo']:+.3f},{h2['r_ci_hi']:+.3f}] | "
            f"pass={bool(h1['both_halves_excl_0_same_sign'])}"
        )

    print(
        f"Outputs saved to: {OUT_DIR} "
        f"(3 CSVs: per_pitch.csv, fp_br_duration_speed_models.csv, checks.csv)"
    )


if __name__ == "__main__":
    main()
