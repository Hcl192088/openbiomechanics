"""Test new pre-stated within-pitcher mediators of pre-peak glove-shoulder thorax power -> pitch speed.

Open question #1 (`結論/理論整理.md` 目前還不懂的):
  Thorax-end glove-shoulder mean power before the `torso_velo_z` peak
  (`fp_poi_time` -> torso peak, W/kg) is the only within-pitcher speed predictor
  retained in the joint model, while its downstream mechanical pathway remains
  unclear.

Exact glove-power definition reused from `analyze_pitching_batch_t.py`
(backing `結論/細節/手套肩作用於胸廓的功.md`):
  - Source signals: `data/full_sig/energy_flow.csv` (`thorax_dist_glove_seg_pwr`,
    plus `glove_upper_arm_prox_seg_pwr` & `glove_shoulder_energy_generated` for
    segment balance RMSE check), `data/full_sig/joint_velos.csv` (`torso_velo_z`),
    `data/metadata.csv` (`session_mass_kg`), `data/poi/poi_metrics.csv`.
  - Event window: `FP = fp_poi_time` (never `fp_10_time` / `fp_100_time`),
    `BR = BR_time`; `peak = argmax_t(torso_velo_z)` over `[fp_poi_time, BR_time]`
    using `window()` linear endpoint interpolation; require `fp < peak < br` and
    finite power across `[fp, br]`.
  - Per-pitch metric:
      `glove_pre_Jkg = trapezoid(thorax_dist_glove_seg_pwr, t in [fp, peak]) / session_mass_kg`
      `glove_pre_Wkg = glove_pre_Jkg / (peak - fp)`  (W/kg).
  - Verified pitch-by-pitch against `pitching_batch_t_outputs/glove_pitches.csv`
    (`pre_Wkg`) and checked to reproduce within-pitcher `r(glove_pre_Wkg,
    pitch_speed_mph) ~= +0.21`.

New pre-stated mediators (all per pitch, within pitcher = pitcher-centred):
  (a) `layback_lab_deg`      : Lab forearm layback at MER
      (`mer_geometry_outputs/per_pitch_mer_geometry.csv`).
  (b) `torso_rotation_mer`   : Torso angle Z (`torso_angle_z`) at `MER_time`
      (`mer_geometry_outputs/per_pitch_mer_geometry.csv`, cross-validated vs POI).
  (c) `fp_to_mer_duration_ms`: `1000 * (MER_time - fp_poi_time)` (ms).
  (d) `mer_wrist_vx_m_s`     : MER wrist center +x velocity toward home plate
      (`mer_br_wrist_speed_outputs/per_pitch_mer_br_wrist_speed.csv`).
  (e) `br_wrist_speed3d_m_s` : BR wrist center 3D speed magnitude
      (`mer_br_wrist_speed_outputs/per_pitch_mer_br_wrist_speed.csv`).

Within-pitcher mediation & split-half statistics:
  - Pitcher-cluster bootstrap: `N_BOOT = 2000`, `BOOT_SEED = 0`.
  - For each mediator M (with X = `glove_pre_Wkg`, Y = `pitch_speed_mph`):
      * within `r(X, M)` and partial `r(M, Y | X)` (with cluster bootstrap 95% CIs)
      * total within slope `b_total = S_xy / S_xx`, direct slope `b_direct` from
        `Y ~ X + M`, indirect slope `b_total - b_direct = a * b_{m|x}`, and
        `% attenuation = 100 * (b_total - b_direct) / b_total` with cluster
        bootstrap 95% CI.
  - Split-half (`sorted(sessions)` shuffled with `np.random.default_rng(27)`)
    for the top mediator (ranked by `attenuation_pct`; if largest `|attenuation_pct|`
    differs, both are reported with explicit `selection_reason`).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/glove_power_new_paths_outputs/
    1. checks.csv
    2. mediation_within_full.csv
    3. split_half_top_mediator.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_layback_sources import (
    GEOM_PER_PITCH_PATH,
    LAB_LAYBACK_COL,
    MATCH_R_THRESHOLD,
)
from analyze_mer_br_wrist_speed import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    OUT_DIR as WRIST_SPEED_OUT_DIR,
    PEAK_MATCH_R_THRESHOLD,
    SPEED_COL,
    match_stats,
    require_cols,
    safe_within_pitcher_partial_r,
    safe_within_pitcher_r,
)
from analyze_pitching_batch_t import (
    GLOVE,
    GLOVE_NET,
    OUT as BATCH_T_OUT_DIR,
    UPPER,
    signed,
    window,
)
from analyze_separation_closing_sources import boot_ci

OUT_DIR = HERE / "glove_power_new_paths_outputs"
WRIST_PER_PITCH_PATH = WRIST_SPEED_OUT_DIR / "per_pitch_mer_br_wrist_speed.csv"
PRIOR_GLOVE_PITCHES_PATH = BATCH_T_OUT_DIR / "glove_pitches.csv"

GLOVE_COL = "glove_pre_Wkg"
SPLIT_SEED = 27
EVENT_ALIGN_TOL_S = 1.5e-4
BASE_WITHIN_R_EXPECTED = 0.210745
BASE_WITHIN_R_TOL = 0.005

MEDIATOR_SPECS: list[dict[str, str]] = [
    dict(
        mediator_id="a",
        key=LAB_LAYBACK_COL,
        source="mer_geometry_outputs/per_pitch_mer_geometry.csv:layback_lab_deg",
        label=(
            "Lab-Referenced Forearm Layback at MER "
            "(External/Backward Layback (+), 90 deg = Lab Up, 180 deg = Lab Horizontal Toward -X, deg)"
        ),
        units="deg",
    ),
    dict(
        mediator_id="b",
        key="torso_rotation_mer",
        source="mer_geometry_outputs/per_pitch_mer_geometry.csv:torso_rotation_mer (torso_angle_z@MER_time)",
        label="Torso Angle Z at MER (Axial Rotation Towards (+)/Away (-) from Home Plate, deg)",
        units="deg",
    ),
    dict(
        mediator_id="c",
        key="fp_to_mer_duration_ms",
        source="1000*(MER_time - fp_poi_time)",
        label="FP-to-MER Duration (MER After FP (+)/Before (-), ms)",
        units="ms",
    ),
    dict(
        mediator_id="d",
        key="mer_wrist_vx_m_s",
        source="mer_br_wrist_speed_outputs/per_pitch_mer_br_wrist_speed.csv:mer_wrist_vx_m_s",
        label="Wrist Center Velocity X at MER (Central Diff, Toward Home (+)/Away (-), m/s)",
        units="m/s",
    ),
    dict(
        mediator_id="e",
        key="br_wrist_speed3d_m_s",
        source="mer_br_wrist_speed_outputs/per_pitch_mer_br_wrist_speed.csv:br_wrist_speed3d_m_s",
        label="Wrist Center 3D Speed at BR (Central Diff Magnitude, m/s)",
        units="m/s",
    ),
]

METRIC_LABELS: dict[str, str] = {
    GLOVE_COL: (
        "Pre-Peak Thorax-End Glove-Shoulder Mean Power "
        "(thorax_dist_glove_seg_pwr, FP=fp_poi_time to Torso Peak, Power Into Thorax (+), W/kg)"
    ),
    SPEED_COL: "Pitch Speed (mph)",
    **{spec["key"]: spec["label"] for spec in MEDIATOR_SPECS},
}


def _mediation_stats_from_gram(S: np.ndarray) -> dict[str, float]:
    """Compute within-pitcher mediation correlations, slopes, and % attenuation from a 3x3 Gram matrix [X, M, Y]."""
    out = dict(
        r_x_y=np.nan,
        r_x_m=np.nan,
        r_m_y=np.nan,
        r_m_y_given_x=np.nan,
        r_x_y_given_m=np.nan,
        b_total=np.nan,
        b_direct=np.nan,
        indirect_slope=np.nan,
        attenuation_pct=np.nan,
        a_slope=np.nan,
        b_m_given_x=np.nan,
    )
    if not np.all(np.isfinite(S)):
        return out

    sxx = float(S[0, 0])
    smm = float(S[1, 1])
    syy = float(S[2, 2])
    sxm = float(S[0, 1])
    sxy = float(S[0, 2])
    smy = float(S[1, 2])

    if sxx <= 0.0 or smm <= 0.0 or syy <= 0.0:
        return out

    r_x_y = sxy / np.sqrt(sxx * syy)
    r_x_m = sxm / np.sqrt(sxx * smm)
    r_m_y = smy / np.sqrt(smm * syy)
    b_total = sxy / sxx
    a_slope = sxm / sxx

    out["r_x_y"] = float(r_x_y)
    out["r_x_m"] = float(r_x_m)
    out["r_m_y"] = float(r_m_y)
    out["b_total"] = float(b_total)
    out["a_slope"] = float(a_slope)

    det = sxx * smm - sxm * sxm
    if det <= 1e-12 * sxx * smm:
        return out

    b_direct = (smm * sxy - sxm * smy) / det
    b_m_given_x = (sxx * smy - sxm * sxy) / det
    indirect_slope = b_total - b_direct
    attenuation_pct = (
        100.0 * indirect_slope / b_total if abs(b_total) > 1e-12 else np.nan
    )

    smm_x = smm - (sxm * sxm) / sxx
    syy_x = syy - (sxy * sxy) / sxx
    smy_x = smy - (sxm * sxy) / sxx
    r_m_y_given_x = (
        smy_x / np.sqrt(smm_x * syy_x) if (smm_x > 0.0 and syy_x > 0.0) else np.nan
    )

    sxx_m = sxx - (sxm * sxm) / smm
    syy_m = syy - (smy * smy) / smm
    sxy_m = sxy - (sxm * smy) / smm
    r_x_y_given_m = (
        sxy_m / np.sqrt(sxx_m * syy_m) if (sxx_m > 0.0 and syy_m > 0.0) else np.nan
    )

    out["b_direct"] = float(b_direct)
    out["b_m_given_x"] = float(b_m_given_x)
    out["indirect_slope"] = float(indirect_slope)
    out["attenuation_pct"] = float(attenuation_pct) if np.isfinite(attenuation_pct) else np.nan
    out["r_m_y_given_x"] = float(r_m_y_given_x) if np.isfinite(r_m_y_given_x) else np.nan
    out["r_x_y_given_m"] = float(r_x_y_given_m) if np.isfinite(r_x_y_given_m) else np.nan
    return out


def within_pitcher_mediation_ci(
    df: pd.DataFrame, xcol: str, mcol: str, ycol: str
) -> dict[str, object]:
    """Compute within-pitcher mediation metrics and pitcher-cluster bootstrap 95% CIs (2000, seed 0)."""
    d = df.dropna(subset=[xcol, mcol, ycol, "session"]).copy()
    n_pitches = int(len(d))
    n_pitchers = int(d["session"].nunique()) if not d.empty else 0

    if n_pitches < 5 or n_pitchers < 4:
        return dict(
            n_pitches=n_pitches,
            n_pitchers=n_pitchers,
            n_pitchers_ge2=0,
            r_x_y=np.nan,
            r_x_y_ci_lo=np.nan,
            r_x_y_ci_hi=np.nan,
            r_x_m=np.nan,
            r_x_m_ci_lo=np.nan,
            r_x_m_ci_hi=np.nan,
            r_m_y=np.nan,
            r_m_y_ci_lo=np.nan,
            r_m_y_ci_hi=np.nan,
            r_m_y_given_x=np.nan,
            r_m_y_given_x_ci_lo=np.nan,
            r_m_y_given_x_ci_hi=np.nan,
            r_x_y_given_m=np.nan,
            r_x_y_given_m_ci_lo=np.nan,
            r_x_y_given_m_ci_hi=np.nan,
            b_total_mph_per_Wkg=np.nan,
            b_total_ci_lo=np.nan,
            b_total_ci_hi=np.nan,
            b_direct_mph_per_Wkg=np.nan,
            b_direct_ci_lo=np.nan,
            b_direct_ci_hi=np.nan,
            indirect_slope_mph_per_Wkg=np.nan,
            indirect_slope_ci_lo=np.nan,
            indirect_slope_ci_hi=np.nan,
            attenuation_pct=np.nan,
            attenuation_pct_ci_lo=np.nan,
            attenuation_pct_ci_hi=np.nan,
            a_slope_m_per_Wkg=np.nan,
            a_slope_ci_lo=np.nan,
            a_slope_ci_hi=np.nan,
            b_m_given_x_mph_per_m=np.nan,
            b_m_given_x_ci_lo=np.nan,
            b_m_given_x_ci_hi=np.nan,
            mediation_identity_err=np.nan,
            helper_r_max_err=np.nan,
        )

    # Reuse validated within-pitcher correlation / partial-correlation helpers
    r_xy_h, lo_xy, hi_xy, n_ge2_xy, _ = safe_within_pitcher_r(d, xcol, ycol)
    r_xm_h, lo_xm, hi_xm, n_ge2_xm, _ = safe_within_pitcher_r(d, xcol, mcol)
    r_my_h, lo_my, hi_my, _, _ = safe_within_pitcher_r(d, mcol, ycol)
    r_my_x_h, lo_my_x, hi_my_x, n_ge2_pr = safe_within_pitcher_partial_r(
        d, mcol, ycol, xcol
    )
    r_xy_m_h, lo_xy_m, hi_xy_m, _ = safe_within_pitcher_partial_r(d, xcol, ycol, mcol)

    # Build exact per-pitcher centred 3x3 Gram matrices [X, M, Y] sorted by session
    d["_xc"] = d[xcol] - d.groupby("session")[xcol].transform("mean")
    d["_mc"] = d[mcol] - d.groupby("session")[mcol].transform("mean")
    d["_yc"] = d[ycol] - d.groupby("session")[ycol].transform("mean")

    grams: list[np.ndarray] = []
    n_ge2 = 0
    for _, g in d.groupby("session", sort=True):
        v = g[["_xc", "_mc", "_yc"]].to_numpy(dtype=float)
        if len(g) >= 2:
            n_ge2 += 1
        grams.append(v.T @ v)
    grams_a = np.asarray(grams, dtype=float)
    n_clusters = len(grams_a)

    pt = _mediation_stats_from_gram(grams_a.sum(axis=0))
    id_err = (
        abs(pt["indirect_slope"] - pt["a_slope"] * pt["b_m_given_x"])
        if np.isfinite(pt["indirect_slope"])
        and np.isfinite(pt["a_slope"])
        and np.isfinite(pt["b_m_given_x"])
        else np.nan
    )
    helper_errs = [
        abs(pt["r_x_y"] - r_xy_h),
        abs(pt["r_x_m"] - r_xm_h),
        abs(pt["r_m_y"] - r_my_h),
        abs(pt["r_m_y_given_x"] - r_my_x_h),
        abs(pt["r_x_y_given_m"] - r_xy_m_h),
    ]
    helper_r_max_err = (
        float(np.max(helper_errs)) if np.all(np.isfinite(helper_errs)) else np.nan
    )

    def _boot_gram_metric(key: str) -> tuple[float, float]:
        if n_clusters < 4 or n_ge2 < 3:
            return (np.nan, np.nan)
        return boot_ci(
            lambda idx: _mediation_stats_from_gram(grams_a[idx].sum(axis=0))[key],
            n_clusters,
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )

    lo_bt, hi_bt = _boot_gram_metric("b_total")
    lo_bd, hi_bd = _boot_gram_metric("b_direct")
    lo_ind, hi_ind = _boot_gram_metric("indirect_slope")
    lo_att, hi_att = _boot_gram_metric("attenuation_pct")
    lo_a, hi_a = _boot_gram_metric("a_slope")
    lo_bmx, hi_bmx = _boot_gram_metric("b_m_given_x")

    return dict(
        n_pitches=n_pitches,
        n_pitchers=n_pitchers,
        n_pitchers_ge2=int(min(n_ge2, n_ge2_xy, n_ge2_xm, n_ge2_pr)),
        r_x_y=float(r_xy_h),
        r_x_y_ci_lo=float(lo_xy),
        r_x_y_ci_hi=float(hi_xy),
        r_x_m=float(r_xm_h),
        r_x_m_ci_lo=float(lo_xm),
        r_x_m_ci_hi=float(hi_xm),
        r_m_y=float(r_my_h),
        r_m_y_ci_lo=float(lo_my),
        r_m_y_ci_hi=float(hi_my),
        r_m_y_given_x=float(r_my_x_h),
        r_m_y_given_x_ci_lo=float(lo_my_x),
        r_m_y_given_x_ci_hi=float(hi_my_x),
        r_x_y_given_m=float(r_xy_m_h),
        r_x_y_given_m_ci_lo=float(lo_xy_m),
        r_x_y_given_m_ci_hi=float(hi_xy_m),
        b_total_mph_per_Wkg=float(pt["b_total"]),
        b_total_ci_lo=float(lo_bt),
        b_total_ci_hi=float(hi_bt),
        b_direct_mph_per_Wkg=float(pt["b_direct"]),
        b_direct_ci_lo=float(lo_bd),
        b_direct_ci_hi=float(hi_bd),
        indirect_slope_mph_per_Wkg=float(pt["indirect_slope"]),
        indirect_slope_ci_lo=float(lo_ind),
        indirect_slope_ci_hi=float(hi_ind),
        attenuation_pct=float(pt["attenuation_pct"]),
        attenuation_pct_ci_lo=float(lo_att),
        attenuation_pct_ci_hi=float(hi_att),
        a_slope_m_per_Wkg=float(pt["a_slope"]),
        a_slope_ci_lo=float(lo_a),
        a_slope_ci_hi=float(hi_a),
        b_m_given_x_mph_per_m=float(pt["b_m_given_x"]),
        b_m_given_x_ci_lo=float(lo_bmx),
        b_m_given_x_ci_hi=float(hi_bmx),
        mediation_identity_err=float(id_err) if np.isfinite(id_err) else np.nan,
        helper_r_max_err=helper_r_max_err,
    )


def _both_ci_excl_zero(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    if not all(np.isfinite([lo1, hi1, lo2, hi2])):
        return False
    return bool((lo1 > 0.0 and lo2 > 0.0) or (hi1 < 0.0 and hi2 < 0.0))


def _same_sign_all(v_full: float, v1: float, v2: float) -> bool:
    if not all(np.isfinite([v_full, v1, v2])):
        return False
    if v_full == 0.0 or v1 == 0.0 or v2 == 0.0:
        return False
    return bool(np.sign(v_full) == np.sign(v1) == np.sign(v2))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(
            OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig"
        )
        print(msg)
        raise SystemExit(msg)

    add_bool_check(
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 27,
    )

    for label, path in [
        ("mer_geometry_per_pitch_exists", GEOM_PER_PITCH_PATH),
        ("mer_br_wrist_speed_per_pitch_exists", WRIST_PER_PITCH_PATH),
    ]:
        exists = path.exists()
        add_bool_check(label, str(path), exists)
        if not exists:
            stop_with_checks(f"STOP: missing prerequisite file: {path}")

    # ---------------- 1. Load POI metrics & body mass ----------------
    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
        "max_torso_rotational_velo",
        "torso_rotation_mer",
    ]
    poi = pd.read_csv(
        DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols
    )
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)
    poi["session"] = poi["session"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    poi_sess_ok = bool((poi["session"] == poi["session_pitch"].str.split("_").str[0]).all())
    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    hand_ok = bool(
        poi["p_throws"].isin(["R", "L"]).all()
        and (poi.groupby("session")["p_throws"].nunique(dropna=True) == 1).all()
    )
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)
    add_bool_check("poi_session_matches_prefix", poi_sess_ok, poi_sess_ok)
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)
    add_bool_check("p_throws_valid_and_unique_per_session", hand_ok, hand_ok)
    if not (poi_dup == 0 and poi_sess_ok and fp_range_ok and hand_ok):
        stop_with_checks("STOP: POI integrity check failed.")

    meta_cols = ["session_pitch", "session_mass_kg"]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    mass_map = meta.set_index("session_pitch")["session_mass_kg"]
    poi_pids = set(poi["session_pitch"])
    mass_ok = bool(
        meta_dup == 0
        and poi_pids.issubset(set(mass_map.index))
        and np.all(np.isfinite(mass_map.loc[poi["session_pitch"]].to_numpy(dtype=float)))
        and np.all(mass_map.loc[poi["session_pitch"]].to_numpy(dtype=float) > 0.0)
    )
    add_bool_check("metadata_mass_complete_and_positive", mass_ok, mass_ok)
    if not mass_ok:
        stop_with_checks("STOP: metadata session_mass_kg check failed.")

    # ---------------- 2. Recompute pre-peak glove-shoulder power exactly (batch_t) ----------------
    ef_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        GLOVE,
        UPPER,
        GLOVE_NET,
    ]
    ef = pd.read_csv(
        DATA_DIR / "full_sig" / "energy_flow.csv", usecols=lambda c: c in ef_cols
    )
    require_cols(ef, ef_cols, "energy_flow.csv")
    ef["session_pitch"] = ef["session_pitch"].astype(str)
    ef_dup = int(ef.duplicated(["session_pitch", "time"]).sum())
    ef = ef.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ef_grp = {k: g for k, g in ef.groupby("session_pitch", sort=False)}
    add_bool_check(
        "energy_flow_unique_and_matches_poi",
        f"dup={ef_dup}, n={len(ef_grp)}/{len(poi_pids)}",
        ef_dup == 0 and set(ef_grp.keys()) == poi_pids,
    )

    vel_cols = ["session_pitch", "time", "torso_velo_z"]
    vel = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_velos.csv", usecols=lambda c: c in vel_cols
    )
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel["session_pitch"] = vel["session_pitch"].astype(str)
    vel_dup = int(vel.duplicated(["session_pitch", "time"]).sum())
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}
    add_bool_check(
        "joint_velos_unique_and_matches_poi",
        f"dup={vel_dup}, n={len(vel_grp)}/{len(poi_pids)}",
        vel_dup == 0 and set(vel_grp.keys()) == poi_pids,
    )
    if not (
        ef_dup == 0
        and set(ef_grp.keys()) == poi_pids
        and vel_dup == 0
        and set(vel_grp.keys()) == poi_pids
    ):
        stop_with_checks("STOP: energy_flow or joint_velos pitch/time integrity check failed.")

    glove_rows: list[dict[str, object]] = []
    excluded_rows: list[dict[str, str]] = []
    ef_fp_mismatch = 0
    ef_order_bad = 0

    for row in poi.itertuples(index=False):
        sp = str(row.session_pitch)
        g_ef = ef_grp[sp]
        g_vel = vel_grp[sp]

        fp = float(g_ef["fp_poi_time"].iloc[0])
        mer = float(g_ef["MER_time"].iloc[0])
        br = float(g_ef["BR_time"].iloc[0])
        if abs(fp - float(row.fp_poi_time)) >= EVENT_ALIGN_TOL_S:
            ef_fp_mismatch += 1
        if not (np.isfinite(fp) and np.isfinite(mer) and np.isfinite(br) and fp < mer < br):
            ef_order_bad += 1
            excluded_rows.append(dict(session_pitch=sp, reason="invalid FP/MER/BR order"))
            continue

        mass = float(mass_map.loc[sp])
        try:
            _, full_p = window(g_ef, fp, br, [GLOVE, UPPER, GLOVE_NET])
        except ValueError as err:
            excluded_rows.append(dict(session_pitch=sp, reason=str(err)))
            continue

        balance_rmse_w = float(
            np.sqrt(np.mean((full_p[:, 0] + full_p[:, 1] - full_p[:, 2]) ** 2))
        )
        vt, vv = window(g_vel, fp, br, ["torso_velo_z"])
        peak_idx = int(vv[:, 0].argmax())
        peak_t = float(vt[peak_idx])
        torso_peak_dps = float(vv[peak_idx, 0])

        if not (fp < peak_t < br):
            excluded_rows.append(
                dict(session_pitch=sp, reason="thorax peak at FP/BR boundary")
            )
            continue

        pre_t, pre_p = window(g_ef, fp, peak_t, [GLOVE])
        pre_jkg = float(signed(pre_t, pre_p[:, 0]) / mass)
        pre_wkg = float(pre_jkg / (peak_t - fp))

        glove_rows.append(
            dict(
                session_pitch=sp,
                ef_fp_poi_time=fp,
                ef_MER_time=mer,
                ef_BR_time=br,
                session_mass_kg=mass,
                glove_pre_Jkg=pre_jkg,
                glove_pre_Wkg=pre_wkg,
                fp_to_torso_peak_ms=float(1000.0 * (peak_t - fp)),
                torso_peak_dps=torso_peak_dps,
                glove_balance_rmse_W=balance_rmse_w,
            )
        )

    add_bool_check("energy_flow_fp_matches_poi", ef_fp_mismatch == 0, ef_fp_mismatch == 0)
    add_bool_check("energy_flow_event_order_fp_lt_mer_lt_br", ef_order_bad == 0, ef_order_bad == 0)
    add_check(
        "glove_power_exclusions",
        f"excluded={len(excluded_rows)}, kept={len(glove_rows)}/{len(poi)}",
        "INFO",
    )

    glove_df = pd.DataFrame(glove_rows)
    df = poi.merge(glove_df, on="session_pitch", how="inner", validate="one_to_one")

    max_bal_rmse = float(df["glove_balance_rmse_W"].max())
    med_bal_rmse = float(df["glove_balance_rmse_W"].median())
    bal_ok = bool(np.isfinite(max_bal_rmse) and max_bal_rmse < 0.01)
    add_bool_check(
        "glove_segment_power_balance_rmse_W",
        f"med={med_bal_rmse:.6f} W, max={max_bal_rmse:.6f} W (<0.01 W)",
        bal_ok,
    )

    r_tp, mad_tp, n_tp = match_stats(df["torso_peak_dps"], df["max_torso_rotational_velo"])
    r_tp_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "torso_peak_dps"],
        df.loc[df["p_throws"] == "R", "max_torso_rotational_velo"],
    )
    r_tp_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "torso_peak_dps"],
        df.loc[df["p_throws"] == "L", "max_torso_rotational_velo"],
    )
    tp_ok = bool(
        np.isfinite(r_tp)
        and r_tp > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_tp_r)
        and r_tp_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_tp_l)
        and r_tp_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "validate_torso_velo_z_peak_vs_poi",
        f"r={r_tp:.6f} (R={r_tp_r:.6f}, L={r_tp_l:.6f}), med|d|={mad_tp:.3f} deg/s (n={n_tp})",
        tp_ok,
    )

    prior_max_diff_wkg = np.nan
    prior_repro_ok = True
    if PRIOR_GLOVE_PITCHES_PATH.exists():
        prior = pd.read_csv(
            PRIOR_GLOVE_PITCHES_PATH,
            usecols=["session_pitch", "pre_Wkg", "pre_Jkg", "peak_ms"],
            dtype={"session_pitch": str},
        )
        same_ids = set(prior["session_pitch"]).issubset(set(df["session_pitch"]))  # batch_t kept 403 (force-plate pitches); here 411
        merged_prior = df[["session_pitch", GLOVE_COL, "glove_pre_Jkg", "fp_to_torso_peak_ms"]].merge(
            prior, on="session_pitch", how="inner", validate="one_to_one"
        )
        prior_max_diff_wkg = (
            float(np.max(np.abs(merged_prior[GLOVE_COL] - merged_prior["pre_Wkg"])))
            if len(merged_prior) > 0
            else np.nan
        )
        prior_max_diff_jkg = (
            float(np.max(np.abs(merged_prior["glove_pre_Jkg"] - merged_prior["pre_Jkg"])))
            if len(merged_prior) > 0
            else np.nan
        )
        prior_repro_ok = bool(
            same_ids
            and np.isfinite(prior_max_diff_wkg)
            and prior_max_diff_wkg < 1e-12
            and np.isfinite(prior_max_diff_jkg)
            and prior_max_diff_jkg < 1e-12
        )
        add_bool_check(
            "reproduce_batch_t_glove_pitches_exact",
            f"same_ids={same_ids} (n={len(df)}), max|dWkg|={prior_max_diff_wkg:.2e}, max|dJkg|={prior_max_diff_jkg:.2e}",
            prior_repro_ok,
        )
    else:
        add_check("reproduce_batch_t_glove_pitches_exact", "prior CSV not present", "INFO")

    if not (ef_fp_mismatch == 0 and ef_order_bad == 0 and bal_ok and tp_ok and prior_repro_ok):
        stop_with_checks("STOP: glove-power reconstruction or validation failed.")

    # ---------------- 3. Merge MER geometry & wrist speed mediators ----------------
    geom_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "MER_time",
        "BR_time",
        LAB_LAYBACK_COL,
        "torso_rotation_mer",
    ]
    geom = pd.read_csv(GEOM_PER_PITCH_PATH, usecols=lambda c: c in geom_cols)
    require_cols(geom, geom_cols, str(GEOM_PER_PITCH_PATH.name))
    geom["session_pitch"] = geom["session_pitch"].astype(str)
    geom["session"] = geom["session"].astype(str)
    geom = geom.rename(
        columns={
            "session": "geom_session",
            "p_throws": "geom_p_throws",
            SPEED_COL: "geom_speed",
            "fp_poi_time": "geom_fp_poi_time",
            "MER_time": "geom_MER_time",
            "BR_time": "geom_BR_time",
            "torso_rotation_mer": "geom_torso_rotation_mer",
        }
    )

    wrist_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "mer_wrist_vx_m_s",
        "br_wrist_speed3d_m_s",
    ]
    wrist = pd.read_csv(WRIST_PER_PITCH_PATH, usecols=lambda c: c in wrist_cols)
    require_cols(wrist, wrist_cols, str(WRIST_PER_PITCH_PATH.name))
    wrist["session_pitch"] = wrist["session_pitch"].astype(str)
    wrist["session"] = wrist["session"].astype(str)
    wrist = wrist.rename(
        columns={
            "session": "wrist_session",
            "p_throws": "wrist_p_throws",
            SPEED_COL: "wrist_speed",
            "fp_poi_time": "wrist_fp_poi_time",
            "MER_time": "wrist_MER_time",
            "BR_time": "wrist_BR_time",
        }
    )

    df = df.merge(geom, on="session_pitch", how="left", validate="one_to_one")
    df = df.merge(wrist, on="session_pitch", how="left", validate="one_to_one")

    geom_align_ok = bool(
        (df["session"] == df["geom_session"]).all()
        and (df["p_throws"] == df["geom_p_throws"]).all()
        and np.allclose(df[SPEED_COL], df["geom_speed"], rtol=1e-9, atol=1e-9)
        and np.allclose(df["ef_fp_poi_time"], df["geom_fp_poi_time"], atol=EVENT_ALIGN_TOL_S)
        and np.allclose(df["ef_MER_time"], df["geom_MER_time"], atol=EVENT_ALIGN_TOL_S)
        and np.allclose(df["ef_BR_time"], df["geom_BR_time"], atol=EVENT_ALIGN_TOL_S)
    )
    wrist_align_ok = bool(
        (df["session"] == df["wrist_session"]).all()
        and (df["p_throws"] == df["wrist_p_throws"]).all()
        and np.allclose(df[SPEED_COL], df["wrist_speed"], rtol=1e-9, atol=1e-9)
        and np.allclose(df["ef_fp_poi_time"], df["wrist_fp_poi_time"], atol=EVENT_ALIGN_TOL_S)
        and np.allclose(df["ef_MER_time"], df["wrist_MER_time"], atol=EVENT_ALIGN_TOL_S)
        and np.allclose(df["ef_BR_time"], df["wrist_BR_time"], atol=EVENT_ALIGN_TOL_S)
    )
    add_bool_check("geom_table_alignment", geom_align_ok, geom_align_ok)
    add_bool_check("wrist_speed_table_alignment", wrist_align_ok, wrist_align_ok)

    # Cross-validate torso_angle_z@MER_time against POI torso_rotation_mer
    r_tr, mad_tr, n_tr = match_stats(df["geom_torso_rotation_mer"], df["torso_rotation_mer"])
    r_tr_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "geom_torso_rotation_mer"],
        df.loc[df["p_throws"] == "R", "torso_rotation_mer"],
    )
    r_tr_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "geom_torso_rotation_mer"],
        df.loc[df["p_throws"] == "L", "torso_rotation_mer"],
    )
    tr_ok = bool(
        np.isfinite(r_tr)
        and r_tr > MATCH_R_THRESHOLD
        and np.isfinite(r_tr_r)
        and r_tr_r > MATCH_R_THRESHOLD
        and np.isfinite(r_tr_l)
        and r_tr_l > MATCH_R_THRESHOLD
    )
    add_bool_check(
        "validate_torso_rotation_mer_vs_poi",
        f"r={r_tr:.6f} (R={r_tr_r:.6f}, L={r_tr_l:.6f}), med|d|={mad_tr:.4f} deg (n={n_tr})",
        tr_ok,
    )

    # Use validated full-signal torso_angle_z@MER_time from per_pitch_mer_geometry.csv
    df["torso_rotation_mer"] = df["geom_torso_rotation_mer"]
    df["fp_to_mer_duration_ms"] = 1000.0 * (df["geom_MER_time"] - df["geom_fp_poi_time"])

    med_keys = [spec["key"] for spec in MEDIATOR_SPECS]
    missing_counts = {c: int(df[c].isna().sum()) for c in [GLOVE_COL, SPEED_COL, *med_keys]}
    all_complete = all(v == 0 for v in missing_counts.values())
    add_bool_check("all_analysis_columns_complete", missing_counts, all_complete)

    if not (geom_align_ok and wrist_align_ok and tr_ok and all_complete):
        stop_with_checks("STOP: mediator table alignment, angle validation, or completeness failed.")

    # ---------------- 4. Verify baseline within-pitcher r(glove_pre_Wkg, speed) ~= +0.21 ----------------
    r_base, lo_base, hi_base, n_ge2_base, _ = safe_within_pitcher_r(df, GLOVE_COL, SPEED_COL)
    base_ok = bool(
        np.isfinite(r_base)
        and abs(r_base - BASE_WITHIN_R_EXPECTED) < BASE_WITHIN_R_TOL
        and np.isfinite(lo_base)
        and lo_base > 0.0
    )
    add_bool_check(
        "reproduce_within_r_glove_pre_Wkg_speed",
        f"r={r_base:+.4f} [{lo_base:+.4f}, {hi_base:+.4f}] (expected ~ +{BASE_WITHIN_R_EXPECTED:.4f}, n_ge2={n_ge2_base})",
        base_ok,
    )
    if not base_ok:
        stop_with_checks("STOP: baseline within-pitcher r(glove_pre_Wkg, pitch_speed_mph) did not reproduce ~ +0.21.")

    # ---------------- 5. Full-sample within-pitcher mediation across 5 pre-stated mediators ----------------
    med_rows: list[dict[str, object]] = []
    for spec in MEDIATOR_SPECS:
        mkey = spec["key"]
        res = within_pitcher_mediation_ci(df, GLOVE_COL, mkey, SPEED_COL)
        med_rows.append(
            dict(
                mediator_id=spec["mediator_id"],
                mediator_key=mkey,
                mediator_label=spec["label"],
                units=spec["units"],
                source=spec["source"],
                **res,
            )
        )

    med_df = pd.DataFrame(med_rows)
    med_df["rank_attenuation_pct"] = (
        med_df["attenuation_pct"].rank(ascending=False, method="min").astype(int)
    )
    med_df["rank_abs_attenuation_pct"] = (
        med_df["attenuation_pct"].abs().rank(ascending=False, method="min").astype(int)
    )

    max_id_err = float(med_df["mediation_identity_err"].max())
    max_helper_err = float(med_df["helper_r_max_err"].max())
    add_bool_check(
        "mediation_algebraic_identity_ab_eq_total_minus_direct",
        f"max_err={max_id_err:.2e}",
        np.isfinite(max_id_err) and max_id_err < 1e-12,
    )
    add_bool_check(
        "gram_vs_helper_within_r_agreement",
        f"max_err={max_helper_err:.2e}",
        np.isfinite(max_helper_err) and max_helper_err < 1e-12,
    )

    # ---------------- 6. Split-half (sorted sessions, default_rng(27)) for top mediator ----------------
    sessions = np.array(sorted(df["session"].astype(str).unique()))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    h1_sessions = sessions[:half_n]
    h2_sessions = sessions[half_n:]
    df_h1 = df[df["session"].isin(h1_sessions)].copy()
    df_h2 = df[df["session"].isin(h2_sessions)].copy()

    add_bool_check(
        "split_half_sizes_seed27",
        f"H1={len(h1_sessions)}s/{len(df_h1)}p, H2={len(h2_sessions)}s/{len(df_h2)}p",
        len(h1_sessions) == half_n and len(h2_sessions) == len(sessions) - half_n,
    )

    idx_top_att = int(med_df["attenuation_pct"].idxmax())
    idx_top_abs = int(med_df["attenuation_pct"].abs().idxmax())
    top_att_key = str(med_df.at[idx_top_att, "mediator_key"])
    top_abs_key = str(med_df.at[idx_top_abs, "mediator_key"])

    if top_att_key == top_abs_key:
        selected_for_split = [(top_att_key, "top_attenuation_pct_and_abs")]
    else:
        selected_for_split = [
            (top_att_key, "top_positive_attenuation_pct"),
            (top_abs_key, "top_abs_attenuation_pct_companion"),
        ]

    spec_by_key = {spec["key"]: spec for spec in MEDIATOR_SPECS}
    split_rows: list[dict[str, object]] = []
    split_summary_lines: list[str] = []

    for mkey, reason in selected_for_split:
        spec = spec_by_key[mkey]
        res_full = within_pitcher_mediation_ci(df, GLOVE_COL, mkey, SPEED_COL)
        res_h1 = within_pitcher_mediation_ci(df_h1, GLOVE_COL, mkey, SPEED_COL)
        res_h2 = within_pitcher_mediation_ci(df_h2, GLOVE_COL, mkey, SPEED_COL)

        flags = dict(
            same_sign_r_x_m=_same_sign_all(res_full["r_x_m"], res_h1["r_x_m"], res_h2["r_x_m"]),
            same_sign_r_m_y_given_x=_same_sign_all(
                res_full["r_m_y_given_x"], res_h1["r_m_y_given_x"], res_h2["r_m_y_given_x"]
            ),
            same_sign_attenuation=_same_sign_all(
                res_full["attenuation_pct"], res_h1["attenuation_pct"], res_h2["attenuation_pct"]
            ),
            both_halves_ci_excl_zero_r_x_m=_both_ci_excl_zero(
                res_h1["r_x_m_ci_lo"],
                res_h1["r_x_m_ci_hi"],
                res_h2["r_x_m_ci_lo"],
                res_h2["r_x_m_ci_hi"],
            ),
            both_halves_ci_excl_zero_r_m_y_given_x=_both_ci_excl_zero(
                res_h1["r_m_y_given_x_ci_lo"],
                res_h1["r_m_y_given_x_ci_hi"],
                res_h2["r_m_y_given_x_ci_lo"],
                res_h2["r_m_y_given_x_ci_hi"],
            ),
            both_halves_ci_excl_zero_attenuation=_both_ci_excl_zero(
                res_h1["attenuation_pct_ci_lo"],
                res_h1["attenuation_pct_ci_hi"],
                res_h2["attenuation_pct_ci_lo"],
                res_h2["attenuation_pct_ci_hi"],
            ),
            both_halves_ci_excl_zero_indirect=_both_ci_excl_zero(
                res_h1["indirect_slope_ci_lo"],
                res_h1["indirect_slope_ci_hi"],
                res_h2["indirect_slope_ci_lo"],
                res_h2["indirect_slope_ci_hi"],
            ),
        )

        for split_name, res_s in [("full", res_full), ("half_1", res_h1), ("half_2", res_h2)]:
            split_rows.append(
                dict(
                    selection_reason=reason,
                    mediator_id=spec["mediator_id"],
                    mediator_key=mkey,
                    mediator_label=spec["label"],
                    split_seed=SPLIT_SEED,
                    split=split_name,
                    **res_s,
                    **flags,
                )
            )

        split_summary_lines.append(
            f"Split-half (seed={SPLIT_SEED}, H1={len(h1_sessions)}s/{len(df_h1)}p, "
            f"H2={len(h2_sessions)}s/{len(df_h2)}p) ({spec['mediator_id']}) {mkey} [{reason}]:"
        )
        split_summary_lines.append(
            f"  H1: r(G,M)={res_h1['r_x_m']:+.3f} [{res_h1['r_x_m_ci_lo']:+.3f},{res_h1['r_x_m_ci_hi']:+.3f}] | "
            f"r(M,V|G)={res_h1['r_m_y_given_x']:+.3f} [{res_h1['r_m_y_given_x_ci_lo']:+.3f},{res_h1['r_m_y_given_x_ci_hi']:+.3f}] | "
            f"atten={res_h1['attenuation_pct']:+.1f}% [{res_h1['attenuation_pct_ci_lo']:+.1f},{res_h1['attenuation_pct_ci_hi']:+.1f}] | "
            f"r(G,V)={res_h1['r_x_y']:+.3f}"
        )
        split_summary_lines.append(
            f"  H2: r(G,M)={res_h2['r_x_m']:+.3f} [{res_h2['r_x_m_ci_lo']:+.3f},{res_h2['r_x_m_ci_hi']:+.3f}] | "
            f"r(M,V|G)={res_h2['r_m_y_given_x']:+.3f} [{res_h2['r_m_y_given_x_ci_lo']:+.3f},{res_h2['r_m_y_given_x_ci_hi']:+.3f}] | "
            f"atten={res_h2['attenuation_pct']:+.1f}% [{res_h2['attenuation_pct_ci_lo']:+.1f},{res_h2['attenuation_pct_ci_hi']:+.1f}] | "
            f"r(G,V)={res_h2['r_x_y']:+.3f} | "
            f"sameSign(atten)={flags['same_sign_attenuation']} bothCI0(atten/ind)="
            f"{flags['both_halves_ci_excl_zero_attenuation']}/{flags['both_halves_ci_excl_zero_indirect']}"
        )

    # ---------------- 7. Save 3 CSVs ----------------
    checks_df = pd.DataFrame(checks)
    split_df = pd.DataFrame(split_rows)

    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
    med_df.to_csv(OUT_DIR / "mediation_within_full.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_top_mediator.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    n_pitchers = int(df["session"].nunique())
    n_r = int(df.loc[df["p_throws"] == "R", "session"].nunique())
    n_l = int(df.loc[df["p_throws"] == "L", "session"].nunique())
    b_tot = float(med_df["b_total_mph_per_Wkg"].iloc[0])
    b_tot_lo = float(med_df["b_total_ci_lo"].iloc[0])
    b_tot_hi = float(med_df["b_total_ci_hi"].iloc[0])

    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL (failed={failed}) | "
        f"Sample: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L), "
        f"excluded={len(excluded_rows)} | batch_t max|dWkg|={prior_max_diff_wkg:.2e}"
    )
    print(
        f"Baseline within (G=glove_pre_Wkg, V=pitch_speed_mph): "
        f"r(G,V)={r_base:+.4f} [{lo_base:+.4f},{hi_base:+.4f}] | "
        f"b_total={b_tot:+.4f} [{b_tot_lo:+.4f},{b_tot_hi:+.4f}] mph/(W/kg)"
    )
    for row in med_df.itertuples(index=False):
        print(
            f"  ({row.mediator_id}) {row.mediator_key:23s} | "
            f"r(G,M)={row.r_x_m:+.3f} [{row.r_x_m_ci_lo:+.3f},{row.r_x_m_ci_hi:+.3f}] | "
            f"r(M,V|G)={row.r_m_y_given_x:+.3f} [{row.r_m_y_given_x_ci_lo:+.3f},{row.r_m_y_given_x_ci_hi:+.3f}] | "
            f"atten={row.attenuation_pct:+.1f}% [{row.attenuation_pct_ci_lo:+.1f},{row.attenuation_pct_ci_hi:+.1f}]"
        )
    for line in split_summary_lines:
        print(line)
    print(f"Outputs (3 CSVs): {OUT_DIR}")


if __name__ == "__main__":
    main()
