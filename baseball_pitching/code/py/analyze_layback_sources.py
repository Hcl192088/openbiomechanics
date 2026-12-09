"""Screen kinematic, timing, lab-geometry, and anthropometric correlates of lab forearm layback at MER.

Context (`結論/細節/最大外旋的幾何拆解.md`):
  Decomposing POI `max_shoulder_external_rotation` (MER) shows that lab-referenced
  forearm layback at MER (`layback_lab_deg`, independent of thorax forward tilt)
  is what tracks pitch speed within pitcher (+0.08 mph/deg) and lower elbow varus
  moment between pitchers. This script screens what correlates with larger
  `layback_lab_deg` between pitchers (pitcher means) and within pitcher
  (pitcher-centred), excluding torso forward tilt (already known, geometric).

Data & conventions (per AGENTS.md & README.md):
  - Per-pitch `layback_lab_deg` and MER-frame joint angles are read from
    `mer_geometry_outputs/per_pitch_mer_geometry.csv` (from `analyze_mer_geometry.py`),
    and cross-validated against `data/poi/poi_metrics.csv`.
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`);
    `session` = prefix of `session_pitch` before '_'.
  - `torso_velo_z` at `MER_time` (scalar) and peak `torso_velo_z` time in
    `[fp_poi_time, BR_time]` are extracted from `data/full_sig/joint_velos.csv`
    and validated vs POI `max_torso_rotational_velo` (`r >= 0.99` overall, R, L).
  - Humerus elevation in lab at MER (`humerus_elevation_lab_mer_deg`) is computed
    from `data/full_sig/landmarks.csv` at `MER_time` as the elevation angle of
    `shoulder_jc -> elbow_jc` above lab horizontal (`atan2(dz, hypot(dx, dy))`),
    with left-hander landmarks mirrored via `M = diag(1, -1, 1)` exactly as in
    `analyze_mer_geometry.py`, and cross-checked via `cos(elev) == u_lab_proj_norm`.
  - Height and mass are read from `data/metadata.csv`.
  - Bootstrap CI = 2000 pitcher / pitcher-cluster resamples (`seed = 0`);
    split-half = sorted sessions shuffled with `np.random.default_rng(22)`.

Pre-stated candidates (12 total; torso forward tilt excluded as known/geometric):
  1.  `shoulder_abduction_mer`            : `shoulder_angle_y` at `MER_time` (deg)
  2.  `shoulder_horizontal_abduction_mer` : `shoulder_angle_x` at `MER_time` (deg)
  3.  `elbow_flexion_mer`                 : `elbow_angle_x` at `MER_time` (deg)
  4.  `torso_lateral_tilt_mer`            : `torso_angle_y` at `MER_time` (deg)
  5.  `torso_rotation_mer`                : `torso_angle_z` at `MER_time` (deg)
  6.  `max_torso_rotational_velo`         : POI `max_torso_rotational_velo` (deg/s)
  7.  `torso_velo_z_mer`                  : `torso_velo_z` at `MER_time` (scalar, deg/s)
  8.  `torso_peak_to_mer_lag_ms`          : `1000 * (MER_time - t_torso_peak)` (ms)
  9.  `fp_to_mer_duration_ms`             : `1000 * (MER_time - fp_poi_time)` (ms)
  10. `humerus_elevation_lab_mer_deg`     : humerus elevation above lab horizontal at MER (deg)
  11. `session_height_m`                  : `metadata.csv` `session_height_m` (m)
  12. `session_mass_kg`                   : `metadata.csv` `session_mass_kg` (kg)

Analyses:
  1. Between pitchers (pitcher means): Pearson r with `layback_lab_deg`, pitcher
     bootstrap 95% CI (2000 resamples, seed 0), raw p-value, and Benjamini-Hochberg
     FDR q-value across the 12 pre-stated candidates. Within pitcher (pitcher-centred):
     Pearson r with pitcher-cluster bootstrap 95% CI (2000 resamples, seed 0).
  2. Split-half (`sorted(sessions)`, `np.random.default_rng(22)`) for the top 3
     within-pitcher and top 3 between-pitcher candidates (ranked by `|r|` on full sample).
  3. Between-pitcher multivariable OLS and leave-one-pitcher-out (LOPO) CV R^2
     using all BH-significant (`q < 0.05`) between-pitcher candidates (plus nested
     selection LOPO CV R^2 diagnostic).

Outputs (4 CSVs) in:
  baseball_pitching/code/py/layback_sources_outputs/
    1. screen_layback_sources.csv
    2. split_half_top3.csv
    3. multivariable_between_model.csv
    4. checks.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_mer_geometry import (
    LAB_LAYBACK_COL,
    OUT_DIR as MER_GEOM_OUT_DIR,
    SNAP_MAX_TOL_MS,
    TORSO_TILT_COL,
    mirror_point_rh,
    unit_vec,
)
from analyze_mer_sources import (
    BH_ALPHA,
    BOOT_SEED,
    DATA_DIR,
    HEIGHT_COL,
    MASS_COL,
    MATCH_R_THRESHOLD,
    MER_COL,
    N_BOOT,
    PEAK_MATCH_R_THRESHOLD,
    SPEED_COL,
    between_pitcher_joint_ols_ci,
    bh_adjust,
    compute_vifs,
    lopo_cv_ols,
    match_stats,
    near,
    nested_lopo_cv_bh_ols,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)

OUT_DIR = HERE / "layback_sources_outputs"
GEOM_PER_PITCH_PATH = MER_GEOM_OUT_DIR / "per_pitch_mer_geometry.csv"
SPLIT_SEED = 22
TARGET_COL = LAB_LAYBACK_COL
TARGET_SIGN_CONVENTION = (
    "External/Backward Layback (+), 90 deg = Lab Up, 180 deg = Lab Horizontal Toward -X"
)

# Pre-stated 12 candidates (torso forward tilt explicitly excluded: already known, geometric)
CANDIDATE_SPECS: list[dict[str, str]] = [
    dict(
        key="shoulder_abduction_mer",
        source="per_pitch_mer_geometry.csv (joint_angles.csv:shoulder_angle_y@MER_time)",
        label="Shoulder Angle Y at MER (Abduction (+)/Adduction (-), deg)",
        sign_convention="Abduction (+)/Adduction (-)",
        readme_sign_note=(
            "Validated vs POI shoulder_abduction_fp (positive ~85-95 deg for R & L); "
            "README Kinematics table prints reversed 'Add (+)/Abduction (-)'"
        ),
        units="deg",
    ),
    dict(
        key="shoulder_horizontal_abduction_mer",
        source="per_pitch_mer_geometry.csv (joint_angles.csv:shoulder_angle_x@MER_time)",
        label="Shoulder Angle X at MER (Horizontal Abduction (+)/Adduction (-), deg)",
        sign_convention="Horizontal Abduction (+)/Adduction (-)",
        readme_sign_note="Matches README Kinematics table & POI shoulder_horizontal_abduction_fp",
        units="deg",
    ),
    dict(
        key="elbow_flexion_mer",
        source="per_pitch_mer_geometry.csv (joint_angles.csv:elbow_angle_x@MER_time)",
        label="Elbow Angle X at MER (Flexion (+)/Extension (-), deg)",
        sign_convention="Flexion (+)/Extension (-)",
        readme_sign_note="Matches README Kinematics table, POI elbow_flexion_fp & elbow_flexion_mer",
        units="deg",
    ),
    dict(
        key="torso_lateral_tilt_mer",
        source="per_pitch_mer_geometry.csv (joint_angles.csv:torso_angle_y@MER_time)",
        label="Torso Angle Y at MER (Glove-Side (+)/Throwing-Side (-) Lateral Flexion, deg)",
        sign_convention="Glove-Side (+)/Throwing-Side (-) Lateral Flexion",
        readme_sign_note="Matches README Kinematics table, POI torso_lateral_tilt_fp & _mer",
        units="deg",
    ),
    dict(
        key="torso_rotation_mer",
        source="per_pitch_mer_geometry.csv (joint_angles.csv:torso_angle_z@MER_time)",
        label="Torso Angle Z at MER (Axial Rotation Towards (+)/Away (-) from Home Plate, deg)",
        sign_convention="Axial Rotation Towards (+)/Away (-) from Home Plate",
        readme_sign_note="Matches README Kinematics table, POI torso_rotation_fp & _mer",
        units="deg",
    ),
    dict(
        key="max_torso_rotational_velo",
        source="poi_metrics.csv:max_torso_rotational_velo",
        label=(
            "Max Torso Rotational Velocity "
            "(Axial Rotation Towards (+)/Away (-) from Home Plate, deg/s)"
        ),
        sign_convention="Axial Rotation Towards (+)/Away (-) from Home Plate",
        readme_sign_note=(
            "Matches README Kinematics table (Torso C3 _Z) & "
            "max(torso_velo_z) in [fp_poi_time, BR_time]"
        ),
        units="deg/s",
    ),
    dict(
        key="torso_velo_z_mer",
        source="joint_velos.csv:torso_velo_z@MER_time",
        label=(
            "Torso Rotational Velocity Z at MER "
            "(Axial Rotation Towards (+)/Away (-) from Home Plate, deg/s)"
        ),
        sign_convention="Axial Rotation Towards (+)/Away (-) from Home Plate",
        readme_sign_note=(
            "Matches README Kinematics table (Torso C3 _Z); scalar sample of "
            "joint_velos.csv torso_velo_z at nearest frame to MER_time"
        ),
        units="deg/s",
    ),
    dict(
        key="torso_peak_to_mer_lag_ms",
        source="1000*(MER_time - argmax_t(torso_velo_z in [fp_poi_time, BR_time]))",
        label="Torso Peak-to-MER Lag (MER After Torso Peak (+)/Before (-), ms)",
        sign_convention="MER After Torso Peak (+)/Before (-)",
        readme_sign_note=(
            "Derived from MER_time minus time of validated torso_velo_z peak "
            "in [fp_poi_time, BR_time]"
        ),
        units="ms",
    ),
    dict(
        key="fp_to_mer_duration_ms",
        source="1000*(MER_time - fp_poi_time)",
        label="FP-to-MER Duration (MER After FP (+)/Before (-), ms)",
        sign_convention="MER After FP (+)/Before (-)",
        readme_sign_note="Derived strictly from MER_time minus fp_poi_time (never fp_10/fp_100)",
        units="ms",
    ),
    dict(
        key="humerus_elevation_lab_mer_deg",
        source="landmarks.csv:atan2(dz,hypot(dx,dy))(elbow_jc-shoulder_jc)@MER_time (M-mirrored)",
        label=(
            "Humerus Elevation in Lab at MER "
            "(Above Lab Horizontal (+)/Below (-), deg)"
        ),
        sign_convention="Above Lab Horizontal (+)/Below Lab Horizontal (-)",
        readme_sign_note=(
            "README GCS (+x home, +z up); elbow_jc - shoulder_jc mirrored via "
            "M=diag(1,-1,1) for LHP as in analyze_mer_geometry.py"
        ),
        units="deg",
    ),
    dict(
        key=HEIGHT_COL,
        source=f"metadata.csv:{HEIGHT_COL}",
        label="Pitcher Height (Standing Height (+), m)",
        sign_convention="Standing Height (+)",
        readme_sign_note="Metadata pitcher-constant anthropometry (between-pitcher only)",
        units="m",
    ),
    dict(
        key=MASS_COL,
        source=f"metadata.csv:{MASS_COL}",
        label="Pitcher Mass (Body Mass (+), kg)",
        sign_convention="Body Mass (+)",
        readme_sign_note="Metadata pitcher-constant anthropometry (between-pitcher only)",
        units="kg",
    ),
]

POI_MER_CROSSVAL_COLS: list[str] = [
    "elbow_flexion_mer",
    "torso_lateral_tilt_mer",
    "torso_rotation_mer",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        print(msg)
        raise SystemExit(msg)

    candidate_keys = [spec["key"] for spec in CANDIDATE_SPECS]
    spec_by_key = {spec["key"]: spec for spec in CANDIDATE_SPECS}

    add_bool_check(
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 22,
    )
    add_bool_check(
        "torso_forward_tilt_excluded_and_12_candidates",
        f"n_candidates={len(candidate_keys)}, torso_tilt_excluded={TORSO_TILT_COL not in candidate_keys}",
        len(candidate_keys) == 12 and (TORSO_TILT_COL not in candidate_keys),
    )

    # ---------------- 1. Load per_pitch_mer_geometry.csv ----------------
    if not GEOM_PER_PITCH_PATH.exists():
        add_bool_check("geom_per_pitch_exists", str(GEOM_PER_PITCH_PATH), False)
        stop_with_checks(
            f"STOP: missing prerequisite file {GEOM_PER_PITCH_PATH}. "
            "Run analyze_mer_geometry.py first."
        )

    geom_cols = [
        "session_pitch",
        "session",
        "p_throws",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "lm_mer_snap_ms",
        SPEED_COL,
        MER_COL,
        TARGET_COL,
        "shoulder_abduction_mer",
        "shoulder_horizontal_abduction_mer",
        "elbow_flexion_mer",
        "torso_lateral_tilt_mer",
        "torso_rotation_mer",
        "u_lab_proj_norm",
    ]
    geom = pd.read_csv(GEOM_PER_PITCH_PATH, usecols=lambda c: c in geom_cols)
    require_cols(geom, geom_cols, str(GEOM_PER_PITCH_PATH.name))
    geom["session_pitch"] = geom["session_pitch"].astype(str)
    geom["session"] = geom["session"].astype(str)

    geom_dup = int(geom["session_pitch"].duplicated().sum())
    add_bool_check("geom_session_pitch_unique", geom_dup == 0, geom_dup == 0)
    geom_sess_ok = bool((geom["session"] == geom["session_pitch"].str.split("_").str[0]).all())
    add_bool_check("geom_session_matches_prefix", geom_sess_ok, geom_sess_ok)

    hand_unique = bool((geom.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_unique_per_session", hand_unique, hand_unique)

    lay_med_r = float(geom.loc[geom["p_throws"] == "R", TARGET_COL].median())
    lay_med_l = float(geom.loc[geom["p_throws"] == "L", TARGET_COL].median())
    lay_finite_n = int(geom[TARGET_COL].notna().sum())
    lay_ok = bool(
        lay_finite_n == len(geom)
        and np.isfinite(lay_med_r)
        and np.isfinite(lay_med_l)
        and lay_med_r > 90.0
        and lay_med_l > 90.0
    )
    add_bool_check(
        "layback_lab_complete_and_positive_R_L",
        f"n={lay_finite_n}/{len(geom)}, med R={lay_med_r:.2f}, L={lay_med_l:.2f} deg",
        lay_ok,
    )

    sh_y_med_r = float(geom.loc[geom["p_throws"] == "R", "shoulder_abduction_mer"].median())
    sh_y_med_l = float(geom.loc[geom["p_throws"] == "L", "shoulder_abduction_mer"].median())
    sh_y_pos_ok = bool(
        np.isfinite(sh_y_med_r)
        and np.isfinite(sh_y_med_l)
        and sh_y_med_r > 45.0
        and sh_y_med_l > 45.0
    )
    add_bool_check(
        "shoulder_abduction_mer_positive_R_L_vs_readme_note",
        f"MER med R={sh_y_med_r:.2f}, L={sh_y_med_l:.2f} deg (Abduction (+); README table reversed)",
        sh_y_pos_ok,
    )

    max_geom_snap = float(geom["lm_mer_snap_ms"].dropna().max()) if geom["lm_mer_snap_ms"].notna().any() else np.nan
    add_bool_check(
        "geom_lm_mer_snap_max_ms",
        f"{max_geom_snap:.4f}",
        np.isfinite(max_geom_snap) and max_geom_snap < SNAP_MAX_TOL_MS,
    )

    geom["fp_to_mer_duration_ms"] = 1000.0 * (geom["MER_time"] - geom["fp_poi_time"])
    n_mer_outside = int(
        (
            (geom["MER_time"] < geom["fp_poi_time"] - 1e-4)
            | (geom["MER_time"] > geom["BR_time"] + 1e-4)
        )
        .fillna(False)
        .sum()
    )
    add_bool_check("mer_time_within_fp_br_window", f"outside={n_mer_outside}", n_mer_outside == 0)

    if not (geom_dup == 0 and geom_sess_ok and hand_unique and lay_ok and sh_y_pos_ok):
        stop_with_checks("STOP: per_pitch_mer_geometry.csv integrity or sign check failed.")

    # ---------------- 2. Load & cross-validate POI metrics & metadata ----------------
    poi_cols = list(
        dict.fromkeys(
            [
                "session_pitch",
                "session",
                "p_throws",
                SPEED_COL,
                MER_COL,
                "max_torso_rotational_velo",
                "fp_poi_time",
                "fp_poi_range_ms",
                "fp_poi_n",
            ]
            + POI_MER_CROSSVAL_COLS
        )
    )
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)
    poi["session"] = poi["session"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)
    poi_sess_ok = bool((poi["session"] == poi["session_pitch"].str.split("_").str[0]).all())
    add_bool_check("poi_session_matches_prefix", poi_sess_ok, poi_sess_ok)

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    poi_pids = set(poi["session_pitch"])
    same_pitch_set = set(geom["session_pitch"]) == poi_pids and len(geom) == len(poi)
    add_bool_check(
        "geom_matches_poi_pitch_set",
        f"geom={len(geom)}, poi={len(poi)}, equal={same_pitch_set}",
        same_pitch_set,
    )
    if not (poi_dup == 0 and poi_sess_ok and fp_range_ok and same_pitch_set):
        stop_with_checks("STOP: POI integrity or pitch-set alignment with MER geometry failed.")

    poi_ren = poi.rename(
        columns={
            "session": "poi_session",
            "p_throws": "poi_p_throws",
            SPEED_COL: "poi_speed",
            MER_COL: "poi_mer",
            "fp_poi_time": "poi_fp_poi_time",
            **{c: f"poi_val_{c}" for c in POI_MER_CROSSVAL_COLS},
        }
    )
    df = geom.merge(poi_ren, on="session_pitch", how="inner", validate="one_to_one")

    geom_poi_align = bool(
        (df["session"] == df["poi_session"]).all()
        and (df["p_throws"] == df["poi_p_throws"]).all()
        and np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["poi_speed"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
        and np.allclose(
            df[MER_COL].to_numpy(dtype=float),
            df["poi_mer"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
        and np.allclose(
            df["fp_poi_time"].to_numpy(dtype=float),
            df["poi_fp_poi_time"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
    )
    add_bool_check("geom_poi_columns_exact_match", geom_poi_align, geom_poi_align)
    df = df.drop(columns=["poi_session", "poi_p_throws", "poi_speed", "poi_mer", "poi_fp_poi_time"])

    mer_crossval_failed: list[str] = []
    for col in POI_MER_CROSSVAL_COLS:
        pcol = f"poi_val_{col}"
        ra, mada, na = match_stats(df[col], df[pcol])
        rr, _, _ = match_stats(
            df.loc[df["p_throws"] == "R", col], df.loc[df["p_throws"] == "R", pcol]
        )
        rl, _, _ = match_stats(
            df.loc[df["p_throws"] == "L", col], df.loc[df["p_throws"] == "L", pcol]
        )
        ok = bool(
            np.isfinite(ra)
            and ra > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(rr)
            and rr > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(rl)
            and rl > PEAK_MATCH_R_THRESHOLD
        )
        add_bool_check(
            f"geom_mer_angle_vs_poi_{col}",
            f"r={ra:.6f} (R={rr:.6f}, L={rl:.6f}), med|d|={mada:.4f} deg (n={na})",
            ok,
        )
        if not ok:
            mer_crossval_failed.append(col)

    if not geom_poi_align or mer_crossval_failed:
        stop_with_checks(
            f"STOP: geometry/POI cross-validation failed "
            f"(align={geom_poi_align}, failed_cols={mer_crossval_failed})."
        )

    meta_cols = ["session_pitch", "session", HEIGHT_COL, MASS_COL, SPEED_COL]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta["session"] = meta["session"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_bool_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_speed"})

    df = df.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    sess_match_meta = bool((df["session"] == df["meta_session"]).all())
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
        and (df[HEIGHT_COL] > 0.0).all()
        and (df[MASS_COL] > 0.0).all()
    )
    add_bool_check("meta_height_mass_complete_positive", hm_ok, hm_ok)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    add_bool_check("height_mass_constant_within_session", h_const and m_const, h_const and m_const)
    if not (meta_dup == 0 and sess_match_meta and speed_match_meta and hm_ok and h_const and m_const):
        stop_with_checks("STOP: metadata integrity or anthropometry check failed.")

    # ---------------- 3. Load joint_velos.csv -> torso_velo_z at MER & peak lag ----------------
    vel_cols = [
        "session_pitch",
        "time",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "torso_velo_z",
    ]
    vel = pd.read_csv(DATA_DIR / "full_sig" / "joint_velos.csv", usecols=lambda c: c in vel_cols)
    require_cols(vel, vel_cols, "joint_velos.csv")
    vel["session_pitch"] = vel["session_pitch"].astype(str)
    vel = vel.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    vel_grp = {k: g for k, g in vel.groupby("session_pitch", sort=False)}

    add_bool_check(
        "joint_velos_session_pitch_matches_poi",
        f"{len(vel_grp)} vs {len(poi_pids)}",
        set(vel_grp.keys()) == poi_pids,
    )
    if set(vel_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and joint_velos.csv.")

    vel_fp_mismatch = 0
    vel_mer_mismatch = 0
    vel_br_mismatch = 0
    vel_mer_snaps_ms: list[float] = []
    n_torso_hit_fp = 0
    n_torso_hit_br = 0
    n_torso_nan_win = 0
    vel_rows: list[dict[str, object]] = []

    for row in df[["session_pitch", "fp_poi_time", "MER_time", "BR_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_ref = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        mer_ref = float(row.MER_time) if pd.notna(row.MER_time) else np.nan
        br_ref = float(row.BR_time) if pd.notna(row.BR_time) else np.nan

        gv = vel_grp[sp]
        t_v = gv["time"].to_numpy(dtype=float)
        fp_vals = gv["fp_poi_time"].dropna().unique()
        mer_vals = gv["MER_time"].dropna().unique()
        br_vals = gv["BR_time"].dropna().unique()
        fp_v = float(fp_vals[0]) if len(fp_vals) > 0 else np.nan
        mer_v = float(mer_vals[0]) if len(mer_vals) > 0 else np.nan
        br_v = float(br_vals[0]) if len(br_vals) > 0 else np.nan

        if not (np.isfinite(fp_v) and np.isfinite(br_v)):
            stop_with_checks(f"STOP: NaN fp_poi_time or BR_time in joint_velos for {sp}")

        if np.isfinite(fp_ref) and abs(fp_ref - fp_v) > 1e-4:
            vel_fp_mismatch += 1
        if np.isfinite(mer_ref) and np.isfinite(mer_v) and abs(mer_ref - mer_v) > 1e-4:
            vel_mer_mismatch += 1
        if np.isfinite(br_ref) and abs(br_ref - br_v) > 1e-4:
            vel_br_mismatch += 1

        i_fp = near(t_v, fp_v)
        i_br = near(t_v, br_v)
        if i_br < i_fp:
            stop_with_checks(f"STOP: BR_time precedes fp_poi_time in joint_velos for {sp}")

        sig = gv["torso_velo_z"].to_numpy(dtype=float)
        win = sig[i_fp : i_br + 1]
        n_torso_nan_win += int(np.isnan(win).sum())

        if np.isfinite(win).any():
            j_pk = i_fp + int(np.nanargmax(win))
            t_pk = float(t_v[j_pk])
            v_pk = float(sig[j_pk])
            if j_pk == i_fp:
                n_torso_hit_fp += 1
            if j_pk == i_br:
                n_torso_hit_br += 1
            lag_ms = 1000.0 * (mer_v - t_pk) if np.isfinite(mer_v) else np.nan
        else:
            t_pk = np.nan
            v_pk = np.nan
            lag_ms = np.nan

        if np.isfinite(mer_v):
            i_mer = near(t_v, mer_v)
            snap_ms = abs(float(t_v[i_mer]) - mer_v) * 1000.0
            vel_mer_snaps_ms.append(snap_ms)
            tv_mer = float(sig[i_mer])
        else:
            snap_ms = np.nan
            tv_mer = np.nan

        vel_rows.append(
            dict(
                session_pitch=sp,
                t_torso_peak_s=t_pk,
                torso_peak_velo_sig=v_pk,
                torso_velo_z_mer=tv_mer,
                torso_peak_to_mer_lag_ms=lag_ms,
                vel_mer_snap_ms=snap_ms,
            )
        )

    df = df.merge(pd.DataFrame(vel_rows), on="session_pitch", how="left", validate="one_to_one")

    add_bool_check(
        "joint_velos_event_times_match_geom",
        f"fp_mis={vel_fp_mismatch}, mer_mis={vel_mer_mismatch}, br_mis={vel_br_mismatch}",
        vel_fp_mismatch == 0 and vel_mer_mismatch == 0 and vel_br_mismatch == 0,
    )
    max_vel_mer_snap = float(np.max(vel_mer_snaps_ms)) if vel_mer_snaps_ms else np.nan
    add_bool_check(
        "joint_velos_mer_snap_max_ms",
        f"{max_vel_mer_snap:.4f}",
        np.isfinite(max_vel_mer_snap) and max_vel_mer_snap < SNAP_MAX_TOL_MS,
    )

    r_tv_all, mad_tv_all, n_tv_all = match_stats(
        df["torso_peak_velo_sig"], df["max_torso_rotational_velo"]
    )
    r_tv_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "torso_peak_velo_sig"],
        df.loc[df["p_throws"] == "R", "max_torso_rotational_velo"],
    )
    r_tv_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "torso_peak_velo_sig"],
        df.loc[df["p_throws"] == "L", "max_torso_rotational_velo"],
    )
    tv_ok = bool(
        np.isfinite(r_tv_all)
        and r_tv_all >= MATCH_R_THRESHOLD
        and np.isfinite(r_tv_r)
        and r_tv_r >= MATCH_R_THRESHOLD
        and np.isfinite(r_tv_l)
        and r_tv_l >= MATCH_R_THRESHOLD
    )
    add_bool_check(
        "validate_torso_velo_z_peak_vs_poi",
        (
            f"r={r_tv_all:.6f} (R={r_tv_r:.6f}, L={r_tv_l:.6f}), "
            f"med|d|={mad_tv_all:.4f} deg/s (n={n_tv_all}); "
            f"hit_fp={n_torso_hit_fp}, hit_br={n_torso_hit_br}, nan_win={n_torso_nan_win}"
        ),
        tv_ok,
    )
    tv_mer_med_r = float(df.loc[df["p_throws"] == "R", "torso_velo_z_mer"].median())
    tv_mer_med_l = float(df.loc[df["p_throws"] == "L", "torso_velo_z_mer"].median())
    tv_mer_n = int(df["torso_velo_z_mer"].notna().sum())
    add_bool_check(
        "torso_velo_z_mer_complete_and_same_sign_R_L",
        f"n={tv_mer_n}/{len(df)}, med R={tv_mer_med_r:.1f}, L={tv_mer_med_l:.1f} deg/s",
        tv_mer_n == len(df)
        and np.isfinite(tv_mer_med_r)
        and np.isfinite(tv_mer_med_l)
        and np.sign(tv_mer_med_r) == np.sign(tv_mer_med_l),
    )
    if not tv_ok or vel_fp_mismatch > 0 or vel_mer_mismatch > 0 or vel_br_mismatch > 0:
        stop_with_checks(
            f"STOP: joint_velos validation failed "
            f"(tv_ok={tv_ok}, r={r_tv_all:.6f}, R={r_tv_r:.6f}, L={r_tv_l:.6f})."
        )

    # ---------------- 4. Load landmarks.csv -> humerus elevation in lab at MER ----------------
    lm_pts = ["shoulder_jc", "elbow_jc", "glove_shoulder_jc"]
    lm_coord_cols = [f"{p}_{ax}" for p in lm_pts for ax in "xyz"]
    lm_cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"] + lm_coord_cols
    lm = pd.read_csv(DATA_DIR / "full_sig" / "landmarks.csv", usecols=lambda c: c in lm_cols)
    require_cols(lm, lm_cols, "landmarks.csv")
    lm["session_pitch"] = lm["session_pitch"].astype(str)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}

    add_bool_check(
        "landmarks_session_pitch_matches_poi",
        f"{len(lm_grp)} vs {len(poi_pids)}",
        set(lm_grp.keys()) == poi_pids,
    )
    if set(lm_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and landmarks.csv.")

    lm_fp_mismatch = 0
    lm_mer_mismatch = 0
    lm_br_mismatch = 0
    lm_mer_snaps_ms: list[float] = []
    raw_hand_br_mismatch = 0
    mirrored_hand_br_mismatch = 0
    n_h_y_nonneg = 0
    min_h_len_m = np.inf
    lm_rows: list[dict[str, object]] = []

    for row in df[
        ["session_pitch", "p_throws", "fp_poi_time", "MER_time", "BR_time"]
    ].itertuples(index=False):
        sp = row.session_pitch
        throws = str(row.p_throws)
        fp_ref = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        mer_ref = float(row.MER_time) if pd.notna(row.MER_time) else np.nan
        br_ref = float(row.BR_time) if pd.notna(row.BR_time) else np.nan

        g = lm_grp[sp]
        t_lm = g["time"].to_numpy(dtype=float)
        fp_lm = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_lm = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_lm = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if np.isfinite(fp_ref) and np.isfinite(fp_lm) and abs(fp_ref - fp_lm) > 1e-4:
            lm_fp_mismatch += 1
        if np.isfinite(mer_ref) and np.isfinite(mer_lm) and abs(mer_ref - mer_lm) > 1e-4:
            lm_mer_mismatch += 1
        if np.isfinite(br_ref) and np.isfinite(br_lm) and abs(br_ref - br_lm) > 1e-4:
            lm_br_mismatch += 1

        # Handedness mirroring validation at BR_time (same rule as analyze_mer_geometry.py)
        if np.isfinite(br_lm):
            i_br = near(t_lm, br_lm)
            sh_raw_br = np.array(
                [
                    float(g["shoulder_jc_x"].iloc[i_br]),
                    float(g["shoulder_jc_y"].iloc[i_br]),
                    float(g["shoulder_jc_z"].iloc[i_br]),
                ],
                dtype=float,
            )
            gsh_raw_br = np.array(
                [
                    float(g["glove_shoulder_jc_x"].iloc[i_br]),
                    float(g["glove_shoulder_jc_y"].iloc[i_br]),
                    float(g["glove_shoulder_jc_z"].iloc[i_br]),
                ],
                dtype=float,
            )
            dy_raw = float(sh_raw_br[1] - gsh_raw_br[1])
            expected_raw_sign = -1.0 if throws == "R" else 1.0
            if not np.isfinite(dy_raw) or np.sign(dy_raw) != expected_raw_sign:
                raw_hand_br_mismatch += 1
            sh_rh_br = mirror_point_rh(sh_raw_br, throws)
            gsh_rh_br = mirror_point_rh(gsh_raw_br, throws)
            if not (sh_rh_br[1] < gsh_rh_br[1]):
                mirrored_hand_br_mismatch += 1

        elev_deg = np.nan
        h_rh_y = np.nan
        h_len_m = np.nan
        snap_ms = np.nan

        if np.isfinite(mer_lm):
            i_mer = near(t_lm, mer_lm)
            snap_ms = abs(float(t_lm[i_mer]) - mer_lm) * 1000.0
            lm_mer_snaps_ms.append(snap_ms)

            sh_raw = np.array(
                [
                    float(g["shoulder_jc_x"].iloc[i_mer]),
                    float(g["shoulder_jc_y"].iloc[i_mer]),
                    float(g["shoulder_jc_z"].iloc[i_mer]),
                ],
                dtype=float,
            )
            el_raw = np.array(
                [
                    float(g["elbow_jc_x"].iloc[i_mer]),
                    float(g["elbow_jc_y"].iloc[i_mer]),
                    float(g["elbow_jc_z"].iloc[i_mer]),
                ],
                dtype=float,
            )
            sh_rh = mirror_point_rh(sh_raw, throws)
            el_rh = mirror_point_rh(el_raw, throws)

            h_hat, h_len_m = unit_vec(el_rh - sh_rh)
            if np.isfinite(h_len_m):
                min_h_len_m = min(min_h_len_m, h_len_m)
            if np.all(np.isfinite(h_hat)):
                h_rh_y = float(h_hat[1])
                if h_rh_y >= 0.0:
                    n_h_y_nonneg += 1
                elev_deg = float(np.degrees(np.arctan2(h_hat[2], np.hypot(h_hat[0], h_hat[1]))))

        lm_rows.append(
            dict(
                session_pitch=sp,
                humerus_elevation_lab_mer_deg=elev_deg,
                h_rh_y=h_rh_y,
                humerus_len_m=h_len_m,
                lm_elev_mer_snap_ms=snap_ms,
            )
        )

    df = df.merge(pd.DataFrame(lm_rows), on="session_pitch", how="left", validate="one_to_one")

    max_lm_mer_snap = float(np.max(lm_mer_snaps_ms)) if lm_mer_snaps_ms else np.nan
    add_bool_check(
        "landmarks_event_times_match_geom",
        f"fp_mis={lm_fp_mismatch}, mer_mis={lm_mer_mismatch}, br_mis={lm_br_mismatch}",
        lm_fp_mismatch == 0 and lm_mer_mismatch == 0 and lm_br_mismatch == 0,
    )
    add_bool_check(
        "landmarks_mer_snap_max_ms",
        f"{max_lm_mer_snap:.4f}",
        np.isfinite(max_lm_mer_snap) and max_lm_mer_snap < SNAP_MAX_TOL_MS,
    )
    add_bool_check(
        "raw_landmarks_handedness_unmirrored_at_BR",
        f"mismatches={raw_hand_br_mismatch}",
        raw_hand_br_mismatch == 0,
    )
    add_bool_check(
        "mirrored_M_diag_1_neg1_1_canonical_RH_at_BR",
        f"mismatches={mirrored_hand_br_mismatch}",
        mirrored_hand_br_mismatch == 0,
    )

    # Exact identity check vs analyze_mer_geometry.py: cos(humerus_elevation_lab) == u_lab_proj_norm
    id_df = df[["humerus_elevation_lab_mer_deg", "u_lab_proj_norm"]].dropna()
    cos_elev = np.cos(np.radians(id_df["humerus_elevation_lab_mer_deg"].to_numpy(dtype=float)))
    max_cos_err = (
        float(np.max(np.abs(cos_elev - id_df["u_lab_proj_norm"].to_numpy(dtype=float))))
        if len(id_df) > 0
        else np.nan
    )
    elev_id_ok = bool(
        len(id_df) == len(df) and np.isfinite(max_cos_err) and max_cos_err < 1e-9
    )
    add_bool_check(
        "humerus_elevation_cos_matches_geom_u_lab_proj_norm",
        f"n={len(id_df)}/{len(df)}, max|cos(elev)-u_lab_proj_norm|={max_cos_err:.3e}",
        elev_id_ok,
    )

    elev_med_r = float(df.loc[df["p_throws"] == "R", "humerus_elevation_lab_mer_deg"].median())
    elev_med_l = float(df.loc[df["p_throws"] == "L", "humerus_elevation_lab_mer_deg"].median())
    elev_min = float(df["humerus_elevation_lab_mer_deg"].min())
    elev_max = float(df["humerus_elevation_lab_mer_deg"].max())
    add_bool_check(
        "humerus_elevation_lab_mer_range_and_R_L",
        (
            f"med R={elev_med_r:+.2f}, L={elev_med_l:+.2f} deg; "
            f"range=[{elev_min:+.1f}, {elev_max:+.1f}] deg; "
            f"min_len={min_h_len_m:.3f} m; h_y>=0={n_h_y_nonneg}"
        ),
        np.isfinite(elev_med_r)
        and np.isfinite(elev_med_l)
        and np.isfinite(min_h_len_m)
        and min_h_len_m > 0.15
        and (-90.0 <= elev_min)
        and (elev_max <= 90.0),
    )

    if (
        lm_fp_mismatch > 0
        or lm_mer_mismatch > 0
        or lm_br_mismatch > 0
        or raw_hand_br_mismatch > 0
        or mirrored_hand_br_mismatch > 0
        or not elev_id_ok
    ):
        stop_with_checks(
            "STOP: landmarks mirroring or humerus-elevation identity validation failed."
        )

    # ---------------- 5. Pitcher means ----------------
    mean_cols = [TARGET_COL, SPEED_COL] + candidate_keys
    ath = df.groupby("session", sort=True)[mean_cols].mean()
    ath.index = ath.index.astype(str)
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = len(ath)
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())

    # ---------------- 6. Item 1: Between-pitcher (BH) & Within-pitcher screen ----------------
    screen_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    for subset_name, sub_ath, sub_df in subsets:
        for spec in CANDIDATE_SPECS:
            key = spec["key"]
            sa = sub_ath.dropna(subset=[key, TARGET_COL])
            r_b, lo_b, hi_b, p_b = safe_boot_r_ci(
                sa[key].to_numpy(dtype=float),
                sa[TARGET_COL].to_numpy(dtype=float),
            )
            screen_rows.append(
                dict(
                    level="between",
                    subset=subset_name,
                    target=TARGET_COL,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    readme_sign_note=spec["readme_sign_note"],
                    units=spec["units"],
                    n_pitchers=int(len(sa)),
                    n_pitches=int(sub_df.dropna(subset=[key, TARGET_COL]).shape[0]),
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=np.nan,
                    mean=float(sa[key].mean()) if len(sa) > 0 else np.nan,
                    sd=float(sa[key].std(ddof=1)) if len(sa) > 1 else np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=p_b,
                    bh_q=np.nan,
                    bh_sig=False,
                    rank_abs_r=np.nan,
                )
            )

            sp_cc = sub_df.dropna(subset=[key, TARGET_COL])
            r_w, lo_w, hi_w, n_ge2, n_var = safe_within_pitcher_r(sub_df, key, TARGET_COL)
            screen_rows.append(
                dict(
                    level="within",
                    subset=subset_name,
                    target=TARGET_COL,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    readme_sign_note=spec["readme_sign_note"],
                    units=spec["units"],
                    n_pitchers=int(sp_cc["session"].nunique()),
                    n_pitches=int(len(sp_cc)),
                    n_pitchers_ge2=int(n_ge2),
                    n_pitchers_varying_x=int(n_var),
                    mean=float(sp_cc[key].mean()) if len(sp_cc) > 0 else np.nan,
                    sd=float(sp_cc[key].std(ddof=1)) if len(sp_cc) > 1 else np.nan,
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                    bh_q=np.nan,
                    bh_sig=False,
                    rank_abs_r=np.nan,
                )
            )

    screen_df = pd.DataFrame(screen_rows)

    # Benjamini-Hochberg across the 12 pre-stated candidates (between, subset='all')
    btw_all_mask = (screen_df["level"] == "between") & (screen_df["subset"] == "all")
    btw_pvals = screen_df.loc[btw_all_mask, "p_value"].to_numpy(dtype=float)
    btw_qvals = bh_adjust(btw_pvals)
    screen_df.loc[btw_all_mask, "bh_q"] = btw_qvals
    screen_df.loc[btw_all_mask, "bh_sig"] = np.isfinite(btw_qvals) & (btw_qvals < BH_ALPHA)

    # Rank candidates by |r| descending per level on subset='all'
    for lvl in ("between", "within"):
        m_all = (screen_df["level"] == lvl) & (screen_df["subset"] == "all")
        sub_l = screen_df.loc[m_all, ["candidate", "r"]].copy()
        sub_l["abs_r"] = sub_l["r"].abs()
        sub_l = sub_l.sort_values(by="abs_r", ascending=False, na_position="last", kind="mergesort")
        rank_map: dict[str, float] = {}
        rk = 1
        for _, rrow in sub_l.iterrows():
            if np.isfinite(rrow["abs_r"]):
                rank_map[str(rrow["candidate"])] = float(rk)
                rk += 1
            else:
                rank_map[str(rrow["candidate"])] = np.nan
        screen_df.loc[screen_df["level"] == lvl, "rank_abs_r"] = (
            screen_df.loc[screen_df["level"] == lvl, "candidate"].map(rank_map)
        )

    level_ord = {"between": 0, "within": 1}
    sub_ord = {"all": 0, "R": 1, "L": 2}
    screen_df["_lo"] = screen_df["level"].map(level_ord)
    screen_df["_so"] = screen_df["subset"].map(sub_ord)
    screen_df = (
        screen_df.sort_values(
            by=["_lo", "_so", "rank_abs_r"], na_position="last", kind="mergesort"
        )
        .drop(columns=["_lo", "_so"])
        .reset_index(drop=True)
    )

    btw_all_df = screen_df[
        (screen_df["level"] == "between") & (screen_df["subset"] == "all")
    ].reset_index(drop=True)
    wth_all_df = screen_df[
        (screen_df["level"] == "within") & (screen_df["subset"] == "all")
    ].reset_index(drop=True)

    top3_between = btw_all_df[btw_all_df["r"].notna()].head(3).copy()
    top3_within = wth_all_df[wth_all_df["r"].notna()].head(3).copy()
    bh_sig_cols = btw_all_df.loc[btw_all_df["bh_sig"], "candidate"].tolist()

    add_bool_check(
        "bh_screen_between_n_candidates",
        f"m={len(btw_all_df)}, bh_sig(q<{BH_ALPHA})={len(bh_sig_cols)} ({bh_sig_cols})",
        len(btw_all_df) == len(CANDIDATE_SPECS),
    )

    # ---------------- 7. Item 2: Split-half (seed=22) for Top 3 Between & Top 3 Within ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups: list[tuple[str, np.ndarray]] = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_bool_check(
        "split_half_sizes_seed22",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict[str, object]] = []
    for rk_idx, (_, rrow) in enumerate(top3_between.iterrows(), start=1):
        key = str(rrow["candidate"])
        spec = spec_by_key[key]
        for half_name, sess_arr in split_groups:
            sub_a = ath.loc[sess_arr].dropna(subset=[key, TARGET_COL])
            sub_p = df[df["session"].isin(sess_arr)].dropna(subset=[key, TARGET_COL])
            r_h, lo_h, hi_h, p_h = safe_boot_r_ci(
                sub_a[key].to_numpy(dtype=float),
                sub_a[TARGET_COL].to_numpy(dtype=float),
            )
            split_rows.append(
                dict(
                    level="between",
                    rank_full_sample=rk_idx,
                    split_seed=SPLIT_SEED,
                    half=half_name,
                    target=TARGET_COL,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(len(sub_a)),
                    n_pitches=int(len(sub_p)),
                    n_pitchers_ge2=np.nan,
                    n_pitchers_varying_x=np.nan,
                    r=r_h,
                    ci_lo=lo_h,
                    ci_hi=hi_h,
                    p_value=p_h,
                )
            )

    for rk_idx, (_, rrow) in enumerate(top3_within.iterrows(), start=1):
        key = str(rrow["candidate"])
        spec = spec_by_key[key]
        for half_name, sess_arr in split_groups:
            sub_p = df[df["session"].isin(sess_arr)]
            sub_cc = sub_p.dropna(subset=[key, TARGET_COL])
            r_h, lo_h, hi_h, n_ge2_h, n_var_h = safe_within_pitcher_r(sub_p, key, TARGET_COL)
            split_rows.append(
                dict(
                    level="within",
                    rank_full_sample=rk_idx,
                    split_seed=SPLIT_SEED,
                    half=half_name,
                    target=TARGET_COL,
                    candidate=key,
                    label=spec["label"],
                    source=spec["source"],
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(sub_cc["session"].nunique()),
                    n_pitches=int(len(sub_cc)),
                    n_pitchers_ge2=int(n_ge2_h),
                    n_pitchers_varying_x=int(n_var_h),
                    r=r_h,
                    ci_lo=lo_h,
                    ci_hi=hi_h,
                    p_value=np.nan,
                )
            )

    split_df = pd.DataFrame(split_rows)

    # ---------------- 8. Item 3: Between-pitcher OLS & LOPO CV R^2 (BH-significant) ----------------
    nested_cv = nested_lopo_cv_bh_ols(ath, candidate_keys, TARGET_COL, alpha=BH_ALPHA)
    model_rows: list[dict[str, object]] = []
    cv_res: dict[str, float] = dict(
        n_valid_folds=0,
        cv_r2=np.nan,
        cv_r2_vs_loo_mean=np.nan,
        cv_rmse=np.nan,
        cv_mae=np.nan,
        cv_pred_r=np.nan,
        hat_identity_max_err=np.nan,
    )
    mv_fit: dict[str, object] = dict(
        n_pitchers=0,
        dfree=0,
        r2=np.nan,
        adj_r2=np.nan,
        intercept=np.nan,
        max_orth_err=np.nan,
        coefs={},
    )
    in_sample_rmse = np.nan

    if bh_sig_cols:
        sa_mv = ath.dropna(subset=[TARGET_COL] + bh_sig_cols).copy()
        mv_fit = between_pitcher_joint_ols_ci(sa_mv, TARGET_COL, bh_sig_cols)
        X_mv = np.column_stack([sa_mv[c].to_numpy(dtype=float) for c in bh_sig_cols])
        y_mv = sa_mv[TARGET_COL].to_numpy(dtype=float)
        cv_res = lopo_cv_ols(X_mv, y_mv)
        vifs = compute_vifs(X_mv)

        if np.isfinite(mv_fit["intercept"]):
            beta_vec = np.array(
                [float(mv_fit["coefs"][c]["beta"]) for c in bh_sig_cols], dtype=float
            )
            resid_in = y_mv - (float(mv_fit["intercept"]) + X_mv @ beta_vec)
            in_sample_rmse = float(np.sqrt(np.mean(resid_in * resid_in)))

        add_bool_check(
            "multivariable_ols_orthogonality",
            f"k={len(bh_sig_cols)}, n={mv_fit['n_pitchers']}, max|X0'e|={mv_fit['max_orth_err']:.2e}",
            np.isfinite(mv_fit["max_orth_err"]) and float(mv_fit["max_orth_err"]) < 1e-7,
        )
        add_bool_check(
            "lopo_cv_hat_matrix_identity",
            f"folds={int(cv_res['n_valid_folds'])}/{len(sa_mv)}, max_err={cv_res['hat_identity_max_err']:.2e}",
            int(cv_res["n_valid_folds"]) == len(sa_mv)
            and np.isfinite(cv_res["hat_identity_max_err"])
            and float(cv_res["hat_identity_max_err"]) < 1e-8,
        )

        model_rows.append(
            dict(
                row_type="model_summary",
                target=TARGET_COL,
                predictor="ALL_BH_SIGNIFICANT",
                label="; ".join(bh_sig_cols),
                units="deg",
                sign_convention=TARGET_SIGN_CONVENTION,
                n_pitchers=int(mv_fit["n_pitchers"]),
                k_predictors=len(bh_sig_cols),
                dfree=int(mv_fit["dfree"]),
                r2=float(mv_fit["r2"]),
                adj_r2=float(mv_fit["adj_r2"]),
                in_sample_rmse_deg=in_sample_rmse,
                lopo_cv_r2=float(cv_res["cv_r2"]),
                lopo_cv_r2_vs_loo_mean=float(cv_res["cv_r2_vs_loo_mean"]),
                lopo_cv_rmse_deg=float(cv_res["cv_rmse"]),
                lopo_cv_mae_deg=float(cv_res["cv_mae"]),
                lopo_cv_pred_r=float(cv_res["cv_pred_r"]),
                nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                intercept=float(mv_fit["intercept"]),
                beta=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                beta_std=np.nan,
                se=np.nan,
                p_value=np.nan,
                vif=np.nan,
                max_orth_err=float(mv_fit["max_orth_err"]),
                hat_identity_max_err=float(cv_res["hat_identity_max_err"]),
            )
        )

        y_sd = float(np.std(y_mv, ddof=1)) if len(y_mv) > 1 else np.nan
        for j, col in enumerate(bh_sig_cols):
            spec = spec_by_key[col]
            cinfo = mv_fit["coefs"][col]
            x_sd = float(sa_mv[col].std(ddof=1)) if len(sa_mv) > 1 else np.nan
            b_val = float(cinfo["beta"])
            b_std = (
                float(b_val * x_sd / y_sd)
                if np.isfinite(b_val) and np.isfinite(x_sd) and np.isfinite(y_sd) and y_sd > 0.0
                else np.nan
            )
            model_rows.append(
                dict(
                    row_type="predictor",
                    target=TARGET_COL,
                    predictor=col,
                    label=spec["label"],
                    units=f"deg per {spec['units']}",
                    sign_convention=spec["sign_convention"],
                    n_pitchers=int(mv_fit["n_pitchers"]),
                    k_predictors=len(bh_sig_cols),
                    dfree=int(mv_fit["dfree"]),
                    r2=float(mv_fit["r2"]),
                    adj_r2=float(mv_fit["adj_r2"]),
                    in_sample_rmse_deg=in_sample_rmse,
                    lopo_cv_r2=float(cv_res["cv_r2"]),
                    lopo_cv_r2_vs_loo_mean=float(cv_res["cv_r2_vs_loo_mean"]),
                    lopo_cv_rmse_deg=float(cv_res["cv_rmse"]),
                    lopo_cv_mae_deg=float(cv_res["cv_mae"]),
                    lopo_cv_pred_r=float(cv_res["cv_pred_r"]),
                    nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                    nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                    nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                    intercept=float(mv_fit["intercept"]),
                    beta=b_val,
                    ci_lo=float(cinfo["ci_lo"]),
                    ci_hi=float(cinfo["ci_hi"]),
                    beta_std=b_std,
                    se=float(cinfo["se"]),
                    p_value=float(cinfo["p_value"]),
                    vif=float(vifs[j]) if np.isfinite(vifs[j]) else np.nan,
                    max_orth_err=float(mv_fit["max_orth_err"]),
                    hat_identity_max_err=float(cv_res["hat_identity_max_err"]),
                )
            )
    else:
        add_check("multivariable_ols_bh_predictors", "0 predictors with BH q < 0.05", "SKIP")
        model_rows.append(
            dict(
                row_type="model_summary",
                target=TARGET_COL,
                predictor="NONE_BH_SIGNIFICANT",
                label="No candidates passed BH q < 0.05",
                units="deg",
                sign_convention=TARGET_SIGN_CONVENTION,
                n_pitchers=int(ath[TARGET_COL].notna().sum()),
                k_predictors=0,
                dfree=0,
                r2=np.nan,
                adj_r2=np.nan,
                in_sample_rmse_deg=np.nan,
                lopo_cv_r2=np.nan,
                lopo_cv_r2_vs_loo_mean=np.nan,
                lopo_cv_rmse_deg=np.nan,
                lopo_cv_mae_deg=np.nan,
                lopo_cv_pred_r=np.nan,
                nested_lopo_cv_r2=float(nested_cv["nested_cv_r2"]),
                nested_lopo_cv_rmse_deg=float(nested_cv["nested_cv_rmse"]),
                nested_mean_k_selected=float(nested_cv["mean_k_selected"]),
                intercept=np.nan,
                beta=np.nan,
                ci_lo=np.nan,
                ci_hi=np.nan,
                beta_std=np.nan,
                se=np.nan,
                p_value=np.nan,
                vif=np.nan,
                max_orth_err=np.nan,
                hat_identity_max_err=np.nan,
            )
        )

    mv_df = pd.DataFrame(model_rows)

    # ---------------- 9. Save 4 CSVs ----------------
    checks_df = pd.DataFrame(checks)
    screen_df.to_csv(OUT_DIR / "screen_layback_sources.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_top3.csv", index=False, encoding="utf-8-sig")
    mv_df.to_csv(OUT_DIR / "multivariable_between_model.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 10. Concise stdout (Top 3 per level + CV R^2 only) ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    n_skip = int((checks_df["status"] == "SKIP").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"Candidates: {len(CANDIDATE_SPECS)} (torso forward tilt excluded)"
    )

    def _half_str(lvl: str, key: str) -> str:
        h1 = split_df[
            (split_df["level"] == lvl)
            & (split_df["candidate"] == key)
            & (split_df["half"] == "half_1")
        ].iloc[0]
        h2 = split_df[
            (split_df["level"] == lvl)
            & (split_df["candidate"] == key)
            & (split_df["half"] == "half_2")
        ].iloc[0]
        return (
            f"H1={h1['r']:+.3f} [{h1['ci_lo']:+.3f},{h1['ci_hi']:+.3f}] | "
            f"H2={h2['r']:+.3f} [{h2['ci_lo']:+.3f},{h2['ci_hi']:+.3f}]"
        )

    print(
        f"Top 3 Between-Pitcher vs {TARGET_COL} "
        f"(BH q<{BH_ALPHA}: {len(bh_sig_cols)}/{len(CANDIDATE_SPECS)}; split seed={SPLIT_SEED}):"
    )
    for _, rrow in top3_between.iterrows():
        key = str(rrow["candidate"])
        print(
            f"  #{int(rrow['rank_abs_r'])} {key:33s} | "
            f"r={rrow['r']:+.3f} [{rrow['ci_lo']:+.3f},{rrow['ci_hi']:+.3f}] q={rrow['bh_q']:.3g} | "
            f"{_half_str('between', key)}"
        )

    print(
        f"Top 3 Within-Pitcher vs {TARGET_COL} "
        f"(centred, cluster boot; split seed={SPLIT_SEED}):"
    )
    for _, rrow in top3_within.iterrows():
        key = str(rrow["candidate"])
        print(
            f"  #{int(rrow['rank_abs_r'])} {key:33s} | "
            f"r={rrow['r']:+.3f} [{rrow['ci_lo']:+.3f},{rrow['ci_hi']:+.3f}] "
            f"(n_var={int(rrow['n_pitchers_varying_x'])}) | {_half_str('within', key)}"
        )

    if bh_sig_cols:
        print(
            f"Between Multivariable OLS (k={len(bh_sig_cols)}, n={int(mv_fit['n_pitchers'])}; "
            f"BH q<{BH_ALPHA}={bh_sig_cols}): "
            f"R2={mv_fit['r2']:.4f}, adj_R2={mv_fit['adj_r2']:.4f}, "
            f"LOPO CV R2={cv_res['cv_r2']:.4f} "
            f"(RMSE={cv_res['cv_rmse']:.2f} deg; nested CV R2={nested_cv['nested_cv_r2']:.4f})"
        )
    else:
        print(
            f"Between Multivariable OLS (k=0; BH q<{BH_ALPHA}=[]): "
            f"LOPO CV R2=NA (nested CV R2={nested_cv['nested_cv_r2']:.4f})"
        )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
