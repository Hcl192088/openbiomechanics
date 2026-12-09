"""Test whether pre-FP shoulder torque on the thorax brakes axial rotation and drives torso lag.

Question:
  Do the pitching and glove arms exert a braking (negative) axial torque impulse on the
  thorax before foot plant (`fp_poi_time`), letting the torso lag behind the pelvis
  (`d1_wait_angle_10_ms`, `d3_wait_abs200_ms`) and increasing peak hip-shoulder separation
  (`sep_max`)?

Exact reuse (no refitting on W2/W3 or on held-out pitches):
  - Reuses the exact leave-one-pitch-out (LOPO) FP->BR shoulder-load-on-thorax pipeline
    from `analyze_pitching_batch_w2.py` (`thorax_balance` / `map_upper`) and
    `analyze_jfp_force_speed_alignment.py` (`M0`, `prepare`, `fit_offset`, `predict`):
      * Landmark thorax basis `B = [ml, ap, axial]` from `thorax_prox`, `thorax_dist`,
        `thorax_ap` (note `landmarks.csv` is NOT mirrored for left-handers).
      * Static calibration offset `q` and force sign (`(1,)` pitching, `(1, -1)` glove)
        calibrated ONLY on the other pitches of the same session over `[fp_poi_time, BR_time]`
        against official `shoulder_energy_transfer_jfp` / `glove_shoulder_energy_transfer_jfp`;
        force on thorax `F_arm_on_thorax = -sign * map_upper(apply, q)`.
      * Joint moment `M_arm_on_thorax` mapped with the same `(q, M0)` and polarity selected
        ONLY on the other pitches over `[fp_poi_time, BR_time]` against residual rotational
        power `thorax_dist[_glove]_seg_pwr - dot(F_arm_on_thorax, v_shoulder)`.
      * Torque on thorax about midpoint COM `center = thorax_dist + 0.5*(thorax_prox - thorax_dist)`:
          tau_shoulder = M_arm_on_thorax + (p_shoulder_jc - center) x F_arm_on_thorax
      * Axial projection onto FP thorax long axis signed toward home-plate rotation:
          align = B[fp, :, 2] * (+1 if p_throws == 'R' else -1)
        validated independently against `torso_velo_z` (joint_velos.csv) for R and L,
        and cross-checked against `pitching_batch_w2_outputs/q16_pitches.csv`.
  - Per-pitch base:
      * `separation_threshold_free_timing_outputs/per_pitch.csv` (`d1_wait_angle_10_ms`,
        `d3_wait_abs200_ms`, `sep_max`, pelvis/torso times, `session`, `pitch_speed_mph`).
      * `torso_wait_vs_early_landing_outputs/per_pitch.csv` (cross-checked 1-to-1).
  - Statistics helpers: `eval_corr_row`, `boot_ci`, `within_pitcher_r`, `window_indices`
    (between = pitcher means; within = pitcher-centred; pitcher bootstrap N=2000, seed=0).

Fixed pre-FP windows (independent of rotation-onset outcomes; 100 ms = 36 frames @360 Hz):
  - W2 = [fp_poi_time - 150 ms, fp_poi_time - 50 ms]
  - W3 = [fp_poi_time - 100 ms, fp_poi_time]

Primary normalization (stated explicitly):
  - Individual thorax axial moment of inertia `rta_izz_kg_m2` from
    `data/poi/thorax_inertia_estimates.csv` (kg*m^2), so axial angular impulse has units
    `N*m*s / (kg*m^2) = rad/s` (equivalent thorax axial angular-velocity change).
  - Sign convention: `+` = torque/impulse toward home-plate axial rotation;
    `-` = braking forward axial rotation (or accelerating counter-rotation).
  - Sensitivity checks included in outputs: `body_mass_kg * height_m^2` normalization,
    instantaneous thorax long-axis projection `B[t, :, 2]`, thorax COM fraction 0.4/0.6,
    and force-lever (`r x F`) vs joint-moment (`M`) decomposition.

Outputs (3 CSVs) in `baseball_pitching/code/py/arm_torque_torso_lag_outputs/`:
  1. per_pitch.csv
  2. correlations_and_split_half.csv
  3. validation_and_summary.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_pitching_batch_s as arm
import analyze_pitching_batch_u as prior
from analyze_jfp_force_speed_alignment import M0, fit_offset, predict, prepare
from analyze_pitching_batch_t import groups
from analyze_pitching_batch_w2 import map_upper
from analyze_separation_closing_sources import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    boot_ci,
    pearson_r,
    require_cols,
)
from analyze_separation_sources import fmt_ci, fmt_val
from analyze_torso_onset_delay import eval_corr_row
from analyze_torso_wait_sources_fixed import (
    MARKER_TOL_S,
    W2_END_REL_FP_S,
    W2_START_REL_FP_S,
    window_indices,
)

ID = "session_pitch"
PKH = "pkh_time"
FP = "fp_poi_time"
BR = "BR_time"

OUT_DIR = HERE / "arm_torque_torso_lag_outputs"
THRESH_PER_PITCH_PATH = HERE / "separation_threshold_free_timing_outputs" / "per_pitch.csv"
WAIT_PER_PITCH_PATH = HERE / "torso_wait_vs_early_landing_outputs" / "per_pitch.csv"
THORAX_INERTIA_PATH = DATA_DIR / "poi" / "thorax_inertia_estimates.csv"
META_PATH = DATA_DIR / "metadata.csv"
Q16_PITCHES_PATH = HERE / "pitching_batch_w2_outputs" / "q16_pitches.csv"

W3_START_REL_FP_S = -0.100
W3_END_REL_FP_S = 0.000
SPLIT_SEED = 43

POINTS = ("thorax_prox", "thorax_dist", "thorax_ap", "shoulder_jc", "glove_shoulder_jc")
SHOULDERS = ("shoulder", "glove_shoulder")
POWERS = [
    "shoulder_energy_transfer_jfp",
    "glove_shoulder_energy_transfer_jfp",
    "shoulder_energy_transfer_stp",
    "thorax_dist_seg_pwr",
    "thorax_dist_glove_seg_pwr",
]

TARGETS: list[str] = [
    "d1_wait_angle_10_ms",
    "d3_wait_abs200_ms",
    "sep_max",
]

PRIMARY_SPECS: list[tuple[str, str]] = [
    ("w2_pitch_sh_axial_imp", "W2"),
    ("w2_glove_sh_axial_imp", "W2"),
    ("w2_arms_sum_axial_imp", "W2"),
    ("w3_pitch_sh_axial_imp", "W3"),
    ("w3_glove_sh_axial_imp", "W3"),
    ("w3_arms_sum_axial_imp", "W3"),
]
PRIMARY_METRICS: list[str] = [m for m, _ in PRIMARY_SPECS]

COMPONENT_SPECS: list[tuple[str, str]] = [
    ("w2_arms_force_sum_imp", "W2"),
    ("w2_arms_mom_sum_imp", "W2"),
    ("w3_arms_force_sum_imp", "W3"),
    ("w3_arms_mom_sum_imp", "W3"),
]

NORM_SENS_SPECS: list[tuple[str, str]] = [
    ("w2_arms_sum_axial_imp_mh2", "W2"),
    ("w3_arms_sum_axial_imp_mh2", "W3"),
]

METRIC_WINDOW: dict[str, str] = dict(PRIMARY_SPECS + COMPONENT_SPECS + NORM_SENS_SPECS)

METRIC_CONVENTIONS: dict[str, str] = {
    "w2_pitch_sh_axial_imp": (
        "W2 [FP-150ms, FP-50ms] Pitching-Shoulder Total (r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w2_glove_sh_axial_imp": (
        "W2 [FP-150ms, FP-50ms] Glove-Shoulder Total (r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w2_arms_sum_axial_imp": (
        "W2 [FP-150ms, FP-50ms] Both-Shoulders Sum (Pitching + Glove, r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w3_pitch_sh_axial_imp": (
        "W3 [FP-100ms, FP] Pitching-Shoulder Total (r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w3_glove_sh_axial_imp": (
        "W3 [FP-100ms, FP] Glove-Shoulder Total (r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w3_arms_sum_axial_imp": (
        "W3 [FP-100ms, FP] Both-Shoulders Sum (Pitching + Glove, r x F + M) Axial Impulse on Thorax / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home-plate rotation, - braking)"
    ),
    "w2_arms_force_sum_imp": (
        "W2 [FP-150ms, FP-50ms] Both-Shoulders Force-Lever (r x F only) Axial Impulse / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home, - braking)"
    ),
    "w2_arms_mom_sum_imp": (
        "W2 [FP-150ms, FP-50ms] Both-Shoulders Joint-Moment (M only) Axial Impulse / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home, - braking)"
    ),
    "w3_arms_force_sum_imp": (
        "W3 [FP-100ms, FP] Both-Shoulders Force-Lever (r x F only) Axial Impulse / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home, - braking)"
    ),
    "w3_arms_mom_sum_imp": (
        "W3 [FP-100ms, FP] Both-Shoulders Joint-Moment (M only) Axial Impulse / rta_izz "
        "(N*m*s/(kg*m^2) = rad/s; + toward home, - braking)"
    ),
    "w2_arms_sum_axial_imp_mh2": (
        "W2 [FP-150ms, FP-50ms] Both-Shoulders Sum Axial Impulse / (body_mass_kg * height_m^2) "
        "(N*m*s/(kg*m^2); + toward home, - braking)"
    ),
    "w3_arms_sum_axial_imp_mh2": (
        "W3 [FP-100ms, FP] Both-Shoulders Sum Axial Impulse / (body_mass_kg * height_m^2) "
        "(N*m*s/(kg*m^2); + toward home, - braking)"
    ),
    "d1_wait_angle_10_ms": (
        "D1 Angle-Based Wait (+10 deg from PKH->BR Min): Torso t10 minus Pelvis t10 "
        "(ms; + = torso reaches +10 deg after pelvis)"
    ),
    "d3_wait_abs200_ms": (
        "D3 Fixed-Threshold Onset Wait (>200 deg/s): Torso t200 minus Pelvis t200 in PKH->BR "
        "(ms; + = torso crosses 200 deg/s after pelvis)"
    ),
    "sep_max": "Torso-Pelvis Angle Z at t_maxsep: Hip-Shoulder Separation (+)/Closing (-) (deg)",
    SPEED_COL: "Pitch Speed (mph)",
}


def safe_angular_velocity(rot: np.ndarray) -> np.ndarray:
    """Exact match to `arm.angular_velocity(rot)` on finite frames, tolerating edge NaNs."""
    if np.isfinite(rot).all():
        return arm.angular_velocity(rot)
    delta = rot[2:] @ rot[:-2].transpose(0, 2, 1)
    ok = np.isfinite(delta).all(axis=(1, 2))
    v = np.full((len(delta), 3), np.nan, dtype=float)
    if ok.any():
        v[ok] = Rotation.from_matrix(delta[ok]).as_rotvec() / (2.0 * arm.DT)
    return np.vstack((v[0], v, v[-1]))


def safe_pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if len(a_arr) < 2 or not (np.isfinite(a_arr).all() and np.isfinite(b_arr).all()):
        return np.nan
    return pearson_r(a_arr, b_arr)


def boot_mean_ci(vals: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    mean_pt = float(v.mean())
    lo, hi = boot_ci(lambda idx: float(v[idx].mean()), len(v), n_boot=n_boot, seed=seed)
    return mean_pt, lo, hi


def eval_paired_corr_row(
    pitch_df: pd.DataFrame,
    sample: str,
    section: str,
    target: str,
    metric: str,
) -> dict:
    """Evaluate between (pitcher means) & within (centred) r on exact paired valid pitches."""
    sub_p = pitch_df.dropna(subset=[metric, target])
    sub_a = sub_p.groupby("session", sort=True)[[metric, target]].mean()
    win = METRIC_WINDOW.get(metric, "other")
    conv = METRIC_CONVENTIONS.get(metric, "")
    if len(sub_a) < 3 or len(sub_p) < 3:
        return dict(
            sample=sample,
            section=section,
            window=win,
            target=target,
            metric=metric,
            metric_convention=conv,
            n_pitchers=len(sub_a),
            n_pitches=len(sub_p),
            n_pitchers_ge2=int((sub_p.groupby("session").size() >= 2).sum()),
            r_between=np.nan,
            r_between_lo=np.nan,
            r_between_hi=np.nan,
            p_between=np.nan,
            r_within=np.nan,
            r_within_lo=np.nan,
            r_within_hi=np.nan,
        )
    row = eval_corr_row(sub_a, sub_p, sample, section, target, metric)
    row.pop("selection_rank", None)
    row.pop("candidate_group", None)
    row["window"] = win
    row["metric_convention"] = conv
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    def add_check(
        category: str,
        name: str,
        value_str: str,
        ok: bool,
        window: str = "all",
        n_pitches: int | float = np.nan,
        n_pitchers: int | float = np.nan,
        estimate: float = np.nan,
        ci_lo: float = np.nan,
        ci_hi: float = np.nan,
        note: str = "",
    ) -> None:
        summary_rows.append(
            dict(
                record_type="check",
                category=category,
                window=window,
                name=name,
                n_pitches=n_pitches,
                n_pitchers=n_pitchers,
                estimate=estimate,
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                value_str=str(value_str),
                ok=bool(ok),
                note=note,
            )
        )

    add_check(
        "config",
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 43,
        note="Pitcher-cluster bootstrap for means and between/within r; sorted-session split-half seed 43",
    )
    add_check(
        "config",
        "normalization_choice",
        "rta_izz_kg_m2 (data/poi/thorax_inertia_estimates.csv)",
        True,
        note="Primary unit: N*m*s / (kg*m^2) = rad/s (equivalent thorax axial angular-velocity change); body_mass*height^2 included as sensitivity",
    )

    # ---------------- 1. Load & cross-check per-pitch bases, thorax Izz, metadata ----------------
    for path in (THRESH_PER_PITCH_PATH, WAIT_PER_PITCH_PATH, THORAX_INERTIA_PATH, META_PATH):
        if not path.exists():
            raise SystemExit(f"STOP: missing required input file: {path}")

    thresh_cols = [
        ID,
        "session",
        "p_throws",
        SPEED_COL,
        PKH,
        FP,
        BR,
        "t_maxsep",
        "sep_max",
        "pelvis_onset_time",
        "torso_onset_time",
        "t_pelvis_velo_peak",
        "t_torso_velo_peak",
        "A1_onset_lag_ms",
        "A2_peak_lag_ms",
        "A3_onset_lag_pct_pel_br",
        "pelvis_t10_time",
        "torso_t10_time",
        "d1_wait_angle_10_ms",
        "pelvis_abs200_time",
        "torso_abs200_time",
        "d3_wait_abs200_ms",
    ]
    base = pd.read_csv(
        THRESH_PER_PITCH_PATH,
        usecols=lambda c: c in thresh_cols,
        dtype={ID: str, "session": str},
    )
    require_cols(base, thresh_cols, str(THRESH_PER_PITCH_PATH))
    base = base.sort_values(ID).reset_index(drop=True)

    wait_shared = [
        ID,
        "session",
        "p_throws",
        SPEED_COL,
        PKH,
        FP,
        BR,
        "sep_max",
        "pelvis_onset_time",
        "torso_onset_time",
    ]
    wait_extra = ["torso_onset_pct_pkh_fp", "B1_fp_minus_pel_onset_ms", "shoulder_er_fp"]
    wait_df = pd.read_csv(
        WAIT_PER_PITCH_PATH,
        usecols=lambda c: c in (wait_shared + wait_extra),
        dtype={ID: str, "session": str},
    )
    require_cols(wait_df, wait_shared + wait_extra, str(WAIT_PER_PITCH_PATH))
    wait_df = wait_df.sort_values(ID).reset_index(drop=True)

    bases_id_match = bool(len(base) == len(wait_df) and (base[ID].to_numpy() == wait_df[ID].to_numpy()).all())
    if not bases_id_match:
        raise SystemExit("STOP: session_pitch mismatch between threshold-free and torso-wait base CSVs")
    shared_max_diff = 0.0
    shared_str_ok = True
    for col in wait_shared[1:]:
        if col in ("session", "p_throws"):
            shared_str_ok = shared_str_ok and bool((base[col].astype(str) == wait_df[col].astype(str)).all())
        else:
            d = float(np.nanmax(np.abs(base[col].to_numpy(float) - wait_df[col].to_numpy(float))))
            shared_max_diff = max(shared_max_diff, d)
    add_check(
        "base",
        "base_tables_1to1_match",
        f"n={len(base)}, str_ok={shared_str_ok}, max|diff|={shared_max_diff:.2e}",
        bases_id_match and shared_str_ok and shared_max_diff < 1e-9,
        n_pitches=len(base),
        n_pitchers=int(base["session"].nunique()),
    )
    base = base.merge(wait_df[[ID, *wait_extra]], on=ID, validate="one_to_one")

    sess_from_id = base[ID].str.split("_").str[0]
    sess_ok = bool((base["session"] == sess_from_id).all())
    hands_ok = bool(base["p_throws"].isin(["R", "L"]).all())
    single_hand_ok = bool((base.groupby("session")["p_throws"].nunique() == 1).all())
    if not (sess_ok and hands_ok and single_hand_ok):
        raise SystemExit(f"STOP: invalid session/p_throws integrity (sess={sess_ok}, hands={hands_ok}, single={single_hand_ok})")

    sess_hand = base.groupby("session")["p_throws"].first()
    n_r_base = int((sess_hand == "R").sum())
    n_l_base = int((sess_hand == "L").sum())
    add_check(
        "base",
        "base_pitchers_handedness",
        f"{len(base)}p/{len(sess_hand)}a ({n_r_base}R/{n_l_base}L)",
        len(base) == 411 and len(sess_hand) == 100 and n_l_base == 22,
        n_pitches=len(base),
        n_pitchers=len(sess_hand),
    )

    props = pd.read_csv(
        THORAX_INERTIA_PATH,
        usecols=["session", "body_mass_kg", "height_m", "rta_mass_kg", "rta_izz_kg_m2"],
        dtype={"session": str},
    )
    require_cols(props, ["session", "body_mass_kg", "height_m", "rta_mass_kg", "rta_izz_kg_m2"], str(THORAX_INERTIA_PATH))
    if props["session"].duplicated().any():
        raise SystemExit("STOP: duplicate session rows in thorax_inertia_estimates.csv")
    props = props.set_index("session")
    missing_sess_props = sorted(set(base["session"]) - set(props.index))
    if missing_sess_props:
        raise SystemExit(f"STOP: sessions missing from thorax_inertia_estimates.csv: {missing_sess_props[:10]}")
    props_sub = props.loc[sorted(base["session"].unique())]
    izz_ok = bool(np.isfinite(props_sub["rta_izz_kg_m2"]).all() and (props_sub["rta_izz_kg_m2"] > 0.0).all())

    meta = pd.read_csv(
        META_PATH,
        usecols=[ID, "session", "session_mass_kg", "session_height_m"],
        dtype={ID: str, "session": str},
    )
    meta_chk = base[[ID, "session"]].merge(meta, on=[ID, "session"], validate="one_to_one")
    mass_diff = float(np.max(np.abs(meta_chk["session_mass_kg"].to_numpy(float) - props.loc[meta_chk["session"], "body_mass_kg"].to_numpy(float))))
    ht_diff = float(np.max(np.abs(meta_chk["session_height_m"].to_numpy(float) - props.loc[meta_chk["session"], "height_m"].to_numpy(float))))
    add_check(
        "base",
        "thorax_inertia_and_metadata_match",
        f"izz_range=[{props_sub['rta_izz_kg_m2'].min():.3f},{props_sub['rta_izz_kg_m2'].max():.3f}] kg*m^2, max|d_mass|={mass_diff:.2e}, max|d_ht|={ht_diff:.2e}",
        izz_ok and mass_diff < 1e-4 and ht_diff < 1e-4,
        n_pitchers=len(props_sub),
    )

    # ---------------- 2. Load full-signal tables & prepare per-pitch inputs ----------------
    base_pids = set(base[ID])
    geometry = groups("landmarks", PKH, FP, BR, *arm.xyz(*POINTS))
    kin_names = [f"{s}_thorax_{k}" for s in SHOULDERS for k in ("force", "moment")]
    kinetics = groups("forces_moments", *arm.xyz(*kin_names))
    energy = groups("energy_flow", *POWERS)
    velos = groups("joint_velos", "torso_velo_z")

    for src_name, src_dict in (
        ("landmarks", geometry),
        ("forces_moments", kinetics),
        ("energy_flow", energy),
        ("joint_velos", velos),
    ):
        if set(src_dict.keys()) != base_pids:
            raise SystemExit(f"STOP: session_pitch mismatch between base and {src_name}.csv")

    base_idx = base.set_index(ID)
    prepared: dict[str, dict] = {}
    excl_reasons: dict[str, str] = {}
    max_event_diff = 0.0
    n_edge_nan_pitches = 0

    for sp in base[ID]:
        g_geo = geometry[sp].reset_index(drop=True)
        g_kin = kinetics[sp].reset_index(drop=True)
        g_ene = energy[sp].reset_index(drop=True)
        g_vel = velos[sp].reset_index(drop=True)
        t = g_geo["time"].to_numpy(float)
        np.testing.assert_array_equal(t, g_kin["time"].to_numpy(float))
        np.testing.assert_array_equal(t, g_ene["time"].to_numpy(float))
        np.testing.assert_array_equal(t, g_vel["time"].to_numpy(float))

        kin_cols = [c for c in g_kin.columns if c not in (ID, "time")]
        g = pd.concat([g_geo, g_kin[kin_cols], g_ene[POWERS]], axis=1)

        for ev in (PKH, FP, BR):
            max_event_diff = max(max_event_diff, abs(float(g[ev].iloc[0]) - float(base_idx.at[sp, ev])))

        pkh, fp, br = [prior.event_index(t, float(g[c].iloc[0])) for c in (PKH, FP, BR)]
        fp_time = float(base_idx.at[sp, FP])
        w2_ix = window_indices(t, fp_time + W2_START_REL_FP_S, fp_time + W2_END_REL_FP_S, MARKER_TOL_S)
        w3_ix = window_indices(t, fp_time + W3_START_REL_FP_S, fp_time + W3_END_REL_FP_S, MARKER_TOL_S)

        cal_lo = max(0, fp - 1)
        cal_hi = min(len(t) - 1, br + 1)
        req_cols = arm.xyz(*POINTS) + kin_cols + POWERS
        if not np.isfinite(g[req_cols].iloc[cal_lo : cal_hi + 1].to_numpy(float)).all():
            excl_reasons[sp] = "nonfinite_in_fp_br_calibration_window"
            continue

        if not np.isfinite(g[arm.xyz(*POINTS)].to_numpy(float)).all():
            n_edge_nan_pitches += 1

        fits, apply = [], []
        for j, s in enumerate(SHOULDERS):
            replacements = {
                k: g[c]
                for k, c in zip(
                    arm.xyz("shoulder_jc", "shoulder_thorax_force") + [POWERS[0]],
                    arm.xyz(POINTS[3 + j], f"{s}_thorax_force") + [POWERS[j]],
                )
            }
            side = g.assign(**replacements)
            fits.append(prepare(side.assign(**{FP: t[fp], BR: t[br]})))
            apply.append(prepare(side.assign(**{FP: t[0], BR: t[-1]})))

        fits_ok = all(
            np.isfinite(p["B"]).all()
            and np.isfinite(p["F"]).all()
            and np.isfinite(p["V"]).all()
            and np.isfinite(p["J"]).all()
            for p in fits
        )
        if not fits_ok:
            excl_reasons[sp] = "nonfinite_prepared_fp_br_fit"
            continue

        prepared[sp] = dict(
            g=g,
            tvz=g_vel["torso_velo_z"].to_numpy(float),
            fits=fits,
            apply=apply,
            fp=fp,
            br=br,
            w2_ix=w2_ix,
            w3_ix=w3_ix,
        )

    add_check(
        "alignment",
        "full_sig_event_times_match_base",
        f"max|dt|={max_event_diff:.2e}s, edge_nan_pitches={n_edge_nan_pitches}",
        max_event_diff < 1e-6,
        n_pitches=len(prepared),
    )

    # ---------------- 3. Exact LOPO shoulder force/moment reconstruction & W2/W3 axial impulses ----------------
    sessions_map = (
        base.loc[base[ID].isin(prepared)]
        .groupby("session", sort=True)[ID]
        .apply(list)
        .to_dict()
    )

    pitch_calc: dict[str, dict] = {}
    max_sum_identity_err = 0.0

    for session, keys in sessions_map.items():
        sample = props.loc[session]
        izz = float(sample["rta_izz_kg_m2"])
        body_mass = float(sample["body_mass_kg"])
        height_m = float(sample["height_m"])
        mh2 = body_mass * (height_m ** 2)

        for sp in keys:
            others = [key for key in keys if key != sp]
            if not others:
                excl_reasons[sp] = "single_valid_pitch_in_session_no_lopo"
                continue

            item = prepared[sp]
            g = item["g"]
            tvz = item["tvz"]
            apply = item["apply"]
            fp = item["fp"]
            br = item["br"]
            w2_ix = item["w2_ix"]
            w3_ix = item["w3_ix"]

            t = g["time"].to_numpy(float)
            handed = str(base_idx.at[sp, "p_throws"])
            pxyz = [arm.point(g, name) for name in POINTS]
            top, base_pt, _, s_jc, glove_jc = pxyz
            basis = apply[0]["B"]
            w = safe_angular_velocity(basis)
            vel = lambda x: np.gradient(x, t, axis=0, edge_order=2)

            ext_f: list[np.ndarray] = []
            ext_m: list[np.ndarray] = []
            checks_row: dict[str, float] = {}
            sl = slice(fp, br + 1)

            for j, name in enumerate(SHOULDERS):
                candidates = []
                for sign in ((1,) if j == 0 else (1, -1)):
                    train = [
                        dict(prepared[key]["fits"][j], F=sign * prepared[key]["fits"][j]["F"])
                        for key in others
                    ]
                    q = fit_offset(train)
                    sse = sum(float(np.sum((predict(q, p) - p["J"]) ** 2)) for p in train)
                    candidates.append((sse, sign, q))
                _, sign, q = min(candidates, key=lambda z: z[0])

                force = -sign * map_upper(apply[j], q)
                moment = map_upper(dict(apply[j], F=arm.point(g, f"{name}_thorax_moment")), q)
                jfp = arm.dot(force, vel(pxyz[3 + j]))
                official = g[POWERS[3 + j]].to_numpy(float)
                rotation_power = official - jfp

                # Select moment polarity on other pitches (FP->BR), then validate on this pitch.
                train_dot = 0.0
                for key in others:
                    other = prepared[key]
                    og, all_p, aa, bb = other["g"], other["apply"], other["fp"], other["br"]
                    ix = slice(aa, bb + 1)
                    f_o = -sign * map_upper(all_p[j], q)
                    m_o = map_upper(dict(all_p[j], F=arm.point(og, f"{name}_thorax_moment")), q)
                    wo = safe_angular_velocity(all_p[j]["B"] @ M0)
                    resid_o = og[POWERS[3 + j]].to_numpy(float) - arm.dot(
                        f_o, arm.gradient(arm.point(og, POINTS[3 + j]))
                    )
                    train_dot += float(arm.dot(m_o, wo)[ix] @ resid_o[ix])
                if not np.isfinite(train_dot) or train_dot == 0.0:
                    raise SystemExit(
                        f"STOP: degenerate moment polarity train_dot={train_dot} for {sp} ({name})"
                    )
                moment *= float(np.sign(train_dot))
                ext_f.append(force)
                ext_m.append(moment)

                mom_pwr = arm.dot(moment, w)
                off_jfp = g[POWERS[j]].to_numpy(float)
                checks_row[f"force_power_r_{j}"] = safe_pearson_r(-jfp[sl], off_jfp[sl])
                checks_row[f"moment_power_r_{j}"] = safe_pearson_r(mom_pwr[sl], rotation_power[sl])
                for w_lbl, w_ix in (("w2", w2_ix), ("w3", w3_ix)):
                    if w_ix is not None:
                        ws = slice(w_ix[0], w_ix[1] + 1)
                        checks_row[f"{w_lbl}_force_power_r_{j}"] = safe_pearson_r(-jfp[ws], off_jfp[ws])
                        checks_row[f"{w_lbl}_moment_power_r_{j}"] = safe_pearson_r(mom_pwr[ws], rotation_power[ws])
                    else:
                        checks_row[f"{w_lbl}_force_power_r_{j}"] = np.nan
                        checks_row[f"{w_lbl}_moment_power_r_{j}"] = np.nan

            # Thorax long axis signed so + = rotation toward home plate (exact w2.py line 239).
            hand_sign = 1.0 if handed == "R" else -1.0
            align = basis[fp, :, 2] * hand_sign
            align_inst = basis[:, :, 2] * hand_sign

            # Validate align sign against official mirrored torso_velo_z over FP->BR.
            omega_axial_deg_s = np.degrees(w[sl] @ align)
            checks_row["align_vs_tvz_r"] = safe_pearson_r(omega_axial_deg_s, tvz[sl])
            checks_row["omega_axial_fp_br_mean_deg_s"] = (
                float(np.mean(omega_axial_deg_s)) if np.isfinite(omega_axial_deg_s).all() else np.nan
            )

            # Shoulder torques on thorax about midpoint COM (exact w2.py main frac=0.5).
            center = base_pt + 0.5 * (top - base_pt)
            tau_pitch_force = np.cross(s_jc - center, ext_f[0])
            tau_pitch_mom = ext_m[0]
            tau_pitch_tot = tau_pitch_force + tau_pitch_mom

            tau_glove_force = np.cross(glove_jc - center, ext_f[1])
            tau_glove_mom = ext_m[1]
            tau_glove_tot = tau_glove_force + tau_glove_mom

            tau_sum_force = tau_pitch_force + tau_glove_force
            tau_sum_mom = tau_pitch_mom + tau_glove_mom
            tau_sum_tot = tau_pitch_tot + tau_glove_tot

            center_40 = base_pt + 0.4 * (top - base_pt)
            center_60 = base_pt + 0.6 * (top - base_pt)
            tau_sum_com40 = (
                ext_m[0]
                + np.cross(s_jc - center_40, ext_f[0])
                + ext_m[1]
                + np.cross(glove_jc - center_40, ext_f[1])
            )
            tau_sum_com60 = (
                ext_m[0]
                + np.cross(s_jc - center_60, ext_f[0])
                + ext_m[1]
                + np.cross(glove_jc - center_60, ext_f[1])
            )

            def integ_axial(vec3: np.ndarray, ix: tuple[int, int] | None) -> float:
                if ix is None:
                    return np.nan
                a, b = ix
                seg = vec3[a : b + 1]
                if not np.isfinite(seg).all():
                    return np.nan
                return float(np.trapezoid(seg, t[a : b + 1], axis=0) @ align)

            def integ_axial_inst(vec3: np.ndarray, ix: tuple[int, int] | None) -> float:
                if ix is None:
                    return np.nan
                a, b = ix
                seg = vec3[a : b + 1]
                ax = align_inst[a : b + 1]
                if not (np.isfinite(seg).all() and np.isfinite(ax).all()):
                    return np.nan
                return float(np.trapezoid(arm.dot(seg, ax), t[a : b + 1]))

            rec: dict[str, object] = {
                "rta_izz_kg_m2": izz,
                "body_mass_kg": body_mass,
                "height_m": height_m,
                "mass_height_sq_kg_m2": mh2,
                "arm_torque_valid": True,
                "arm_torque_excl_reason": "",
                **checks_row,
            }

            for w_lbl, w_ix in (("w2", w2_ix), ("w3", w3_ix)):
                rec[f"{w_lbl}_dur_ms"] = (
                    1000.0 * float(t[w_ix[1]] - t[w_ix[0]]) if w_ix is not None else np.nan
                )
                imp_p_nms = integ_axial(tau_pitch_tot, w_ix)
                imp_g_nms = integ_axial(tau_glove_tot, w_ix)
                imp_s_nms = integ_axial(tau_sum_tot, w_ix)
                if np.isfinite([imp_p_nms, imp_g_nms, imp_s_nms]).all():
                    max_sum_identity_err = max(max_sum_identity_err, abs((imp_p_nms + imp_g_nms) - imp_s_nms))

                # Primary: normalized by thorax Izz (N*m*s / (kg*m^2) = rad/s)
                rec[f"{w_lbl}_pitch_sh_axial_imp"] = imp_p_nms / izz
                rec[f"{w_lbl}_glove_sh_axial_imp"] = imp_g_nms / izz
                rec[f"{w_lbl}_arms_sum_axial_imp"] = imp_s_nms / izz

                # Force-lever (r x F) vs joint-moment (M) decomposition (/ Izz)
                rec[f"{w_lbl}_pitch_force_imp"] = integ_axial(tau_pitch_force, w_ix) / izz
                rec[f"{w_lbl}_pitch_mom_imp"] = integ_axial(tau_pitch_mom, w_ix) / izz
                rec[f"{w_lbl}_glove_force_imp"] = integ_axial(tau_glove_force, w_ix) / izz
                rec[f"{w_lbl}_glove_mom_imp"] = integ_axial(tau_glove_mom, w_ix) / izz
                rec[f"{w_lbl}_arms_force_sum_imp"] = integ_axial(tau_sum_force, w_ix) / izz
                rec[f"{w_lbl}_arms_mom_sum_imp"] = integ_axial(tau_sum_mom, w_ix) / izz

                # Alternative normalization: body mass * height^2 (N*m*s / (kg*m^2))
                rec[f"{w_lbl}_pitch_sh_axial_imp_mh2"] = imp_p_nms / mh2
                rec[f"{w_lbl}_glove_sh_axial_imp_mh2"] = imp_g_nms / mh2
                rec[f"{w_lbl}_arms_sum_axial_imp_mh2"] = imp_s_nms / mh2

                # Raw N*m*s, instantaneous-axis sensitivity, and COM fraction sensitivity
                rec[f"{w_lbl}_arms_sum_axial_imp_nms"] = imp_s_nms
                rec[f"{w_lbl}_arms_sum_axial_imp_inst"] = integ_axial_inst(tau_sum_tot, w_ix) / izz
                rec[f"{w_lbl}_arms_sum_axial_imp_com40"] = integ_axial(tau_sum_com40, w_ix) / izz
                rec[f"{w_lbl}_arms_sum_axial_imp_com60"] = integ_axial(tau_sum_com60, w_ix) / izz

            pitch_calc[sp] = rec

    # Merge calculated rows back onto full base (preserving all 411 rows for traceability).
    calc_rows: list[dict] = []
    for sp in base[ID]:
        if sp in pitch_calc:
            calc_rows.append({ID: sp, **pitch_calc[sp]})
        else:
            sess = str(base_idx.at[sp, "session"])
            sample = props.loc[sess]
            body_mass = float(sample["body_mass_kg"])
            height_m = float(sample["height_m"])
            calc_rows.append(
                {
                    ID: sp,
                    "rta_izz_kg_m2": float(sample["rta_izz_kg_m2"]),
                    "body_mass_kg": body_mass,
                    "height_m": height_m,
                    "mass_height_sq_kg_m2": body_mass * (height_m ** 2),
                    "arm_torque_valid": False,
                    "arm_torque_excl_reason": excl_reasons.get(sp, "unknown"),
                }
            )
    calc_df = pd.DataFrame(calc_rows)
    per_pitch = base.merge(calc_df, on=ID, validate="one_to_one")

    valid_p = per_pitch[per_pitch["arm_torque_valid"]].copy()
    n_valid_p = len(valid_p)
    n_valid_a = int(valid_p["session"].nunique())
    valid_hand = valid_p.groupby("session")["p_throws"].first()
    n_r_val = int((valid_hand == "R").sum())
    n_l_val = int((valid_hand == "L").sum())

    excl_df = per_pitch[~per_pitch["arm_torque_valid"]][[ID, "arm_torque_excl_reason"]]
    excl_summary = (
        ", ".join(f"{r[ID]}:{r['arm_torque_excl_reason']}" for _, r in excl_df.iterrows())
        if len(excl_df) > 0
        else "none"
    )
    add_check(
        "coverage",
        "valid_pitches_and_exclusions",
        f"valid={n_valid_p}p/{n_valid_a}a ({n_r_val}R/{n_l_val}L), excluded={len(excl_df)} [{excl_summary}]",
        n_valid_p >= 400 and n_valid_a >= 95,
        n_pitches=n_valid_p,
        n_pitchers=n_valid_a,
    )
    add_check(
        "identity",
        "pitch_plus_glove_equals_sum",
        f"max|err|={max_sum_identity_err:.2e} N*m*s",
        max_sum_identity_err < 1e-12,
        n_pitches=n_valid_p,
    )

    for w_lbl in ("w2", "w3"):
        durs = valid_p[f"{w_lbl}_dur_ms"].dropna()
        n_miss_w = int(valid_p[f"{w_lbl}_arms_sum_axial_imp"].isna().sum())
        ok_w = len(durs) == n_valid_p and abs(float(durs.min()) - 100.0) < 0.5 and abs(float(durs.max()) - 100.0) < 0.5 and n_miss_w == 0
        add_check(
            "window",
            f"{w_lbl}_fixed_duration_ms",
            f"range=[{durs.min():.2f},{durs.max():.2f}]ms, missing={n_miss_w}",
            ok_w,
            window=w_lbl.upper(),
            n_pitches=len(durs),
            estimate=float(durs.mean()) if len(durs) else np.nan,
        )

    # ---------------- 4. Sign, power & exact q16 cross-check validations ----------------
    q16_max_diff = np.nan
    q16_n = 0
    if Q16_PITCHES_PATH.exists():
        q16 = pd.read_csv(
            Q16_PITCHES_PATH,
            usecols=[ID, "force_power_r_0", "moment_power_r_0", "force_power_r_1", "moment_power_r_1"],
            dtype={ID: str},
        )
        m_q16 = valid_p[[ID, "force_power_r_0", "moment_power_r_0", "force_power_r_1", "moment_power_r_1"]].merge(
            q16, on=ID, suffixes=("", "_q16"), validate="one_to_one"
        )
        q16_n = len(m_q16)
        diffs = [
            float(np.max(np.abs(m_q16[c].to_numpy(float) - m_q16[f"{c}_q16"].to_numpy(float))))
            for c in ("force_power_r_0", "moment_power_r_0", "force_power_r_1", "moment_power_r_1")
        ]
        q16_max_diff = max(diffs) if diffs else np.nan
        add_check(
            "cross_check",
            "exact_match_vs_w2_q16_power_r",
            f"n={q16_n}, max|diff|={q16_max_diff:.2e}",
            q16_n >= 400 and np.isfinite(q16_max_diff) and q16_max_diff < 1e-9,
            n_pitches=q16_n,
            estimate=q16_max_diff,
            note="Confirms bit-consistent LOPO shoulder force/moment calibration vs analyze_pitching_batch_w2.py",
        )

    # Thorax long-axis (+ toward home plate) sign check vs mirrored torso_velo_z (R and L separately).
    r_align_R = float(valid_p.loc[valid_p["p_throws"] == "R", "align_vs_tvz_r"].median())
    r_align_L = float(valid_p.loc[valid_p["p_throws"] == "L", "align_vs_tvz_r"].median())
    w_mean_R = float(valid_p.loc[valid_p["p_throws"] == "R", "omega_axial_fp_br_mean_deg_s"].median())
    w_mean_L = float(valid_p.loc[valid_p["p_throws"] == "L", "omega_axial_fp_br_mean_deg_s"].median())
    add_check(
        "sign",
        "thorax_align_axis_vs_torso_velo_z",
        f"med_r R/L={r_align_R:.4f}/{r_align_L:.4f}, med_mean_w R/L={w_mean_R:+.1f}/{w_mean_L:+.1f} deg/s",
        r_align_R > 0.95 and r_align_L > 0.95 and w_mean_R > 200.0 and w_mean_L > 200.0,
        window="FP_BR",
        n_pitches=n_valid_p,
        n_pitchers=n_valid_a,
        note="Confirms +align = toward home-plate axial rotation for both R (+axial) and L (-axial)",
    )

    # Power validations against official energy_flow columns (FP->BR, W2, W3; R & L).
    fpbr_pwr_med: dict[str, tuple[float, float]] = {}
    win_pwr_med: dict[str, float] = {}
    for j, sh_lbl in ((0, "pitch_sh"), (1, "glove_sh")):
        for kind, thresh in (("force", 0.95), ("moment", 0.50)):
            col = f"{kind}_power_r_{j}"
            med_all = float(valid_p[col].median())
            med_r = float(valid_p.loc[valid_p["p_throws"] == "R", col].median())
            med_l = float(valid_p.loc[valid_p["p_throws"] == "L", col].median())
            fpbr_pwr_med[f"{sh_lbl}_{kind}"] = (med_r, med_l)
            add_check(
                "power_validation",
                f"fp_br_{sh_lbl}_{kind}_power_r",
                f"med={med_all:.4f} (R={med_r:.4f}, L={med_l:.4f})",
                med_r > thresh and med_l > thresh,
                window="FP_BR",
                n_pitches=n_valid_p,
                estimate=med_all,
                note=f"LOPO validation of {sh_lbl} {kind} power vs official energy_flow over FP->BR",
            )
            for w_lbl in ("w2", "w3"):
                wcol = f"{w_lbl}_{kind}_power_r_{j}"
                wmed = float(valid_p[wcol].median())
                wmed_r = float(valid_p.loc[valid_p["p_throws"] == "R", wcol].median())
                wmed_l = float(valid_p.loc[valid_p["p_throws"] == "L", wcol].median())
                win_pwr_med[f"{w_lbl}_{sh_lbl}_{kind}"] = wmed
                add_check(
                    "power_validation",
                    f"{w_lbl}_{sh_lbl}_{kind}_power_r",
                    f"med={wmed:.4f} (R={wmed_r:.4f}, L={wmed_l:.4f})",
                    (wmed > 0.50) if kind == "force" else True,
                    window=w_lbl.upper(),
                    n_pitches=int(valid_p[wcol].notna().sum()),
                    estimate=wmed,
                    note="Pre-FP window power diagnostic (note glove-shoulder moment has higher pre-FP uncertainty)",
                )

    # Sensitivity checks: Izz vs m*h^2, FP-fixed vs instantaneous axis, COM 0.4/0.5/0.6.
    sens_strs: list[str] = []
    for w_lbl in ("w2", "w3"):
        ath_s = valid_p.groupby("session", sort=True)[
            [
                f"{w_lbl}_arms_sum_axial_imp",
                f"{w_lbl}_arms_sum_axial_imp_mh2",
                f"{w_lbl}_arms_sum_axial_imp_inst",
                f"{w_lbl}_arms_sum_axial_imp_com40",
                f"{w_lbl}_arms_sum_axial_imp_com60",
            ]
        ].mean()
        r_mh2 = safe_pearson_r(ath_s[f"{w_lbl}_arms_sum_axial_imp"], ath_s[f"{w_lbl}_arms_sum_axial_imp_mh2"])
        r_inst = safe_pearson_r(ath_s[f"{w_lbl}_arms_sum_axial_imp"], ath_s[f"{w_lbl}_arms_sum_axial_imp_inst"])
        d_inst = float(np.mean(ath_s[f"{w_lbl}_arms_sum_axial_imp_inst"] - ath_s[f"{w_lbl}_arms_sum_axial_imp"]))
        d_c40 = float(np.max(np.abs(ath_s[f"{w_lbl}_arms_sum_axial_imp_com40"] - ath_s[f"{w_lbl}_arms_sum_axial_imp"])))
        d_c60 = float(np.max(np.abs(ath_s[f"{w_lbl}_arms_sum_axial_imp_com60"] - ath_s[f"{w_lbl}_arms_sum_axial_imp"])))
        add_check(
            "sensitivity",
            f"{w_lbl}_norm_izz_vs_mh2",
            f"pitcher_mean r={r_mh2:.4f}",
            r_mh2 > 0.90,
            window=w_lbl.upper(),
            n_pitchers=len(ath_s),
            estimate=r_mh2,
        )
        add_check(
            "sensitivity",
            f"{w_lbl}_axis_fp_vs_instantaneous",
            f"pitcher_mean r={r_inst:.4f}, mean_diff={d_inst:+.4f} rad/s",
            r_inst > 0.90,
            window=w_lbl.upper(),
            n_pitchers=len(ath_s),
            estimate=r_inst,
        )
        add_check(
            "sensitivity",
            f"{w_lbl}_thorax_com_40_50_60",
            f"max|com40-50|={d_c40:.4f}, max|com60-50|={d_c60:.4f} rad/s",
            True,
            window=w_lbl.upper(),
            n_pitchers=len(ath_s),
            estimate=max(d_c40, d_c60),
        )
        sens_strs.append(f"{w_lbl.upper()}(r_mh2={r_mh2:.3f}, r_inst={r_inst:.3f}, dCOM={max(d_c40, d_c60):.3f})")

    # ---------------- 5. Descriptive means [pitcher-bootstrap 95% CI] ----------------
    desc_cols = [
        *PRIMARY_METRICS,
        "w2_arms_force_sum_imp",
        "w2_arms_mom_sum_imp",
        "w3_arms_force_sum_imp",
        "w3_arms_mom_sum_imp",
        "w2_arms_sum_axial_imp_mh2",
        "w3_arms_sum_axial_imp_mh2",
    ]
    desc_lookup: dict[str, dict] = {}
    for col in desc_cols:
        sub = valid_p.dropna(subset=[col])
        ath = sub.groupby("session", sort=True)[col].mean()
        mean_b, lo_b, hi_b = boot_mean_ci(ath.to_numpy(float))
        sd_b = float(ath.std(ddof=1)) if len(ath) > 1 else np.nan
        pct_neg_a = 100.0 * float((ath < 0.0).mean()) if len(ath) else np.nan
        pct_neg_p = 100.0 * float((sub[col] < 0.0).mean()) if len(sub) else np.nan
        q25, q50, q75 = (
            np.percentile(sub[col].to_numpy(float), [25, 50, 75]) if len(sub) else (np.nan, np.nan, np.nan)
        )
        r_med = float(sub.loc[sub["p_throws"] == "R", col].median()) if (sub["p_throws"] == "R").any() else np.nan
        l_med = float(sub.loc[sub["p_throws"] == "L", col].median()) if (sub["p_throws"] == "L").any() else np.nan
        is_izz = not col.endswith("_mh2")
        deg_str = f" ({np.degrees(mean_b):+.1f} deg/s)" if (is_izz and np.isfinite(mean_b)) else ""
        val_str = (
            f"mean={mean_b:+.4f} [{lo_b:+.4f},{hi_b:+.4f}]{deg_str} | sd={sd_b:.4f} | "
            f"neg={pct_neg_a:.1f}%a/{pct_neg_p:.1f}%p | med={q50:+.4f} [{q25:+.4f},{q75:+.4f}] | "
            f"R/L_med={r_med:+.4f}/{l_med:+.4f}"
        )
        rec = dict(
            record_type="descriptive",
            category="primary" if col in PRIMARY_METRICS else "component_or_sens",
            window=METRIC_WINDOW.get(col, "other"),
            name=col,
            n_pitches=len(sub),
            n_pitchers=len(ath),
            estimate=mean_b,
            ci_lo=lo_b,
            ci_hi=hi_b,
            value_str=val_str,
            ok=len(sub) > 0,
            note=METRIC_CONVENTIONS[col],
        )
        summary_rows.append(rec)
        desc_lookup[col] = dict(
            mean=mean_b,
            lo=lo_b,
            hi=hi_b,
            deg_s=float(np.degrees(mean_b)) if is_izz else np.nan,
            pct_neg_a=pct_neg_a,
            r_med=r_med,
            l_med=l_med,
            n_p=len(sub),
            n_a=len(ath),
        )

    # ---------------- 6. Full-sample correlations & split-half (seed=43) ----------------
    corr_rows: list[dict] = []

    # Primary: 6 arm-impulse metrics x 3 lag/separation targets
    for metric in PRIMARY_METRICS:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(valid_p, "full", "primary", target, metric))

    # Split-half (sorted sessions, np.random.default_rng(43)): arm-sum vs d1 & vs sep_max in W2 & W3
    sessions_sorted = np.array(sorted(valid_p["session"].astype(str).unique()))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions_sorted)
    half_n = len(sessions_sorted) // 2
    split_groups = [
        ("half_1", sessions_sorted[:half_n]),
        ("half_2", sessions_sorted[half_n:]),
    ]
    for half_name, sess_arr in split_groups:
        sub_half = valid_p[valid_p["session"].isin(sess_arr)]
        for metric in ("w2_arms_sum_axial_imp", "w3_arms_sum_axial_imp"):
            for target in ("d1_wait_angle_10_ms", "sep_max"):
                corr_rows.append(eval_paired_corr_row(sub_half, half_name, "split_half", target, metric))

    # Component check (force-lever vs joint-moment arm sums)
    for metric, _ in COMPONENT_SPECS:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(valid_p, "full", "component_check", target, metric))

    # Normalization sensitivity (m*h^2 arm sums)
    for metric, _ in NORM_SENS_SPECS:
        for target in TARGETS:
            corr_rows.append(eval_paired_corr_row(valid_p, "full", "norm_sensitivity", target, metric))

    # Reference: primary metrics vs pitch speed
    for metric in PRIMARY_METRICS:
        corr_rows.append(eval_paired_corr_row(valid_p, "full", "speed_ref", SPEED_COL, metric))

    corr_cols_order = [
        "sample",
        "section",
        "window",
        "target",
        "metric",
        "metric_convention",
        "n_pitchers",
        "n_pitches",
        "n_pitchers_ge2",
        "r_between",
        "r_between_lo",
        "r_between_hi",
        "p_between",
        "r_within",
        "r_within_lo",
        "r_within_hi",
    ]
    corr_df = pd.DataFrame(corr_rows, columns=corr_cols_order)
    val_summary_df = pd.DataFrame(summary_rows)

    # ---------------- 7. Save outputs (3 CSVs) ----------------
    per_pitch.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")
    val_summary_df.to_csv(OUT_DIR / "validation_and_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------- 8. Compact stdout summary ----------------
    check_rows = [r for r in summary_rows if r["record_type"] == "check"]
    n_pass = sum(1 for r in check_rows if r["ok"])
    failed = [r["name"] for r in check_rows if not r["ok"]]
    print(
        f"Sanity: {n_pass}/{len(check_rows)} PASS (failed={failed}) | "
        f"valid={n_valid_p}p/{n_valid_a}a ({n_r_val}R/{n_l_val}L) | "
        f"excl={len(excl_df)} | q16_max|d|={q16_max_diff:.2e} (n={q16_n}) | norm=rta_izz_kg_m2"
    )
    print(
        f"SignPower: align~tvz R/L={r_align_R:.3f}/{r_align_L:.3f} (w_mean={w_mean_R:+.0f}/{w_mean_L:+.0f}deg/s) | "
        f"FP_BR pwr med_r pitch(F/M)={fpbr_pwr_med['pitch_sh_force'][0]:.3f}/{fpbr_pwr_med['pitch_sh_moment'][0]:.3f}R,"
        f"{fpbr_pwr_med['pitch_sh_force'][1]:.3f}/{fpbr_pwr_med['pitch_sh_moment'][1]:.3f}L "
        f"glove(F/M)={fpbr_pwr_med['glove_sh_force'][0]:.3f}/{fpbr_pwr_med['glove_sh_moment'][0]:.3f}R,"
        f"{fpbr_pwr_med['glove_sh_force'][1]:.3f}/{fpbr_pwr_med['glove_sh_moment'][1]:.3f}L | "
        f"W2(pF/pM/gF/gM)={win_pwr_med['w2_pitch_sh_force']:.2f}/{win_pwr_med['w2_pitch_sh_moment']:.2f}/"
        f"{win_pwr_med['w2_glove_sh_force']:.2f}/{win_pwr_med['w2_glove_sh_moment']:.2f} "
        f"W3={win_pwr_med['w3_pitch_sh_force']:.2f}/{win_pwr_med['w3_pitch_sh_moment']:.2f}/"
        f"{win_pwr_med['w3_glove_sh_force']:.2f}/{win_pwr_med['w3_glove_sh_moment']:.2f}"
    )

    print("Descriptive (N*m*s / thorax_Izz = rad/s; + toward home, - braking; pitcher mean [95% CI]):")
    for col in PRIMARY_METRICS + ["w2_arms_force_sum_imp", "w2_arms_mom_sum_imp", "w3_arms_force_sum_imp", "w3_arms_mom_sum_imp"]:
        d = desc_lookup[col]
        print(
            f"  {col:23s} | {d['mean']:+.4f} [{d['lo']:+.4f},{d['hi']:+.4f}] "
            f"({d['deg_s']:+6.1f} deg/s) | neg={d['pct_neg_a']:5.1f}%a | "
            f"R/L_med={d['r_med']:+.4f}/{d['l_med']:+.4f}"
        )

    print("Correlations (n | d1_10ms btw [CI] / win [CI] | d3_200ms btw/win | sep_max btw [CI] / win [CI]):")
    for metric in PRIMARY_METRICS:
        r_d1 = corr_df[(corr_df["section"] == "primary") & (corr_df["metric"] == metric) & (corr_df["target"] == "d1_wait_angle_10_ms")].iloc[0]
        r_d3 = corr_df[(corr_df["section"] == "primary") & (corr_df["metric"] == metric) & (corr_df["target"] == "d3_wait_abs200_ms")].iloc[0]
        r_sp = corr_df[(corr_df["section"] == "primary") & (corr_df["metric"] == metric) & (corr_df["target"] == "sep_max")].iloc[0]
        print(
            f"  {metric:23s} | {int(r_sp['n_pitches']):3d}p/{int(r_sp['n_pitchers']):3d}a | "
            f"d1 {fmt_ci(r_d1['r_between'], r_d1['r_between_lo'], r_d1['r_between_hi'])} / "
            f"{fmt_ci(r_d1['r_within'], r_d1['r_within_lo'], r_d1['r_within_hi'])} | "
            f"d3 {fmt_val(r_d3['r_between'])}/{fmt_val(r_d3['r_within'])} | "
            f"sep {fmt_ci(r_sp['r_between'], r_sp['r_between_lo'], r_sp['r_between_hi'])} / "
            f"{fmt_ci(r_sp['r_within'], r_sp['r_within_lo'], r_sp['r_within_hi'])}"
        )

    print(f"SplitHalf (seed={SPLIT_SEED}, arms_sum vs d1_wait_angle_10_ms & sep_max):")
    for metric in ("w2_arms_sum_axial_imp", "w3_arms_sum_axial_imp"):
        for target in ("d1_wait_angle_10_ms", "sep_max"):
            sh = corr_df[(corr_df["section"] == "split_half") & (corr_df["metric"] == metric) & (corr_df["target"] == target)]
            h1 = sh[sh["sample"] == "half_1"].iloc[0]
            h2 = sh[sh["sample"] == "half_2"].iloc[0]
            print(
                f"  {metric:21s} vs {target:19s} | "
                f"H1({int(h1['n_pitches'])}p/{int(h1['n_pitchers'])}a) btw={fmt_ci(h1['r_between'], h1['r_between_lo'], h1['r_between_hi'])} win={fmt_val(h1['r_within'])} | "
                f"H2({int(h2['n_pitches'])}p/{int(h2['n_pitchers'])}a) btw={fmt_ci(h2['r_between'], h2['r_between_lo'], h2['r_between_hi'])} win={fmt_val(h2['r_within'])}"
            )

    print(f"Sensitivity: {' | '.join(sens_strs)}")
    print(f"Outputs: {OUT_DIR} (3 CSVs)")


if __name__ == "__main__":
    main()
