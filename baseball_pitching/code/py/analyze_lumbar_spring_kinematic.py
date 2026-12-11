"""Reconstruct framewise lumbar power and test the separation spring hypothesis.

The thorax-side lumbar wrench is obtained from the imported rigid-arm
Newton-Euler model in ``analyze_thorax_budget_kinematic_arms``.  Power at the
lumbar proxy (``thorax_dist``) is

    M_lumbar_on_thorax . (omega_thorax - omega_pelvis)
    + F_lumbar_on_thorax . (v_thorax_dist - v_pelvis_at_thorax_dist).

Thorax frames use ``thorax_prox``, ``thorax_dist`` and ``thorax_ap`` landmark
points.  The thorax long axis is the third axis of the imported q16 basis.
The pelvis proximal point is the same ``thorax_dist`` joint proxy; its velocity
is transported from the existing pelvis COM estimate (hip midpoint plus
0.04 m along the pelvis long axis).  Pelvis angular velocity and left-handed
M R M angle handling are imported from the existing Batch-V pelvis model.
Landmark vectors and all powers remain in lab coordinates.  Long-axis scalar
projections use the project's handedness sign convention.

The primary arm model is rigid at 50% thorax COM.  Point-mass and 40/50/60%
thorax COM variants are sensitivity estimates.  Only summary curves are saved;
raw per-frame arrays are not exported.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_pitching_batch_v as batch_v
import analyze_separation_stretch_shortening as separation
import analyze_thorax_budget_kinematic_arms as thorax
import arm_kinematic_dynamics as arm_kin


ID = batch_v.ID
FP, PKH, BR = batch_v.FP, batch_v.PKH, batch_v.BR
MASS, SPEED = batch_v.MASS, batch_v.SPEED
DATA_DIR = thorax.DATA_DIR
OUT = HERE / "lumbar_spring_kinematic_outputs"
N_BOOT = 2000
BOOT_SEED = 0
PHASE_GRID_PCT = np.arange(0.0, 101.0, 1.0)
MODELS = ("rigid", "point_mass")
COM_FRACTIONS = (0.40, 0.50, 0.60)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"STOP: {message}")


def finite_window(values: np.ndarray, lo: int, hi: int, label: str) -> None:
    if not np.isfinite(np.asarray(values, dtype=float)[lo : hi + 1]).all():
        raise ValueError(f"nonfinite {label} in frames {lo}:{hi}")


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    return separation.pearson_r(x, y)


def regression_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = x - x.mean()
    denom = float(dx @ dx)
    return float(dx @ (y - y.mean()) / denom) if denom > 0.0 else float("nan")


def cluster_bootstrap_stat(
    frame: pd.DataFrame,
    value_col: str,
    statistic,
) -> tuple[float, float, float, int, int]:
    """Pitch-weighted estimate with a session-cluster percentile interval."""
    sub = frame[["session", value_col]].dropna()
    groups = [g[value_col].to_numpy(float) for _, g in sub.groupby("session", sort=True)]
    if not groups or any(len(g) == 0 or not np.isfinite(g).all() for g in groups):
        return float("nan"), float("nan"), float("nan"), len(sub), len(groups)
    estimate = float(statistic(np.concatenate(groups)))
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    boot = np.array(
        [statistic(np.concatenate([groups[i] for i in draw])) for draw in draws],
        dtype=float,
    )
    lo, hi = np.quantile(boot[np.isfinite(boot)], [0.025, 0.975])
    return estimate, float(lo), float(hi), len(sub), len(groups)


def add_stat(
    rows: list[dict],
    *,
    analysis: str,
    model: str,
    com_fraction: float,
    metric: str,
    estimate: float,
    lo: float = np.nan,
    hi: float = np.nan,
    unit: str = "",
    pitches: int = 0,
    sessions: int = 0,
    level: str = "",
    p_value: float = np.nan,
) -> None:
    rows.append(
        {
            "analysis": analysis,
            "model": model,
            "thorax_com_fraction": com_fraction,
            "level": level,
            "metric": metric,
            "estimate": estimate,
            "ci_lo": lo,
            "ci_hi": hi,
            "unit": unit,
            "pitches": pitches,
            "sessions": sessions,
            "p_value": p_value,
            "bootstrap_reps": N_BOOT if np.isfinite(lo) and np.isfinite(hi) else 0,
            "bootstrap_seed": BOOT_SEED,
        }
    )


def add_validation_pitch(
    rows: list[dict],
    *,
    session_pitch: str,
    session: str,
    model: str,
    com_fraction: float,
    window: str,
    metric: str,
    value: float,
    n_frames: int,
    unit: str,
) -> None:
    rows.append(
        {
            "record_type": "pitch",
            "session_pitch": session_pitch,
            "session": session,
            "model": model,
            "thorax_com_fraction": com_fraction,
            "window": window,
            "metric": metric,
            "value": value,
            "n_frames": n_frames,
            "unit": unit,
        }
    )


def summarize_validation(rows: list[dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    output = []
    pitch_rows = frame[frame["record_type"] == "pitch"]
    group_cols = ["model", "thorax_com_fraction", "window", "metric", "unit"]
    for keys, group in pitch_rows.groupby(group_cols, dropna=False, sort=True):
        model, fraction, window, metric, unit = keys
        values = group["value"].dropna().to_numpy(float)
        if not len(values):
            continue
        if metric.startswith("median_"):
            estimate = float(np.median(values))
        elif metric.startswith("mean_"):
            estimate = float(np.mean(values))
        else:
            continue
        output.append(
            {
                "record_type": "aggregate",
                "session_pitch": "",
                "session": "",
                "model": model,
                "thorax_com_fraction": fraction,
                "window": window,
                "metric": metric,
                "value": estimate,
                "n_frames": int(group["n_frames"].sum()),
                "unit": unit,
                "n_pitches": int(group["session_pitch"].nunique()),
            }
        )
    return output


def build_segment_lengths(positions: dict[str, np.ndarray], lo: int, hi: int) -> dict:
    lengths: dict[str, dict[str, float]] = {}
    for side, names in thorax.ARM_POINTS.items():
        result = {}
        for segment, proximal_name, distal_name in zip(
            ("upper_arm", "forearm", "hand"), names, names[1:]
        ):
            distance = np.linalg.norm(
                positions[distal_name][lo : hi + 1] - positions[proximal_name][lo : hi + 1],
                axis=1,
            )
            if not np.isfinite(distance).all() or np.any(distance <= 0.0):
                raise ValueError(f"nonfinite {side} {segment} length in PKH-to-BR")
            result[segment] = float(np.median(distance))
        lengths[side] = result
    return lengths


def model_power(
    ctx: dict,
    pelvis_com: np.ndarray,
    omega_pelvis: np.ndarray,
    *,
    model: str,
    com_fraction: float,
) -> dict[str, np.ndarray]:
    _, variant = thorax._compute_variant(
        ctx, model=model, com_fraction=com_fraction
    )
    t = ctx["time"]
    thorax_dist = ctx["positions"]["thorax_dist"]
    velocity_thorax_joint = arm_kin.gradient(thorax_dist, t)
    velocity_pelvis_com = arm_kin.gradient(pelvis_com, t)
    velocity_pelvis_joint = velocity_pelvis_com + np.cross(
        omega_pelvis, thorax_dist - pelvis_com
    )
    omega_relative = variant["omega"] - omega_pelvis
    hand_sign = 1.0 if ctx["p_throws"] == "R" else -1.0
    long_axis = variant["basis"][:, :, 2] * hand_sign
    moment = variant["required_free_moment_rate"]
    force = variant["thorax_lumbar_force"]
    relative_joint_velocity = velocity_thorax_joint - velocity_pelvis_joint

    moment_long = np.einsum("ij,ij->i", moment, long_axis)
    omega_relative_long = np.einsum("ij,ij->i", omega_relative, long_axis)
    power_long = moment_long * omega_relative_long
    power_rotational = np.einsum("ij,ij->i", moment, omega_relative)
    power_linear = np.einsum("ij,ij->i", force, relative_joint_velocity)
    return {
        "power_long_W": power_long,
        "power_rotational_W": power_rotational,
        "power_linear_W": power_linear,
        "power_total_W": power_rotational + power_linear,
        "omega_relative_long_rad_s": omega_relative_long,
        "moment_long_Nm": moment_long,
        "force_N": force,
        "relative_joint_velocity_m_s": relative_joint_velocity,
        "omega_relative_lab_rad_s": omega_relative,
        "moment_lab_Nm": moment,
        "basis": variant["basis"],
    }


def pelvis_power(
    moment_on_pelvis: np.ndarray,
    force_on_pelvis: np.ndarray,
    power_context: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    hand_sign = power_context["hand_sign"]
    long_axis = power_context["basis"][:, :, 2] * hand_sign
    omega_relative = power_context["omega_relative_lab_rad_s"]
    relative_velocity = power_context["relative_joint_velocity_m_s"]
    moment_on_thorax = -moment_on_pelvis
    force_on_thorax = -force_on_pelvis
    moment_long = np.einsum("ij,ij->i", moment_on_thorax, long_axis)
    omega_long = np.einsum("ij,ij->i", omega_relative, long_axis)
    p_long = moment_long * omega_long
    p_rot = np.einsum("ij,ij->i", moment_on_thorax, omega_relative)
    p_lin = np.einsum("ij,ij->i", force_on_thorax, relative_velocity)
    return {"long_W": p_long, "total_W": p_rot + p_lin}


def add_window_validation(
    rows: list[dict],
    *,
    session_pitch: str,
    session: str,
    model: str,
    com_fraction: float,
    window: str,
    top_long: np.ndarray,
    pelvis_long: np.ndarray,
    top_total: np.ndarray,
    pelvis_total: np.ndarray,
    lo: int,
    hi: int,
    mass: float,
) -> None:
    n = hi - lo + 1
    for metric, value, unit in (
        ("median_r_long_axis_topdown_vs_pelvis", corr(top_long[lo : hi + 1], pelvis_long[lo : hi + 1]), "r"),
        (
            "mean_long_axis_power_difference_topdown_minus_pelvis",
            float(np.mean((top_long[lo : hi + 1] - pelvis_long[lo : hi + 1]) / mass)),
            "W/kg",
        ),
        ("median_r_total_power_topdown_vs_pelvis", corr(top_total[lo : hi + 1], pelvis_total[lo : hi + 1]), "r"),
        (
            "mean_total_power_difference_topdown_minus_pelvis",
            float(np.mean((top_total[lo : hi + 1] - pelvis_total[lo : hi + 1]) / mass)),
            "W/kg",
        ),
    ):
        add_validation_pitch(
            rows,
            session_pitch=session_pitch,
            session=session,
            model=model,
            com_fraction=com_fraction,
            window=window,
            metric=metric,
            value=value,
            n_frames=n,
            unit=unit,
        )


def association_stats(
    data: pd.DataFrame,
    *,
    model: str,
    fraction: float,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
) -> list[dict]:
    output = []
    sub = data[["session", x_col, y_col]].dropna().copy()
    sub = sub.rename(columns={x_col: "_x", y_col: "_y"})
    if sub.empty:
        return output
    for level in ("between", "within"):
        row = separation.bootstrap_corr(
            sub,
            "_x",
            "_y",
            level=level,
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )
        output.append(
            {
                "model": model,
                "thorax_com_fraction": fraction,
                "x": x_label,
                "y": y_label,
                "x_col": x_col,
                "y_col": y_col,
                "metric_pair": f"{x_label}__vs__{y_label}",
                "level": level,
                "estimate": row["r"],
                "ci_lo": row["ci_lo"],
                "ci_hi": row["ci_hi"],
                "p_value": row["p_value"],
                "pitches": row["n_pitches"],
                "sessions": row["n_pitchers"],
            }
        )
    return output


def make_split_rows(
    data: pd.DataFrame,
    full_associations: list[dict],
) -> list[dict]:
    sessions = np.array(sorted(data["session"].dropna().unique()), dtype=object)
    halves = np.array_split(np.random.default_rng(BOOT_SEED).permutation(sessions), 2)
    membership = {session: "half1" for session in halves[0]}
    membership.update({session: "half2" for session in halves[1]})
    split_rows = []
    for full in full_associations:
        if not (np.isfinite(full["ci_lo"]) and np.isfinite(full["ci_hi"])):
            continue
        if not (full["ci_lo"] > 0.0 or full["ci_hi"] < 0.0):
            continue
        for half_name in ("half1", "half2"):
            sessions_in_half = {s for s, label in membership.items() if label == half_name}
            part = data[data["session"].isin(sessions_in_half)]
            x_col = full["x_col"]
            y_col = full["y_col"]
            sub = part[["session", x_col, y_col]].dropna().rename(
                columns={x_col: "_x", y_col: "_y"}
            )
            row = separation.bootstrap_corr(
                sub,
                "_x",
                "_y",
                level=full["level"],
                split_label=half_name,
                n_boot=N_BOOT,
                seed=BOOT_SEED,
            )
            split_rows.append(
                {
                    "metric_pair": full["metric_pair"],
                    "model": full["model"],
                    "thorax_com_fraction": full["thorax_com_fraction"],
                    "level": full["level"],
                    "split": half_name,
                    "full_r": full["estimate"],
                    "full_ci_lo": full["ci_lo"],
                    "full_ci_hi": full["ci_hi"],
                    "split_r": row["r"],
                    "split_ci_lo": row["ci_lo"],
                    "split_ci_hi": row["ci_hi"],
                    "pitches": row["n_pitches"],
                    "sessions": row["n_pitchers"],
                    "half2_ci_excludes_zero": bool(
                        half_name == "half2"
                        and (row["ci_lo"] > 0.0 or row["ci_hi"] < 0.0)
                    ),
                    "sign_agrees_with_full": bool(
                        np.isfinite(row["r"])
                        and np.sign(row["r"]) == np.sign(full["estimate"])
                    ),
                    "bootstrap_reps": N_BOOT,
                    "bootstrap_seed": BOOT_SEED,
                }
            )
    by_key = ["metric_pair", "model", "thorax_com_fraction", "level"]
    if split_rows:
        split_frame = pd.DataFrame(split_rows)
        for _, pair in split_frame.groupby(by_key, sort=False):
            half1 = pair[pair["split"] == "half1"]
            half2 = pair[pair["split"] == "half2"]
            if len(half1) and len(half2):
                passed = bool(
                    half1.iloc[0]["sign_agrees_with_full"]
                    and half2.iloc[0]["sign_agrees_with_full"]
                    and half2.iloc[0]["half2_ci_excludes_zero"]
                )
                split_frame.loc[pair.index, "pass"] = passed
        return split_frame.to_dict("records")
    return split_rows


def main() -> None:
    required_paths = [
        DATA_DIR / "full_sig" / "landmarks.csv",
        DATA_DIR / "full_sig" / "joint_angles.csv",
        DATA_DIR / "full_sig" / "energy_flow.csv",
        DATA_DIR / "full_sig" / "forces_moments.csv",
        DATA_DIR / "poi" / "poi_metrics.csv",
        DATA_DIR / "metadata.csv",
        DATA_DIR / "poi" / "thorax_inertia_estimates.csv",
        HERE / "pelvis_rotation_force_lever_outputs" / "checks.csv",
        HERE / "pelvis_rotation_sources_outputs" / "checks.csv",
    ]
    for path in required_paths:
        require(path.exists(), f"missing required input file: {path}")

    poi_raw = batch_v.load("poi/poi_metrics.csv", "session", SPEED, "p_throws", FP)
    metadata = batch_v.load("metadata.csv", MASS)
    poi = poi_raw.merge(metadata, on=ID, validate="one_to_one").set_index(ID, verify_integrity=True)
    require(poi["p_throws"].isin(["R", "L"]).all(), "p_throws must be R or L for every pitch")
    require(np.isfinite(poi[MASS].to_numpy(float)).all() and (poi[MASS] > 0).all(), "invalid session mass")

    props = pd.read_csv(
        DATA_DIR / "poi" / "thorax_inertia_estimates.csv",
        usecols=["session", "body_mass_kg", "rta_mass_kg", "rta_ixx_kg_m2", "rta_iyy_kg_m2", "rta_izz_kg_m2"],
    ).set_index("session", verify_integrity=True)
    require(np.isfinite(props.to_numpy(float)).all(), "nonfinite thorax mass or inertia")
    require((props[["rta_mass_kg", "rta_ixx_kg_m2", "rta_iyy_kg_m2", "rta_izz_kg_m2"]] > 0).all().all(),
            "nonpositive thorax mass or inertia")

    landmark_points = (
        *thorax.THORAX_POINTS,
        *(name for points in thorax.ARM_POINTS.values() for name in points),
    )
    geometry = thorax.groups("landmarks", PKH, FP, BR, *batch_v.arm.xyz(*landmark_points))
    separation_groups = thorax.groups("joint_angles", *batch_v.arm.xyz("torso_pelvis_angle"))
    energy_groups = thorax.groups("energy_flow", "MER_time", "thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr")
    pelvis_inputs = {
        sp: (g, angle, kinetics, energy, checks)
        for sp, g, angle, kinetics, energy, checks in batch_v.pelvis_inputs()
    }
    expected_ids = set(poi.index.astype(str))
    for name, groups in (
        ("landmarks", geometry),
        ("joint_angles", separation_groups),
        ("energy_flow", energy_groups),
        ("Batch-V pelvis inputs", pelvis_inputs),
    ):
        require(set(groups) == expected_ids, f"{name} session_pitch coverage differs from POI/metadata")

    OUT.mkdir(exist_ok=True)
    per_pitch_rows: list[dict] = []
    excluded_rows: list[dict] = []
    validation_rows: list[dict] = []
    curve_store: dict[tuple[str, float], list[dict[str, np.ndarray]]] = {}

    for sp in sorted(expected_ids):
        prow = poi.loc[sp]
        mass = float(prow[MASS])
        hand = str(prow["p_throws"])
        try:
            g = geometry[sp].sort_values("time").reset_index(drop=True)
            sg = separation_groups[sp].sort_values("time").reset_index(drop=True)
            eg = energy_groups[sp].sort_values("time").reset_index(drop=True)
            pg, pelvis_angle, hip_kinetics, _, checks = pelvis_inputs[sp]
            pg = pg.sort_values("time").reset_index(drop=True)
            pelvis_angle = pelvis_angle.sort_values("time").reset_index(drop=True)
            hip_kinetics = hip_kinetics.sort_values("time").reset_index(drop=True)
            t, events = thorax._event_indices(g)
            pkh_ix, fp_ix, br_ix = (events[name] for name in (PKH, FP, BR))
            require(np.array_equal(t, sg["time"].to_numpy(float)), f"{sp}: joint-angle times differ from landmarks")
            require(np.array_equal(t, eg["time"].to_numpy(float)), f"{sp}: energy-flow times differ from landmarks")
            require(np.array_equal(t, pg["time"].to_numpy(float)), f"{sp}: pelvis landmark times differ")
            require(np.array_equal(t, pelvis_angle["time"].to_numpy(float)), f"{sp}: pelvis-angle times differ")
            require(np.array_equal(t, hip_kinetics["time"].to_numpy(float)), f"{sp}: hip-kinetic times differ")
            if abs(float(g[FP].iloc[0]) - float(prow[FP])) > thorax.MARKER_TOL_S:
                raise ValueError(f"full-signal fp_poi_time differs from POI ({g[FP].iloc[0]} vs {prow[FP]})")
            if not (np.isfinite(t).all() and np.all(np.diff(t) > 0)):
                raise ValueError("nonfinite or nonmonotonic marker time")
            if abs(float(np.mean(np.diff(t))) - 1.0 / arm_kin.SAMPLE_HZ) > 5e-5:
                raise ValueError(f"marker sampling is not 360 Hz: mean dt={np.mean(np.diff(t)):.8f}s")
            session_key = prow["session"]
            if session_key not in props.index:
                raise ValueError(f"missing thorax inertia estimate for session {prow['session']}")
            if float(props.at[session_key, "body_mass_kg"]) != mass:
                raise ValueError("metadata body mass differs from thorax inertia table")
            if float(eg["MER_time"].iloc[0]) != float(eg["MER_time"].iloc[-1]):
                raise ValueError("MER_time changes within pitch")

            positions = {name: batch_v.arm.point(g, name) for name in landmark_points}
            segment_lengths = build_segment_lengths(positions, pkh_ix, br_ix)
            inertia_diag = props.loc[
                session_key, ["rta_ixx_kg_m2", "rta_iyy_kg_m2", "rta_izz_kg_m2"]
            ].to_numpy(float)
            ctx = {
                "session_pitch": sp,
                "session": str(session_key),
                "p_throws": hand,
                "body_mass_kg": mass,
                "thorax_mass_kg": float(props.at[session_key, "rta_mass_kg"]),
                "inertia_diag": inertia_diag,
                "time": t,
                "events": events,
                "q16_ix": None,
                "pkh_fp_ix": None,
                "positions": positions,
                "segment_lengths_m": segment_lengths,
            }
            pelvis_result = thorax._pelvis_side_lumbar(
                pg, pelvis_angle, hip_kinetics, checks, hand, mass
            )
            (
                pelvis_force_q16,
                pelvis_moment_q16,
                pelvis_force_batch_v,
                pelvis_moment_batch_v,
                _,
                _,
                _,
            ) = pelvis_result
            _, pelvis_rotation, omega_pelvis, pelvis_axis_cosine = batch_v.arm.pelvis_frames(
                pg.join(pelvis_angle[batch_v.arm.xyz("pelvis_angle")]), hand
            )
            if abs(pelvis_axis_cosine) < 0.99:
                raise ValueError(f"pelvis frame vs hip axis cosine is {pelvis_axis_cosine:.4f}")
            hips = [batch_v.arm.point(pg, f"{side}_hip") for side in ("rear", "lead")]
            pelvis_com = (hips[0] + hips[1]) / 2.0 + 0.04 * pelvis_rotation[:, :, 2]

            sep = sg["torso_pelvis_angle_z"].to_numpy(float)
            finite_window(sep, pkh_ix, br_ix, "torso_pelvis_angle_z")
            i_max = pkh_ix + int(np.argmax(sep[pkh_ix : br_ix + 1]))
            max_sep_time = float(t[i_max])
            mer_time = float(eg["MER_time"].iloc[0])
            mer_pct = 100.0 * (mer_time - t[pkh_ix]) / (t[br_ix] - t[pkh_ix])
            hand_sign = 1.0 if hand == "R" else -1.0

            variant_powers: dict[tuple[str, float], dict[str, np.ndarray]] = {}
            for model in MODELS:
                for fraction in COM_FRACTIONS:
                    power = model_power(
                        ctx,
                        pelvis_com,
                        omega_pelvis,
                        model=model,
                        com_fraction=fraction,
                    )
                    for key in ("power_long_W", "power_rotational_W", "power_linear_W", "power_total_W"):
                        finite_window(power[key], pkh_ix, br_ix, f"{model} {key}")
                    power["hand_sign"] = hand_sign
                    power["long_axis_pelvis_q16_W"] = np.full(len(t), np.nan)
                    power["total_pelvis_q16_W"] = np.full(len(t), np.nan)
                    power["long_axis_pelvis_batch_v_W"] = np.full(len(t), np.nan)
                    power["total_pelvis_batch_v_W"] = np.full(len(t), np.nan)
                    pelvis_q16 = pelvis_power(pelvis_moment_q16, pelvis_force_q16, power)
                    pelvis_bv = pelvis_power(pelvis_moment_batch_v, pelvis_force_batch_v, power)
                    power["long_axis_pelvis_q16_W"] = pelvis_q16["long_W"]
                    power["total_pelvis_q16_W"] = pelvis_q16["total_W"]
                    power["long_axis_pelvis_batch_v_W"] = pelvis_bv["long_W"]
                    power["total_pelvis_batch_v_W"] = pelvis_bv["total_W"]
                    variant_powers[(model, fraction)] = power

            primary = variant_powers[("rigid", 0.50)]
            omega_rel_deg_s = np.degrees(primary["omega_relative_long_rad_s"])
            sep_rate_deg_s = arm_kin.gradient(sep, t)
            finite_window(omega_rel_deg_s, pkh_ix, br_ix, "relative long-axis angular velocity")
            finite_window(sep_rate_deg_s, pkh_ix, br_ix, "separation angular velocity")
            r_angle = corr(omega_rel_deg_s[pkh_ix : br_ix + 1], sep_rate_deg_s[pkh_ix : br_ix + 1])
            slope_angle = regression_slope(
                sep_rate_deg_s[pkh_ix : br_ix + 1], omega_rel_deg_s[pkh_ix : br_ix + 1]
            )
            add_validation_pitch(
                validation_rows,
                session_pitch=sp,
                session=str(prow["session"]),
                model="rigid",
                com_fraction=0.50,
                window="PKH-BR",
                metric="median_r_relative_long_axis_omega_vs_d_separation_dt",
                value=r_angle,
                n_frames=br_ix - pkh_ix + 1,
                unit="r",
            )
            add_validation_pitch(
                validation_rows,
                session_pitch=sp,
                session=str(prow["session"]),
                model="rigid",
                com_fraction=0.50,
                window="PKH-BR",
                metric="median_slope_relative_long_axis_omega_deg_s_on_separation_rate_deg_s",
                value=slope_angle,
                n_frames=br_ix - pkh_ix + 1,
                unit="deg/s per deg/s",
            )

            row = {
                ID: sp,
                "session": str(prow["session"]),
                "p_throws": hand,
                "pitch_speed_mph": float(prow[SPEED]),
                "session_mass_kg": mass,
                "pkh_time": float(t[pkh_ix]),
                "fp_poi_time": float(t[fp_ix]),
                "mer_time": mer_time,
                "br_time": float(t[br_ix]),
                "mer_phase_pct_pkh_br": mer_pct,
                "separation_opening_start_time": float(t[pkh_ix]),
                "max_separation_time": max_sep_time,
                "max_separation_phase_pct_pkh_br": 100.0 * (max_sep_time - t[pkh_ix]) / (t[br_ix] - t[pkh_ix]),
                "separation_at_pkh_deg": float(sep[pkh_ix]),
                "max_separation_deg": float(sep[i_max]),
                "opening_duration_ms": 1000.0 * (max_sep_time - t[pkh_ix]),
                "closing_duration_ms": 1000.0 * (t[br_ix] - max_sep_time),
                "relative_long_axis_omega_sep_rate_r": r_angle,
                "relative_long_axis_omega_on_sep_rate_slope": slope_angle,
            }

            for (model, fraction), power in variant_powers.items():
                tag = f"{model}_com{int(round(fraction * 100))}"
                p_long = power["power_long_W"] / mass
                p_total = power["power_total_W"] / mass
                row[f"{tag}_W_open_long_J_kg"] = separation.integrate_signed(
                    t[pkh_ix : i_max + 1], p_long[pkh_ix : i_max + 1]
                )
                row[f"{tag}_W_close_long_J_kg"] = separation.integrate_signed(
                    t[i_max : br_ix + 1], p_long[i_max : br_ix + 1]
                )
                row[f"{tag}_W_open_total_J_kg"] = separation.integrate_signed(
                    t[pkh_ix : i_max + 1], p_total[pkh_ix : i_max + 1]
                )
                row[f"{tag}_W_close_total_J_kg"] = separation.integrate_signed(
                    t[i_max : br_ix + 1], p_total[i_max : br_ix + 1]
                )
                segment_sum = (
                    eg["thorax_prox_seg_pwr"].to_numpy(float)
                    + eg["pelvis_thorax_seg_pwr"].to_numpy(float)
                )
                lo, hi = pkh_ix, br_ix
                if not np.isfinite(segment_sum[fp_ix : br_ix + 1]).all():
                    row[f"{tag}_post_fp_segment_sum_r"] = np.nan
                else:
                    row[f"{tag}_post_fp_segment_sum_r"] = corr(
                        power["power_total_W"][fp_ix : br_ix + 1] / mass,
                        segment_sum[fp_ix : br_ix + 1] / mass,
                    )
                neg_ix = np.flatnonzero(power["power_long_W"][lo : hi + 1] < 0.0) + lo
                row[f"{tag}_negative_long_power_frame_count"] = int(len(neg_ix))
                if len(neg_ix):
                    offsets_ms = (t[neg_ix] - max_sep_time) * 1000.0
                    row[f"{tag}_negative_power_offset_median_ms"] = float(np.median(offsets_ms))
                    row[f"{tag}_negative_power_offset_q25_ms"] = float(np.quantile(offsets_ms, 0.25))
                    row[f"{tag}_negative_power_offset_q75_ms"] = float(np.quantile(offsets_ms, 0.75))
                    row[f"{tag}_negative_power_fraction_before_max"] = float(np.mean(offsets_ms < 0.0))
                else:
                    row[f"{tag}_negative_power_offset_median_ms"] = np.nan
                    row[f"{tag}_negative_power_offset_q25_ms"] = np.nan
                    row[f"{tag}_negative_power_offset_q75_ms"] = np.nan
                    row[f"{tag}_negative_power_fraction_before_max"] = np.nan

                if model == "rigid" and fraction == 0.50:
                    curve_store.setdefault((model, fraction), []).append(
                        {
                            "power_long_W_kg": p_long[pkh_ix : br_ix + 1],
                            "power_rotational_W_kg": power["power_rotational_W"][pkh_ix : br_ix + 1] / mass,
                            "power_linear_W_kg": power["power_linear_W"][pkh_ix : br_ix + 1] / mass,
                            "power_total_W_kg": p_total[pkh_ix : br_ix + 1],
                            "time_s": t[pkh_ix : br_ix + 1],
                            "pkh_time": t[pkh_ix],
                            "br_time": t[br_ix],
                            "mer_pct": mer_pct if 0.0 <= mer_pct <= 100.0 else np.nan,
                        }
                    )

                add_window_validation(
                    validation_rows,
                    session_pitch=sp,
                    session=str(prow["session"]),
                    model=model,
                    com_fraction=fraction,
                    window="PKH-FP_BATCH_V",
                    top_long=power["power_long_W"],
                    pelvis_long=power["long_axis_pelvis_batch_v_W"],
                    top_total=power["power_total_W"],
                    pelvis_total=power["total_pelvis_batch_v_W"],
                    lo=pkh_ix,
                    hi=fp_ix,
                    mass=mass,
                )
                add_window_validation(
                    validation_rows,
                    session_pitch=sp,
                    session=str(prow["session"]),
                    model=model,
                    com_fraction=fraction,
                    window="FP-BR_Q16_EXISTING",
                    top_long=power["power_long_W"],
                    pelvis_long=power["long_axis_pelvis_q16_W"],
                    top_total=power["power_total_W"],
                    pelvis_total=power["total_pelvis_q16_W"],
                    lo=fp_ix,
                    hi=br_ix,
                    mass=mass,
                )

                if not np.isfinite(segment_sum[fp_ix : br_ix + 1]).all():
                    if model == "rigid" and fraction == 0.50:
                        excluded_rows.append(
                            {"scope": "post_fp_segment_sum_context", ID: sp,
                             "reason": "missing thorax_prox_seg_pwr or pelvis_thorax_seg_pwr in FP-BR"}
                        )
                else:
                    add_validation_pitch(
                        validation_rows,
                        session_pitch=sp,
                        session=str(prow["session"]),
                        model=model,
                        com_fraction=fraction,
                        window="FP-BR_CONTEXT_ONLY",
                        metric="median_r_total_vs_segment_end_power_sum",
                        value=row[f"{tag}_post_fp_segment_sum_r"],
                        n_frames=br_ix - fp_ix + 1,
                        unit="r",
                    )
                    add_validation_pitch(
                        validation_rows,
                        session_pitch=sp,
                        session=str(prow["session"]),
                        model=model,
                        com_fraction=fraction,
                        window="FP-BR_CONTEXT_ONLY",
                        metric="mean_total_minus_segment_end_power_sum",
                        value=float(np.mean(
                            power["power_total_W"][fp_ix : br_ix + 1] / mass
                            - segment_sum[fp_ix : br_ix + 1] / mass
                        )),
                        n_frames=br_ix - fp_ix + 1,
                        unit="W/kg",
                    )

            per_pitch_rows.append(row)
        except (ValueError, KeyError, AssertionError, FloatingPointError, np.linalg.LinAlgError) as exc:
            excluded_rows.append({"scope": "primary_analysis", ID: sp, "reason": str(exc)})

    per_pitch = pd.DataFrame(per_pitch_rows)
    if per_pitch.empty:
        excluded = pd.DataFrame(excluded_rows, columns=["scope", ID, "reason"])
        excluded.to_csv(OUT / "excluded.csv", index=False, encoding="utf-8-sig")
        reasons = excluded["reason"].value_counts().head(5).to_dict() if not excluded.empty else {}
        raise SystemExit(f"STOP: no pitches passed the PKH-to-BR kinematic analysis; reasons={reasons}")
    per_pitch.to_csv(OUT / "per_pitch.csv", index=False, encoding="utf-8-sig")
    excluded = pd.DataFrame(excluded_rows, columns=["scope", ID, "reason"])
    excluded.to_csv(OUT / "excluded.csv", index=False, encoding="utf-8-sig")

    stats_rows: list[dict] = []
    association_rows: list[dict] = []
    for model in MODELS:
        for fraction in COM_FRACTIONS:
            tag = f"{model}_com{int(round(fraction * 100))}"
            w_open = f"{tag}_W_open_long_J_kg"
            w_close = f"{tag}_W_close_long_J_kg"
            negative = f"{tag}_negative_open"
            absorption = f"{tag}_W_open_absorption_J_kg"
            per_pitch[negative] = per_pitch[w_open] < 0.0
            per_pitch[absorption] = -per_pitch[w_open]
            for metric, col, statistic, unit in (
                ("mean_W_open_long", w_open, np.mean, "J/kg"),
                ("mean_W_close_long", w_close, np.mean, "J/kg"),
                ("fraction_W_open_negative", negative, np.mean, "fraction"),
            ):
                est, lo, hi, n_pitch, n_session = cluster_bootstrap_stat(per_pitch, col, statistic)
                add_stat(
                    stats_rows,
                    analysis="spring_work",
                    model=model,
                    com_fraction=fraction,
                    metric=metric,
                    estimate=est,
                    lo=lo,
                    hi=hi,
                    unit=unit,
                    pitches=n_pitch,
                    sessions=n_session,
                )

            pair_specs = (
                ("W_open_absorption", absorption, w_close, "-W_open", "W_close"),
                ("W_close_vs_speed", w_close, "pitch_speed_mph", "W_close", "pitch_speed_mph"),
                ("W_open_absorption_vs_speed", absorption, "pitch_speed_mph", "-W_open", "pitch_speed_mph"),
            )
            for _name, x_col, y_col, x_label, y_label in pair_specs:
                new_rows = association_stats(
                    per_pitch,
                    model=model,
                    fraction=fraction,
                    x_col=x_col,
                    y_col=y_col,
                    x_label=x_label,
                    y_label=y_label,
                )
                association_rows.extend(new_rows)
                for rrow in new_rows:
                    add_stat(
                        stats_rows,
                        analysis="association",
                        model=model,
                        com_fraction=fraction,
                        metric=rrow["metric_pair"],
                        estimate=rrow["estimate"],
                        lo=rrow["ci_lo"],
                        hi=rrow["ci_hi"],
                        unit="r",
                        pitches=rrow["pitches"],
                        sessions=rrow["sessions"],
                        level=rrow["level"],
                        p_value=rrow["p_value"],
                    )

            neg_timing = per_pitch[f"{tag}_negative_power_offset_median_ms"].dropna().to_numpy(float)
            if len(neg_timing):
                for metric, value in (
                    ("median_negative_power_frame_offset_from_max_sep_ms", float(np.median(neg_timing))),
                    ("negative_power_frame_offset_q25_ms", float(np.quantile(neg_timing, 0.25))),
                    ("negative_power_frame_offset_q75_ms", float(np.quantile(neg_timing, 0.75))),
                ):
                    add_stat(
                        stats_rows,
                        analysis="negative_power_timing",
                        model=model,
                        com_fraction=fraction,
                        metric=metric,
                        estimate=value,
                        unit="ms",
                        pitches=len(neg_timing),
                        sessions=per_pitch.loc[
                            per_pitch[f"{tag}_negative_power_offset_median_ms"].notna(), "session"
                        ].nunique(),
                    )

    split_rows = make_split_rows(per_pitch, association_rows)
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(OUT / "stats.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(split_rows).to_csv(
        OUT / "split.csv",
        index=False,
        encoding="utf-8-sig",
        columns=[
            "metric_pair", "model", "thorax_com_fraction", "level", "split", "full_r",
            "full_ci_lo", "full_ci_hi", "split_r", "split_ci_lo", "split_ci_hi", "pitches",
            "sessions", "half2_ci_excludes_zero", "sign_agrees_with_full", "pass",
            "bootstrap_reps", "bootstrap_seed",
        ],
    )

    validation_rows.extend(summarize_validation(validation_rows))
    validation = pd.DataFrame(validation_rows)
    validation.to_csv(OUT / "validation.csv", index=False, encoding="utf-8-sig")

    curve_rows = []
    for (model, fraction), pitches in curve_store.items():
        arrays: dict[str, list[np.ndarray]] = {}
        mer_values = []
        for pitch in pitches:
            phase = 100.0 * (pitch["time_s"] - pitch["pkh_time"]) / (pitch["br_time"] - pitch["pkh_time"])
            mer_values.append(pitch["mer_pct"])
            for key in ("power_long_W_kg", "power_rotational_W_kg", "power_linear_W_kg", "power_total_W_kg"):
                arrays.setdefault(key, []).append(np.interp(PHASE_GRID_PCT, phase, pitch[key]))
        mer = np.asarray(mer_values, dtype=float)
        mer = mer[np.isfinite(mer)]
        mer_q25, mer_median, mer_q75 = (
            np.quantile(mer, [0.25, 0.50, 0.75]) if len(mer) else (np.nan, np.nan, np.nan)
        )
        for key, samples in arrays.items():
            matrix = np.stack(samples)
            mean = matrix.mean(axis=0)
            q25, q75 = np.quantile(matrix, [0.25, 0.75], axis=0)
            for i, phase in enumerate(PHASE_GRID_PCT):
                curve_rows.append(
                    {
                        "model": model,
                        "thorax_com_fraction": fraction,
                        "phase_pct_pkh_br": phase,
                        "quantity": key,
                        "mean": mean[i],
                        "q25": q25[i],
                        "q75": q75[i],
                        "pitches": matrix.shape[0],
                        "mer_phase_median_pct": mer_median,
                        "mer_phase_q25_pct": mer_q25,
                        "mer_phase_q75_pct": mer_q75,
                        "mer_pitch_count": len(mer),
                    }
                )
    pd.DataFrame(curve_rows).to_csv(
        OUT / "power_timeseries_summary.csv", index=False, encoding="utf-8-sig"
    )

    pre = validation[
        (validation["record_type"] == "aggregate")
        & (validation["model"] == "rigid")
        & (validation["thorax_com_fraction"] == 0.50)
        & (validation["window"] == "PKH-FP_BATCH_V")
    ]
    pre_r = pre.loc[
        pre["metric"] == "median_r_long_axis_topdown_vs_pelvis", "value"
    ]
    pre_diff = pre.loc[
        pre["metric"] == "mean_long_axis_power_difference_topdown_minus_pelvis", "value"
    ]
    angle_r = validation.loc[
        (validation["record_type"] == "aggregate")
        & (validation["metric"] == "median_r_relative_long_axis_omega_vs_d_separation_dt"),
        "value",
    ]
    angle_slope = validation.loc[
        (validation["record_type"] == "aggregate")
        & (validation["metric"] == "median_slope_relative_long_axis_omega_deg_s_on_separation_rate_deg_s"),
        "value",
    ]
    post_fp_r = validation.loc[
        (validation["record_type"] == "aggregate")
        & (validation["model"] == "rigid")
        & (validation["thorax_com_fraction"] == 0.50)
        & (validation["window"] == "FP-BR_Q16_EXISTING")
        & (validation["metric"] == "median_r_long_axis_topdown_vs_pelvis"),
        "value",
    ]
    segment_context = validation.loc[
        (validation["record_type"] == "aggregate")
        & (validation["model"] == "rigid")
        & (validation["thorax_com_fraction"] == 0.50)
        & (validation["window"] == "FP-BR_CONTEXT_ONLY")
        & (validation["metric"] == "median_r_total_vs_segment_end_power_sum"),
        "value",
    ]
    segment_context_diff = validation.loc[
        (validation["record_type"] == "aggregate")
        & (validation["model"] == "rigid")
        & (validation["thorax_com_fraction"] == 0.50)
        & (validation["window"] == "FP-BR_CONTEXT_ONLY")
        & (validation["metric"] == "mean_total_minus_segment_end_power_sum"),
        "value",
    ]
    primary_stats = stats[
        (stats["model"] == "rigid") & (stats["thorax_com_fraction"] == 0.50)
    ]
    w_open_row = primary_stats[primary_stats["metric"] == "mean_W_open_long"]
    w_close_row = primary_stats[primary_stats["metric"] == "mean_W_close_long"]
    frac_row = primary_stats[primary_stats["metric"] == "fraction_W_open_negative"]
    pre_r_val = float(pre_r.iloc[0]) if len(pre_r) else float("nan")
    pre_diff_val = float(pre_diff.iloc[0]) if len(pre_diff) else float("nan")
    angle_r_val = float(angle_r.iloc[0]) if len(angle_r) else float("nan")
    angle_slope_val = float(angle_slope.iloc[0]) if len(angle_slope) else float("nan")
    post_fp_r_val = float(post_fp_r.iloc[0]) if len(post_fp_r) else float("nan")
    segment_context_r = float(segment_context.iloc[0]) if len(segment_context) else float("nan")
    segment_context_diff_val = float(segment_context_diff.iloc[0]) if len(segment_context_diff) else float("nan")
    pre_fp_gate = np.isfinite(pre_r_val) and pre_r_val >= 0.5
    angle_sign_matches = np.isfinite(angle_r_val) and angle_r_val > 0.0 and angle_slope_val > 0.0
    post_fp_gate = np.isfinite(post_fp_r_val) and post_fp_r_val >= 0.5
    interpretation = "TESTABLE" if pre_fp_gate and angle_sign_matches and post_fp_gate else "DESCRIPTIVE_ONLY"
    print(
        f"VALIDATION pre-FP rigid COM50 long-axis median_pitch_r={pre_r_val:.3f}; "
        f"mean_difference={pre_diff_val:.4f} W/kg; n={int(pre['n_pitches'].max()) if len(pre) and 'n_pitches' in pre else len(per_pitch)}"
    )
    print(
        f"VALIDATION relative_omega_vs_d_separation median_pitch_r={angle_r_val:.3f}; "
        f"median_scale_slope={angle_slope_val:.3f}"
    )
    print(f"VALIDATION post-FP Q16 pelvis-side long-axis median_pitch_r={post_fp_r_val:.3f}")
    print(
        f"CONTEXT post-FP total_vs_segment_end_sum median_pitch_r={segment_context_r:.3f}; "
        f"mean_difference={segment_context_diff_val:.3f} W/kg"
    )
    if len(w_open_row) and len(w_close_row) and len(frac_row):
        wo, wc, fn = w_open_row.iloc[0], w_close_row.iloc[0], frac_row.iloc[0]
        print(
            f"SPRING rigid COM50 W_open={wo.estimate:.4f} [{wo.ci_lo:.4f},{wo.ci_hi:.4f}] J/kg; "
            f"W_close={wc.estimate:.4f} [{wc.ci_lo:.4f},{wc.ci_hi:.4f}] J/kg; "
            f"fraction_W_open_negative={fn.estimate:.3f} [{fn.ci_lo:.3f},{fn.ci_hi:.3f}]"
        )
    print(
        f"SPRING_INTERPRETATION={interpretation}; preFP_gate={'PASS' if pre_fp_gate else 'FAIL'}; "
        f"angular_sign={'PASS' if angle_sign_matches else 'FAIL'}; "
        f"postFP_gate={'PASS' if post_fp_gate else 'FAIL'}; "
        f"analyzed={len(per_pitch)} pitches/{per_pitch['session'].nunique()} sessions; excluded={len(excluded_rows)}"
    )
    print(f"Wrote six requested CSVs to {OUT}")


if __name__ == "__main__":
    main()
