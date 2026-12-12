from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "baseball_pitching" / "data"
OUT_DIR = ROOT / "baseball_pitching" / "code" / "py" / "pelvis_rotation_timing_fp_poi_outputs"

ANGLE_PATH = DATA_DIR / "full_sig" / "joint_angles.csv"
VELO_PATH = DATA_DIR / "full_sig" / "joint_velos.csv"
POI_PATH = DATA_DIR / "poi" / "poi_metrics.csv"

EVENT_COLS = ["pkh_time", "fp_poi_time", "BR_time", "MER_time"]
DEBUG_FP_COLS = ["fp_10_time", "fp_100_time"]
ANGLE_COLS = ["pelvis_angle_z", "torso_angle_z", "torso_pelvis_angle_z"]
VELO_COLS = ["pelvis_velo_z", "torso_velo_z", "torso_pelvis_velo_z"]
REQUIRED_ANGLE_COLS = ["session_pitch", "time", *EVENT_COLS, *DEBUG_FP_COLS, *ANGLE_COLS]
REQUIRED_VELO_COLS = ["session_pitch", "time", *EVENT_COLS, *VELO_COLS]
REQUIRED_POI_COLS = ["session_pitch", "pitch_speed_mph"]

ONSET_FRACTION = 0.20
MIN_CONSECUTIVE_FRAMES = 5
PHASE_GRID = np.linspace(0, 100, 101)
ABS_FP_GRID = np.linspace(-0.300, 0.0, 101)
CURVE_COLUMNS = [
    ("pelvis_angle_z", "angle"),
    ("pelvis_velo_z", "velo"),
    ("torso_angle_z", "angle"),
    ("torso_velo_z", "velo"),
    ("torso_pelvis_angle_z", "angle"),
]


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")


def unique_value(group: pd.DataFrame, column: str, session_pitch: str) -> float:
    values = group[column].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{session_pitch} has {len(values)} unique non-null values for {column}")
    return float(values[0])


def interp_at(group: pd.DataFrame, column: str, event_time: float) -> float:
    d = group[["time", column]].dropna().sort_values("time")
    if d.empty or event_time < d["time"].iloc[0] or event_time > d["time"].iloc[-1]:
        return np.nan
    return float(np.interp(event_time, d["time"].to_numpy(), d[column].to_numpy()))


def first_sustained_onset(
    group: pd.DataFrame,
    column: str,
    start: float,
    end: float,
    *,
    fraction: float,
    min_frames: int,
) -> tuple[float, float]:
    window = group.loc[
        (group["time"] >= start) & (group["time"] <= end),
        ["time", column],
    ].dropna().sort_values("time")
    if len(window) < min_frames:
        return np.nan, np.nan

    values = window[column].to_numpy()
    threshold = fraction * np.nanmax(np.abs(values))
    if not np.isfinite(threshold) or threshold <= 0:
        return np.nan, np.nan

    above = np.abs(values) >= threshold
    times = window["time"].to_numpy()
    for idx in range(0, len(above) - min_frames + 1):
        if bool(np.all(above[idx : idx + min_frames])):
            return float(times[idx]), float(threshold)
    return np.nan, float(threshold)


def completion_time(
    group: pd.DataFrame,
    column: str,
    start_time: float,
    end_time: float,
    fraction: float,
) -> float:
    d = group.loc[
        (group["time"] >= start_time) & (group["time"] <= end_time),
        ["time", column],
    ].dropna().sort_values("time")
    if len(d) < 2:
        return np.nan

    start_value = interp_at(group, column, start_time)
    end_value = interp_at(group, column, end_time)
    total_change = end_value - start_value
    if not np.isfinite(total_change) or abs(total_change) <= 1e-9:
        return np.nan

    values = d[column].to_numpy()
    progress = (values - start_value) / total_change
    target = fraction
    if total_change >= 0:
        hits = np.flatnonzero(progress >= target)
    else:
        hits = np.flatnonzero(progress >= target)
    if len(hits) == 0:
        return np.nan
    return float(d["time"].to_numpy()[hits[0]])


def regression_row(x: pd.Series, y: pd.Series, label: str) -> dict[str, float | str | int]:
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(data) < 3:
        return {
            "model": label,
            "n": len(data),
            "slope": np.nan,
            "intercept": np.nan,
            "r": np.nan,
            "r2": np.nan,
            "p": np.nan,
        }
    result = stats.linregress(data["x"], data["y"])
    return {
        "model": label,
        "n": int(len(data)),
        "slope": float(result.slope),
        "intercept": float(result.intercept),
        "r": float(result.rvalue),
        "r2": float(result.rvalue**2),
        "p": float(result.pvalue),
    }


def group_summary(df: pd.DataFrame, label_col: str, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for label, group in df.groupby(label_col, dropna=False):
        row = {"group": label, "n": int(len(group))}
        for metric in metrics:
            s = group[metric].dropna()
            row[f"{metric}_mean"] = float(s.mean()) if len(s) else np.nan
            row[f"{metric}_sd"] = float(s.std(ddof=1)) if len(s) > 1 else np.nan
            row[f"{metric}_median"] = float(s.median()) if len(s) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ttest_row(df: pd.DataFrame, metric: str, group_col: str, a: str, b: str) -> dict[str, float | str | int]:
    x = df.loc[df[group_col] == a, metric].dropna()
    y = df.loc[df[group_col] == b, metric].dropna()
    if len(x) < 2 or len(y) < 2:
        statistic = p_value = np.nan
    else:
        result = stats.ttest_ind(x, y, equal_var=False)
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
    return {
        "comparison": f"{a} vs {b}",
        "metric": metric,
        "n_a": int(len(x)),
        "n_b": int(len(y)),
        "mean_a": float(x.mean()) if len(x) else np.nan,
        "mean_b": float(y.mean()) if len(y) else np.nan,
        "mean_diff_a_minus_b": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
        "welch_t": statistic,
        "p": p_value,
    }


def render_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = df if max_rows is None else df.head(max_rows)
    return shown.to_csv(index=False).strip()


def interpolate_curve(
    group: pd.DataFrame,
    column: str,
    source: str,
    pkh: float,
    fp: float,
    grid: np.ndarray,
) -> np.ndarray:
    d = group[["time", column]].dropna().sort_values("time")
    if len(d) < 2:
        return np.full(len(grid), np.nan)
    times = d["time"].to_numpy()
    values = d[column].to_numpy()
    if source == "phase":
        sample_times = pkh + (grid / 100.0) * (fp - pkh)
    elif source == "absolute_fp":
        sample_times = fp + grid
    else:
        raise ValueError(f"unknown curve source: {source}")
    if sample_times[0] < times[0] or sample_times[-1] > times[-1]:
        return np.full(len(grid), np.nan)
    return np.interp(sample_times, times, values)


def cluster_screens(
    curves: pd.DataFrame,
    group_col: str,
    a: str,
    b: str,
    grid_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for (window, variable), group in curves.groupby(["window", "variable"]):
        pivot = group.pivot_table(index="session_pitch", columns=grid_col, values="value", aggfunc="first")
        labels = group[["session_pitch", group_col]].drop_duplicates().set_index("session_pitch")
        pivot = pivot.join(labels, how="inner").dropna()
        x = pivot.loc[pivot[group_col] == a].drop(columns=[group_col]).to_numpy(dtype=float)
        y = pivot.loc[pivot[group_col] == b].drop(columns=[group_col]).to_numpy(dtype=float)
        if len(x) < 2 or len(y) < 2:
            continue
        result = stats.ttest_ind(x, y, axis=0, equal_var=False)
        p_values = result.pvalue
        diff = np.nanmean(x, axis=0) - np.nanmean(y, axis=0)
        grid_values = pivot.drop(columns=[group_col]).columns.to_numpy(dtype=float)
        mask = p_values < alpha
        start = None
        for idx, is_sig in enumerate(mask):
            if is_sig and start is None:
                start = idx
            at_end = idx == len(mask) - 1
            if start is not None and ((not is_sig) or at_end):
                end = idx if is_sig and at_end else idx - 1
                rows.append(
                    {
                        "comparison": f"{a} vs {b}",
                        "window": window,
                        "variable": variable,
                        "grid_start": float(grid_values[start]),
                        "grid_end": float(grid_values[end]),
                        "n_points": int(end - start + 1),
                        "mean_diff_a_minus_b": float(np.nanmean(diff[start : end + 1])),
                        "min_pointwise_p": float(np.nanmin(p_values[start : end + 1])),
                        "note": "pointwise cluster screen only; not formal permutation-corrected SPM",
                    }
                )
                start = None
    return pd.DataFrame(rows)


def main() -> None:
    angles = pd.read_csv(ANGLE_PATH, usecols=REQUIRED_ANGLE_COLS)
    velos = pd.read_csv(VELO_PATH, usecols=REQUIRED_VELO_COLS)
    poi = pd.read_csv(POI_PATH, usecols=REQUIRED_POI_COLS)

    require_columns(angles, REQUIRED_ANGLE_COLS, ANGLE_PATH)
    require_columns(velos, REQUIRED_VELO_COLS, VELO_PATH)
    require_columns(poi, REQUIRED_POI_COLS, POI_PATH)

    speed = poi.dropna(subset=["session_pitch", "pitch_speed_mph"]).drop_duplicates("session_pitch")
    if len(speed) != speed["session_pitch"].nunique():
        raise ValueError("poi_metrics.csv has duplicate session_pitch speed rows after de-duplication")

    angle_groups = {str(k): g for k, g in angles.groupby("session_pitch", sort=False)}
    velo_groups = {str(k): g for k, g in velos.groupby("session_pitch", sort=False)}

    rows = []
    curve_rows = []
    for _, speed_row in speed.iterrows():
        session_pitch = str(speed_row["session_pitch"])
        if session_pitch not in angle_groups or session_pitch not in velo_groups:
            raise ValueError(f"{session_pitch} missing from joint angle or velocity full-signal data")

        ag = angle_groups[session_pitch]
        vg = velo_groups[session_pitch]
        pkh = unique_value(ag, "pkh_time", session_pitch)
        fp = unique_value(ag, "fp_poi_time", session_pitch)
        br = unique_value(ag, "BR_time", session_pitch)
        mer = unique_value(ag, "MER_time", session_pitch)
        for col in EVENT_COLS:
            v_event = unique_value(vg, col, session_pitch)
            a_event = {"pkh_time": pkh, "fp_poi_time": fp, "BR_time": br, "MER_time": mer}[col]
            if abs(v_event - a_event) > 1e-9:
                raise ValueError(f"{session_pitch} event mismatch between angle/velo for {col}")
        if not (pkh < fp < br):
            raise ValueError(f"{session_pitch} violates pkh_time < fp_poi_time < BR_time")

        pelvis_onset, pelvis_threshold = first_sustained_onset(
            vg,
            "pelvis_velo_z",
            pkh,
            fp,
            fraction=ONSET_FRACTION,
            min_frames=MIN_CONSECUTIVE_FRAMES,
        )
        torso_onset, torso_threshold = first_sustained_onset(
            vg,
            "torso_velo_z",
            pkh,
            fp,
            fraction=ONSET_FRACTION,
            min_frames=MIN_CONSECUTIVE_FRAMES,
        )
        pelvis_peak_time = float(
            vg.loc[(vg["time"] >= pkh) & (vg["time"] <= fp)]
            .assign(abs_value=lambda d: d["pelvis_velo_z"].abs())
            .sort_values("abs_value", ascending=False)["time"]
            .iloc[0]
        )
        torso_peak_time = float(
            vg.loc[(vg["time"] >= pkh) & (vg["time"] <= fp)]
            .assign(abs_value=lambda d: d["torso_velo_z"].abs())
            .sort_values("abs_value", ascending=False)["time"]
            .iloc[0]
        )

        pelvis_pkh = interp_at(ag, "pelvis_angle_z", pkh)
        pelvis_fp = interp_at(ag, "pelvis_angle_z", fp)
        pelvis_br = interp_at(ag, "pelvis_angle_z", br)
        torso_pkh = interp_at(ag, "torso_angle_z", pkh)
        torso_fp = interp_at(ag, "torso_angle_z", fp)
        hss_fp = interp_at(ag, "torso_pelvis_angle_z", fp)
        hss_mer = interp_at(ag, "torso_pelvis_angle_z", mer)

        pkh_fp_duration = fp - pkh
        pkh_br_duration = br - pkh
        pelvis_br_change = pelvis_br - pelvis_pkh
        pelvis_fp_completion_of_br = (
            (pelvis_fp - pelvis_pkh) / pelvis_br_change if abs(pelvis_br_change) > 1e-9 else np.nan
        )

        completion = {}
        for frac in (0.25, 0.50, 0.75):
            t = completion_time(ag, "pelvis_angle_z", pkh, fp, frac)
            completion[f"pelvis_pkh_fp_{int(frac * 100)}pct_time_from_fp"] = t - fp if np.isfinite(t) else np.nan
            completion[f"pelvis_pkh_fp_{int(frac * 100)}pct_phase_pct"] = (
                (t - pkh) / pkh_fp_duration * 100 if np.isfinite(t) else np.nan
            )

        rows.append(
            {
                "session_pitch": session_pitch,
                "pitch_speed_mph": float(speed_row["pitch_speed_mph"]),
                "pkh_time": pkh,
                "fp_poi_time": fp,
                "BR_time": br,
                "MER_time": mer,
                "pkh_fp_duration": pkh_fp_duration,
                "pkh_br_duration": pkh_br_duration,
                "pelvis_onset_time": pelvis_onset,
                "pelvis_onset_time_from_fp": pelvis_onset - fp if np.isfinite(pelvis_onset) else np.nan,
                "pelvis_onset_phase_pct": (
                    (pelvis_onset - pkh) / pkh_fp_duration * 100 if np.isfinite(pelvis_onset) else np.nan
                ),
                "pelvis_onset_threshold_abs_velo": pelvis_threshold,
                "torso_onset_time": torso_onset,
                "torso_onset_time_from_fp": torso_onset - fp if np.isfinite(torso_onset) else np.nan,
                "torso_onset_phase_pct": (
                    (torso_onset - pkh) / pkh_fp_duration * 100 if np.isfinite(torso_onset) else np.nan
                ),
                "torso_onset_threshold_abs_velo": torso_threshold,
                "torso_onset_minus_pelvis_onset": (
                    torso_onset - pelvis_onset
                    if np.isfinite(torso_onset) and np.isfinite(pelvis_onset)
                    else np.nan
                ),
                "pelvis_peak_velo_time_from_fp": pelvis_peak_time - fp,
                "pelvis_peak_velo_phase_pct": (pelvis_peak_time - pkh) / pkh_fp_duration * 100,
                "torso_peak_velo_time_from_fp": torso_peak_time - fp,
                "torso_peak_velo_phase_pct": (torso_peak_time - pkh) / pkh_fp_duration * 100,
                "torso_peak_minus_pelvis_peak": torso_peak_time - pelvis_peak_time,
                "pelvis_angle_change_pkh_fp": pelvis_fp - pelvis_pkh,
                "pelvis_fp_completion_of_pkh_br": pelvis_fp_completion_of_br,
                "torso_angle_change_pkh_fp": torso_fp - torso_pkh,
                "torso_pelvis_angle_z_fp": hss_fp,
                "torso_pelvis_angle_z_mer": hss_mer,
                **completion,
            }
        )
        for column, table_name in CURVE_COLUMNS:
            source_group = ag if table_name == "angle" else vg
            phase_values = interpolate_curve(source_group, column, "phase", pkh, fp, PHASE_GRID)
            abs_values = interpolate_curve(source_group, column, "absolute_fp", pkh, fp, ABS_FP_GRID)
            for grid_value, value in zip(PHASE_GRID, phase_values):
                curve_rows.append(
                    {
                        "session_pitch": session_pitch,
                        "window": "pkh_fp_phase_pct",
                        "grid": float(grid_value),
                        "variable": column,
                        "value": float(value) if np.isfinite(value) else np.nan,
                    }
                )
            for grid_value, value in zip(ABS_FP_GRID, abs_values):
                curve_rows.append(
                    {
                        "session_pitch": session_pitch,
                        "window": "fp_relative_seconds",
                        "grid": float(grid_value),
                        "variable": column,
                        "value": float(value) if np.isfinite(value) else np.nan,
                    }
                )

    metrics = pd.DataFrame(rows)
    metrics["speed_group_90"] = np.where(metrics["pitch_speed_mph"] > 90, "high_gt90", "low_le90")
    q75 = metrics["pitch_speed_mph"].quantile(0.75)
    q25 = metrics["pitch_speed_mph"].quantile(0.25)
    metrics["speed_group_quartile"] = np.select(
        [metrics["pitch_speed_mph"] >= q75, metrics["pitch_speed_mph"] <= q25],
        ["top_quartile", "bottom_quartile"],
        default="middle_50",
    )
    curves = pd.DataFrame(curve_rows).merge(
        metrics[["session_pitch", "speed_group_90", "speed_group_quartile"]],
        on="session_pitch",
        how="left",
    )

    key_metrics = [
        "pitch_speed_mph",
        "pkh_fp_duration",
        "pelvis_onset_time_from_fp",
        "pelvis_onset_phase_pct",
        "pelvis_peak_velo_time_from_fp",
        "pelvis_peak_velo_phase_pct",
        "pelvis_angle_change_pkh_fp",
        "pelvis_fp_completion_of_pkh_br",
        "torso_onset_minus_pelvis_onset",
        "torso_peak_minus_pelvis_peak",
        "torso_pelvis_angle_z_fp",
        "torso_pelvis_angle_z_mer",
    ]

    regressions = pd.DataFrame(
        [
            regression_row(metrics["pkh_fp_duration"], metrics["pitch_speed_mph"], "pitch_speed_mph ~ pkh_fp_duration"),
            regression_row(metrics["pitch_speed_mph"], metrics["pkh_fp_duration"], "pkh_fp_duration ~ pitch_speed_mph"),
            regression_row(
                metrics["pelvis_onset_time_from_fp"],
                metrics["pitch_speed_mph"],
                "pitch_speed_mph ~ pelvis_onset_time_from_fp",
            ),
            regression_row(
                metrics["pelvis_onset_phase_pct"],
                metrics["pitch_speed_mph"],
                "pitch_speed_mph ~ pelvis_onset_phase_pct",
            ),
            regression_row(
                metrics["torso_onset_minus_pelvis_onset"],
                metrics["pitch_speed_mph"],
                "pitch_speed_mph ~ torso_onset_minus_pelvis_onset",
            ),
            regression_row(
                metrics["torso_pelvis_angle_z_fp"],
                metrics["pitch_speed_mph"],
                "pitch_speed_mph ~ torso_pelvis_angle_z_fp",
            ),
        ]
    )

    group90 = group_summary(metrics, "speed_group_90", key_metrics)
    groupq = group_summary(metrics, "speed_group_quartile", key_metrics)
    comparisons = pd.DataFrame(
        [
            ttest_row(metrics, metric, "speed_group_90", "high_gt90", "low_le90")
            for metric in key_metrics
            if metric != "pitch_speed_mph"
        ]
        + [
            ttest_row(metrics, metric, "speed_group_quartile", "top_quartile", "bottom_quartile")
            for metric in key_metrics
            if metric != "pitch_speed_mph"
        ]
    )

    debug_rows = []
    event_one_row = angles[
        ["session_pitch", "pkh_time", "fp_poi_time", *DEBUG_FP_COLS]
    ].drop_duplicates("session_pitch")
    event_one_row = event_one_row.merge(speed, on="session_pitch", how="inner")
    for fp_col in ["fp_poi_time", *DEBUG_FP_COLS]:
        duration = event_one_row[fp_col] - event_one_row["pkh_time"]
        reg = regression_row(duration, event_one_row["pitch_speed_mph"], f"pitch_speed_mph ~ {fp_col}_minus_pkh")
        reg["fp_column"] = fp_col
        debug_rows.append(reg)
    debug_event_regressions = pd.DataFrame(debug_rows)
    curve_clusters = pd.concat(
        [
            cluster_screens(curves, "speed_group_90", "high_gt90", "low_le90", "grid"),
            cluster_screens(curves, "speed_group_quartile", "top_quartile", "bottom_quartile", "grid"),
        ],
        ignore_index=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_DIR / "pelvis_rotation_timing_metrics.csv", index=False, encoding="utf-8-sig")
    regressions.to_csv(OUT_DIR / "pelvis_rotation_timing_regressions.csv", index=False, encoding="utf-8-sig")
    group90.to_csv(OUT_DIR / "pelvis_rotation_timing_group90_summary.csv", index=False, encoding="utf-8-sig")
    groupq.to_csv(OUT_DIR / "pelvis_rotation_timing_quartile_summary.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(OUT_DIR / "pelvis_rotation_timing_group_comparisons.csv", index=False, encoding="utf-8-sig")
    debug_event_regressions.to_csv(
        OUT_DIR / "debug_event_duration_regressions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    curves.to_csv(OUT_DIR / "pelvis_rotation_timing_curves_long.csv", index=False, encoding="utf-8-sig")
    curve_clusters.to_csv(OUT_DIR / "pelvis_rotation_timing_curve_cluster_screen.csv", index=False, encoding="utf-8-sig")

    report = [
        "# Pelvis rotation timing diagnostic",
        "",
        "FP definition: `fp_poi_time` only. `fp_10_time` and `fp_100_time` are not used.",
        f"Onset definition: first PKH-to-FP frame where abs(velocity) >= {ONSET_FRACTION:.0%} of that pitch's PKH-to-FP max abs velocity for at least {MIN_CONSECUTIVE_FRAMES} consecutive frames.",
        "",
        f"Valid pitches: {len(metrics)}",
        f"Top quartile threshold: >= {q75:.3f} mph; bottom quartile threshold: <= {q25:.3f} mph.",
        "",
        "## Regressions",
        render_table(regressions),
        "",
        "## 90 mph group summary",
        render_table(group90),
        "",
        "## Quartile group summary",
        render_table(groupq),
        "",
        "## Group comparisons",
        render_table(comparisons),
        "",
        "## Debug-only FP event duration regressions",
        "These rows compare legacy FP event columns to locate older results. Main analysis uses `fp_poi_time` only.",
        render_table(debug_event_regressions),
        "",
        "## Curve pointwise cluster screen",
        "This is a pointwise cluster screen for discussion. It is not formal permutation-corrected SPM.",
        render_table(curve_clusters),
        "",
    ]
    (OUT_DIR / "pelvis_rotation_timing_report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Wrote outputs to {OUT_DIR}")
    print(regressions.to_string(index=False))


if __name__ == "__main__":
    main()
