from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spm1d
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "baseball_pitching" / "data"
OUT_DIR = ROOT / "baseball_pitching" / "code" / "py" / "pelvis_early_rotation_validation_outputs"
IMG_DIR = ROOT / "baseball_pitching" / "imgs"

ANGLE_PATH = DATA_DIR / "full_sig" / "joint_angles.csv"
VELO_PATH = DATA_DIR / "full_sig" / "joint_velos.csv"
POI_PATH = DATA_DIR / "poi" / "poi_metrics.csv"

FP_COL = "fp_poi_time"
VALUE_COL = "pelvis_angle_z"
VELO_COL = "pelvis_velo_z"
SPEED_COL = "pitch_speed_mph"
EVENT_COLS = ["pkh_time", FP_COL, "BR_time"]
N_FRAMES_EACH_SIDE = 20
ONSET_FRACTION = 0.20
MIN_CONSECUTIVE_FRAMES = 5


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")


def unique_value(group: pd.DataFrame, col: str, session_pitch: str) -> float:
    values = group[col].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{session_pitch} has {len(values)} non-null unique values for {col}")
    return float(values[0])


def interp_at(group: pd.DataFrame, col: str, event_time: float) -> float:
    d = group[["time", col]].dropna().sort_values("time")
    if d.empty or event_time < d["time"].iloc[0] or event_time > d["time"].iloc[-1]:
        return np.nan
    return float(np.interp(event_time, d["time"].to_numpy(), d[col].to_numpy()))


def extract_frame_window(group: pd.DataFrame, col: str, fp_time: float) -> np.ndarray | None:
    d = group[["time", col]].dropna().sort_values("time").reset_index(drop=True)
    if d.empty:
        return None
    fp_idx = int((d["time"] - fp_time).abs().idxmin())
    start = fp_idx - N_FRAMES_EACH_SIDE
    end = fp_idx + N_FRAMES_EACH_SIDE
    if start < 0 or end >= len(d):
        return None
    return d.loc[start:end, col].to_numpy(dtype=float)


def first_sustained_onset(group: pd.DataFrame, start: float, end: float) -> tuple[float, float]:
    window = group.loc[
        (group["time"] >= start) & (group["time"] <= end),
        ["time", VELO_COL],
    ].dropna().sort_values("time")
    if len(window) < MIN_CONSECUTIVE_FRAMES:
        return np.nan, np.nan

    values = window[VELO_COL].to_numpy(dtype=float)
    threshold = ONSET_FRACTION * np.nanmax(np.abs(values))
    if not np.isfinite(threshold) or threshold <= 0:
        return np.nan, np.nan

    above = np.abs(values) >= threshold
    times = window["time"].to_numpy(dtype=float)
    for idx in range(0, len(above) - MIN_CONSECUTIVE_FRAMES + 1):
        if bool(np.all(above[idx : idx + MIN_CONSECUTIVE_FRAMES])):
            return float(times[idx]), float(threshold)
    return np.nan, float(threshold)


def completion_time(group: pd.DataFrame, start: float, end: float, target_fraction: float) -> float:
    d = group.loc[
        (group["time"] >= start) & (group["time"] <= end),
        ["time", VALUE_COL],
    ].dropna().sort_values("time")
    if len(d) < 2:
        return np.nan
    start_value = interp_at(group, VALUE_COL, start)
    end_value = interp_at(group, VALUE_COL, end)
    total = end_value - start_value
    if not np.isfinite(total) or abs(total) < 1e-9:
        return np.nan
    progress = (d[VALUE_COL].to_numpy(dtype=float) - start_value) / total
    hit = np.flatnonzero(progress >= target_fraction)
    if len(hit) == 0:
        return np.nan
    return float(d["time"].to_numpy(dtype=float)[hit[0]])


def peak_velocity(group: pd.DataFrame, start: float, end: float) -> tuple[float, float]:
    d = group.loc[
        (group["time"] >= start) & (group["time"] <= end),
        ["time", VELO_COL],
    ].dropna().sort_values("time")
    if d.empty:
        return np.nan, np.nan
    idx = d[VELO_COL].abs().idxmax()
    return float(d.loc[idx, "time"]), float(d.loc[idx, VELO_COL])


def group_masks(data: pd.DataFrame, mode: str) -> tuple[pd.Series, pd.Series, str]:
    if mode == "quartile":
        q75 = data[SPEED_COL].quantile(0.75)
        q25 = data[SPEED_COL].quantile(0.25)
        return data[SPEED_COL] >= q75, data[SPEED_COL] <= q25, f"top quartile >= {q75:.1f} vs bottom <= {q25:.1f}"
    if mode == "p55_p45":
        q55 = data[SPEED_COL].quantile(0.55)
        q45 = data[SPEED_COL].quantile(0.45)
        return data[SPEED_COL] >= q55, data[SPEED_COL] <= q45, f">=55th pct {q55:.1f} vs <=45th pct {q45:.1f}"
    if mode == "90mph":
        return data[SPEED_COL] > 90, data[SPEED_COL] <= 90, ">90 mph vs <=90 mph"
    raise ValueError(f"unknown group mode: {mode}")


def welch_row(df: pd.DataFrame, metric: str, mode: str) -> dict[str, float | int | str]:
    high, low, label = group_masks(df, mode)
    x = df.loc[high, metric].dropna()
    y = df.loc[low, metric].dropna()
    if len(x) < 2 or len(y) < 2:
        t_value = p_value = np.nan
    else:
        result = stats.ttest_ind(x, y, equal_var=False)
        t_value = float(result.statistic)
        p_value = float(result.pvalue)
    return {
        "mode": mode,
        "group_label": label,
        "metric": metric,
        "n_high": int(len(x)),
        "n_low": int(len(y)),
        "mean_high": float(x.mean()) if len(x) else np.nan,
        "mean_low": float(y.mean()) if len(y) else np.nan,
        "diff_high_minus_low": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
        "welch_t": t_value,
        "p": p_value,
    }


def regression_row(df: pd.DataFrame, metric: str) -> dict[str, float | int | str]:
    d = df[[SPEED_COL, metric]].dropna()
    if len(d) < 3:
        return {"metric": metric, "n": len(d), "r": np.nan, "r2": np.nan, "slope": np.nan, "p": np.nan}
    result = stats.linregress(d[metric], d[SPEED_COL])
    return {
        "metric": metric,
        "n": int(len(d)),
        "model": f"{SPEED_COL} ~ {metric}",
        "r": float(result.rvalue),
        "r2": float(result.rvalue**2),
        "slope": float(result.slope),
        "p": float(result.pvalue),
    }


def spm_summary(frame_data: pd.DataFrame, mode: str, signal: str) -> tuple[dict[str, float | int | str], object]:
    high, low, label = group_masks(frame_data, mode)
    cols = [f"{signal}_frame_{idx:+d}" for idx in range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1)]
    offsets = np.array(list(range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1)))
    y_high = frame_data.loc[high, cols].to_numpy(dtype=float)
    y_low = frame_data.loc[low, cols].to_numpy(dtype=float)
    keep = (np.nanstd(y_high, axis=0, ddof=1) > 0) & (np.nanstd(y_low, axis=0, ddof=1) > 0)
    if keep.sum() < 2:
        raise ValueError(f"{mode} {signal} has fewer than 2 non-zero-variance nodes")
    y_high_test = y_high[:, keep]
    y_low_test = y_low[:, keep]
    test = spm1d.stats.ttest2(y_high_test, y_low_test, equal_var=False)
    inference = test.inference(alpha=0.05, two_tailed=True, interp=True)
    p_values = [float(cluster.P) for cluster in inference.clusters]
    return (
        {
            "mode": mode,
            "group_label": label,
            "signal": signal,
            "n_high": int(len(y_high)),
            "n_low": int(len(y_low)),
            "n_nodes_used": int(keep.sum()),
            "first_frame_used": int(offsets[keep][0]),
            "last_frame_used": int(offsets[keep][-1]),
            "zstar": float(inference.zstar),
            "n_clusters": int(len(inference.clusters)),
            "min_cluster_p": min(p_values) if p_values else np.nan,
        },
        inference,
    )


def plot_spm_grid(frame_data: pd.DataFrame, mode: str, out_path: Path) -> None:
    signals = [
        ("raw_angle", "Raw pelvis angle"),
        ("window_baseline_angle", "Window-baseline angle"),
        ("pkh_baseline_angle", "PKH-baseline angle"),
        ("velocity", "Pelvis velocity"),
    ]
    x = np.arange(0, 2 * N_FRAMES_EACH_SIDE + 1)
    high, low, label = group_masks(frame_data, mode)
    fig, axes = plt.subplots(len(signals), 2, figsize=(10, 12), dpi=180)
    for row_idx, (signal, title) in enumerate(signals):
        cols = [f"{signal}_frame_{idx:+d}" for idx in range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1)]
        y_high = frame_data.loc[high, cols].to_numpy(dtype=float)
        y_low = frame_data.loc[low, cols].to_numpy(dtype=float)
        high_mean = np.nanmean(y_high, axis=0)
        low_mean = np.nanmean(y_low, axis=0)
        high_sem = np.nanstd(y_high, axis=0, ddof=1) / np.sqrt(len(y_high))
        low_sem = np.nanstd(y_low, axis=0, ddof=1) / np.sqrt(len(y_low))
        axes[row_idx, 0].plot(x, high_mean, color="red", linewidth=2)
        axes[row_idx, 0].fill_between(x, high_mean - high_sem, high_mean + high_sem, color="red", alpha=0.2)
        axes[row_idx, 0].plot(x, low_mean, color="black", linewidth=2)
        axes[row_idx, 0].fill_between(x, low_mean - low_sem, low_mean + low_sem, color="gray", alpha=0.25)
        axes[row_idx, 0].axhline(0, color="0.6", linestyle=":", linewidth=1)
        axes[row_idx, 0].set_title(title)
        axes[row_idx, 0].set_xlim(0, 40)
        axes[row_idx, 0].set_xticks([0, 10, 20, 30, 40])

        summary, inference = spm_summary(frame_data, mode, signal)
        inference.plot(ax=axes[row_idx, 1])
        axes[row_idx, 1].set_title(f"SPM(t), p={summary['min_cluster_p']:.4g}" if np.isfinite(summary["min_cluster_p"]) else "SPM(t), no cluster")
        axes[row_idx, 1].set_xlim(0, 40)
        axes[row_idx, 1].set_xticks([0, 10, 20, 30, 40])
    fig.suptitle(f"Pelvis early-rotation validation: {label}; FP={FP_COL}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    angles = pd.read_csv(ANGLE_PATH, usecols=["session_pitch", "time", *EVENT_COLS, VALUE_COL])
    velos = pd.read_csv(VELO_PATH, usecols=["session_pitch", "time", *EVENT_COLS, VELO_COL])
    speeds = pd.read_csv(POI_PATH, usecols=["session_pitch", SPEED_COL])
    require_columns(angles, ["session_pitch", "time", *EVENT_COLS, VALUE_COL], ANGLE_PATH)
    require_columns(velos, ["session_pitch", "time", *EVENT_COLS, VELO_COL], VELO_PATH)
    require_columns(speeds, ["session_pitch", SPEED_COL], POI_PATH)

    speed_map = dict(
        zip(
            speeds.dropna(subset=["session_pitch", SPEED_COL])["session_pitch"].astype(str),
            speeds.dropna(subset=["session_pitch", SPEED_COL])[SPEED_COL].astype(float),
        )
    )
    angle_groups = {str(k): g for k, g in angles.groupby("session_pitch", sort=False)}
    velo_groups = {str(k): g for k, g in velos.groupby("session_pitch", sort=False)}

    metric_rows = []
    frame_rows = []
    for session_pitch, ag in angle_groups.items():
        if session_pitch not in speed_map or session_pitch not in velo_groups:
            continue
        vg = velo_groups[session_pitch]
        pkh = unique_value(ag, "pkh_time", session_pitch)
        fp = unique_value(ag, FP_COL, session_pitch)
        br = unique_value(ag, "BR_time", session_pitch)
        if not (pkh < fp < br):
            raise ValueError(f"{session_pitch} violates pkh_time < {FP_COL} < BR_time")
        for col in EVENT_COLS:
            if abs(unique_value(vg, col, session_pitch) - unique_value(ag, col, session_pitch)) > 1e-9:
                raise ValueError(f"{session_pitch} event mismatch for {col}")

        raw_window = extract_frame_window(ag, VALUE_COL, fp)
        velo_window = extract_frame_window(vg, VELO_COL, fp)
        if raw_window is None or velo_window is None:
            continue
        pkh_angle = interp_at(ag, VALUE_COL, pkh)
        if not np.isfinite(pkh_angle):
            continue
        frame_row = {"session_pitch": session_pitch, SPEED_COL: speed_map[session_pitch]}
        for offset, raw_value, velo_value in zip(
            range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1),
            raw_window,
            velo_window,
        ):
            frame_row[f"raw_angle_frame_{offset:+d}"] = raw_value
            frame_row[f"window_baseline_angle_frame_{offset:+d}"] = raw_value - raw_window[0]
            frame_row[f"pkh_baseline_angle_frame_{offset:+d}"] = raw_value - pkh_angle
            frame_row[f"velocity_frame_{offset:+d}"] = velo_value
        frame_rows.append(frame_row)

        onset_time, onset_threshold = first_sustained_onset(vg, pkh, fp)
        peak_time, peak_value = peak_velocity(vg, pkh, fp)
        row = {
            "session_pitch": session_pitch,
            SPEED_COL: speed_map[session_pitch],
            "pkh_fp_duration": fp - pkh,
            "pelvis_onset_time_from_fp": onset_time - fp if np.isfinite(onset_time) else np.nan,
            "pelvis_onset_phase_pct": (onset_time - pkh) / (fp - pkh) * 100 if np.isfinite(onset_time) else np.nan,
            "pelvis_onset_threshold_abs_velo": onset_threshold,
            "pelvis_peak_velo_time_from_fp": peak_time - fp if np.isfinite(peak_time) else np.nan,
            "pelvis_peak_velo_phase_pct": (peak_time - pkh) / (fp - pkh) * 100 if np.isfinite(peak_time) else np.nan,
            "pelvis_peak_velo_value": peak_value,
            "pelvis_peak_abs_velo": abs(peak_value) if np.isfinite(peak_value) else np.nan,
            "pelvis_angle_change_pkh_fp": interp_at(ag, VALUE_COL, fp) - pkh_angle,
            "pelvis_angle_at_pkh": pkh_angle,
            "pelvis_angle_at_fp": interp_at(ag, VALUE_COL, fp),
        }
        for fraction in (0.25, 0.50, 0.75):
            t_pkh_fp = completion_time(ag, pkh, fp, fraction)
            t_pkh_br = completion_time(ag, pkh, br, fraction)
            label = int(fraction * 100)
            row[f"completion_pkh_fp_{label}_time_from_fp"] = t_pkh_fp - fp if np.isfinite(t_pkh_fp) else np.nan
            row[f"completion_pkh_fp_{label}_phase_pct"] = (
                (t_pkh_fp - pkh) / (fp - pkh) * 100 if np.isfinite(t_pkh_fp) else np.nan
            )
            row[f"completion_pkh_br_{label}_time_from_fp"] = t_pkh_br - fp if np.isfinite(t_pkh_br) else np.nan
            row[f"completion_pkh_br_{label}_phase_pct"] = (
                (t_pkh_br - pkh) / (br - pkh) * 100 if np.isfinite(t_pkh_br) else np.nan
            )
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    frames = pd.DataFrame(frame_rows)
    if metrics.empty or frames.empty:
        raise ValueError("No valid pitches for validation")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_DIR / "pelvis_early_rotation_event_metrics.csv", index=False, encoding="utf-8-sig")
    frames.to_csv(OUT_DIR / "pelvis_early_rotation_frame_windows.csv", index=False, encoding="utf-8-sig")

    metric_names = [
        "pkh_fp_duration",
        "pelvis_angle_at_pkh",
        "pelvis_angle_at_fp",
        "pelvis_angle_change_pkh_fp",
        "pelvis_onset_time_from_fp",
        "pelvis_onset_phase_pct",
        "pelvis_peak_velo_time_from_fp",
        "pelvis_peak_velo_phase_pct",
        "pelvis_peak_abs_velo",
        "completion_pkh_fp_25_time_from_fp",
        "completion_pkh_fp_50_time_from_fp",
        "completion_pkh_fp_75_time_from_fp",
        "completion_pkh_br_25_time_from_fp",
        "completion_pkh_br_50_time_from_fp",
        "completion_pkh_br_75_time_from_fp",
    ]
    group_rows = []
    for mode in ("90mph", "quartile", "p55_p45"):
        group_rows.extend(welch_row(metrics, metric, mode) for metric in metric_names)
    group_comparisons = pd.DataFrame(group_rows)
    regressions = pd.DataFrame(regression_row(metrics, metric) for metric in metric_names)

    spm_rows = []
    for mode in ("90mph", "quartile", "p55_p45"):
        for signal in ("raw_angle", "window_baseline_angle", "pkh_baseline_angle", "velocity"):
            summary, _ = spm_summary(frames, mode, signal)
            spm_rows.append(summary)
        plot_spm_grid(frames, mode, IMG_DIR / f"pelvis_early_rotation_validation_{mode}.png")
    spm = pd.DataFrame(spm_rows)

    group_comparisons.to_csv(OUT_DIR / "pelvis_early_rotation_group_comparisons.csv", index=False, encoding="utf-8-sig")
    regressions.to_csv(OUT_DIR / "pelvis_early_rotation_regressions.csv", index=False, encoding="utf-8-sig")
    spm.to_csv(OUT_DIR / "pelvis_early_rotation_spm_sensitivity.csv", index=False, encoding="utf-8-sig")

    report = [
        "# Pelvis early-rotation validation",
        "",
        f"FP definition: `{FP_COL}` only.",
        f"Onset definition: first PKH-to-FP frame where abs({VELO_COL}) >= {ONSET_FRACTION:.0%} of that pitch's PKH-to-FP max abs velocity for at least {MIN_CONSECUTIVE_FRAMES} consecutive frames.",
        "",
        "## SPM sensitivity",
        spm.to_csv(index=False).strip(),
        "",
        "## Event timing group comparisons",
        group_comparisons.to_csv(index=False).strip(),
        "",
        "## Continuous regressions",
        regressions.to_csv(index=False).strip(),
        "",
    ]
    (OUT_DIR / "pelvis_early_rotation_validation_report.md").write_text("\n".join(report), encoding="utf-8")

    print("SPM sensitivity")
    print(spm.to_string(index=False))
    print("\nKey event timing comparisons")
    key = group_comparisons[group_comparisons["metric"].isin([
        "pelvis_angle_at_pkh",
        "pelvis_angle_at_fp",
        "pelvis_onset_time_from_fp",
        "pelvis_onset_phase_pct",
        "pelvis_peak_velo_time_from_fp",
        "pelvis_peak_abs_velo",
        "completion_pkh_fp_50_time_from_fp",
        "completion_pkh_br_50_time_from_fp",
    ])]
    print(key.to_string(index=False))


if __name__ == "__main__":
    main()
