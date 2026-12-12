from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spm1d


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "baseball_pitching" / "data"
IMG_DIR = ROOT / "baseball_pitching" / "imgs"
OUT_DIR = ROOT / "baseball_pitching" / "code" / "py" / "pelvis_velocity_spm_fp_poi_neg80_pos20_outputs"

VELO_PATH = DATA_DIR / "full_sig" / "joint_velos.csv"
POI_PATH = DATA_DIR / "poi" / "poi_metrics.csv"

FP_COL = "fp_poi_time"
PKH_COL = "pkh_time"
VALUE_COL = "pelvis_velo_z"
SPEED_COL = "pitch_speed_mph"
PRE_FRAMES = 80
POST_FRAMES = 20
ONSET_FRACTIONS = [0.10, 0.20, 0.30, 0.40]
MIN_CONSECUTIVE_FRAMES = 5
ACCEL_THRESHOLD_FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
OVERLAY_ONSET_FRACTION = 0.30


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")


def unique_value(group: pd.DataFrame, col: str, session_pitch: str) -> float:
    values = group[col].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{session_pitch} has {len(values)} non-null unique values for {col}")
    return float(values[0])


def onset_frame_offset(group: pd.DataFrame, session_pitch: str, fraction: float) -> int | None:
    pkh_time = unique_value(group, PKH_COL, session_pitch)
    fp_time = unique_value(group, FP_COL, session_pitch)
    ordered = group[["time", VALUE_COL]].dropna().sort_values("time").reset_index(drop=True)
    if ordered.empty:
        return None
    fp_idx = int((ordered["time"] - fp_time).abs().idxmin())
    pkh_idx = int((ordered["time"] - pkh_time).abs().idxmin())
    if pkh_idx >= fp_idx:
        raise ValueError(f"{session_pitch} violates {PKH_COL} < {FP_COL}")
    window = ordered.loc[pkh_idx:fp_idx, VALUE_COL].to_numpy(dtype=float)
    threshold = fraction * np.nanmax(np.abs(window))
    if not np.isfinite(threshold) or threshold <= 0:
        return None
    above = np.abs(window) >= threshold
    for idx in range(0, len(above) - MIN_CONSECUTIVE_FRAMES + 1):
        if bool(np.all(above[idx : idx + MIN_CONSECUTIVE_FRAMES])):
            return int((pkh_idx + idx) - fp_idx)
    return None


def acceleration_onset_frame_offset(group: pd.DataFrame, session_pitch: str, fraction: float) -> int | None:
    pkh_time = unique_value(group, PKH_COL, session_pitch)
    fp_time = unique_value(group, FP_COL, session_pitch)
    ordered = group[["time", VALUE_COL]].dropna().sort_values("time").reset_index(drop=True)
    if len(ordered) < MIN_CONSECUTIVE_FRAMES + 2:
        return None
    fp_idx = int((ordered["time"] - fp_time).abs().idxmin())
    pkh_idx = int((ordered["time"] - pkh_time).abs().idxmin())
    if pkh_idx >= fp_idx:
        raise ValueError(f"{session_pitch} violates {PKH_COL} < {FP_COL}")

    times = ordered["time"].to_numpy(dtype=float)
    values = ordered[VALUE_COL].to_numpy(dtype=float)
    accel = np.gradient(values, times)
    window = accel[pkh_idx : fp_idx + 1]
    positive_max = np.nanmax(window)
    threshold = fraction * positive_max
    if not np.isfinite(threshold) or threshold <= 0:
        return None
    above = window >= threshold
    for idx in range(0, len(above) - MIN_CONSECUTIVE_FRAMES + 1):
        if bool(np.all(above[idx : idx + MIN_CONSECUTIVE_FRAMES])):
            return int((pkh_idx + idx) - fp_idx)
    return None


def peak_acceleration_frame_offset(group: pd.DataFrame, session_pitch: str) -> tuple[int | None, float | None]:
    pkh_time = unique_value(group, PKH_COL, session_pitch)
    fp_time = unique_value(group, FP_COL, session_pitch)
    ordered = group[["time", VALUE_COL]].dropna().sort_values("time").reset_index(drop=True)
    if len(ordered) < 3:
        return None, None
    fp_idx = int((ordered["time"] - fp_time).abs().idxmin())
    pkh_idx = int((ordered["time"] - pkh_time).abs().idxmin())
    if pkh_idx >= fp_idx:
        raise ValueError(f"{session_pitch} violates {PKH_COL} < {FP_COL}")
    times = ordered["time"].to_numpy(dtype=float)
    values = ordered[VALUE_COL].to_numpy(dtype=float)
    accel = np.gradient(values, times)
    window = accel[pkh_idx : fp_idx + 1]
    idx = int(np.nanargmax(window))
    return int((pkh_idx + idx) - fp_idx), float(window[idx])


def extract_window(group: pd.DataFrame, session_pitch: str) -> np.ndarray | None:
    fp_time = unique_value(group, FP_COL, session_pitch)
    ordered = group[["time", VALUE_COL]].dropna().sort_values("time").reset_index(drop=True)
    if ordered.empty:
        return None
    fp_idx = int((ordered["time"] - fp_time).abs().idxmin())
    start = fp_idx - PRE_FRAMES
    end = fp_idx + POST_FRAMES
    if start < 0 or end >= len(ordered):
        return None
    return ordered.loc[start:end, VALUE_COL].to_numpy(dtype=float)


def build_matrix(velos: pd.DataFrame, speeds: pd.DataFrame) -> pd.DataFrame:
    speed_map = dict(zip(speeds["session_pitch"].astype(str), speeds[SPEED_COL].astype(float)))
    rows = []
    for session_pitch, group in velos.groupby("session_pitch", sort=False):
        session_pitch = str(session_pitch)
        if session_pitch not in speed_map:
            continue
        window = extract_window(group, session_pitch)
        if window is None:
            continue
        row = {"session_pitch": session_pitch, SPEED_COL: speed_map[session_pitch]}
        for offset, value in zip(range(-PRE_FRAMES, POST_FRAMES + 1), window):
            row[f"frame_{offset:+d}"] = value
        for fraction in ONSET_FRACTIONS:
            label = int(fraction * 100)
            row[f"onset_{label}pct_frame_offset"] = onset_frame_offset(group, session_pitch, fraction)
        for fraction in ACCEL_THRESHOLD_FRACTIONS:
            label = int(fraction * 100)
            row[f"accel_onset_{label}pct_frame_offset"] = acceleration_onset_frame_offset(
                group,
                session_pitch,
                fraction,
            )
        peak_accel_frame, peak_accel_value = peak_acceleration_frame_offset(group, session_pitch)
        row["peak_accel_frame_offset"] = peak_accel_frame
        row["peak_accel_value"] = peak_accel_value
        rows.append(row)
    return pd.DataFrame(rows)


def group_masks(data: pd.DataFrame, mode: str) -> tuple[pd.Series, pd.Series, str]:
    if mode == "90mph":
        return data[SPEED_COL] > 90, data[SPEED_COL] <= 90, ">90 mph vs <=90 mph"
    if mode == "quartile":
        q75 = data[SPEED_COL].quantile(0.75)
        q25 = data[SPEED_COL].quantile(0.25)
        return data[SPEED_COL] >= q75, data[SPEED_COL] <= q25, f"top quartile >= {q75:.1f} mph vs bottom <= {q25:.1f} mph"
    if mode == "p55_p45":
        q55 = data[SPEED_COL].quantile(0.55)
        q45 = data[SPEED_COL].quantile(0.45)
        return data[SPEED_COL] >= q55, data[SPEED_COL] <= q45, f">=55th pct {q55:.1f} mph vs <=45th pct {q45:.1f} mph"
    raise ValueError(f"unknown mode: {mode}")


def analyze_mode(data: pd.DataFrame, mode: str) -> dict[str, float | int | str]:
    high, low, label = group_masks(data, mode)
    cols = [f"frame_{offset:+d}" for offset in range(-PRE_FRAMES, POST_FRAMES + 1)]
    y_high = data.loc[high, cols].to_numpy(dtype=float)
    y_low = data.loc[low, cols].to_numpy(dtype=float)
    if len(y_high) < 2 or len(y_low) < 2:
        raise ValueError(f"{mode} has too few pitches")

    inference = spm1d.stats.ttest2(y_high, y_low, equal_var=False).inference(
        alpha=0.05,
        two_tailed=True,
        interp=True,
    )
    p_values = [float(cluster.P) for cluster in inference.clusters]
    x = np.arange(0, PRE_FRAMES + POST_FRAMES + 1)

    high_mean = np.nanmean(y_high, axis=0)
    low_mean = np.nanmean(y_low, axis=0)
    high_sem = np.nanstd(y_high, axis=0, ddof=1) / np.sqrt(len(y_high))
    low_sem = np.nanstd(y_low, axis=0, ddof=1) / np.sqrt(len(y_low))

    out_path = IMG_DIR / f"pelvis_velocity_spm_fp_poi_neg80_pos20_{mode}.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=200)
    axes[0].plot(x, high_mean, color="red", linewidth=2)
    axes[0].fill_between(x, high_mean - high_sem, high_mean + high_sem, color="red", alpha=0.25, linewidth=0)
    axes[0].plot(x, low_mean, color="black", linewidth=2)
    axes[0].fill_between(x, low_mean - low_sem, low_mean + low_sem, color="gray", alpha=0.25, linewidth=0)
    axes[0].axhline(0, color="0.6", linestyle=":", linewidth=1)
    axes[0].axvline(PRE_FRAMES, color="0.3", linestyle="--", linewidth=1)
    onset_label = int(OVERLAY_ONSET_FRACTION * 100)
    onset_col = f"onset_{onset_label}pct_frame_offset"
    high_onset = data.loc[high, onset_col].dropna()
    low_onset = data.loc[low, onset_col].dropna()
    if len(high_onset) and len(low_onset):
        high_onset_x = PRE_FRAMES + float(high_onset.median())
        low_onset_x = PRE_FRAMES + float(low_onset.median())
        axes[0].axvline(high_onset_x, color="red", linestyle=":", linewidth=2, label=f"High median {onset_label}% onset")
        axes[0].axvline(low_onset_x, color="black", linestyle=":", linewidth=2, label=f"Low median {onset_label}% onset")
        axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title(label, fontsize=9)
    axes[0].set_ylabel("Pelvis velocity")
    axes[0].set_xlabel("-80 to +20 frames around FP")
    axes[0].set_xticks([0, 20, 40, 60, 80, 100], ["-80", "-60", "-40", "-20", "0", "+20"])

    inference.plot(ax=axes[1])
    axes[1].axvline(PRE_FRAMES, color="0.3", linestyle="--", linewidth=1)
    axes[1].set_xlabel("-80 to +20 frames around FP")
    axes[1].set_xticks([0, 20, 40, 60, 80, 100], ["-80", "-60", "-40", "-20", "0", "+20"])
    if p_values:
        axes[1].text(
            1,
            axes[1].get_ylim()[1] * 0.88,
            f"p = {min(p_values):.3g}",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.7", "pad": 2},
        )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "mode": mode,
        "fp_column": FP_COL,
        "value_column": VALUE_COL,
        "n_high": int(len(y_high)),
        "n_low": int(len(y_low)),
        "mean_speed_high": float(data.loc[high, SPEED_COL].mean()),
        "mean_speed_low": float(data.loc[low, SPEED_COL].mean()),
        "zstar": float(inference.zstar),
        "n_clusters": int(len(inference.clusters)),
        "min_cluster_p": min(p_values) if p_values else np.nan,
        "high_30pct_onset_median_frame": float(data.loc[high, "onset_30pct_frame_offset"].median()),
        "low_30pct_onset_median_frame": float(data.loc[low, "onset_30pct_frame_offset"].median()),
        "high_30pct_onset_mean_frame": float(data.loc[high, "onset_30pct_frame_offset"].mean()),
        "low_30pct_onset_mean_frame": float(data.loc[low, "onset_30pct_frame_offset"].mean()),
        "high_peak_accel_median_frame": float(data.loc[high, "peak_accel_frame_offset"].median()),
        "low_peak_accel_median_frame": float(data.loc[low, "peak_accel_frame_offset"].median()),
        "figure": str(out_path.relative_to(ROOT)),
    }


def onset_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in ["90mph", "quartile", "p55_p45"]:
        high, low, _ = group_masks(data, mode)
        for fraction in ONSET_FRACTIONS:
            label = int(fraction * 100)
            col = f"onset_{label}pct_frame_offset"
            x = data.loc[high, col].dropna()
            y = data.loc[low, col].dropna()
            if len(x) < 2 or len(y) < 2:
                t_value = p_value = np.nan
            else:
                result = pd.Series(dtype=float)
                from scipy import stats

                result = stats.ttest_ind(x, y, equal_var=False)
                t_value = float(result.statistic)
                p_value = float(result.pvalue)
            rows.append(
                {
                    "mode": mode,
                    "threshold_fraction": fraction,
                    "n_high": int(len(x)),
                    "n_low": int(len(y)),
                    "high_median_frame": float(x.median()) if len(x) else np.nan,
                    "low_median_frame": float(y.median()) if len(y) else np.nan,
                    "high_mean_frame": float(x.mean()) if len(x) else np.nan,
                    "low_mean_frame": float(y.mean()) if len(y) else np.nan,
                    "mean_diff_high_minus_low": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
                    "welch_t": t_value,
                    "p": p_value,
                }
            )
    return pd.DataFrame(rows)


def acceleration_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in ["90mph", "quartile", "p55_p45"]:
        high, low, _ = group_masks(data, mode)
        for metric in ["peak_accel_frame_offset", "peak_accel_value"]:
            x = data.loc[high, metric].dropna()
            y = data.loc[low, metric].dropna()
            from scipy import stats

            result = stats.ttest_ind(x, y, equal_var=False) if len(x) >= 2 and len(y) >= 2 else None
            rows.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "threshold_fraction": np.nan,
                    "n_high": int(len(x)),
                    "n_low": int(len(y)),
                    "high_median": float(x.median()) if len(x) else np.nan,
                    "low_median": float(y.median()) if len(y) else np.nan,
                    "high_mean": float(x.mean()) if len(x) else np.nan,
                    "low_mean": float(y.mean()) if len(y) else np.nan,
                    "mean_diff_high_minus_low": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
                    "welch_t": float(result.statistic) if result is not None else np.nan,
                    "p": float(result.pvalue) if result is not None else np.nan,
                }
            )
        for fraction in ACCEL_THRESHOLD_FRACTIONS:
            label = int(fraction * 100)
            col = f"accel_onset_{label}pct_frame_offset"
            x = data.loc[high, col].dropna()
            y = data.loc[low, col].dropna()
            from scipy import stats

            result = stats.ttest_ind(x, y, equal_var=False) if len(x) >= 2 and len(y) >= 2 else None
            rows.append(
                {
                    "mode": mode,
                    "metric": col,
                    "threshold_fraction": fraction,
                    "n_high": int(len(x)),
                    "n_low": int(len(y)),
                    "high_median": float(x.median()) if len(x) else np.nan,
                    "low_median": float(y.median()) if len(y) else np.nan,
                    "high_mean": float(x.mean()) if len(x) else np.nan,
                    "low_mean": float(y.mean()) if len(y) else np.nan,
                    "mean_diff_high_minus_low": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
                    "welch_t": float(result.statistic) if result is not None else np.nan,
                    "p": float(result.pvalue) if result is not None else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    velos = pd.read_csv(VELO_PATH, usecols=["session_pitch", "time", PKH_COL, FP_COL, VALUE_COL])
    speeds = pd.read_csv(POI_PATH, usecols=["session_pitch", SPEED_COL])
    require_columns(velos, ["session_pitch", "time", PKH_COL, FP_COL, VALUE_COL], VELO_PATH)
    require_columns(speeds, ["session_pitch", SPEED_COL], POI_PATH)

    speeds = speeds.dropna(subset=["session_pitch", SPEED_COL]).drop_duplicates("session_pitch")
    matrix = build_matrix(velos, speeds)
    if matrix.empty:
        raise ValueError("No valid -80/+20 frame windows could be extracted")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(OUT_DIR / "pelvis_velocity_fp_poi_neg80_pos20_frame_windows.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame([analyze_mode(matrix, mode) for mode in ["90mph", "quartile", "p55_p45"]])
    sensitivity = onset_sensitivity(matrix)
    accel_sensitivity = acceleration_sensitivity(matrix)
    summary.to_csv(OUT_DIR / "pelvis_velocity_spm_fp_poi_neg80_pos20_summary.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(OUT_DIR / "pelvis_velocity_onset_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    accel_sensitivity.to_csv(OUT_DIR / "pelvis_acceleration_timing_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print("\nOnset threshold sensitivity")
    print(sensitivity.to_string(index=False))
    print("\nAcceleration timing sensitivity")
    print(accel_sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
