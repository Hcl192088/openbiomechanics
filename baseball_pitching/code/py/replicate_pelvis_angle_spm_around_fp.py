from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spm1d


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "baseball_pitching" / "data"
IMG_DIR = ROOT / "baseball_pitching" / "imgs"
OUT_DIR = ROOT / "baseball_pitching" / "code" / "py" / "pelvis_angle_spm_fp_outputs"

ANGLE_PATH = DATA_DIR / "full_sig" / "joint_angles.csv"
POI_PATH = DATA_DIR / "poi" / "poi_metrics.csv"

MAIN_FP_COL = "fp_poi_time"
DEBUG_FP_COLS = ["fp_100_time", "fp_10_time"]
VALUE_COL = "pelvis_angle_z"
SPEED_COL = "pitch_speed_mph"
N_FRAMES_EACH_SIDE = 20


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")


def one_event_value(group: pd.DataFrame, col: str, session_pitch: str, strict: bool) -> float | None:
    values = group[col].dropna().unique()
    if len(values) == 0 and not strict:
        return None
    if len(values) != 1:
        raise ValueError(f"{session_pitch} has {len(values)} non-null unique values for {col}")
    return float(values[0])


def extract_window(group: pd.DataFrame, session_pitch: str, fp_col: str, strict: bool) -> np.ndarray | None:
    fp_time = one_event_value(group, fp_col, session_pitch, strict)
    if fp_time is None:
        return None
    ordered = group[["time", VALUE_COL]].dropna().sort_values("time").reset_index(drop=True)
    if ordered.empty:
        return None

    fp_idx = int((ordered["time"] - fp_time).abs().idxmin())
    start = fp_idx - N_FRAMES_EACH_SIDE
    end = fp_idx + N_FRAMES_EACH_SIDE
    if start < 0 or end >= len(ordered):
        return None

    return ordered.loc[start:end, VALUE_COL].to_numpy(dtype=float)


def build_matrix(angles: pd.DataFrame, speeds: pd.DataFrame, fp_col: str, strict: bool) -> pd.DataFrame:
    rows = []
    speed_map = dict(zip(speeds["session_pitch"].astype(str), speeds[SPEED_COL].astype(float)))
    for session_pitch, group in angles.groupby("session_pitch", sort=False):
        session_pitch = str(session_pitch)
        if session_pitch not in speed_map:
            continue
        window = extract_window(group, session_pitch, fp_col, strict)
        if window is None:
            continue
        row = {
            "session_pitch": session_pitch,
            SPEED_COL: speed_map[session_pitch],
        }
        for idx, value in enumerate(window):
            row[f"frame_{idx - N_FRAMES_EACH_SIDE:+d}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def group_masks(data: pd.DataFrame, mode: str) -> tuple[pd.Series, pd.Series, str]:
    if mode == "90mph":
        high = data[SPEED_COL] > 90
        low = data[SPEED_COL] <= 90
        return high, low, "high > 90 mph vs low <= 90 mph"
    if mode == "quartile":
        q75 = data[SPEED_COL].quantile(0.75)
        q25 = data[SPEED_COL].quantile(0.25)
        high = data[SPEED_COL] >= q75
        low = data[SPEED_COL] <= q25
        return high, low, f"top quartile >= {q75:.1f} mph vs bottom quartile <= {q25:.1f} mph"
    if mode == "tertile":
        q67 = data[SPEED_COL].quantile(2 / 3)
        q33 = data[SPEED_COL].quantile(1 / 3)
        high = data[SPEED_COL] >= q67
        low = data[SPEED_COL] <= q33
        return high, low, f"top tertile >= {q67:.1f} mph vs bottom tertile <= {q33:.1f} mph"
    if mode == "p55_p45":
        q55 = data[SPEED_COL].quantile(0.55)
        q45 = data[SPEED_COL].quantile(0.45)
        high = data[SPEED_COL] >= q55
        low = data[SPEED_COL] <= q45
        return high, low, f">= 55th pct {q55:.1f} mph vs <= 45th pct {q45:.1f} mph"
    raise ValueError(f"unknown group mode: {mode}")


def sem(values: np.ndarray) -> np.ndarray:
    return np.nanstd(values, axis=0, ddof=1) / np.sqrt(values.shape[0])


def plot_result(
    y_high: np.ndarray,
    y_low: np.ndarray,
    inference,
    x: np.ndarray,
    group_label: str,
    fp_col: str,
    p_value: float,
    out_path: Path,
) -> None:
    high_mean = np.nanmean(y_high, axis=0)
    low_mean = np.nanmean(y_low, axis=0)
    high_sem = sem(y_high)
    low_sem = sem(y_low)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=200)

    axes[0].plot(x, high_mean, color="red", linewidth=2)
    axes[0].fill_between(x, high_mean - high_sem, high_mean + high_sem, color="red", alpha=0.25, linewidth=0)
    axes[0].plot(x, low_mean, color="black", linewidth=2)
    axes[0].fill_between(x, low_mean - low_sem, low_mean + low_sem, color="gray", alpha=0.25, linewidth=0)
    axes[0].axhline(0, color="0.6", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Pelvis angle")
    axes[0].set_xlabel("+/- 20 Frames around FP")
    axes[0].set_xlim(0, 40)
    axes[0].set_xticks([0, 10, 20, 30, 40])
    axes[0].set_title(f"{fp_col}; {group_label}", fontsize=8)

    inference.plot(ax=axes[1])
    axes[1].set_xlabel("+/- 20 Frames around FP")
    axes[1].set_xlim(0, 40)
    axes[1].set_xticks([0, 10, 20, 30, 40])
    axes[1].set_ylabel("SPM(t)")
    if np.isfinite(p_value):
        axes[1].text(
            1,
            axes[1].get_ylim()[1] * 0.88,
            f"p = {p_value:.3f}",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.7", "pad": 2},
        )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def analyze_mode(data: pd.DataFrame, mode: str, fp_col: str) -> dict[str, float | int | str]:
    high_mask, low_mask, group_label = group_masks(data, mode)
    frame_cols = [f"frame_{idx:+d}" for idx in range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1)]
    y_high = data.loc[high_mask, frame_cols].to_numpy(dtype=float)
    y_low = data.loc[low_mask, frame_cols].to_numpy(dtype=float)
    if len(y_high) < 2 or len(y_low) < 2:
        raise ValueError(f"{mode} has too few pitches: high={len(y_high)}, low={len(y_low)}")

    test = spm1d.stats.ttest2(y_high, y_low, equal_var=False)
    inference = test.inference(alpha=0.05, two_tailed=True, interp=True)
    x = np.arange(0, 2 * N_FRAMES_EACH_SIDE + 1)

    p_values = [float(cluster.P) for cluster in inference.clusters]
    min_p = min(p_values) if p_values else np.nan
    fp_slug = fp_col.replace("_time", "")
    out_path = IMG_DIR / f"pelvis_angle_spm_{fp_slug}_{mode}.png"
    plot_result(y_high, y_low, inference, x, group_label, fp_col, min_p, out_path)

    return {
        "mode": mode,
        "fp_column": fp_col,
        "value_column": VALUE_COL,
        "n_high": int(len(y_high)),
        "n_low": int(len(y_low)),
        "mean_speed_high": float(data.loc[high_mask, SPEED_COL].mean()),
        "mean_speed_low": float(data.loc[low_mask, SPEED_COL].mean()),
        "zstar": float(inference.zstar),
        "n_clusters": int(len(inference.clusters)),
        "min_cluster_p": min_p,
        "figure": str(out_path.relative_to(ROOT)),
    }


def scan_percentiles(data: pd.DataFrame, fp_col: str) -> pd.DataFrame:
    frame_cols = [f"frame_{idx:+d}" for idx in range(-N_FRAMES_EACH_SIDE, N_FRAMES_EACH_SIDE + 1)]
    rows = []
    for pct in range(55, 91, 5):
        high_threshold = data[SPEED_COL].quantile(pct / 100)
        low_threshold = data[SPEED_COL].quantile(1 - pct / 100)
        high = data[SPEED_COL] >= high_threshold
        low = data[SPEED_COL] <= low_threshold
        y_high = data.loc[high, frame_cols].to_numpy(dtype=float)
        y_low = data.loc[low, frame_cols].to_numpy(dtype=float)
        if len(y_high) < 2 or len(y_low) < 2:
            continue
        inference = spm1d.stats.ttest2(y_high, y_low, equal_var=False).inference(
            alpha=0.05,
            two_tailed=True,
            interp=True,
        )
        p_values = [float(cluster.P) for cluster in inference.clusters]
        rows.append(
            {
                "fp_column": fp_col,
                "upper_percentile": pct,
                "lower_percentile": 100 - pct,
                "high_threshold_mph": float(high_threshold),
                "low_threshold_mph": float(low_threshold),
                "n_high": int(len(y_high)),
                "n_low": int(len(y_low)),
                "zstar": float(inference.zstar),
                "n_clusters": int(len(inference.clusters)),
                "min_cluster_p": min(p_values) if p_values else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    fp_cols = [MAIN_FP_COL, *DEBUG_FP_COLS]
    angles = pd.read_csv(ANGLE_PATH, usecols=["session_pitch", "time", *fp_cols, VALUE_COL])
    speeds = pd.read_csv(POI_PATH, usecols=["session_pitch", SPEED_COL])
    require_columns(angles, ["session_pitch", "time", *fp_cols, VALUE_COL], ANGLE_PATH)
    require_columns(speeds, ["session_pitch", SPEED_COL], POI_PATH)

    speeds = speeds.dropna(subset=["session_pitch", SPEED_COL]).drop_duplicates("session_pitch")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    percentile_sweeps = []
    for fp_col in fp_cols:
        matrix = build_matrix(angles, speeds, fp_col, strict=(fp_col == MAIN_FP_COL))
        if matrix.empty:
            raise ValueError(f"No valid +/-20 frame windows could be extracted for {fp_col}")
        matrix.to_csv(OUT_DIR / f"pelvis_angle_{fp_col}_frame_windows.csv", index=False, encoding="utf-8-sig")
        percentile_sweeps.append(scan_percentiles(matrix, fp_col))
        for mode in ["90mph", "quartile", "tertile", "p55_p45"]:
            summaries.append(analyze_mode(matrix, mode, fp_col))

    summary = pd.DataFrame(summaries)
    sweep = pd.concat(percentile_sweeps, ignore_index=True)
    summary.to_csv(OUT_DIR / "pelvis_angle_spm_summary.csv", index=False, encoding="utf-8-sig")
    sweep.to_csv(OUT_DIR / "pelvis_angle_spm_percentile_sweep.csv", index=False, encoding="utf-8-sig")

    print(summary.to_string(index=False))
    print("\nPercentile sweep closest to p=0.008:")
    candidates = sweep.dropna(subset=["min_cluster_p"]).copy()
    candidates["abs_delta_from_0p008"] = (candidates["min_cluster_p"] - 0.008).abs()
    print(candidates.sort_values("abs_delta_from_0p008").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
