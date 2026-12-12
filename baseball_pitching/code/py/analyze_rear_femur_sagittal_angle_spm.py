from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "baseball_pitching" / "data"
IMG = ROOT / "baseball_pitching" / "imgs"
NOTE = ROOT / "baseball_pitching" / "結論" / "後股骨矢狀面角度時序分析.md"
SUMMARY = ROOT / "baseball_pitching" / "code" / "py" / "rear_femur_sagittal_angle_spm_summary.csv"

TARGET = "torso_anterior_tilt_br"
GRID = np.linspace(0.0, 100.0, 101)
REQUIRED_JOINT_COLUMNS = {
    "session_pitch",
    "time",
    "fp_poi_time",
    "MER_time",
    "BR_time",
    "pelvis_angle_x",
    "rear_hip_angle_x",
}


def require_columns(df: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"{source} missing required columns: {missing}")


def corr(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float, float, int]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < 10 or d["x"].nunique() < 2 or d["y"].nunique() < 2:
        return np.nan, np.nan, len(d)
    r, p = stats.pearsonr(d["x"], d["y"])
    return float(r), float(p), int(len(d))


def femur_angle_series(group: pd.DataFrame) -> pd.DataFrame:
    d = group[["time", "pelvis_angle_x", "rear_hip_angle_x"]].dropna().sort_values("time").copy()
    d["rear_femur_sagittal_angle"] = d["pelvis_angle_x"] - d["rear_hip_angle_x"]
    return d[["time", "rear_femur_sagittal_angle"]]


def interp_fp_br(group: pd.DataFrame) -> np.ndarray | None:
    fp = group["fp_poi_time"].iloc[0]
    br = group["BR_time"].iloc[0]
    if pd.isna(fp) or pd.isna(br) or br <= fp:
        return None
    d = femur_angle_series(group)
    if len(d) < 5:
        return None
    t = d["time"].to_numpy()
    sample_t = fp + (br - fp) * GRID / 100.0
    if sample_t[0] < t[0] or sample_t[-1] > t[-1]:
        return None
    return np.interp(sample_t, t, d["rear_femur_sagittal_angle"].to_numpy())


def value_at_event(group: pd.DataFrame, event_col: str) -> float:
    event_time = group[event_col].iloc[0]
    if pd.isna(event_time):
        return np.nan
    d = femur_angle_series(group)
    if d.empty or event_time < d["time"].min() or event_time > d["time"].max():
        return np.nan
    return float(np.interp(event_time, d["time"].to_numpy(), d["rear_femur_sagittal_angle"].to_numpy()))


def r_curve(series: dict[str, np.ndarray], target: pd.Series) -> tuple[np.ndarray, list[str]]:
    ids = [k for k in series if k in target.index and pd.notna(target.loc[k])]
    mat = np.vstack([series[k] for k in ids])
    y = target.loc[ids].to_numpy()
    rs = np.array([
        np.nan if np.nanstd(mat[:, i]) == 0 else stats.pearsonr(mat[:, i], y)[0]
        for i in range(mat.shape[1])
    ])
    return rs, ids


def cluster_p(rs: np.ndarray, series: dict[str, np.ndarray], target: pd.Series, ids: list[str], n_perm: int = 500) -> dict:
    mat = np.vstack([series[k] for k in ids])
    y = target.loc[ids].to_numpy()
    n = len(y)
    rcrit_t = stats.t.ppf(0.975, n - 2)
    rcrit = rcrit_t / np.sqrt(rcrit_t**2 + n - 2)
    mask = np.abs(rs) >= rcrit

    clusters = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if start is not None and (not v or i == len(mask) - 1):
            end = i - 1 if not v else i
            mass = float(np.sum(np.abs(rs[start : end + 1]) - rcrit))
            clusters.append((start, end, mass))
            start = None
    if not clusters:
        return {"cluster": None, "p": np.nan, "rcrit": float(rcrit)}

    rng = np.random.default_rng(42)
    max_masses = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        prs = np.array([
            np.nan if np.nanstd(mat[:, i]) == 0 else stats.pearsonr(mat[:, i], yp)[0]
            for i in range(mat.shape[1])
        ])
        prs = np.nan_to_num(prs, nan=0.0)
        pmask = np.abs(prs) >= rcrit
        best = 0.0
        pstart = None
        for i, v in enumerate(pmask):
            if v and pstart is None:
                pstart = i
            if pstart is not None and (not v or i == len(pmask) - 1):
                pend = i - 1 if not v else i
                best = max(best, float(np.sum(np.abs(prs[pstart : pend + 1]) - rcrit)))
                pstart = None
        max_masses.append(best)

    best_cluster = max(clusters, key=lambda x: x[2])
    p = (1 + sum(m >= best_cluster[2] for m in max_masses)) / (n_perm + 1)
    return {"cluster": best_cluster, "p": float(p), "rcrit": float(rcrit)}


def mer_timing_summary(joint: pd.DataFrame) -> dict[str, float]:
    pct = []
    for _, group in joint.groupby("session_pitch", sort=False):
        fp = group["fp_poi_time"].iloc[0]
        mer = group["MER_time"].iloc[0]
        br = group["BR_time"].iloc[0]
        if pd.notna(fp) and pd.notna(mer) and pd.notna(br) and br > fp:
            value = (mer - fp) / (br - fp) * 100.0
            if 0 <= value <= 100:
                pct.append(float(value))
    if not pct:
        raise ValueError("No valid MER timing inside FP-BR interval.")
    return {
        "median": float(np.median(pct)),
        "q1": float(np.percentile(pct, 25)),
        "q3": float(np.percentile(pct, 75)),
    }


def plot_curve(rs: np.ndarray, cluster: dict, out: Path, mer: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color="black", lw=0.8)
    ax.plot(GRID, rs, color="#2563eb", lw=2)
    ax.axhline(cluster["rcrit"], color="#64748b", lw=0.9, ls=":")
    ax.axhline(-cluster["rcrit"], color="#64748b", lw=0.9, ls=":")
    if cluster["cluster"] is not None:
        s, e, _ = cluster["cluster"]
        ax.axvspan(GRID[s], GRID[e], color="#f59e0b", alpha=0.25, label=f"cluster p={cluster['p']:.3f}")
    ax.axvspan(mer["q1"], mer["q3"], color="#22c55e", alpha=0.14, label=f"MER IQR {mer['q1']:.1f}-{mer['q3']:.1f}%")
    ax.axvline(mer["median"], color="#16a34a", lw=1.8, ls="--", label=f"MER median {mer['median']:.1f}%")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Rear femur sagittal angle vs BR trunk flexion")
    ax.set_xlabel("FP-BR (%)")
    ax.set_ylabel("r with BR trunk flexion")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    poi_path = DATA / "poi" / "poi_metrics.csv"
    joint_path = DATA / "full_sig" / "joint_angles.csv"
    poi = pd.read_csv(poi_path).set_index("session_pitch")
    joint = pd.read_csv(joint_path)
    require_columns(joint, REQUIRED_JOINT_COLUMNS, joint_path)
    if TARGET not in poi.columns:
        raise ValueError(f"{poi_path} missing required column: {TARGET}")

    target = poi[TARGET]
    series = {}
    event_rows = []
    for sid, group in joint.groupby("session_pitch", sort=False):
        arr = interp_fp_br(group)
        if arr is not None:
            series[sid] = arr
        if sid in target.index:
            event_rows.append({
                "session_pitch": sid,
                "rear_femur_sagittal_angle_fp": value_at_event(group, "fp_poi_time"),
                "rear_femur_sagittal_angle_mer": value_at_event(group, "MER_time"),
                "rear_femur_sagittal_angle_br": value_at_event(group, "BR_time"),
            })

    rs, ids = r_curve(series, target)
    cluster = cluster_p(rs, series, target, ids)
    mer = mer_timing_summary(joint)
    out_img = IMG / "trunk_flexion_rear_femur_sagittal_angle_r_curve.png"
    plot_curve(rs, cluster, out_img, mer)

    event_df = pd.DataFrame(event_rows).set_index("session_pitch")
    event_df = event_df.join(target)
    event_summary = []
    for col, label in [
        ("rear_femur_sagittal_angle_fp", "FP"),
        ("rear_femur_sagittal_angle_mer", "MER"),
        ("rear_femur_sagittal_angle_br", "BR"),
    ]:
        r, p, n = corr(event_df[col], event_df[TARGET])
        event_summary.append({"event": label, "r": r, "p": p, "n": n})

    max_i = int(np.nanargmax(np.abs(rs)))
    cluster_text = "無"
    if cluster["cluster"] is not None:
        s, e, _ = cluster["cluster"]
        cluster_text = f"{GRID[s]:.0f}-{GRID[e]:.0f}%"

    summary_rows = [
        {
            "metric": "rear_femur_sagittal_angle",
            "definition": "pelvis_angle_x - rear_hip_angle_x",
            "n": len(ids),
            "max_abs_r": float(rs[max_i]),
            "max_abs_r_pct": float(GRID[max_i]),
            "cluster": cluster_text,
            "cluster_p": cluster["p"],
            "mer_median_pct": mer["median"],
            "mer_q1_pct": mer["q1"],
            "mer_q3_pct": mer["q3"],
        },
        *[
            {
                "metric": f"rear_femur_sagittal_angle_{row['event'].lower()}",
                "definition": "pelvis_angle_x - rear_hip_angle_x",
                "n": row["n"],
                "max_abs_r": row["r"],
                "max_abs_r_pct": np.nan,
                "cluster": row["event"],
                "cluster_p": row["p"],
                "mer_median_pct": mer["median"],
                "mer_q1_pct": mer["q1"],
                "mer_q3_pct": mer["q3"],
            }
            for row in event_summary
        ],
    ]
    pd.DataFrame(summary_rows).to_csv(SUMMARY, index=False)

    lines = [
        "---",
        'up: "[[軀幹前傾分析]]"',
        "---",
        "",
        "# 後股骨矢狀面角度時序分析",
        "",
        "## 簡短結論",
        "",
        f"- 指標：`pelvis_angle_x - rear_hip_angle_x`，用來表示後股骨矢狀面角度。",
        f"- 目標變數：`{TARGET}`；FP-BR normalize 後 n = {len(ids)}。",
        f"- FP-BR 時序最大相關出現在 {GRID[max_i]:.0f}% FP-BR，r = {rs[max_i]:.3f}。",
        f"- permutation cluster screen：cluster = {cluster_text}，cluster p = {cluster['p']:.4g}。",
        f"- MER 時間位於 FP-BR median {mer['median']:.1f}%（IQR {mer['q1']:.1f}-{mer['q3']:.1f}%）。",
        "- 解讀：如果 cluster 主要落在後段或接近 BR，應視為釋球姿勢逐步形成的同時關聯；不能直接當成早期上游預測因子。",
        "",
        "## 事件單點相關",
        "",
        "| 事件 | r vs BR trunk flexion | p | n |",
        "|---|---:|---:|---:|",
    ]
    for row in event_summary:
        lines.append(f"| {row['event']} | {row['r']:.3f} | {row['p']:.4g} | {int(row['n'])} |")
    lines += [
        "",
        "## 圖",
        "",
        "![Rear femur sagittal angle r curve](../imgs/trunk_flexion_rear_femur_sagittal_angle_r_curve.png)",
        "",
        "## 重跑方式",
        "",
        "```powershell",
        "C:\\Users\\User\\AppData\\Local\\Microsoft\\WindowsApps\\pwsh.exe -Command '$env:PYTHONIOENCODING=\"utf-8\"; . .\\baseball_pitching_env\\Scripts\\Activate.ps1; python .\\baseball_pitching\\code\\py\\analyze_rear_femur_sagittal_angle_spm.py'",
        "```",
        "",
        f"完整表格輸出：`{SUMMARY.relative_to(ROOT)}`",
        "",
    ]
    NOTE.write_text("\n".join(lines), encoding="utf-8")

    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"Wrote {NOTE}")
    print(f"Wrote {SUMMARY}")
    print(f"Wrote {out_img}")


if __name__ == "__main__":
    main()
