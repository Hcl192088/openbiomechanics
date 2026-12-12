from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "baseball_pitching" / "data"
IMG = ROOT / "baseball_pitching" / "imgs"
NOTE = ROOT / "baseball_pitching" / "結論" / "軀幹前傾分析.md"
SUMMARY = ROOT / "baseball_pitching" / "code" / "py" / "trunk_flexion_predictors_summary.csv"

TARGET = "torso_anterior_tilt_br"
GRID = np.linspace(0.0, 100.0, 101)


def corr(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float, float, int]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < 10 or d["x"].nunique() < 2 or d["y"].nunique() < 2:
        return np.nan, np.nan, len(d)
    r, p = stats.pearsonr(d["x"], d["y"])
    return float(r), float(p), int(len(d))


def interp_fp_br(group: pd.DataFrame, col: str) -> np.ndarray | None:
    fp = group["fp_poi_time"].iloc[0]
    br = group["BR_time"].iloc[0]
    if pd.isna(fp) or pd.isna(br) or br <= fp:
        return None
    d = group[["time", col]].dropna().sort_values("time")
    if len(d) < 5:
        return None
    t = d["time"].to_numpy()
    y = d[col].to_numpy()
    sample_t = fp + (br - fp) * GRID / 100.0
    if sample_t[0] < t[0] or sample_t[-1] > t[-1]:
        return None
    return np.interp(sample_t, t, y)


def interp_landmark_displacement(group: pd.DataFrame, cols: list[str]) -> np.ndarray | None:
    fp = group["fp_poi_time"].iloc[0]
    br = group["BR_time"].iloc[0]
    if pd.isna(fp) or pd.isna(br) or br <= fp:
        return None
    d = group[["time", *cols]].dropna().sort_values("time")
    if len(d) < 5:
        return None
    t = d["time"].to_numpy()
    sample_t = fp + (br - fp) * GRID / 100.0
    if sample_t[0] < t[0] or sample_t[-1] > t[-1]:
        return None
    values = np.vstack([np.interp(sample_t, t, d[c].to_numpy()) for c in cols]).T
    return np.linalg.norm(values - values[0], axis=1)


def interp_rear_femur_x_projection_ratio(group: pd.DataFrame) -> np.ndarray | None:
    fp = group["fp_poi_time"].iloc[0]
    br = group["BR_time"].iloc[0]
    cols = ["rear_hip_x", "rear_hip_y", "rear_hip_z", "rear_knee_jc_x", "rear_knee_jc_y", "rear_knee_jc_z"]
    if pd.isna(fp) or pd.isna(br) or br <= fp:
        return None
    d = group[["time", *cols]].dropna().sort_values("time")
    if len(d) < 5:
        return None
    t = d["time"].to_numpy()
    sample_t = fp + (br - fp) * GRID / 100.0
    if sample_t[0] < t[0] or sample_t[-1] > t[-1]:
        return None
    values = {col: np.interp(sample_t, t, d[col].to_numpy()) for col in cols}
    femur_x = values["rear_knee_jc_x"] - values["rear_hip_x"]
    femur_y = values["rear_knee_jc_y"] - values["rear_hip_y"]
    femur_z = values["rear_knee_jc_z"] - values["rear_hip_z"]
    femur_len = np.sqrt(femur_x**2 + femur_y**2 + femur_z**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (values["rear_hip_x"] - values["rear_knee_jc_x"]) / femur_len


def rear_femur_x_projection_ratio_at(group: pd.DataFrame, event_col: str) -> float:
    event_time = group[event_col].iloc[0]
    cols = ["rear_hip_x", "rear_hip_y", "rear_hip_z", "rear_knee_jc_x", "rear_knee_jc_y", "rear_knee_jc_z"]
    if pd.isna(event_time):
        return np.nan
    d = group[["time", *cols]].dropna().sort_values("time")
    if d.empty or event_time < d["time"].min() or event_time > d["time"].max():
        return np.nan
    t = d["time"].to_numpy()
    values = {col: np.interp(event_time, t, d[col].to_numpy()) for col in cols}
    femur = np.array([
        values["rear_knee_jc_x"] - values["rear_hip_x"],
        values["rear_knee_jc_y"] - values["rear_hip_y"],
        values["rear_knee_jc_z"] - values["rear_hip_z"],
    ])
    femur_len = np.linalg.norm(femur)
    if femur_len == 0:
        return np.nan
    return float((values["rear_hip_x"] - values["rear_knee_jc_x"]) / femur_len)


def value_at_event(group: pd.DataFrame, col: str, event_col: str) -> float:
    event_time = group[event_col].iloc[0]
    if pd.isna(event_time):
        return np.nan
    d = group[["time", col]].dropna().sort_values("time")
    if d.empty or event_time < d["time"].min() or event_time > d["time"].max():
        return np.nan
    return float(np.interp(event_time, d["time"].to_numpy(), d[col].to_numpy()))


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
    rcrit = stats.t.ppf(0.975, n - 2) / np.sqrt(stats.t.ppf(0.975, n - 2) ** 2 + n - 2)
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
        return {"cluster": None, "p": np.nan, "max_r": float(np.nanmax(np.abs(rs)))}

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
    return {"cluster": best_cluster, "p": float(p), "max_r": float(np.nanmax(np.abs(rs)))}


def plot_curve(
    name: str,
    rs: np.ndarray,
    cluster: dict,
    out: Path,
    mer_summary: dict[str, float] | None = None,
    ylabel: str = "r with BR trunk flexion",
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color="black", lw=0.8)
    ax.plot(GRID, rs, color="#2563eb", lw=2)
    if cluster["cluster"] is not None:
        s, e, _ = cluster["cluster"]
        ax.axvspan(GRID[s], GRID[e], color="#f59e0b", alpha=0.25, label=f"cluster p={cluster['p']:.3f}")
    if mer_summary:
        ax.axvspan(
            mer_summary["q1"],
            mer_summary["q3"],
            color="#22c55e",
            alpha=0.14,
            label=f"MER IQR {mer_summary['q1']:.1f}-{mer_summary['q3']:.1f}%",
        )
        ax.axvline(
            mer_summary["median"],
            color="#16a34a",
            lw=1.8,
            ls="--",
            label=f"MER median {mer_summary['median']:.1f}%",
        )
    if cluster["cluster"] is not None or mer_summary:
        ax.legend(frameon=False, fontsize=9)
    ax.set_title(name)
    ax.set_xlabel("FP-BR (%)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    poi = pd.read_csv(DATA / "poi" / "poi_metrics.csv").set_index("session_pitch")
    target = poi[TARGET]

    poi_predictors = [
        "pelvis_anterior_tilt_fp",
        "torso_anterior_tilt_fp",
        "torso_lateral_tilt_fp",
        "pelvis_lateral_tilt_fp",
        "shoulder_horizontal_abduction_fp",
        "max_shoulder_external_rotation",
        "shoulder_external_rotation_fp",
        "lead_knee_extension_from_fp_to_br",
        "stride_length",
        "stride_angle",
        "rotation_hip_shoulder_separation_fp",
        "max_rotation_hip_shoulder_separation",
        "lead_grf_mag_max",
        "lead_grf_z_max",
        "rear_grf_mag_max",
        "max_rear_hip_flexion",
    ]
    rows = []
    for col in poi_predictors:
        if col in poi.columns:
            r, p, n = corr(poi[col], target)
            rows.append({"family": "poi", "metric": col, "r": r, "p": p, "n": n})

    joint = pd.read_csv(DATA / "full_sig" / "joint_angles.csv")
    landmark = pd.read_csv(DATA / "full_sig" / "landmarks.csv")
    mer_pct = []
    for _, group in joint.groupby("session_pitch", sort=False):
        fp = group["fp_poi_time"].iloc[0]
        mer = group["MER_time"].iloc[0]
        br = group["BR_time"].iloc[0]
        if pd.notna(fp) and pd.notna(mer) and pd.notna(br) and br > fp:
            pct = (mer - fp) / (br - fp) * 100.0
            if 0 <= pct <= 100:
                mer_pct.append(float(pct))
    mer_summary = {
        "median": float(np.median(mer_pct)),
        "q1": float(np.percentile(mer_pct, 25)),
        "q3": float(np.percentile(mer_pct, 75)),
    }

    ts_specs = {
        "Pelvis anterior tilt": ("joint", "pelvis_angle_x"),
        "Lead hip flexion": ("joint", "lead_hip_angle_x"),
        "Rear hip flexion-extension": ("joint", "rear_hip_angle_x"),
        "Rear knee flexion-extension": ("joint", "rear_knee_angle_x"),
        "Shoulder horizontal abduction": ("joint", "shoulder_angle_x"),
        "Rear foot displacement": ("landmark", ["rear_ankle_jc_x", "rear_ankle_jc_y", "rear_ankle_jc_z"]),
        "Rear femur posterior x projection ratio": ("rear_femur_x_projection_ratio", None),
    }

    curve_summaries = []
    for label, spec in ts_specs.items():
        series = {}
        if spec[0] == "joint":
            col = spec[1]
            for sid, group in joint.groupby("session_pitch", sort=False):
                arr = interp_fp_br(group, col)
                if arr is not None:
                    series[sid] = arr
        else:
            if spec[0] == "landmark":
                cols = spec[1]
                for sid, group in landmark.groupby("session_pitch", sort=False):
                    arr = interp_landmark_displacement(group, cols)
                    if arr is not None:
                        series[sid] = arr
            elif spec[0] == "rear_femur_x_projection_ratio":
                for sid, group in landmark.groupby("session_pitch", sort=False):
                    arr = interp_rear_femur_x_projection_ratio(group)
                    if arr is not None:
                        series[sid] = arr
        rs, ids = r_curve(series, target)
        cl = cluster_p(rs, series, target, ids)
        slug = label.lower().replace(" ", "_").replace("-", "_")
        plot_curve(label, rs, cl, IMG / f"trunk_flexion_{slug}_r_curve.png", mer_summary=mer_summary)

        max_i = int(np.nanargmax(np.abs(rs)))
        end_r, end_p, end_n = corr([series[k][-1] for k in ids], target.loc[ids])
        rows.append({"family": "timeseries_end", "metric": f"{label} end FP-BR", "r": end_r, "p": end_p, "n": end_n})
        curve_summaries.append({
            "metric": label,
            "n": len(ids),
            "max_abs_r": float(rs[max_i]),
            "max_abs_r_pct": float(GRID[max_i]),
            "cluster_start": None if cl["cluster"] is None else float(GRID[cl["cluster"][0]]),
            "cluster_end": None if cl["cluster"] is None else float(GRID[cl["cluster"][1]]),
            "cluster_p": cl["p"],
        })

    mer_rows = []
    for sid, group in landmark.groupby("session_pitch", sort=False):
        if sid not in target.index:
            continue
        femur_mer = rear_femur_x_projection_ratio_at(group, "MER_time")
        femur_br = rear_femur_x_projection_ratio_at(group, "BR_time")
        mer_rows.append({
            "session_pitch": sid,
            "rear_femur_posterior_x_projection_ratio_mer": femur_mer,
            "rear_femur_posterior_x_projection_ratio_br": femur_br,
        })
    mer_df = pd.DataFrame(mer_rows).set_index("session_pitch")
    joint_rows = []
    for sid, group in joint.groupby("session_pitch", sort=False):
        if sid not in target.index:
            continue
        pelvis_mer = value_at_event(group, "pelvis_angle_x", "MER_time")
        rear_hip_mer = value_at_event(group, "rear_hip_angle_x", "MER_time")
        joint_rows.append({
            "session_pitch": sid,
            "pelvis_angle_x_mer": pelvis_mer,
            "rear_hip_angle_x_mer": rear_hip_mer,
            "pelvis_plus_rear_hip_x_mer": pelvis_mer + rear_hip_mer,
            "torso_angle_x_mer": value_at_event(group, "torso_angle_x", "MER_time"),
        })
    mer_df = mer_df.join(pd.DataFrame(joint_rows).set_index("session_pitch"))
    mer_df = mer_df.join(poi[["torso_anterior_tilt_mer", "torso_anterior_tilt_br"]])
    mer_comparisons = [
        ("rear_femur_posterior_x_projection_ratio_mer", "torso_anterior_tilt_mer", "rear femur projection @ MER vs torso anterior tilt @ MER"),
        ("rear_femur_posterior_x_projection_ratio_mer", "torso_anterior_tilt_br", "rear femur projection @ MER vs torso anterior tilt @ BR"),
        ("rear_femur_posterior_x_projection_ratio_mer", "pelvis_plus_rear_hip_x_mer", "rear femur projection @ MER vs pelvis anterior tilt + rear hip extension @ MER"),
        ("pelvis_plus_rear_hip_x_mer", "torso_anterior_tilt_mer", "pelvis anterior tilt + rear hip extension @ MER vs torso anterior tilt @ MER"),
        ("pelvis_plus_rear_hip_x_mer", "torso_anterior_tilt_br", "pelvis anterior tilt + rear hip extension @ MER vs torso anterior tilt @ BR"),
    ]
    mer_summary_rows = []
    for xcol, ycol, label in mer_comparisons:
        r, p, n = corr(mer_df[xcol], mer_df[ycol])
        mer_summary_rows.append({"comparison": label, "r": r, "p": p, "n": n})

    summary = pd.DataFrame(rows).sort_values("r", key=lambda s: s.abs(), ascending=False)
    summary.to_csv(SUMMARY, index=False)

    curve_df = pd.DataFrame(curve_summaries)
    mer_summary_df = pd.DataFrame(mer_summary_rows)
    lines = [
        "---",
        'up: "[[軀幹]]"',
        "---",
        "",
        "# 軀幹前傾分析",
        "",
        "## 簡短結論",
        f"- 目標變數：`{TARGET}`，n = {int(target.notna().sum())}。",
        "- 目前最穩定的單點預測仍是「已經在 FP 出現的軀幹姿勢」；這比較像姿勢延續，不是上游原因。",
        "- 骨盆前傾在 FP 的單點相關偏弱，但 FP-BR 時間序列和 BR 軀幹前傾有明顯連續區段，代表它比較像「落地後骨盆持續往前傾」的問題。",
        "- 後髖角度、前髖角度與後腳位移都有連續時間區段；後膝角度效果最弱，暫時不宜當主機制。",
        "- 後腳位移的 cluster 很長，而且早期百分點也有相關，下一步要拆成位移量、速度、方向分量，避免把 FP-BR 時間長短混進來。",
        "- 後股骨往後延伸程度用 `rear femur posterior x projection ratio` 表示，這是 landmark 前後向投影比例，不同於 BR 當下的矢狀面股骨角度；SPM 未形成 cluster，MER 單點也未明顯預測軀幹前傾。",
        "- 這個後股骨幾何指標和 `pelvis anterior tilt + rear hip extension` 在 MER 幾乎是同一類資訊，較適合作為幾何整合指標，而不是新的獨立軀幹前傾預測因子。",
        "- 水平肩外展與 MER 可以保留在投球手/軀幹交界：`max_shoulder_external_rotation` 是強單點指標，水平肩外展時間序列則集中在後段。",
        "",
        "## POI 單點相關",
        "",
        "| 指標 | r | p | n |",
        "|---|---:|---:|---:|",
    ]
    for _, row in summary.head(12).iterrows():
        lines.append(f"| `{row['metric']}` | {row['r']:.3f} | {row['p']:.4g} | {int(row['n'])} |")

    lines += [
        "",
        "## FP-BR 時間序列",
        "",
        "以下是 FP-BR 0-100% normalize 後的 r curve 與 permutation cluster screen；這裡先當作探索性 SPM，不等同正式 `spm1d` 模型。",
        "",
        "| 指標 | 最大絕對 r | 位置 (% FP-BR) | cluster | cluster p | n |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for _, row in curve_df.iterrows():
        cluster = "無" if pd.isna(row["cluster_start"]) else f"{row['cluster_start']:.0f}-{row['cluster_end']:.0f}%"
        lines.append(f"| {row['metric']} | {row['max_abs_r']:.3f} | {row['max_abs_r_pct']:.0f}% | {cluster} | {row['cluster_p']:.4g} | {int(row['n'])} |")

    lines += [
        "",
        "## MER 單點幾何檢查",
        "",
        "`rear femur posterior x projection ratio` 定義為 `(rear_hip_x - rear_knee_jc_x) / rear_femur_length`；+X 朝本壘，因此數值越大代表後膝相對後髖越在投手身後。",
        "",
        "| 比較 | r | p | n |",
        "|---|---:|---:|---:|",
    ]
    for _, row in mer_summary_df.iterrows():
        lines.append(f"| {row['comparison']} | {row['r']:.3f} | {row['p']:.4g} | {int(row['n'])} |")

    lines += [
        "",
        "## 圖",
        "",
        "![Pelvis anterior tilt r curve](../imgs/trunk_flexion_pelvis_anterior_tilt_r_curve.png)",
        "",
        "![Rear foot displacement r curve](../imgs/trunk_flexion_rear_foot_displacement_r_curve.png)",
        "",
        "![Lead hip flexion r curve](../imgs/trunk_flexion_lead_hip_flexion_r_curve.png)",
        "",
        "![Rear hip flexion-extension r curve](../imgs/trunk_flexion_rear_hip_flexion_extension_r_curve.png)",
        "",
        "![Rear knee flexion-extension r curve](../imgs/trunk_flexion_rear_knee_flexion_extension_r_curve.png)",
        "",
        "![Shoulder horizontal abduction r curve](../imgs/trunk_flexion_shoulder_horizontal_abduction_r_curve.png)",
        "",
        "![Rear femur posterior x projection ratio r curve](../imgs/trunk_flexion_rear_femur_posterior_x_projection_ratio_r_curve.png)",
        "",
        "## 重跑方式",
        "",
        "```powershell",
        "C:\\Users\\User\\AppData\\Local\\Microsoft\\WindowsApps\\pwsh.exe -Command '$env:PYTHONIOENCODING=\"utf-8\"; . .\\baseball_pitching_env\\Scripts\\Activate.ps1; python .\\baseball_pitching\\code\\py\\analyze_trunk_flexion_predictors.py'",
        "```",
        "",
        f"完整表格輸出：`{SUMMARY.relative_to(ROOT)}`",
        "",
    ]
    NOTE.write_text("\n".join(lines), encoding="utf-8")

    print(summary.head(20).to_string(index=False))
    print(curve_df.to_string(index=False))
    print(f"Wrote {NOTE}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
