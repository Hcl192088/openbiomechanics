"""Figure: is the "HSS matters most at FP pelvis 30-40 deg" R^2 pattern real or noise?

Left : cutpoint sensitivity - R^2 of max HSS vs speed (pitcher means) in low / middle / high pelvis band for
       several cutpoint pairs (original 30/40 highlighted).
Right: permutation null - spread (max - min band R^2) when FP pelvis angle is shuffled across pitchers,
       with the observed spread marked.
Data/definitions as analyze_hss_band_mechanism.py (FP = fp_poi_time).
Output: baseball_pitching/imgs/hss_pelvis_band_noise_check.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_hss_band_mechanism import DATA, r2_by_band  # noqa: F401
import analyze_hss_band_mechanism as m
import pandas as pd

HERE = Path(__file__).resolve().parent
IMG = HERE.parents[1] / "imgs" / "hss_pelvis_band_noise_check.png"
NP = 5000
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_LOW, C_MID, C_HIGH = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (fixed order)
CUTS = [(30, 40), (25, 35), (28, 38), (32, 42), (25, 40), (30, 45), (35, 45)]


def load():
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "max_rotation_hip_shoulder_separation",
                                                            "pelvis_rotation_fp"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph"])
    P = poi.merge(meta, on="session_pitch", validate="one_to_one")
    return P.drop(columns="session_pitch").groupby("session").mean().rename(columns={
        "max_rotation_hip_shoulder_separation": "hss", "pelvis_rotation_fp": "pelvis", "pitch_speed_mph": "speed"})


def main():
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "axes.unicode_minus": False})
    A = load()
    rng = np.random.default_rng(1)
    obs = r2_by_band(A, [30, 40]) * 100
    spread_obs = np.nanmax(obs) - np.nanmin(obs)
    null = np.array([np.ptp(r2_by_band(A.assign(pelvis=rng.permutation(A.pelvis.to_numpy())), [30, 40]) * 100)
                     for _ in range(NP)])
    p_perm = (null >= spread_obs).mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.patch.set_facecolor("white")

    # Left: cutpoint sensitivity dot plot
    for i, (lo, hi) in enumerate(CUTS):
        r = r2_by_band(A, [lo, hi]) * 100
        y = len(CUTS) - 1 - i
        if i == 0:
            ax1.axhspan(y - 0.45, y + 0.45, color="#f3f3f3", zorder=0)
        ax1.plot([np.nanmin(r), np.nanmax(r)], [y, y], color=GRID, lw=2, zorder=1)
        for v, c in zip(r, [C_LOW, C_MID, C_HIGH]):
            ax1.scatter(v, y, s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax1.text(np.nanmax(r) + 1.2, y, f"中間組 {r[1]:.0f}%", va="center", fontsize=9, color=INK2)
    ax1.set_yticks(range(len(CUTS)))
    ax1.set_yticklabels([f"{lo}° / {hi}°" + ("（原圖）" if (lo, hi) == (30, 40) else "")
                         for lo, hi in CUTS][::-1], fontsize=10, color=INK)
    ax1.set_xlabel("最大肩髖分離對球速的 R²（%，投手平均）", color=INK2)
    ax1.set_ylabel("FP 骨盆角切點", color=INK2)
    ax1.set_xlim(-1, 46)
    ax1.set_title("切點挪 5°，「最有用的區間」就跑掉", loc="left", fontsize=12, color=INK, fontweight="bold")
    for s, c in zip(["低於下切點", "中間", "高於上切點"], [C_LOW, C_MID, C_HIGH]):
        ax1.scatter([], [], s=70, color=c, label=s)
    ax1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)

    # Right: permutation null
    ax2.hist(null, bins=40, color="#84b9f3", edgecolor="white", linewidth=1)
    ax2.axvline(spread_obs, color=INK, lw=2)
    top = ax2.get_ylim()[1]
    ax2.annotate(f"實際落差 {spread_obs:.1f} 個百分點\n隨機分組 ≥ 它的機率 {p_perm:.0%}",
                 xy=(spread_obs, top * 0.75), xytext=(spread_obs + 13, top * 0.8), fontsize=10, color=INK,
                 va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax2.set_xlabel("三組 R² 最高 − 最低（百分點）", color=INK2)
    ax2.set_ylabel(f"次數（骨盆角隨機打亂 {NP:,} 次）", color=INK2)
    ax2.set_title("隨便分組也常出現這麼大的落差", loc="left", fontsize=12, color=INK, fontweight="bold")

    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=INK2)
    fig.suptitle("「FP 骨盆 30–40° 時肩髖分離最有用」大半是抽樣雜訊（OBP 100 位投手，FP = fp_poi_time）",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(IMG, dpi=150)
    print(f"saved {IMG.name}; observed spread {spread_obs:.1f}, permutation p {p_perm:.2f}")


IMG2 = HERE.parents[1] / "imgs" / "hss_pelvis_band_r2_by_cutpoint.png"
EXTERNAL = (2.4, 19.2, 5.8)  # values read off the external chart (J. Thorne, 2025-12-27), pitch-level


def bars_by_cutpoint():
    """Same form as the external chart (three bars of R^2 per FP pelvis band), one panel per cutpoint pair."""
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "axes.unicode_minus": False})
    A = load()
    cols = ["#f47230", "#008a17", "#257de0"]  # closed / middle / open, fixed per position
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    panels = [("外部原圖（30° / 40°，逐球）", EXTERNAL, None, (30, 40))] + \
             [(f"OBP {lo}° / {hi}°" + ("（同原圖切點）" if (lo, hi) == (30, 40) else ""),
               r2_by_band(A, [lo, hi]) * 100, np.bincount(np.digitize(A.pelvis, [lo, hi]), minlength=3), (lo, hi))
              for lo, hi in CUTS]
    for ax, (title, r2, n, (lo, hi)) in zip(axes.flat, panels):
        x = np.arange(3)
        ax.bar(x, r2, width=0.62, color=cols, edgecolor="white", linewidth=2)
        for i, v in enumerate(r2):
            ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
        ticks = [f"關\n(<{lo}°)", f"中\n({lo}–{hi}°)", f"開\n(>{hi}°)"]
        if n is not None:
            ticks = [f"{t}\n{k} 人" for t, k in zip(ticks, n)]
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=9, color=INK2)
        ax.set_title(title, fontsize=11, color=INK, fontweight="bold" if n is None or (lo, hi) == (30, 40) else None)
        if n is None:
            ax.set_facecolor("#f6f6f6")
        ax.set_ylim(0, 44)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("R²（%，最大肩髖分離 → 球速）", color=INK2)
    fig.suptitle("同一種畫法換切點：FP 骨盆角分三組，最大肩髖分離對球速的 R²"
                 "（OBP 為 100 位投手平均；FP = fp_poi_time）", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(IMG2, dpi=150)
    print(f"saved {IMG2.name}")


if __name__ == "__main__":
    main()
    bars_by_cutpoint()
