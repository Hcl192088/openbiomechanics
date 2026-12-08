"""Telescoping link-chain decomposition of hand velocity.

v_hand_x = v_COM_x
         + (pelvis_mid - COM)'
         + (thorax_dist - pelvis_mid)'
         + (thorax_prox - thorax_dist)'
         + (shoulder_jc - thorax_prox)'
         + (elbow_jc - shoulder_jc)'
         + (wrist_jc - elbow_jc)'
         + (hand_jc - wrist_jc)'

The identity is exact in 3D. Each term is projected on the unit hand-velocity
direction at the peak-hand-speed frame (searched FP -> BR + 10 ms), so terms sum
to peak hand speed. A dot product is invariant to left-hander y-mirroring, so
unmirrored landmarks are fine. Time series use the same fixed direction. Each term is the swing of a
*link* (absolute segment motion), not a joint's own contribution.

Window: fp_poi_time -> BR_time, normalized 0-100 %.
Outputs (code/py/hand_velocity_link_chain_outputs/):
  link_terms_at_br.csv     per-pitch terms at BR
  variance_shares.csv      cov(term, total)/var(total), between / within pitcher
  link_terms_timeseries.csv mean term per normalized % (FP->BR)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LM = ROOT / "data" / "full_sig" / "landmarks.csv"
POI = ROOT / "data" / "poi" / "poi_metrics.csv"
OUT = Path(__file__).resolve().parent / "hand_velocity_link_chain_outputs"
OUT.mkdir(exist_ok=True)

FS = 360.0
POINTS = ["centerofmass", "pelvis_mid", "thorax_dist", "thorax_prox",
          "shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc"]
LINKS = ["COM", "COM->pelvis", "pelvis->lower_trunk", "lower->upper_trunk",
         "upper_trunk->shoulder", "upper_arm", "forearm", "hand"]

AX = "xyz"
cols = ["session_pitch", "time", "BR_time", "fp_poi_time"] +     [f"{h}_hip_{a}" for h in ("rear", "lead") for a in AX] +     [f"{p}_{a}" for p in POINTS if p != "pelvis_mid" for a in AX]
lm = pd.read_csv(LM, usecols=cols)
poi = pd.read_csv(POI, usecols=["session_pitch", "session", "pitch_speed_mph"])

rows, ts = [], []
grid = np.linspace(0, 100, 101)
skipped = 0
for sp, g in lm.groupby("session_pitch", sort=False):
    g = g.sort_values("time")
    fp, br = g["fp_poi_time"].iloc[0], g["BR_time"].iloc[0]
    if not (np.isfinite(fp) and np.isfinite(br) and br > fp):
        skipped += 1
        continue
    t = g["time"].to_numpy()
    pos = {p: g[[f"{p}_{a}" for a in AX]].to_numpy() for p in POINTS if p != "pelvis_mid"}
    pos["pelvis_mid"] = (g[[f"rear_hip_{a}" for a in AX]].to_numpy() + g[[f"lead_hip_{a}" for a in AX]].to_numpy()) / 2
    vel = {p: np.gradient(pos[p], t, axis=0) for p in POINTS}
    hs = np.linalg.norm(vel["hand_jc"], axis=1)
    win = np.where((t >= fp) & (t <= br + 0.010))[0]
    ib = win[np.argmax(hs[win])]
    u = vel["hand_jc"][ib] / hs[ib]
    terms = [vel[POINTS[0]]] + [vel[POINTS[i]] - vel[POINTS[i - 1]] for i in range(1, len(POINTS))]
    terms = np.vstack([tm @ u for tm in terms])  # links x frames, projected
    rows.append({"session_pitch": sp, **{k: terms[i, ib] for i, k in enumerate(LINKS)},
                 "hand_vx": hs[ib], "peak_ms_from_br": (t[ib] - br) * 1000,
                 "pct_peak": (t[ib] - fp) / (br - fp) * 100})
    m = (t >= fp) & (t <= br)
    pct = (t[m] - fp) / (br - fp) * 100
    ts.append(np.vstack([np.interp(grid, pct, terms[i, m]) for i in range(len(LINKS))]))

df = pd.DataFrame(rows).merge(poi, on="session_pitch", how="inner")
df.to_csv(OUT / "link_terms_at_br.csv", index=False)

# identity check
resid = (df[LINKS].sum(axis=1) - df["hand_vx"]).abs().max()

def shares(d, y):
    v = d[y].var()
    return {k: d[k].cov(d[y]) / v for k in LINKS}

pm = df.groupby("session")[LINKS + ["hand_vx", "pitch_speed_mph"]].mean()
within = df[LINKS + ["hand_vx", "pitch_speed_mph"]] - df.groupby("session")[LINKS + ["hand_vx", "pitch_speed_mph"]].transform("mean")
out = pd.DataFrame({
    "mean_ms_at_br": df[LINKS].mean(),
    "share_of_hand_vx_between": pd.Series(shares(pm, "hand_vx")),
    "share_of_hand_vx_within": pd.Series(shares(within, "hand_vx")),
    "r_speed_between": pm[LINKS].corrwith(pm["pitch_speed_mph"]),
    "r_speed_within": within[LINKS].corrwith(within["pitch_speed_mph"]),
})
out.to_csv(OUT / "variance_shares.csv")

tsm = np.mean(np.stack(ts), axis=0)
pd.DataFrame(tsm.T, columns=LINKS, index=grid).rename_axis("pct_fp_br").to_csv(OUT / "link_terms_timeseries.csv")
peak_pct = {k: grid[np.argmax(tsm[i])] for i, k in enumerate(LINKS)}

print(f"peak hand frame vs BR ms: median={df['peak_ms_from_br'].median():.1f}")
print(f"n pitches={len(df)} pitchers={df['session'].nunique()} skipped={skipped} identity_max_resid={resid:.2e}")
print(f"r(hand_vx, speed) between={pm['hand_vx'].corr(pm['pitch_speed_mph']):.2f} within={within['hand_vx'].corr(within['pitch_speed_mph']):.2f}")
print(out.round(2).to_string())
print("mean-curve peak % FP-BR:", {k: round(v) for k, v in peak_pct.items()})


def make_figure():
    import matplotlib.pyplot as plt

    curves = pd.read_csv(OUT / "link_terms_timeseries.csv", index_col="pct_fp_br")
    styles = [
        ("Center of mass", "#8a929b", 1.4, "-"),
        ("COM to pelvis", "#8b8099", 1.4, "--"),
        ("Pelvis to lower trunk", "#74908b", 1.4, "-."),
        ("Lower to upper trunk", "#a38a70", 1.4, "--"),
        ("Upper trunk to shoulder", "#76869d", 1.4, "-"),
        ("Upper arm", "#5a6270", 1.6, ":"),
        ("Forearm", "#0068a0", 2.8, "-"),
        ("Hand", "#c04b18", 2.8, "-"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.axvspan(74.5, 79.0, color="#dfe4ed", label="MER median (IQR)", zorder=0)
    ax.axvline(77.1, color="#657185", linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(0, color="#b9bfc7", linewidth=0.8, zorder=1)
    for link, (label, color, width, linestyle) in zip(LINKS, styles):
        ax.plot(curves.index, curves[link], label=label, color=color,
                linewidth=width, linestyle=linestyle)
    ax.set(
        xlim=(0, 100),
        xlabel="FP to BR normalized time (%)",
        ylabel="Mean projected velocity contribution (m/s)",
        title="Hand speed by link, FP (fp_poi_time) to BR",
    )
    ax.grid(axis="y", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
              loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(ROOT / "imgs" / "hand_velocity_link_chain_timeseries.png", dpi=180)
    plt.close(fig)


make_figure()
