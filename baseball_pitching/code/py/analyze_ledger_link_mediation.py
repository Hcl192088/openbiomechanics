"""Link upstream POI measurements to same-frame hand velocity terms."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "ledger_link_mediation_outputs"
ID = "session_pitch"
MASS = "session_mass_kg"
UP = {
    "max_torso_rotational_velo": "Torso rotation",
    "max_pelvis_rotational_velo": "Pelvis rotation",
    "lead_grf_mag_max": "Lead GRF",
    "max_cog_velo_x": "Forward COM speed",
    "rotation_hip_shoulder_separation_fp": "Hip–shoulder separation",
    "elbow_transfer_fp_br": "Elbow transfer",
    "shoulder_transfer_fp_br": "Shoulder transfer",
    "thorax_distal_transfer_fp_br": "Distal thorax transfer",
}
MED = {
    "hand_vx": "Peak hand speed", "trunk_carried": "Trunk-carried",
    "shoulder_spin": "Shoulder spin", "elbow": "Elbow residual", "hand": "Hand link",
}
Y = "pitch_speed_mph"
PATHS = [list(UP)[i] for i in (0, 5, 6, 7)]


def levels(data, sessions):
    grouped = data.groupby(sessions)
    return {"between": grouped.mean(), "within": data - grouped.transform("mean")}


def groups_for_boot(values, sessions, level):
    return [v.to_numpy() for _, v in values.groupby(
        values.index if level == "between" else sessions)]


def mediation(raw, level):
    z = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    x, m, y = z[:, :3].T
    cov = [np.ones(len(z))] + ([z[:, 3]] if level == "between" else [])
    design = np.column_stack([x, *cov])
    a = np.linalg.lstsq(design, m, rcond=None)[0][0]
    c = np.linalg.lstsq(design, y, rcond=None)[0][0]
    b, direct = np.linalg.lstsq(np.column_stack([m, design]), y, rcond=None)[0][:2]
    return np.array([a, b, c, direct, a*b, a*b/c])


def main():
    keys = [ID, "hand_vx", "peak_ms_from_br", "forearm"]
    links = pd.read_csv(HERE / "hand_velocity_link_chain_outputs/link_terms_at_br.csv",
                        usecols=keys + ["lower->upper_trunk", "upper_trunk->shoulder", "hand"])
    arm = pd.read_csv(HERE / "forearm_swing_joint_decomposition_outputs/terms_at_peak.csv",
                      usecols=keys + ["trunk", "shoulder_spin", "elbow"])
    df = links.merge(arm, on=ID, suffixes=("", "_arm"), validate="one_to_one", how="outer")
    np.testing.assert_allclose(df[keys[1:]], df[[f"{k}_arm" for k in keys[1:]]],
                               atol=1e-10, rtol=0, equal_nan=False)
    df["trunk_carried"] = df["lower->upper_trunk"] + df["upper_trunk->shoulder"] + df.trunk
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv", usecols=[ID, "session", Y, *UP])
    meta = pd.read_csv(ROOT / "data/metadata.csv", usecols=[ID, "session", MASS])
    df = df.merge(poi, on=ID, validate="one_to_one", how="outer").merge(
        meta, on=[ID, "session"], validate="one_to_one", how="outer")
    if len(df) != 411 or df.session.nunique() != 100 or df[[*MED, Y, MASS]].isna().any().any():
        raise ValueError("Ledger, POI, or mass coverage mismatch")
    if (df.groupby("session")[MASS].nunique() != 1).any():
        raise ValueError("Mass is not constant within pitcher")
    OUT.mkdir(exist_ok=True)
    df[[ID, "session", MASS, Y, *UP, *MED]].to_csv(OUT / "per_pitch.csv", index=False)

    corr, paths = [], []
    rng = np.random.default_rng(0)
    for upstream in UP:
        for target in [*MED, Y]:
            data = df[[upstream, target]].dropna()
            for level, values in levels(data, df.session).items():
                corr.append(dict(upstream=upstream, target=target, level=level,
                                 r=values.iloc[:, 0].corr(values.iloc[:, 1]), n=len(values),
                                 pitches=len(data), pitchers=df.session.loc[data.index].nunique()))
        if upstream not in PATHS:
            continue
        data = df[[upstream, "hand_vx", Y, MASS]].dropna()
        for level, values in levels(data, df.session).items():
            if level == "within":
                values = values.drop(columns=MASS)
            blocks = groups_for_boot(values, df.session, level)
            point = mediation(values.to_numpy(), level)
            draws = rng.integers(len(blocks), size=(2000, len(blocks)))
            boot = np.array([mediation(np.concatenate([blocks[i] for i in draw]), level) for draw in draws])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            for j, effect in enumerate(["a", "b", "total", "direct", "indirect", "proportion"]):
                paths.append(dict(upstream=upstream, level=level, effect=effect, estimate=point[j],
                                  low=lo[j], high=hi[j], pitches=len(data), pitchers=len(blocks)))
    corr = pd.DataFrame(corr)
    corr.to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT / "mediation.csv", index=False)
    matrix = corr.query("level == 'between'").pivot(index="upstream", columns="target", values="r")
    values = matrix.loc[list(UP), list(MED)].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    iy, ix = np.indices(values.shape)
    image = ax.scatter(ix, iy, c=values, s=850, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(xlim=(-.6, len(MED)-.4), ylim=(len(UP)-.5, -.5))
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > .65 else "black")
    ax.set_xticks(range(len(MED)), list(MED.values()), rotation=20, ha="right")
    ax.set_yticks(range(len(UP)), list(UP.values()))
    ax.set_title("Upstream measures and hand-speed terms across pitchers")
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.savefig(ROOT / "imgs/ledger_link_correlations.png", dpi=180)
    plt.close(fig)
    print(f"Aligned {len(df)} peak frames across {df.session.nunique()} pitchers.")
    for upstream in PATHS:
        row = [p for p in paths if p["upstream"] == upstream and p["effect"] == "indirect"]
        print(upstream, " ".join(f"{p['level']} {p['estimate']:.3f} [{p['low']:.3f}, {p['high']:.3f}]" for p in row))


if __name__ == "__main__":
    main()

