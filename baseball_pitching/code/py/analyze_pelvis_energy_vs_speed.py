"""Does the pelvis's mechanical energy relate to pitch speed?

No pelvis inertia is exported, so instead of 0.5*I*w^2 we use Visual3D's own
segment powers (power flowing INTO the pelvis at each boundary):
    P_net = pelvis_rearhip_seg_pwr + pelvis_leadhip_seg_pwr + pelvis_thorax_seg_pwr
E(t) = integral of P_net from PKH = change of pelvis mechanical energy since
PKH (translational + rotational; gravity's work not included).

Events: PKH = pkh_time, FP = fp_poi_time, BR = BR_time. 360 Hz.
Outputs per-pitch metrics + correlation table to CSV; stdout prints r only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "pelvis_energy_vs_speed_outputs"
N_BOOT = 2_000
RNG_SEED = 20261207
PWR = ["pelvis_rearhip_seg_pwr", "pelvis_leadhip_seg_pwr", "pelvis_thorax_seg_pwr"]


def integ(p, t, i0, i1, part=None):
    seg_p, seg_t = p[i0:i1 + 1], t[i0:i1 + 1]
    if part == "pos":
        seg_p = np.clip(seg_p, 0, None)
    elif part == "neg":
        seg_p = np.clip(seg_p, None, 0)
    return np.trapezoid(seg_p, seg_t)


def per_pitch(flow: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for sp, g in flow.groupby("session_pitch"):
        if g[PWR].isna().all().any():
            continue  # no force plate -> no hip powers
        g = g.sort_values("time")
        t = g["time"].to_numpy()
        ev = g.iloc[0]
        pkh, fp, br = (int(np.argmin(np.abs(t - ev[c]))) for c in ("pkh_time", "fp_poi_time", "BR_time"))
        rear, lead, thx = (g[c].fillna(0).to_numpy() for c in PWR)
        net = rear + lead + thx
        e = np.concatenate([[0], np.cumsum((net[1:] + net[:-1]) / 2 * np.diff(t))])
        e = e - e[pkh]
        rows[sp] = {
            "pelvis_E_fp": e[fp],                       # energy gained PKH->FP
            "pelvis_E_peak": np.max(e[pkh:br + 1]),     # peak energy gained
            "pelvis_E_peak_time_rel_fp_ms": (t[pkh + np.argmax(e[pkh:br + 1])] - t[fp]) * 1000,
            "hips_in_pkh_fp": integ(rear + lead, t, pkh, fp),
            "hips_in_fp_br": integ(rear + lead, t, fp, br),
            "rear_hip_in_pkh_fp": integ(rear, t, pkh, fp),
            "lead_hip_in_pkh_fp": integ(lead, t, pkh, fp),
            "to_thorax_pkh_fp": -integ(thx, t, pkh, fp),
            "to_thorax_fp_br": -integ(thx, t, fp, br),
            "to_thorax_pkh_br": -integ(thx, t, pkh, br),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def boot_ci(d, x, y):
    rng = np.random.default_rng(RNG_SEED)
    groups = [(g[x].to_numpy(), g[y].to_numpy()) for _, g in d.groupby("user")]
    est = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(groups), len(groups))
        est[i] = np.corrcoef(np.concatenate([groups[j][0] for j in idx]),
                             np.concatenate([groups[j][1] for j in idx]))[0, 1]
    return np.quantile(est, [0.025, 0.975])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    flow = pd.read_csv(DATA / "full_sig" / "energy_flow.csv",
                       usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time"] + PWR)
    flow = flow.dropna(subset=["pkh_time", "fp_poi_time", "BR_time"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["user", "session_pitch", "session_mass_kg"])
    poi = pd.read_csv(DATA / "poi" / "poi_metrics.csv",
                      usecols=["session_pitch", "pitch_speed_mph", "max_pelvis_rotational_velo",
                               "max_torso_rotational_velo", "pelvis_lumbar_transfer_fp_br"])
    feat = per_pitch(flow)
    df = (feat.reset_index(names="session_pitch")
          .merge(poi, on="session_pitch").merge(meta, on="session_pitch"))
    energy_cols = list(feat.columns.drop("pelvis_E_peak_time_rel_fp_ms"))
    for c in energy_cols:
        df[c + "_per_kg"] = df[c] / df["session_mass_kg"]
    meta_h = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session_height_m"])
    df = df.merge(meta_h, on="session_pitch")
    w2 = np.deg2rad(df["max_pelvis_rotational_velo"]) ** 2
    df["pelvis_omega_sq"] = w2                                  # rad^2/s^2
    df["mass_x_omega_sq"] = df["session_mass_kg"] * w2           # KE proxy, I ~ m
    df["mass_h2_x_omega_sq"] = df["session_mass_kg"] * df["session_height_m"] ** 2 * w2
    energy_cols += ["pelvis_omega_sq", "mass_x_omega_sq", "mass_h2_x_omega_sq"]
    df.to_csv(OUT / "pelvis_energy_per_pitch.csv", index=False)

    # Sanity: our to_thorax_fp_br vs official POI column
    chk = df["to_thorax_fp_br"].corr(df["pelvis_lumbar_transfer_fp_br"])
    print(f"pitches={len(df)} athletes={df['user'].nunique()}  "
          f"r(to_thorax_fp_br, POI pelvis_lumbar_transfer_fp_br)={chk:+.3f}")
    print("median J: E_fp={:.0f} E_peak={:.0f} peak@FP{:+.0f}ms hips_in_pkh_fp={:.0f} "
          "to_thorax_pkh_br={:.0f}".format(*df[["pelvis_E_fp", "pelvis_E_peak",
          "pelvis_E_peak_time_rel_fp_ms", "hips_in_pkh_fp", "to_thorax_pkh_br"]].median()))

    preds = (["max_pelvis_rotational_velo", "session_mass_kg"]
             + [c for c in energy_cols]
             + [c + "_per_kg" for c in energy_cols if c + "_per_kg" in df])
    rows = []
    for outcome in ["pitch_speed_mph", "max_torso_rotational_velo"]:
        for c in preds:
            d = df[[c, outcome, "user"]].dropna()
            ath = d.groupby("user")[[c, outcome]].mean()
            w = d[[c, outcome]] - d.groupby("user")[[c, outcome]].transform("mean")
            lo, hi = boot_ci(d, c, outcome)
            rows.append(dict(outcome=outcome, predictor=c, n=len(d),
                             r_pitch=d[c].corr(d[outcome]), ci_lo=lo, ci_hi=hi,
                             r_between=ath[c].corr(ath[outcome]),
                             r_within=w[c].corr(w[outcome])))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "pelvis_energy_correlations.csv", index=False)
    # Partial: does m*w^2 add anything beyond body mass?
    for c in ["mass_x_omega_sq", "mass_h2_x_omega_sq"]:
        rx = df[c] - np.polyval(np.polyfit(df["session_mass_kg"], df[c], 1), df["session_mass_kg"])
        ry = df["pitch_speed_mph"] - np.polyval(
            np.polyfit(df["session_mass_kg"], df["pitch_speed_mph"], 1), df["session_mass_kg"])
        print(f"partial r({c}, speed | mass) = {rx.corr(ry):+.3f}")
    show = res[res.predictor.isin(["pelvis_omega_sq", "mass_x_omega_sq", "mass_h2_x_omega_sq",
                                   "max_pelvis_rotational_velo", "session_mass_kg", "pelvis_E_fp",
                                   "pelvis_E_peak", "pelvis_E_fp_per_kg", "pelvis_E_peak_per_kg",
                                   "hips_in_pkh_fp_per_kg", "rear_hip_in_pkh_fp_per_kg",
                                   "lead_hip_in_pkh_fp_per_kg", "to_thorax_fp_br",
                                   "to_thorax_fp_br_per_kg", "to_thorax_pkh_br_per_kg"])]
    for r in show.itertuples():
        print(f"{r.outcome[:12]:12s} {r.predictor:28s} r={r.r_pitch:+.2f} "
              f"[{r.ci_lo:+.2f},{r.ci_hi:+.2f}] btw={r.r_between:+.2f} win={r.r_within:+.2f}")


if __name__ == "__main__":
    main()
