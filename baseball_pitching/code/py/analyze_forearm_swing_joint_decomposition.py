"""Decompose wrist-relative-to-elbow velocity using landmark-derived frames."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("forearm_swing_joint_decomposition_outputs")
POINTS = ("shoulder_jc", "glove_shoulder_jc", "thorax_dist", "elbow_jc", "wrist_jc", "hand_jc")
LABELS = {
    "trunk": "Trunk rotation",
    "shoulder_spin": "Shoulder IR/ER (long-axis)",
    "shoulder_swing": "Shoulder swing (humerus axis)",
    "elbow": "Elbow",
}
TERMS = list(LABELS)
POI_CHECKS = {
    "peak_thorax_deg_s": "max_torso_rotational_velo",
    "peak_shoulder_ir_deg_s": "max_shoulder_internal_rotational_velo",
    "peak_elbow_extension_deg_s": "max_elbow_extension_velo",
}
GRID = np.arange(101)


def unit(vector):
    length = np.linalg.norm(vector, axis=1)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError("Nonfinite or zero-length frame vector")
    return vector / length[:, None]


def angular_velocity(axes, time):
    return 0.5 * sum(np.cross(axis, np.gradient(axis, time, axis=0)) for axis in axes)


def analyze_pitch(g, handedness):
    g = g.sort_values("time")
    time = g["time"].to_numpy()
    fp, br = g[["fp_poi_time", "BR_time"]].iloc[0]
    if not (np.isfinite([fp, br]).all() and time[0] <= fp < br <= time[-1]):
        raise ValueError("Invalid FP-to-BR window")
    phase = (time >= fp) & (time <= br)
    peak_window = np.flatnonzero((time >= fp) & (time <= br + 0.010))
    shoulder, glove, thorax_dist, elbow, wrist, hand = (
        g[[f"{point}_{axis}" for axis in "xyz"]].to_numpy() for point in POINTS
    )
    v_hand = np.gradient(hand, time, axis=0)
    hand_speed = np.linalg.norm(v_hand, axis=1)
    peak = peak_window[np.argmax(hand_speed[peak_window])]
    u = v_hand[peak] / hand_speed[peak]

    across = unit(shoulder - glove)
    up = (shoulder + glove) / 2 - thorax_dist
    up = unit(up - np.sum(up * across, axis=1)[:, None] * across)
    omega_thorax = angular_velocity((across, up, np.cross(across, up)), time)
    r = wrist - elbow
    e_h = unit(elbow - shoulder)
    e_r = unit(r)
    e_n = unit(np.cross(e_h, r))
    omega_arm = angular_velocity((e_h, e_n, np.cross(e_n, e_h)), time)

    v_rel = np.gradient(wrist, time, axis=0) - np.gradient(elbow, time, axis=0)
    omega_rel = omega_arm - omega_thorax
    spin = np.sum(omega_rel * e_h, axis=1)
    omega_spin = spin[:, None] * e_h
    vectors = [
        np.cross(omega_thorax, r),
        np.cross(omega_spin, r),
        np.cross(omega_rel - omega_spin, r),
        v_rel - np.cross(omega_arm, r),
    ]
    residual = np.linalg.norm(sum(vectors) - v_rel, axis=1).max()
    projected = np.stack([vector @ u for vector in vectors])
    length_change = np.gradient(np.linalg.norm(r, axis=1), time) * (e_r @ u)
    elbow_angle = np.arctan2(
        np.linalg.norm(np.cross(e_h, e_r), axis=1), np.sum(e_h * e_r, axis=1)
    )
    # Mirroring flips the axial scalar. Test both global IR signs against POI.
    spin = {"R": -1, "L": 1}[handedness] * spin
    row = {
        **dict(zip(TERMS, projected[:, peak])),
        "forearm": v_rel[peak] @ u,
        "hand_vx": hand_speed[peak],
        "peak_ms_from_br": (time[peak] - br) * 1000,
        "pct_peak": (time[peak] - fp) / (br - fp) * 100,
        "projected_length_change_m_s": length_change[peak],
        "elbow_angle_straight_zero_deg": np.degrees(elbow_angle[peak]),
        "identity_max_residual_m_s": residual,
        "peak_thorax_deg_s": np.degrees(np.linalg.norm(omega_thorax[phase], axis=1).max()),
        "peak_shoulder_ir_deg_s": np.degrees(spin[phase].max()),
        "opposite_spin_deg_s": np.degrees((-spin[phase]).max()),
        "peak_elbow_extension_deg_s": np.degrees((-np.gradient(elbow_angle, time))[phase].max()),
    }
    pct = (time[phase] - fp) / (br - fp) * 100
    curves = np.stack([np.interp(GRID, pct, term[phase]) for term in projected])
    return row, curves


def variance_shares(df):
    data = df[TERMS + ["forearm", "hand_vx", "pitch_speed_mph"]]
    grouped = data.groupby(df["session"])
    stats = {"mean_m_s_at_peak": df[TERMS].mean()}
    for label, values in (("between", grouped.mean()), ("within", data - grouped.transform("mean"))):
        for total in ("forearm", "hand_vx"):
            stats[f"share_of_{total}_{label}"] = values[TERMS].apply(
                lambda term: term.cov(values[total]) / values[total].var()
            )
        stats[f"r_speed_{label}"] = values[TERMS].corrwith(values["pitch_speed_mph"])
    return pd.DataFrame(stats).rename_axis("term")


def make_figure(curves):
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for term, label in LABELS.items():
        ax.plot(curves.index, curves[term], linewidth=2, label=label)
    ax.axvspan(74.5, 79.0, color="#dfe4ed", label="MER median (IQR)", zorder=0)
    ax.axvline(77.1, color="#657185", linestyle="--", linewidth=1.2)
    ax.axhline(0, color="#b9bfc7", linewidth=0.8)
    ax.set(
        xlim=(0, 100),
        xlabel="FP to BR normalized time (%)",
        ylabel="Mean projected velocity contribution (m/s)",
        title="Forearm swing by joint source, FP (fp_poi_time) to BR",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(ROOT / "imgs" / "forearm_swing_joint_decomposition_timeseries.png", dpi=180)
    plt.close(fig)


def main():
    poi_path = ROOT / "data" / "poi" / "poi_metrics.csv"
    poi_header = pd.read_csv(poi_path, nrows=0).columns
    checks = {rate: ref for rate, ref in POI_CHECKS.items() if ref in poi_header}
    for ref in POI_CHECKS.values():
        if ref not in poi_header:
            print(f"POI validation unavailable: missing {ref}")
    poi = pd.read_csv(
        poi_path, usecols=["session_pitch", "session", "pitch_speed_mph", "p_throws", *checks.values()]
    ).set_index("session_pitch", verify_integrity=True)
    columns = ["session_pitch", "time", "BR_time", "fp_poi_time"]
    columns += [f"{point}_{axis}" for point in POINTS for axis in "xyz"]
    lm = pd.read_csv(ROOT / "data" / "full_sig" / "landmarks.csv", usecols=columns)
    if set(lm["session_pitch"]) != set(poi.index):
        raise ValueError("Landmarks and POI pitch IDs differ")

    rows, series = [], []
    for pitch, group in lm.groupby("session_pitch", sort=False):
        try:
            row, curves = analyze_pitch(group, poi.at[pitch, "p_throws"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"{pitch}: {error}") from error
        rows.append({"session_pitch": pitch, **row})
        series.append(curves)
    df = pd.DataFrame(rows).join(poi, on="session_pitch", validate="one_to_one")
    if not np.isfinite(df.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite values in pitch results")

    ir = "peak_shoulder_ir_deg_s"
    if ir in checks:
        ref = df[checks[ir]]
        signs = df[[ir, "opposite_spin_deg_s"]].corrwith(ref)
        if signs["opposite_spin_deg_s"] > signs[ir]:
            df[ir] = df["opposite_spin_deg_s"]
            print("IR sign: raw + for R, raw - for L")
        else:
            print("IR sign: raw - for R, raw + for L")
        print(f"IR sign comparison r (-R/+L, +R/-L): {signs[ir]:.3f}, {signs['opposite_spin_deg_s']:.3f}")
    else:
        df = df.drop(columns=ir)
    df = df.drop(columns="opposite_spin_deg_s")

    residual = df["identity_max_residual_m_s"].max()
    if residual > 1e-10:
        raise ValueError(f"Velocity identity residual {residual:.3g} m/s")
    shares = variance_shares(df)
    curves = pd.DataFrame(np.mean(series, axis=0).T, columns=TERMS, index=GRID)
    curves.index.name = "pct_fp_br"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "terms_at_peak.csv", index=False)
    shares.to_csv(OUT / "variance_shares.csv")
    curves.to_csv(OUT / "timeseries.csv")
    make_figure(curves)

    print(f"Pitches={len(df)}, pitchers={df['session'].nunique()}, max 3D residual={residual:.2e} m/s")
    length = df["projected_length_change_m_s"].abs().mean()
    print(f"Peak mean absolute length-change projection={length:.3f} m/s" + (" (flag)" if length > 1 else ""))
    angle = df["elbow_angle_straight_zero_deg"]
    print(f"Peak median elbow angle={angle.median():.2f} deg, <10 deg={(angle < 10).sum()}")
    for rate, ref in checks.items():
        correlation = df[rate].corr(df[ref])
        print(f"{ref}: r={correlation:.3f}" + (" (flag)" if correlation < 0.5 else ""))
    print("Mean curve peak %:", curves.idxmax().to_dict())


if __name__ == "__main__":
    main()
