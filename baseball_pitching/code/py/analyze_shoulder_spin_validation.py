"""Validate the landmark shoulder spin against velocity and POI events."""
import numpy as np
import pandas as pd

from analyze_forearm_swing_joint_decomposition import (
    ROOT, POINTS, TERMS, analyze_pitch, angular_velocity, unit,
)

OUT = ROOT / "code/py/shoulder_spin_validation_outputs"
REF = "max_shoulder_internal_rotational_velo"


def main():
    poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv",
                      usecols=["session_pitch", "session", "p_throws", REF])
    full = ROOT / "data/full_sig"
    keys = ["session_pitch", "time"]
    lm = pd.read_csv(full / "landmarks.csv", usecols=[
        *keys, "fp_poi_time", "BR_time", "MIR_time",
        *[f"{point}_{axis}" for point in POINTS for axis in "xyz"],
    ])
    vel = pd.read_csv(full / "joint_velos.csv", usecols=[*keys, "shoulder_velo_z"])
    lm = lm.merge(vel, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not lm["_merge"].eq("both").all():
        raise ValueError("Landmark and angular-velocity time grids differ")
    poi = poi.set_index("session_pitch", verify_integrity=True)
    rows = []
    for pitch, g in lm.groupby("session_pitch"):
        row = poi.loc[pitch]
        handed = row.p_throws
        g = g.sort_values("time")
        native, curves = analyze_pitch(g, handed)
        mirror_error = np.nan
        if handed == "L":
            mirrored = g.copy()
            axes = [f"{point}_y" for point in POINTS]
            mirrored[axes] = -mirrored[axes]
            reflected, other = analyze_pitch(mirrored, "R")
            mirror_error = max(np.max(np.abs(curves - other)),
                               max(abs(native[k] - reflected[k]) for k in TERMS))
            if not np.isclose(native["peak_shoulder_ir_deg_s"], reflected["peak_shoulder_ir_deg_s"]):
                raise ValueError("Mirroring changed handedness-corrected spin")

        sh, glove, dist, elbow, wrist, _ = (
            g[[f"{p}_{a}" for a in "xyz"]].to_numpy() for p in POINTS
        )
        t = g.time.to_numpy()
        across = unit(sh - glove)
        up = (sh + glove) / 2 - dist
        up = unit(up - np.sum(up * across, axis=1)[:, None] * across)
        thorax = angular_velocity((across, up, np.cross(across, up)), t)
        humerus = unit(elbow - sh)
        normal = unit(np.cross(humerus, wrist - elbow))
        arm = angular_velocity((humerus, normal, np.cross(normal, humerus)), t)
        spin = np.degrees({"R": -1, "L": 1}[handed] * np.sum((arm - thorax) * humerus, axis=1))
        fp, br, mir = g[["fp_poi_time", "BR_time", "MIR_time"]].iloc[0]
        phase = (t >= fp) & (t <= br)
        joint = g.shoulder_velo_z.to_numpy()
        peak = t[phase][spin[phase].argmax()]
        joint_frame = np.flatnonzero(phase)[joint[phase].argmax()]
        joint_peak_time = t[joint_frame]
        if not np.isclose(spin[phase].max(), native["peak_shoulder_ir_deg_s"]):
            raise ValueError("Diagnostic peak differs from ledger")
        rows.append(dict(session_pitch=pitch, session=row.session, hand=handed, poi=row[REF],
                         landmark=spin[phase].max(), joint_peak=joint[phase].max(),
                         landmark_at_joint_peak=spin[joint_frame],
                         joint_at_mir=np.interp(mir,t,joint), landmark_at_mir=np.interp(mir,t,spin),
                         mir_in_phase=fp <= mir <= br,
                         peak_minus_mir_ms=1000*(peak-mir), peak_minus_joint_ms=1000*(peak-joint_peak_time), mirror_error=mirror_error,
                         waveform_r=np.corrcoef(spin[phase],joint[phase])[0,1]))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "per_pitch.csv", index=False)
    stats = []
    differences = []
    rng = np.random.default_rng(0)
    for hand, sample in df.groupby("hand"):
        cols = ["landmark", "landmark_at_mir", "joint_peak", "landmark_at_joint_peak", "joint_at_mir", "poi"]
        grouped = sample.groupby("session")[cols]
        for level, values in [("pooled", sample[cols]), ("between", grouped.mean()),
                              ("within", sample[cols] - grouped.transform("mean"))]:
            blocks = [g.to_numpy() for _, g in values.groupby(
                sample.session if level != "between" else values.index)]
            boot = []
            for draw in rng.integers(len(blocks), size=(2000, len(blocks))):
                a = np.concatenate([blocks[i] for i in draw])
                r = np.corrcoef(a, rowvar=False)
                boot.append([r[1, -1] - r[0, -1], r[3, -1] - r[0, -1]])
            for k, name in enumerate(["at_mir_minus_own_peak", "at_joint_peak_minus_own_peak"]):
                lo, hi = np.percentile(np.asarray(boot)[:, k], [2.5, 97.5])
                differences.append(dict(hand=hand, level=level, contrast=name, lo=lo, hi=hi))
            for col in cols[:-1]:
                stats.append(dict(hand=hand, level=level, feature=col, r=values[col].corr(values.poi),
                                  n=len(values), pitchers=grouped.ngroups))
        print(f"{hand}: {len(sample)} pitches, {grouped.ngroups} pitchers, "
              f"MIR in phase={sample.mir_in_phase.sum()}, median landmark minus joint peak ms={sample.peak_minus_joint_ms.median():.2f}, "
              f"waveform r median={sample.waveform_r.median():.3f}")
    pd.DataFrame(stats).to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(differences).to_csv(OUT / "timing_difference_ci.csv", index=False)
    print(f"Projected mirror max error={df.mirror_error.max():.2g} m/s")


if __name__ == "__main__":
    main()

