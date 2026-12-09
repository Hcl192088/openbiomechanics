"""Round ce: thorax-end glove-shoulder work and wrist direction at BR."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "pitching_batch_ce_outputs"
ID, GROUP, WORK, SPEED = "session_pitch", "session", "pre_Jkg", "pitch_speed_mph"
XYZ = ["wrist_jc_" + axis for axis in "xyz"]
DIRECTIONS = ["horizontal_deg", "vertical_deg", "forward_share"]


def load_pitches():
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=[ID, GROUP, SPEED, "p_throws"])
    work = pd.read_csv(HERE / "pitching_batch_t_outputs/glove_pitches.csv",
                       usecols=[ID, WORK, GROUP, SPEED])
    lm = pd.read_csv(DATA / "full_sig/landmarks.csv", usecols=[ID, "time", "BR_time", *XYZ])
    assert poi[ID].is_unique and set(lm[ID]) == set(poi[ID])
    rows = []
    for pitch, frames in lm.groupby(ID):
        frames = frames.sort_values("time")
        time = frames.time.to_numpy()
        br = frames.BR_time.iloc[0]
        assert np.all(np.diff(time) > 0)
        assert frames.BR_time.eq(br).all() and time[0] < br < time[-1]
        velocity = np.gradient(frames[XYZ].to_numpy(), time, axis=0)
        rows.append([pitch, *(np.interp(br, time, v) for v in velocity.T),
                     np.min(np.abs(time - br)) * 1000])
    wrist = pd.DataFrame(rows, columns=[ID, "vx", "vy_lab", "vz", "nearest_br_ms"])
    wrist = poi.merge(wrist, on=ID, validate="one_to_one")
    assert set(wrist.p_throws) == {"L", "R"}
    wrist["vy_mirrored"] = wrist.vy_lab * wrist.p_throws.map({"L": -1, "R": 1})
    wrist["wrist_speed_mps"] = np.linalg.norm(wrist[["vx", "vy_lab", "vz"]], axis=1)
    assert wrist.vx.gt(0).all()
    wrist["horizontal_deg"] = np.degrees(np.arctan2(wrist.vy_mirrored, wrist.vx))
    wrist["vertical_deg"] = np.degrees(np.arctan2(wrist.vz, wrist.vx))
    wrist["forward_share"] = wrist.vx / wrist.wrist_speed_mps
    pitches = wrist.merge(work, on=[ID, GROUP, SPEED], how="left", validate="one_to_one")
    assert pitches[WORK].notna().sum() == len(work)
    assert np.isfinite(pitches[[SPEED, *DIRECTIONS, "wrist_speed_mps"]]).all().all()
    return pitches


def estimate(data, layer, subset):
    columns = [WORK, *DIRECTIONS, SPEED]
    groups = data.groupby(GROUP)[columns]
    if layer == "between":
        blocks = groups.mean().to_numpy()[:, None, :]
    else:
        centered = data[columns] - groups.transform("mean")
        blocks = [block.to_numpy() for _, block in centered.groupby(data[GROUP])]

    def covariance(sample):
        values = np.concatenate([blocks[i] for i in sample])
        return np.cov(values, rowvar=False)

    def legs(cov):
        sd = np.sqrt(cov.diagonal())
        return np.stack([cov[0, 1:-1] / (sd[0] * sd[1:-1]),
                         cov[1:-1, -1] / (sd[1:-1] * sd[-1])], axis=1)

    size = len(blocks)
    observed = covariance(range(size))
    rng = np.random.default_rng(0)
    boot = np.array([covariance(sample) for sample in rng.integers(size, size=(2000, size))])
    point = legs(observed)
    lo, hi = np.percentile([legs(cov) for cov in boot], [2.5, 97.5], axis=0)
    rows = []
    for i, direction in enumerate(DIRECTIONS):
        for j, effect in enumerate(("work_to_direction_r", "direction_to_speed_r")):
            rows.append((direction, effect, point[i, j], lo[i, j], hi[i, j]))
        if ((lo[i] > 0) | (hi[i] < 0)).all():
            m = i + 1

            def indirect(cov):
                a = cov[0, m] / cov[0, 0]
                b = (cov[m, -1] - a * cov[0, -1]) / (cov[m, m] - a * cov[0, m])
                return a * b

            low, high = np.percentile([indirect(cov) for cov in boot], [2.5, 97.5])
            rows.append((direction, "indirect_mph_per_Jkg", indirect(observed), low, high))
    result = pd.DataFrame(rows, columns=["direction", "effect", "estimate", "lo", "hi"])
    return result.assign(layer=layer, subset=subset, pitches=len(data), pitchers=size)


def main():
    pitches = load_pitches()
    complete = pitches.dropna(subset=[WORK])
    sessions = np.random.default_rng(18).permutation(np.sort(complete[GROUP].unique()))
    halves = np.array_split(sessions, 2)
    stats = pd.concat([
        estimate(complete, "between", "all"),
        estimate(complete, "within", "all"),
        *(estimate(complete[complete[GROUP].isin(half)], "within", f"half_{i}")
          for i, half in enumerate(halves, 1)),
    ], ignore_index=True)
    pitches["half"] = pitches[GROUP].map({s: i for i, half in enumerate(halves, 1) for s in half})
    OUT.mkdir(exist_ok=True)
    pitches.to_csv(OUT / "pitches.csv", index=False)
    stats.to_csv(OUT / "stats.csv", index=False)
    print(f"BR wrist: {len(pitches)} pitches, nearest frame <= {pitches.nearest_br_ms.max():.4f} ms; "
          f"median {pitches.wrist_speed_mps.median():.2f} m/s. "
          f"Work: {len(complete)} pitches / {len(sessions)} pitchers.")
    print("Mediation rows:", stats.effect.eq("indirect_mph_per_Jkg").sum())


if __name__ == "__main__":
    main()

