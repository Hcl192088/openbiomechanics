"""FP→BR energy timing, hand-marker sensitivity, and airborne lead-hip work."""
from pathlib import Path

import numpy as np
import pandas as pd

PY = Path(__file__).resolve().parent
ROOT = PY.parents[1]
OUT = PY / "pitching_batch_q_outputs"
FULL = ROOT / "data/full_sig"
SPEED = "pitch_speed_mph"
EVENTS = ["pkh_time", "fp_poi_time", "BR_time"]
POI_TRANSFER = ["pelvis_lumbar_transfer_fp_br", "thorax_distal_transfer_fp_br",
                "shoulder_transfer_fp_br", "elbow_transfer_fp_br"]
STAGES = ["lumbar", "thorax_distal", "shoulder", "elbow"]
POINTS = ["centerofmass", "pelvis_mid", "thorax_dist", "thorax_prox",
          "shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc"]
LINKS = ["COM", "COM_to_pelvis", "pelvis_to_lower_trunk", "lower_to_upper_trunk",
         "upper_trunk_to_shoulder", "upper_arm", "forearm", "hand"]


def read(path, cols):
    return pd.read_csv(path, usecols=["session_pitch", *cols])


def bootstrap(data, columns, metric, levels=("between", "within")):
    groups = [g[columns].to_numpy(float) for _, g in data.groupby("session")]
    assert all(np.isfinite(g).all() for g in groups)
    means = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - m for g, m in zip(groups, means)]
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    rows = []
    for level in levels:
        def evaluate(indices):
            x = means[indices] if level == "between" else np.concatenate(
                [centered[i] for i in indices])
            return metric(x)

        point = evaluate(np.arange(len(groups)))
        low, high = np.quantile([list(evaluate(d).values()) for d in draws], [.025, .975], axis=0)
        rows.extend(dict(level=level, metric=name, estimate=value, lo=l, hi=h,
                         pitches=len(data), pitchers=len(groups))
                    for (name, value), l, h in zip(point.items(), low, high))
    return pd.DataFrame(rows)


def r(x, y):
    return np.corrcoef(x, y)[0, 1]


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def energy(poi):
    p = ["pelvis_thorax_seg_pwr", "thorax_dist_seg_pwr",
         "shoulder_energy_transfer_stp", "shoulder_energy_transfer_jfp",
         "elbow_energy_transfer_stp", "elbow_energy_transfer_jfp",
         "upper_arm_dist_seg_pwr", "forearm_prox_seg_pwr"]
    data = read(FULL / "energy_flow.csv", ["time", *EVENTS[1:], *p])
    rows, excluded, curves, checks = [], [], [], []
    grid = np.arange(101)
    for sp, g in data.groupby("session_pitch"):
        g = g.sort_values("time")
        fp, br = g[EVENTS[1:]].iloc[0]
        w = g.loc[g.time.between(fp, br)]
        if w.empty or w[p].isna().any().any():
            excluded.append({"session_pitch": sp, "reason": "missing FP–BR power"})
            continue
        t = w.time.to_numpy()
        pct = 100 * (t - fp) / (br - fp)
        a = w[p].to_numpy()
        downstream = np.column_stack((-a[:, 0], -a[:, 1], a[:, 2] + a[:, 3],
                                      a[:, 4] + a[:, 5]))
        assert (downstream.max(axis=0) > 0).all(), sp
        idx = downstream.argmax(axis=0)
        row = {"session_pitch": sp, "duration_ms": 1000 * (br - fp)}
        for i, stage in enumerate(STAGES):
            row[f"{stage}_pct"] = pct[idx[i]]
            row[f"{stage}_ms"] = 1000 * (t[idx[i]] - fp)
            row[f"{stage}_J"] = np.trapezoid(np.maximum(downstream[:, i], 0), t)
            row[f"{stage}_at_boundary"] = int(idx[i] in (0, len(t) - 1))
        for i, stage in enumerate(STAGES[1:], 1):
            for unit in ("ms", "pct"):
                row[f"gap_{stage}_{unit}"] = row[f"{stage}_{unit}"] - row[f"{STAGES[i-1]}_{unit}"]
        row["strict_order"] = int(np.all(np.diff(idx) > 0))
        row["nondecreasing_order"] = int(np.all(np.diff(idx) >= 0))
        rows.append(row)
        curves.append(np.stack([np.interp(grid, pct, y) for y in downstream.T], axis=1))
        # Compare both sign conventions against the official elbow STP.
        for sign in (1, -1):
            proximal = a[:, 6] + sign * a[:, 5]
            distal = a[:, 7] - sign * a[:, 5]
            predicted = np.where(proximal * distal < 0,
                                 np.sign(distal) * np.minimum(abs(proximal), abs(distal)), 0)
            checks.append((sign, np.sum((predicted - a[:, 4]) ** 2), len(t)))
    frame = pd.DataFrame(rows).merge(poi, validate="one_to_one")
    save(frame, "energy_per_pitch")
    save(pd.DataFrame(excluded), "energy_excluded")
    check = pd.DataFrame(checks, columns=["elbow_jfp_sign", "squared_error", "frames"])
    check = check.groupby("elbow_jfp_sign", as_index=False).sum()
    check["rmse_w"] = np.sqrt(check.squared_error / check.frames)
    validation = pd.DataFrame({"stage": STAGES,
        "r_with_poi": [r(frame[f"{s}_J"], frame[c]) for s, c in zip(STAGES, POI_TRANSFER)]})
    save(validation, "energy_integral_validation")
    save(check, "energy_elbow_validation")
    assert validation.r_with_poi.min() > .8 and check.set_index("elbow_jfp_sign").rmse_w.idxmin() == 1
    timing = [f"{s}_{unit}" for unit in ("pct", "ms") for s in STAGES]
    gaps = [f"gap_{s}_{unit}" for unit in ("pct", "ms") for s in STAGES[1:]]
    flags = ["strict_order", "nondecreasing_order", *[f"{s}_at_boundary" for s in STAGES]]
    summaries = frame[timing + gaps + flags].agg(["mean", "median", lambda x: x.quantile(.25),
                                                  lambda x: x.quantile(.75)]).T
    summaries.columns = ["mean", "median", "q25", "q75"]
    save(summaries.rename_axis("metric").reset_index(), "energy_summary")

    def metric(x):
        results = {f"r_{c}": r(x[:, i], x[:, -1]) for i, c in enumerate(timing + gaps)}
        results.update({f"mean_{c}": x[:, i+len(timing)].mean() for i, c in enumerate(gaps)})
        return results

    stats = bootstrap(frame, timing + gaps + [SPEED], metric)
    save(stats.loc[~((stats.level == "within") & stats.metric.str.startswith("mean_"))],
         "energy_stats")
    import matplotlib.pyplot as plt
    average = pd.DataFrame(np.mean(curves, axis=0), columns=STAGES)
    save(average.assign(pct=grid), "energy_mean_curves")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.axvspan(74.5, 79.0, color="#dfe4ed", label="MER IQR")
    ax.axvline(77.1, color="#657185", linestyle="--", label="MER median")
    for stage, label in zip(STAGES, ["Lumbar outflow", "Thorax distal outflow",
                                      "Shoulder transfer", "Elbow transfer"]):
        ax.plot(grid, average[stage], label=label)
    ax.set(xlabel="FP to BR (%)", ylabel="Mean downstream power (W)", xlim=(0, 100))
    ax.legend()
    fig.savefig(ROOT / "imgs/energy_transfer_peak_timing.png", dpi=160)
    plt.close(fig)
    print(f"Energy: {len(frame)} pitches, {frame.session.nunique()} pitchers; strict order {frame.strict_order.mean():.3f}")


def landmarks(poi):
    names = [p for p in POINTS if p != "pelvis_mid"] + ["rear_hip", "lead_hip", "lead_ankle_jc"]
    cols = [f"{p}_{a}" for p in names for a in "xyz"]
    data = read(FULL / "landmarks.csv", ["time", *EVENTS, *cols])
    contact_cols = ["t_contact_ms", "lead_z_torque_pkh_contact_pos", "lead_z_torque_pkh_contact_neg"]
    contact = read(PY / "pelvis_rotation_sources_outputs/per_pitch.csv", contact_cols)
    contact = contact.set_index("session_pitch")
    hand_rows, stride_rows = [], []
    for sp, g in data.groupby("session_pitch"):
        g = g.sort_values("time")
        pkh, fp, br = g[EVENTS].iloc[0]
        t = g.time.to_numpy()
        pos = {p: g[[f"{p}_{a}" for a in "xyz"]].to_numpy() for p in names}
        pos["pelvis_mid"] = (pos["rear_hip"] + pos["lead_hip"]) / 2
        vel = np.stack([np.gradient(pos[p], t, axis=0) for p in POINTS], axis=1)
        win = np.flatnonzero((t >= fp) & (t <= br + .010))
        row = {"session_pitch": sp}
        for marker, n in (("hand", 8), ("wrist", 7)):
            endpoint = vel[:, n-1]
            peak = win[np.linalg.norm(endpoint[win], axis=1).argmax()]
            for width in (1, 3):
                tag = f"{marker}{width}"
                sample = np.arange(peak - width//2, peak + width//2 + 1)
                assert sample.min() >= 0 and sample.max() < len(t)
                v = vel[sample, :n].mean(axis=0)
                total = np.linalg.norm(v[-1])
                terms = np.diff(np.vstack((np.zeros(3), v)), axis=0) @ (v[-1] / total)
                assert abs(terms.sum() - total) < 1e-10
                row.update({f"{tag}_{link}": term for link, term in zip(LINKS[:n], terms)})
                row[f"{tag}_total"] = total
                row[f"{tag}_peak_ms_from_br"] = 1000 * (t[peak] - br)
        hand_rows.append(row)
        if sp in contact.index and np.isfinite(contact.at[sp, "t_contact_ms"]):
            end = min(fp, fp + contact.at[sp, "t_contact_ms"] / 1000)
            assert end > pkh
            ankle = pos["lead_ankle_jc"]
            relative = ankle - pos["pelvis_mid"]
            stride = {}
            for label, signal in (("ankle_forward", ankle[:, 0]), ("ankle_relative_forward", relative[:, 0]),
                                  ("com_forward", pos["centerofmass"][:, 0])):
                stride[label] = (np.interp(end, t, signal) - np.interp(pkh, t, signal)) / (end-pkh)
            stride["ankle_drop"] = (np.interp(pkh, t, relative[:, 2]) -
                                    np.interp(end, t, relative[:, 2])) / (end-pkh)
            stride_rows.append(dict(session_pitch=sp, air_ms=1000*(end-pkh), **stride))

    hand = pd.DataFrame(hand_rows).merge(poi, validate="one_to_one")
    assert len(hand) == len(poi)
    baseline = read(PY / "hand_velocity_link_chain_outputs/link_terms_at_br.csv", ["hand_vx"])
    compare = hand.merge(baseline, validate="one_to_one")
    assert len(compare) == len(hand) and np.allclose(compare.hand1_total, compare.hand_vx)
    save(hand, "hand_per_pitch")
    cols = [c for c in hand_rows[0] if c != "session_pitch" and "_peak_ms" not in c]
    tags = ["hand1", "hand3", "wrist1", "wrist3"]

    def metric(x):
        a = dict(zip(cols + [SPEED], x.T))
        result = {}
        for tag in tags:
            total = a[f"{tag}_total"]
            result[f"sd_{tag}"] = total.std()
            result[f"r_{tag}_total"] = r(total, a[SPEED])
            for link in LINKS if tag.startswith("hand") else LINKS[:-1]:
                v = a[f"{tag}_{link}"]
                result[f"share_{tag}_{link}"] = np.cov(v, total, ddof=0)[0, 1] / total.var()
                result[f"r_{tag}_{link}"] = r(v, a[SPEED])
        for tag in tags[1:]:
            for key in ("r_{}_total", "r_{}_forearm", "share_{}_forearm"):
                result["delta_" + key.format(tag)] = result[key.format(tag)] - result[key.format("hand1")]
        result["delta_share_hand3_hand"] = result["share_hand3_hand"] - result["share_hand1_hand"]
        return result

    stats = bootstrap(hand, cols + [SPEED], metric)
    save(stats, "hand_stats")
    print(f"Hand: {len(hand)} pitches; original peak speed reproduced")
    return pd.DataFrame(stride_rows).merge(contact.reset_index(), validate="one_to_one")


def airborne(poi, stride):
    meta = read(ROOT / "data/metadata.csv", ["session_mass_kg", "session_height_m"])
    early = read(PY / "early_pelvis_rotation_separation_outputs/per_pitch.csv", ["w_m20f"])
    frame = stride.merge(poi, validate="one_to_one").merge(meta, validate="one_to_one")
    frame = frame.merge(early, validate="one_to_one")
    frame["work_j"] = frame.lead_z_torque_pkh_contact_pos + frame.lead_z_torque_pkh_contact_neg
    frame["work_j_kg"] = frame.work_j / frame.session_mass_kg
    frame["leg_action_forward"] = frame.ankle_relative_forward
    candidates = ["com_forward", "leg_action_forward", "ankle_drop", "air_ms", "w_m20f",
                  "session_mass_kg", "session_height_m"]
    save(frame, "airborne_per_pitch")
    save(poi.loc[~poi.session_pitch.isin(frame.session_pitch), ["session_pitch"]], "airborne_excluded")

    def metric(x):
        work, speed = x[:, -2:].T
        early = x[:, candidates.index("w_m20f")]
        design = np.column_stack((np.ones(len(x)), early))
        outcomes = np.column_stack((work, speed))
        residuals = outcomes - design @ np.linalg.lstsq(design, outcomes, rcond=None)[0]
        result = {"r_speed": r(work, speed), "partial_r_speed_given_early": r(*residuals.T)}
        usable = [i for i, c in enumerate(candidates)
                  if c not in ("session_mass_kg", "session_height_m") or x[:, i].std() > 1e-9]
        a = x[:, usable]
        z = (a - a.mean(axis=0)) / a.std(axis=0)
        y = (work - work.mean()) / work.std()
        beta = np.linalg.lstsq(z, y, rcond=None)[0]
        result["r2_work"] = 1 - np.mean((y - z @ beta)**2)
        for i, b in zip(usable, beta):
            result[f"r_{candidates[i]}"] = r(x[:, i], work)
            result[f"beta_{candidates[i]}"] = b
        return result

    columns = candidates + ["work_j_kg", SPEED]
    stats = bootstrap(frame, columns, metric)
    save(stats, "airborne_stats")
    print(f"Airborne: {len(frame)} pitches, {frame.session.nunique()} pitchers")


def main():
    OUT.mkdir(exist_ok=True)
    poi = read(ROOT / "data/poi/poi_metrics.csv", ["session", SPEED, *POI_TRANSFER])
    energy(poi)
    airborne(poi, landmarks(poi))


if __name__ == "__main__":
    main()




