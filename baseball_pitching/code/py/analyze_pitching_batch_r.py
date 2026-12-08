"""Definitions, shoulder transfer prediction, FP posture and lead-hip diagnostics."""
import ast

import ezc3d
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import KFold

from analyze_pitching_batch_q import PY, ROOT, FULL, bootstrap, r, read
from analyze_pelvis_rotation_force_lever import frames as pelvis_frames

OUT = PY / "pitching_batch_r_outputs"
ID = "session_pitch"
KEY = [ID, "time"]
FP, BR = "fp_poi_time", "BR_time"
MASS, HEIGHT = "session_mass_kg", "session_height_m"
TRANSFER = "shoulder_transfer_fp_br"
ANGLES = ["pelvis_rotation_fp", "torso_rotation_fp"]
PREDICTORS = ["max_torso_rotational_velo", "lead_grf_mag_max",
              "shoulder_external_rotation_fp", "shoulder_horizontal_abduction_fp",
              "rotation_hip_shoulder_separation_fp", HEIGHT, "arm_length_m",
              "vx_sagittal_lean", "trunk_base_vx_loss_fp_br"]
POINTS = ["shoulder_jc", "elbow_jc", "wrist_jc", "rear_hip", "lead_hip",
          "lead_knee_jc", "glove_shoulder_jc", "glove_elbow_jc", "glove_hand_jc"]


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def xyz(name):
    return [f"{name}_{a}" for a in "xyz"]


def point(frame, name):
    return frame[xyz(name)].to_numpy(float)


def at_time(t, p, event):
    return np.array([np.interp(event, t, a) for a in p.T])


def design(x):
    return np.column_stack((np.ones(len(x)), x))


def fit(x, y, weight=None):
    if weight is None:
        return np.linalg.lstsq(x, y, rcond=None)[0]
    w = np.sqrt(weight)
    return np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]


def residual(y, x):
    a = design(x)
    return y - a @ fit(a, y)


def definitions(poi):
    cols = ["shoulder_energy_transfer_stp", "shoulder_energy_transfer_jfp",
            "shoulder_energy_generated", "thorax_dist_seg_pwr", "upper_arm_prox_seg_pwr"]
    data = read(FULL / "energy_flow.csv", ["time", FP, BR, *cols])
    fields = [TRANSFER, "shoulder_generation_fp_br", "shoulder_absorption_fp_br"]
    rows = []
    for pitch, g in data.groupby(ID):
        g = g.sort_values("time")
        fp, br = g[[FP, BR]].iloc[0]
        stp, jfp, gen, prox, dist = g[cols].to_numpy().T
        t = g.time.to_numpy()
        w = (t >= fp - 1e-6) & (t <= br + 1e-6)
        powers = [np.maximum(stp + jfp, 0), np.maximum(gen, 0), np.maximum(-gen, 0)]
        row = {ID: pitch, FP: fp, BR: br, "frames": w.sum(),
               "generation_vs_sum_rmse_w": np.sqrt(np.mean((gen[w] - (prox + dist)[w])**2))}
        for field, power in zip(fields, powers):
            row[field] = poi.at[pitch, field]
            window = np.r_[fp, t[(t > fp + 1e-6) & (t < br - 1e-6)], br]
            row[field + "_trap"] = np.trapezoid(np.interp(window, t, power), window)
            row[field + "_rectangle"] = power[w].sum() / 360
        rows.append(row)
    result = pd.DataFrame(rows)
    example = result.iloc[0]
    assert abs(example[TRANSFER] - example[TRANSFER + "_trap"]) < .0001
    save(result, "definition_per_pitch")
    checks = []
    for field in fields:
        ref = result[field]
        for method in ("trap", "rectangle"):
            for sign in ([1, -1] if "absorption" in field else [1]):
                estimate = sign * result[field + "_" + method]
                error = estimate - ref
                checks.append(dict(field=field, method=method, sign=sign,
                                   n=error.notna().sum(), mae=error.abs().mean(),
                                   median_abs=error.abs().median(), r=ref.corr(estimate)))
    save(pd.DataFrame(checks), "definition_summary")
    print("R1:", len(result), "pitches")


def landmarks(data, poi):
    rows = []
    for pitch, g in data.groupby(ID):
        g = g.sort_values("time")
        t = g.time.to_numpy()
        pkh, fp = g[["pkh_time", FP]].iloc[0]
        stride = (t >= pkh) & (t <= fp + 1e-6)
        points = {p: point(g, p) for p in POINTS}
        arm = (np.linalg.norm(points["shoulder_jc"] - points["elbow_jc"], axis=1)
               + np.linalg.norm(points["elbow_jc"] - points["wrist_jc"], axis=1))
        positions = {p: at_time(t, q, fp) for p, q in points.items()}
        side = -1 if poi.at[pitch, "p_throws"] == "R" else 1
        pelvis = (positions["rear_hip"] + positions["lead_hip"]) / 2
        row = {ID: pitch, "pitch_arm_length_m": np.median(arm[stride])}
        for end in ("elbow", "hand"):
            offset = positions[f"glove_{end}_jc"] - pelvis
            rel = positions[f"glove_{end}_jc"] - positions["glove_shoulder_jc"]
            for ref, vector in (("pelvis", offset), ("shoulder", rel)):
                for a, value in zip(("forward", "arm_side", "up"), 100 * vector * [1, side, 1]):
                    row[f"glove_{end}_{ref}_{a}_cm"] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index(ID)


def screening(poi, meta, geometry):
    lean = read(PY / "trunk_base_rel_pelvis_sources_outputs/per_pitch.csv", [PREDICTORS[-2]])
    slow = read(PY / "pitching_batch_j_outputs/per_pitch.csv", [PREDICTORS[-1]])
    data = (poi[["session", TRANSFER, *PREDICTORS[:5]]].join(meta[[MASS, HEIGHT]])
            .join(geometry[["pitch_arm_length_m"]])
            .join(lean.set_index(ID), validate="one_to_one")
            .join(slow.set_index(ID), validate="one_to_one"))
    data["arm_length_m"] = data.groupby("session").pitch_arm_length_m.transform("median")
    data["transfer_j_kg"] = data[TRANSFER] / data[MASS]
    excluded = data.loc[data.isna().any(axis=1)]
    save(excluded.reset_index(), "screen_excluded")
    data = data.dropna()
    save(data.reset_index(), "screen_per_pitch")
    groups = list(data.groupby("session"))
    n = len(groups)
    folds = np.empty(n, int)
    for fold, (_, test) in enumerate(KFold(5, shuffle=True, random_state=0).split(groups)):
        folds[test] = fold
    save(pd.DataFrame({"session": [s for s, _ in groups], "fold": folds}), "screen_folds")
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), size=2000)
    results, predictions = [], []
    for level in ("between", "within"):
        cols = [p for p in PREDICTORS if level == "between" or p not in (HEIGHT, "arm_length_m")]
        blocks = [g[[*cols, MASS, TRANSFER, "transfer_j_kg"]].to_numpy() for _, g in groups]
        if level == "between":
            a = np.stack([b.mean(axis=0) for b in blocks])
            ids = np.arange(n)
            keys = [s for s, _ in groups]
        else:
            a = np.concatenate([b - b.mean(axis=0) for b in blocks])
            ids = np.repeat(np.arange(n), [len(b) for b in blocks])
            keys = [pitch for _, g in groups for pitch in g.index]
        x = design(a[:, :-3])
        mass = design(a[:, [-3]])
        for target in ("J/kg", "mass_residual_J"):
            raw = a[:, -1] if target == "J/kg" else a[:, -2]
            adjust = target == "mass_residual_J" and level == "between"

            def estimate(count, record=False):
                weight = count[ids]
                y = raw - mass @ fit(mass, raw, weight) if adjust else raw
                beta = fit(x, y, weight)[1:]
                center = np.average(a[:, :-3], weights=weight, axis=0)
                sx = np.sqrt(np.average((a[:, :-3] - center)**2, weights=weight, axis=0))
                sy = np.sqrt(np.average((y - np.average(y, weights=weight))**2, weights=weight))
                obs, pred, base = (np.empty(len(a)) for _ in range(3))
                for f in range(5):
                    test = folds[ids] == f
                    train = ~test
                    fold_y = (raw - mass @ fit(mass[train], raw[train], weight[train])
                              if adjust else raw)
                    obs[test] = fold_y[test]
                    pred[test] = x[test] @ fit(x[train], fold_y[train], weight[train])
                    base[test] = np.average(fold_y[train], weights=weight[train])
                cv = 1 - np.dot(weight, (obs - pred)**2) / np.dot(weight, (obs - base)**2)
                if record:
                    predictions.extend(dict(level=level, target=target, key=k, fold=f,
                                            observed=o, predicted=p, baseline=b)
                                       for k, f, o, p, b in zip(keys, folds[ids], obs, pred, base))
                return np.r_[cv, beta * sx / sy]

            values = estimate(np.ones(n), record=True)
            low, high = np.quantile([estimate(d) for d in draws], [.025, .975], axis=0)
            results.extend(dict(level=level, target=target, metric=m, estimate=v, lo=l, hi=h,
                                pitches=len(data), pitchers=n)
                           for m, v, l, h in zip(["CV_R2", *cols], values, low, high))
    save(pd.DataFrame(results), "screen_stats")
    save(pd.DataFrame(predictions), "screen_oof")
    print("R2/R3:", len(data), "pitches,", n, "pitchers")


def posture(poi, geom):
    stack_cols = [f"{seg}_{axis}_cm" for seg in ("head", "upper") for axis in ("forward", "arm_side")]
    stack = read(PY / "head_trunk_stack_fp_outputs/per_pitch.csv", stack_cols)
    gloves = ["glove_shoulder_abduction_fp", "glove_shoulder_horizontal_abduction_fp"]
    positions = [c for c in geom if c.startswith("glove_")]
    df = (poi[["session", *ANGLES, *gloves]].join(stack.set_index(ID), validate="one_to_one")
          .join(geom[positions], validate="one_to_one"))
    save(df[df.isna().any(axis=1)].reset_index(), "posture_excluded")
    df = df.dropna()
    save(df.reset_index(), "posture_per_pitch")
    cols = [*stack_cols, *positions, *gloves]

    def metric(a):
        closed = -residual(a[:, 1], a[:, [0]])
        return {f"{c}_{kind}": r(closed, x)
                for c, v in zip(cols, a[:, 2:].T)
                for kind, x in (("r", v), ("partial_r", residual(v, a[:, [0]])))}

    save(bootstrap(df, ANGLES + cols, metric), "posture_stats")
    print("R4:", len(df), "pitches")


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def marker_points(meta, t, hand):
    path = ROOT / "data/c3d" / f"{int(meta.user):06d}" / meta.filename_new
    c = ezc3d.c3d(str(path))
    labels = c["parameters"]["POINT"]["LABELS"]["value"]
    fps = c["header"]["points"]["frame_rate"]
    frames = c["header"]["points"]["first_frame"] + np.arange(c["data"]["points"].shape[2])
    assert c["parameters"]["POINT"]["UNITS"]["value"][0] == "m" and fps == 360
    times = frames / fps
    indices = np.rint((t-times[0])*fps).astype(int)
    covered = (indices >= 0) & (indices < len(times))
    # Published time is rounded to four decimals.
    assert np.max(abs(times[indices[covered]]-t[covered])) <= 0.00005001
    side = "L" if hand == "R" else "R"
    names = ["LASI", "RASI", "LPSI", "RPSI", side+"THI", side+"KNE", side+"MKNE"]
    if not set(names).issubset(labels):
        return None, "missing pelvis or thigh marker labels"
    markers = c["data"]["points"][:3, [labels.index(k) for k in names], :].T
    filtered = sosfiltfilt(butter(4, 20, fs=360, output="sos"), markers, axis=0)
    aligned = np.full((len(t), len(names), 3), np.nan)
    aligned[covered] = filtered[indices[covered]]
    return aligned.transpose(1, 0, 2), None


def hip_power(poi, meta, lm):
    angles = read(FULL / "joint_angles.csv", ["time", "pkh_time", FP, BR, *xyz("pelvis_angle")])
    force = read(FULL / "forces_moments.csv", ["time", *xyz("lead_hip_pelvis_force")])
    energy = read(FULL / "energy_flow.csv", ["time", "lead_hip_energy_transfer_jfp"])
    prior = pd.read_csv(PY / "pelvis_rotation_force_lever_outputs/checks.csv", index_col=0).iloc[:, 0]
    prior_excluded = pd.read_csv(PY / "pelvis_rotation_force_lever_outputs/excluded.csv", usecols=[ID])
    contact = read(PY / "pelvis_rotation_sources_outputs/per_pitch.csv", ["t_contact_ms"]).set_index(ID)
    signs = {h: np.asarray(ast.literal_eval(prior[f"lead_{h}_force_signs"])) for h in ("R", "L")}
    assert all(int(prior[f"lead_{h}_jfp_sign"]) == 1 for h in signs)
    data = angles.merge(lm[KEY + xyz("lead_hip") + xyz("rear_hip")], on=KEY, validate="one_to_one")
    data = data.merge(force, on=KEY, validate="one_to_one").merge(energy, on=KEY, validate="one_to_one")
    assert len(data) == len(angles) == len(force) == len(energy)
    rows, lever, excluded = [], [], []
    signal_cols = xyz("lead_hip_pelvis_force") + ["lead_hip_energy_transfer_jfp"]
    for pitch, g in data.groupby(ID):
        g = g.sort_values("time")
        if pitch not in contact.index or not np.isfinite(contact.at[pitch, "t_contact_ms"]):
            excluded.append({ID: pitch, "reason": "no lead contact"})
            continue
        hand = poi.at[pitch, "p_throws"]
        t, rotation, omega, cosine = pelvis_frames(g, hand)
        assert abs(cosine) >= .99
        pkh, fp, br = g[["pkh_time", FP, BR]].iloc[0]
        air_end = min(fp, fp + contact.at[pitch, "t_contact_ms"] / 1000)
        air = (t >= pkh) & (t < air_end)
        post = (t >= fp - 1e-6) & (t <= br + 1e-6)
        use = air | post
        if not np.isfinite(g.loc[use, signal_cols].to_numpy()).all():
            excluded.append({ID: pitch, "reason": "missing lead-hip force/power"})
            continue
        hip, rear = point(g, "lead_hip"), point(g, "rear_hip")
        mid = (hip + rear) / 2
        markers, reason = marker_points(meta.loc[pitch], t, hand)
        required = use | np.r_[use[1:], False] | np.r_[False, use[:-1]]
        if reason or not np.isfinite(markers[:, required]).all():
            excluded.append({ID: pitch, "reason": reason or "C3D incomplete in power/derivative windows"})
            continue
        lasi, rasi, lpsi, rpsi, wand, knee_lat, knee_med = markers
        anterior, posterior = (lasi+rasi)/2, (lpsi+rpsi)/2
        pelvis = (anterior + posterior) / 2
        lateral = unit(lasi - rasi)
        front = unit((anterior-posterior) - np.sum((anterior-posterior)*lateral, axis=1)[:, None]*lateral)
        up = unit(np.cross(front, lateral))
        width = np.median(np.linalg.norm(lasi-rasi, axis=1)[air])
        depth = np.median(np.linalg.norm(anterior-posterior, axis=1)[air])
        regression_hip = (anterior - (.24*depth + .0099)*front
                          + (1 if hand == "R" else -1)*(.33*width+.0073)*lateral
                          - (.30*width+.0109)*up)
        local = np.einsum("nji,nj->ni", rotation, hip-pelvis)
        fixed = pelvis + rotation @ np.median(local[air], axis=0)
        knee = (knee_lat + knee_med) / 2
        knee_axis = unit(knee_med - knee_lat)
        thigh_up = unit((wand-knee) - np.sum((wand-knee)*knee_axis, axis=1)[:, None]*knee_axis)
        thigh_frame = np.stack((knee_axis, thigh_up, np.cross(knee_axis, thigh_up)), axis=-1)
        local_thigh = np.einsum("nji,nj->ni", thigh_frame, hip-knee)
        thigh_proxy = knee + thigh_frame @ np.median(local_thigh[air], axis=0)
        f = np.einsum("nij,nj->ni", rotation, point(g, "lead_hip_pelvis_force") * signs[hand])
        target = g.lead_hip_energy_transfer_jfp.to_numpy()
        candidates = {"landmark": hip, "hip_midpoint": mid, "pelvis_marker_origin": pelvis,
                      "pelvis_fixed_hip": fixed, "pelvis_regression_hip": regression_hip,
                      "thigh_marker_fixed_hip": thigh_proxy}
        for name, pos in candidates.items():
            assert np.isfinite(pos[use]).all(), (pitch, name)
            power = np.einsum("ij,ij->i", f, np.gradient(pos, t, axis=0))
            ez = rotation[:, :, 2]
            axial = np.sum(np.cross(pos-mid, f)*ez, axis=1) * np.sum(omega*ez, axis=1)
            bounds = (t >= fp - .1) & (t <= br + 1e-6)
            peak = t[bounds][np.argmax(abs(np.sum(omega[bounds]*ez[bounds], axis=1)))]
            row = {ID: pitch, "hand": hand, "point": name, "peak_ms_from_fp": (peak-fp)*1000}
            for label, start, stop in (("fp_peak", fp, peak), ("peak_br", peak, br)):
                w = (t >= start - 1e-6) & (t <= stop + 1e-6)
                row[label + "_J"] = np.trapezoid(axial[w], t[w]) if peak >= fp else np.nan
            lever.append(row)
            for label, w in (("air", air), ("FP_BR", post)):
                rows.append(pd.DataFrame({ID: pitch, "hand": hand, "window": label, "point": name,
                                          "time": t[w], "pred_w": power[w], "official_w": target[w]}))
    matches = pd.concat(rows, ignore_index=True)
    matches["squared_error"] = (matches.pred_w - matches.official_w)**2
    by_pitch = (matches.groupby([ID, "hand", "window", "point"]).squared_error
                .agg(frames="size", mse="mean").reset_index())
    save(by_pitch, "hip_pitch_errors")
    save(pd.DataFrame(lever), "hip_lever_per_pitch")
    save(pd.DataFrame(excluded, columns=[ID, "reason"]), "hip_excluded")
    checks = []
    for cohort, subset in (("all", matches),
                           ("prior_validated", matches[~matches[ID].isin(prior_excluded[ID])])):
        for (window, name), g in subset.groupby(["window", "point"]):
            for hand, block in [("both", g), *g.groupby("hand")]:
                p, y = block[["pred_w", "official_w"]].to_numpy().T
                checks.append(dict(cohort=cohort, window=window, point=name, hand=hand,
                                   pitches=block[ID].nunique(), frames=len(block),
                                   r=r(p, y), rmse=np.sqrt(np.mean((p-y)**2)),
                                   gain=np.dot(p, y)/np.dot(p, p),
                                   median_abs_ratio=np.median(abs(p))/np.median(abs(y))))
    save(pd.DataFrame(checks), "hip_validation")
    errors = by_pitch.query("window == 'FP_BR'").pivot(index=ID, columns="point", values="mse")
    errors = errors.join(poi.session)
    columns = candidates.keys()
    grouped = errors.groupby("session")[list(columns)].mean()
    samples = np.random.default_rng(0).integers(len(grouped), size=(2000, len(grouped)))
    diff = np.sqrt(grouped.to_numpy()[samples].mean(axis=1))
    diff -= diff[:, [list(columns).index("landmark")]].copy()
    rmse = np.sqrt(grouped.mean())
    low, high = np.quantile(diff, [.025, .975], axis=0)
    save(pd.DataFrame({"point": columns, "equal_pitcher_rmse": rmse.to_numpy(),
                       "delta_vs_landmark": (rmse-rmse["landmark"]).to_numpy(),
                       "lo": low, "hi": high, "pitchers": len(grouped)}), "hip_rmse_contrasts")
    print("R5:", matches[ID].nunique(), "pitches")


def airborne(meta):
    hp = pd.read_csv(ROOT.parent / "high_performance/data/hp_obp.csv", usecols=["athlete_uid"])
    keys = hp.athlete_uid.dropna().astype(str)
    audit = [dict(key=key, hp_rows=len(hp), hp_unique=keys.nunique(),
                  obp_unique=meta[key].nunique(), overlap=len(set(keys) & set(meta[key].astype(str))))
             for key in ("user", "session")]
    save(pd.DataFrame(audit), "air_hp_keys")
    data = pd.read_csv(PY / "pitching_batch_q_outputs/airborne_per_pitch.csv")
    angle_cols = ["lead_hip_angle_x", "lead_hip_angle_z", "lead_knee_angle_x"]
    angles = read(FULL / "joint_angles.csv", ["time", "pkh_time", FP, *angle_cols])
    rows = []
    elapsed_by_pitch = data.set_index(ID).air_ms / 1000
    for pitch, g in angles[angles[ID].isin(data[ID])].groupby(ID):
        g = g.sort_values("time")
        pkh, fp = g[["pkh_time", FP]].iloc[0]
        elapsed = elapsed_by_pitch.at[pitch]
        t, p = g.time.to_numpy(), g[angle_cols].to_numpy()
        assert t[0] <= pkh < pkh + elapsed <= fp + 1e-8
        rate = (at_time(t, p, pkh+elapsed) - at_time(t, p, pkh)) / elapsed
        rows.append(dict(zip([ID, *[c+"_deg_s" for c in angle_cols]], [pitch, *rate])))
    data = data.merge(pd.DataFrame(rows), on=ID, validate="one_to_one")
    save(data, "air_per_pitch")
    features = ["com_forward", "leg_action_forward", "ankle_drop", "air_ms", "w_m20f", MASS, HEIGHT,
                *[c+"_deg_s" for c in angle_cols]]
    for target in ("work_j", "work_j_kg"):
        cols = features + [target]
        def metric(a):
            y = a[:, -1]
            x = a[:, :-1]
            use = x.std(axis=0) > 1e-9
            z = (x[:, use] - x[:, use].mean(axis=0))/x[:, use].std(axis=0)
            y = (y-y.mean())/y.std()
            beta = fit(design(z), y)[1:]
            return {"R2": 1-np.mean((y-z@beta)**2),
                    **{f"beta_{c}": b for c, b in zip(np.array(features)[use], beta)}}
        save(bootstrap(data, cols, metric), f"air_{target}_stats")
    print("R6:", len(data), "pitches, HP key overlap", [a["overlap"] for a in audit])


def main():
    OUT.mkdir(exist_ok=True)
    fields = ["session", "p_throws", TRANSFER, "shoulder_generation_fp_br",
              "shoulder_absorption_fp_br", *ANGLES, *PREDICTORS[:5],
              "glove_shoulder_abduction_fp", "glove_shoulder_horizontal_abduction_fp"]
    poi = read(ROOT / "data/poi/poi_metrics.csv", fields).set_index(ID)
    meta = read(ROOT / "data/metadata.csv", ["user", "session", "filename_new", MASS, HEIGHT]).set_index(ID)
    assert poi.index.is_unique and meta.index.is_unique and poi.session.equals(meta.session.reindex(poi.index))
    lm = read(FULL / "landmarks.csv", ["time", "pkh_time", FP, *[c for p in POINTS for c in xyz(p)]])
    definitions(poi)
    geom = landmarks(lm, poi)
    screening(poi, meta, geom)
    posture(poi, geom)
    hip_power(poi, meta, lm)
    airborne(meta)


if __name__ == "__main__":
    main()
