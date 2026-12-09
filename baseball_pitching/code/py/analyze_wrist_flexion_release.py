"""Analyze whether MER->BR wrist flexion adds pitch speed beyond wrist-centre forward speed.

Step 1: Empirically identify the wrist flexion/extension axis and sign in joint_angles.csv
        by correlating wrist_angle_{x,y,z} over MER->BR against the landmark-derived
        sagittal wrist flexion angle (hand_jc - wrist_jc vs wrist_jc - elbow_jc with
        forearm palm-plane normal; left-handers mirrored along y). Stop if |r| <= 0.8.
Step 2: Compute per-pitch wrist flexion change (BR - MER), peak wrist flexion velocity
        over MER->BR (centered derivative), MER->BR duration, and wrist-centre forward
        (+x) speed at BR (reusing the exact centered-difference definition from
        analyze_pitching_batch_be.py / 放球腕垂直速度與球速.md).
Step 3: Estimate between-pitcher and within-pitcher r and partial r (controlling
        br_wrist_x_m_s and mer_br_ms) with pitcher cluster bootstrap (2,000 draws, seed 0).
Step 4: Run a within-pitcher split-half check (sorted sessions, np.random.default_rng(50))
        for the partial r of the stronger of the two wrist flexion metrics.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PY = Path(__file__).resolve().parent
DATA = PY.parents[1] / "data"
OUT = PY / "wrist_flexion_release_outputs"

ID = "session_pitch"
SESSION = "session"
HAND = "p_throws"
SPEED = "pitch_speed_mph"
FP = "fp_poi_time"
MER = "MER_time"
BR = "BR_time"
TOLERANCE = 0.00015

WRIST_AXES = ("wrist_angle_x", "wrist_angle_y", "wrist_angle_z")
ARM_LANDMARKS = ("shoulder_jc", "elbow_jc", "wrist_jc", "hand_jc")
CONTROLS = ("br_wrist_x_m_s", "mer_br_ms")
N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 50
AXIS_R_THRESHOLD = 0.8


def xyz(*stems):
    return [f"{stem}_{axis}" for stem in stems for axis in ("x", "y", "z")]


def unit(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    out = np.full_like(vectors, np.nan, dtype=float)
    valid = np.isfinite(norms[..., 0]) & (norms[..., 0] > 1e-9)
    out[valid] = vectors[valid] / norms[valid]
    return out


def dot(a, b):
    return np.sum(a * b, axis=-1)


def event_frames(times, events):
    events_arr = np.asarray(events, dtype=float)
    indices = np.abs(times[:, None] - events_arr[None, :]).argmin(axis=0)
    max_diff = float(np.max(np.abs(times[indices] - events_arr)))
    assert max_diff < TOLERANCE, f"Event alignment exceeded {TOLERANCE}s: {max_diff:.6f}s"
    return indices


def central_velocity_at(signal, times, idx):
    assert 0 < idx < len(times) - 1, f"Boundary index {idx} has no centered neighbors"
    dt = times[idx + 1] - times[idx - 1]
    assert dt > 0, f"Non-positive dt at frame {idx}: {dt}"
    val = float((signal[idx + 1] - signal[idx - 1]) / dt)
    assert np.isfinite(val), f"Non-finite velocity at frame {idx}"
    return val


def safe_pearson(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return np.nan
    aa = a[mask] - a[mask].mean()
    bb = b[mask] - b[mask].mean()
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom == 0.0:
        return np.nan
    return float(np.dot(aa, bb) / denom)


def partial_corr(frame, source, target, controls=()):
    xy = frame[[source, target]].to_numpy(dtype=float)
    xy = xy - xy.mean(axis=0)
    if controls:
        z = frame[list(controls)].to_numpy(dtype=float)
        z = z - z.mean(axis=0)
        beta, _, _, _ = np.linalg.lstsq(z, xy, rcond=None)
        xy = xy - z @ beta
    sx = float(np.sqrt(np.dot(xy[:, 0], xy[:, 0])))
    sy = float(np.sqrt(np.dot(xy[:, 1], xy[:, 1])))
    if sx == 0.0 or sy == 0.0:
        return np.nan
    return float(np.dot(xy[:, 0], xy[:, 1]) / (sx * sy))


def fmt_r(val):
    return "nan" if not np.isfinite(val) else f"{val:+.3f}"


def bootstrap_estimates(frame, mode, metric, n_boot=N_BOOT, seed=BOOT_SEED):
    columns = [c for c in frame.columns if c != SESSION]
    grouped = frame.groupby(SESSION, sort=True)[columns]
    if mode == "between":
        blocks = [row[None, :] for row in grouped.mean()[columns].to_numpy(dtype=float)]
        n_pitches = len(frame)
    elif mode == "within":
        blocks = []
        n_pitches = 0
        for _, grp in grouped:
            if len(grp) >= 2:
                arr = grp.to_numpy(dtype=float)
                blocks.append(arr - arr.mean(axis=0))
                n_pitches += len(grp)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    n_pitchers = len(blocks)
    assert n_pitchers >= 2, f"Need >=2 pitchers for mode={mode}, got {n_pitchers}"

    def evaluate(indices):
        values = np.concatenate([blocks[i] for i in indices], axis=0)
        centered = values - values.mean(axis=0)
        return metric(pd.DataFrame(centered, columns=columns))

    point = evaluate(range(n_pitchers))
    terms = list(point.keys())
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(terms)), dtype=float)
    for b in range(n_boot):
        res = evaluate(rng.integers(n_pitchers, size=n_pitchers))
        draws[b] = [res[t] for t in terms]
    low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "term": terms,
            "estimate": [point[t] for t in terms],
            "low": low,
            "high": high,
            "mode": mode,
            "pitches": n_pitches,
            "pitchers": n_pitchers,
        }
    )


def load_grouped_signals(filename, columns):
    path = DATA / "full_sig" / filename
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in (ID, "time", *columns) if c not in header]
    if missing:
        raise KeyError(f"Missing expected columns in {filename}: {missing}")
    frame = pd.read_csv(path, usecols=[ID, "time", *columns], dtype={ID: str})
    assert not frame.duplicated([ID, "time"]).any(), f"Duplicate (session_pitch, time) in {filename}"
    return {key: grp.sort_values("time").reset_index(drop=True) for key, grp in frame.groupby(ID)}, header


def compute_landmark_wrist_flexion(lm_df, ja_df, hand, sl):
    """Compute signed sagittal wrist flexion angle (deg; + = flexion) over slice sl.

    Left-handers (p_throws == 'L') are mirrored across y (M = diag(1, -1, 1)) so all
    pitches share right-handed anatomical geometry matching joint_angles.csv.
    Forearm palm-plane normal:
      - e_hinge = unit(f x u) points out of the palm at neutral forearm (0 deg pronation).
      - e_palmar_sup = unit(f x e_hinge) points toward the thumb at neutral (palm at -90 deg).
      - Rotating e_hinge by forearm pronation phi = deg2rad(elbow_angle_z) gives
        n_palm = cos(phi) * e_hinge - sin(phi) * e_palmar_sup.
    """
    pts = {}
    lm_win = lm_df.iloc[sl]
    ja_win = ja_df.iloc[sl]
    for name in ARM_LANDMARKS:
        arr = lm_win[xyz(name)].to_numpy(dtype=float).copy()
        if hand == "L":
            arr[:, 1] *= -1.0
        pts[name] = arr

    u = unit(pts["elbow_jc"] - pts["shoulder_jc"])
    f = unit(pts["wrist_jc"] - pts["elbow_jc"])
    h = unit(pts["hand_jc"] - pts["wrist_jc"])

    e_hinge = unit(np.cross(f, u))
    e_palmar_sup = unit(np.cross(f, e_hinge))
    phi = np.deg2rad(ja_win["elbow_angle_z"].to_numpy(dtype=float))
    n_palm_pron = np.cos(phi)[:, None] * e_hinge - np.sin(phi)[:, None] * e_palmar_sup

    flex_pron_deg = np.rad2deg(np.arctan2(dot(h, n_palm_pron), dot(h, f)))
    flex_neutral_deg = np.rad2deg(np.arctan2(dot(h, e_hinge), dot(h, f)))
    return flex_pron_deg, flex_neutral_deg


def summarize_axis_validation(per_pitch_corr, pooled_store):
    rows = []
    for method in ("pronation_adjusted", "neutral_hinge"):
        for axis in WRIST_AXES:
            for hand_label in ("all", "R", "L"):
                sub = per_pitch_corr if hand_label == "all" else per_pitch_corr[per_pitch_corr[HAND] == hand_label]
                vals = sub[f"{method}__{axis}"].to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                pooled_x = np.concatenate(pooled_store[(method, axis, hand_label, "x")])
                pooled_y = np.concatenate(pooled_store[(method, axis, hand_label, "y")])
                pooled_r = safe_pearson(pooled_x, pooled_y)
                if len(finite):
                    med_r = float(np.median(finite))
                    mean_r = float(np.mean(finite))
                    q25_r, q75_r = [float(v) for v in np.quantile(finite, [0.25, 0.75])]
                    implied_sign = 1 if med_r > 0 else (-1 if med_r < 0 else 0)
                else:
                    med_r = mean_r = q25_r = q75_r = np.nan
                    implied_sign = 0
                rows.append(
                    {
                        "method": method,
                        "axis": axis,
                        "hand": hand_label,
                        "n_pitches": len(sub),
                        "n_valid_r": int(len(finite)),
                        "median_r": med_r,
                        "mean_r": mean_r,
                        "q25_r": q25_r,
                        "q75_r": q75_r,
                        "pooled_r": pooled_r,
                        "implied_flexion_sign": implied_sign,
                        "passes_0p8": bool(np.isfinite(med_r) and abs(med_r) > AXIS_R_THRESHOLD),
                        "selected": False,
                    }
                )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    poi = pd.read_csv(
        DATA / "poi" / "poi_metrics.csv",
        usecols=[ID, SESSION, HAND, SPEED, FP],
        dtype={ID: str},
    ).set_index(ID, verify_integrity=True)
    assert set(poi[HAND].unique()) <= {"R", "L"}, f"Unexpected p_throws values: {poi[HAND].unique()}"
    assert np.isfinite(poi[[SPEED, FP]]).all().all(), "Non-finite speed or fp_poi_time in poi_metrics.csv"

    lm_cols = [FP, MER, BR, *xyz(*ARM_LANDMARKS)]
    ja_cols = [FP, MER, BR, "elbow_angle_z", *WRIST_AXES]
    landmarks, lm_header = load_grouped_signals("landmarks.csv", lm_cols)
    joint_angles, _ = load_grouped_signals("joint_angles.csv", ja_cols)
    assert set(landmarks) == set(joint_angles) == set(poi.index), "Pitch ID mismatch across POI/landmarks/joint_angles"

    palm_marker_cols = [c for c in lm_header if any(k in c.lower() for k in ("wra", "wrb", "radial", "ulnar", "palm"))]
    palm_source = "elbow_hinge(f x u)_rotated_by_elbow_angle_z"
    palm_note = f"extra_wrist_markers={len(palm_marker_cols)}"

    # Align events and run Step 1 empirical axis/sign validation across all pitches.
    pitch_meta = {}
    corr_rows = []
    pooled_store = {
        (m, ax, h, side): []
        for m in ("pronation_adjusted", "neutral_hinge")
        for ax in WRIST_AXES
        for h in ("all", "R", "L")
        for side in ("x", "y")
    }

    for sp, row in poi.iterrows():
        lm = landmarks[sp]
        ja = joint_angles[sp]
        t_lm = lm["time"].to_numpy(dtype=float)
        t_ja = ja["time"].to_numpy(dtype=float)
        assert len(t_lm) == len(t_ja) and np.allclose(t_lm, t_ja, atol=1e-6, rtol=0), f"Time grid mismatch: {sp}"

        fp_lm, mer_lm, br_lm = lm[[FP, MER, BR]].iloc[0].to_numpy(dtype=float)
        fp_ja, mer_ja, br_ja = ja[[FP, MER, BR]].iloc[0].to_numpy(dtype=float)
        assert abs(fp_lm - row[FP]) < TOLERANCE and abs(fp_ja - row[FP]) < TOLERANCE, f"FP mismatch: {sp}"
        assert abs(mer_lm - mer_ja) < TOLERANCE and abs(br_lm - br_ja) < TOLERANCE, f"MER/BR mismatch: {sp}"
        assert fp_lm < mer_lm < br_lm, f"Non-increasing events for {sp}: {fp_lm}, {mer_lm}, {br_lm}"

        i_mer, i_br = event_frames(t_lm, [mer_lm, br_lm])
        assert i_mer < i_br, f"MER frame >= BR frame for {sp}"
        sl = slice(i_mer, i_br + 1)
        hand = row[HAND]

        flex_pron, flex_neutral = compute_landmark_wrist_flexion(lm, ja, hand, sl)
        ja_win = ja.iloc[sl]
        corr_row = {ID: sp, HAND: hand}
        for method, landmark_series in (("pronation_adjusted", flex_pron), ("neutral_hinge", flex_neutral)):
            for axis in WRIST_AXES:
                angle_series = ja_win[axis].to_numpy(dtype=float)
                corr_row[f"{method}__{axis}"] = safe_pearson(landmark_series, angle_series)
                for hand_bucket in ("all", hand):
                    pooled_store[(method, axis, hand_bucket, "x")].append(landmark_series)
                    pooled_store[(method, axis, hand_bucket, "y")].append(angle_series)
        corr_rows.append(corr_row)
        pitch_meta[sp] = (t_lm, int(i_mer), int(i_br), float(fp_lm), float(mer_lm), float(br_lm))

    per_pitch_corr = pd.DataFrame(corr_rows).set_index(ID, verify_integrity=True)
    axis_val = summarize_axis_validation(per_pitch_corr, pooled_store)

    primary_all = axis_val[(axis_val["method"] == "pronation_adjusted") & (axis_val["hand"] == "all")].copy()
    valid_candidates = primary_all[np.isfinite(primary_all["median_r"])]
    best_axis = None
    best_sign = 0
    passes_gate = False
    if not valid_candidates.empty:
        best_idx = valid_candidates["median_r"].abs().idxmax()
        best_axis = str(valid_candidates.loc[best_idx, "axis"])
        best_rows = axis_val[(axis_val["method"] == "pronation_adjusted") & (axis_val["axis"] == best_axis)].set_index("hand")
        r_all = float(best_rows.at["all", "median_r"])
        r_r = float(best_rows.at["R", "median_r"])
        r_l = float(best_rows.at["L", "median_r"])
        sign_r = int(best_rows.at["R", "implied_flexion_sign"])
        sign_l = int(best_rows.at["L", "implied_flexion_sign"])
        if (
            np.isfinite(r_all)
            and np.isfinite(r_r)
            and np.isfinite(r_l)
            and abs(r_all) > AXIS_R_THRESHOLD
            and abs(r_r) > AXIS_R_THRESHOLD
            and abs(r_l) > AXIS_R_THRESHOLD
            and sign_r == sign_l != 0
        ):
            best_sign = sign_r
            passes_gate = True
            axis_val.loc[
                (axis_val["method"] == "pronation_adjusted") & (axis_val["axis"] == best_axis),
                "selected",
            ] = True

    axis_val.to_csv(OUT / "axis_validation.csv", index=False)

    print(
        f"Data: {len(poi)} pitches, {poi[SESSION].nunique()} pitchers "
        f"(R={(poi[HAND] == 'R').sum()}, L={(poi[HAND] == 'L').sum()}); "
        f"palm_normal={palm_source} ({palm_note})",
        flush=True,
    )
    for method in ("pronation_adjusted", "neutral_hinge"):
        sub = axis_val[axis_val["method"] == method]
        parts = []
        for axis in WRIST_AXES:
            ax_sub = sub[sub["axis"] == axis].set_index("hand")
            parts.append(
                f"{axis}: all={fmt_r(ax_sub.at['all', 'median_r'])} "
                f"(R={fmt_r(ax_sub.at['R', 'median_r'])}, L={fmt_r(ax_sub.at['L', 'median_r'])}, "
                f"pool={fmt_r(ax_sub.at['all', 'pooled_r'])})"
            )
        print(f"AxisCheck[{method}]: " + " | ".join(parts), flush=True)

    if not passes_gate:
        print(
            f"STOP: no wrist_angle_* axis met |median_r| > {AXIS_R_THRESHOLD} consistently across R and L "
            f"(best={best_axis}). Saved {OUT / 'axis_validation.csv'}.",
            flush=True,
        )
        sys.exit(1)

    print(
        f"SelectedAxis: {best_axis}, flexion_sign={best_sign:+d} "
        f"(flexion_deg = {best_sign:+d} * {best_axis}; positive = more flexed)",
        flush=True,
    )

    # Step 2: Per-pitch metrics.
    pitch_rows = []
    for sp, row in poi.iterrows():
        t, i_mer, i_br, fp_t, mer_t, br_t = pitch_meta[sp]
        lm = landmarks[sp]
        ja = joint_angles[sp]

        flexion = best_sign * ja[best_axis].to_numpy(dtype=float)
        flex_mer = float(flexion[i_mer])
        flex_br = float(flexion[i_br])
        flex_change = flex_br - flex_mer

        has_neighbors = 0 < i_mer and i_br < len(t) - 1
        if has_neighbors:
            idx = np.arange(i_mer, i_br + 1)
            dt = t[idx + 1] - t[idx - 1]
            assert (dt > 0).all(), f"Non-positive centered dt for {sp}"
            flex_velo = (flexion[idx + 1] - flexion[idx - 1]) / dt
            assert np.isfinite(flex_velo).all(), f"Non-finite flexion velocity for {sp}"
            peak_offset = int(np.argmax(flex_velo))
            peak_flex_velo = float(flex_velo[peak_offset])
            peak_ms_from_mer = float(1000.0 * (t[idx[peak_offset]] - mer_t))
            br_wrist_x = central_velocity_at(lm["wrist_jc_x"].to_numpy(dtype=float), t, i_br)
        else:
            peak_flex_velo = np.nan
            peak_ms_from_mer = np.nan
            br_wrist_x = np.nan

        pitch_rows.append(
            {
                ID: sp,
                SESSION: row[SESSION],
                HAND: row[HAND],
                SPEED: float(row[SPEED]),
                FP: fp_t,
                MER: mer_t,
                BR: br_t,
                "mer_br_ms": float(1000.0 * (br_t - mer_t)),
                "axis_used": best_axis,
                "flexion_sign": best_sign,
                "landmark_axis_r": float(per_pitch_corr.at[sp, f"pronation_adjusted__{best_axis}"]),
                "wrist_flexion_mer_deg": flex_mer,
                "wrist_flexion_br_deg": flex_br,
                "wrist_flexion_change_deg": flex_change,
                "peak_wrist_flexion_velo_deg_s": peak_flex_velo,
                "peak_wrist_flexion_velo_ms_from_mer": peak_ms_from_mer,
                "br_wrist_x_m_s": br_wrist_x,
            }
        )

    per_pitch = pd.DataFrame(pitch_rows).set_index(ID, verify_integrity=True)
    model_cols = [SPEED, "wrist_flexion_change_deg", "peak_wrist_flexion_velo_deg_s", *CONTROLS]
    assert not np.isinf(per_pitch[model_cols]).any().any(), "Infinite values in model columns"
    per_pitch["included"] = per_pitch[model_cols].notna().all(axis=1)
    sample = per_pitch.loc[per_pitch["included"], [SESSION, *model_cols]].copy()
    counts = sample[SESSION].value_counts()
    per_pitch["within_included"] = per_pitch["included"] & per_pitch[SESSION].map(counts).ge(2)

    # Step 3: Between and within r & partial r (pitcher bootstrap 2,000, seed 0).
    def main_metric(centered):
        return {
            "r_flexion_change_speed": partial_corr(centered, "wrist_flexion_change_deg", SPEED),
            "partial_r_flexion_change_speed": partial_corr(
                centered, "wrist_flexion_change_deg", SPEED, CONTROLS
            ),
            "r_peak_flexion_velo_speed": partial_corr(centered, "peak_wrist_flexion_velo_deg_s", SPEED),
            "partial_r_peak_flexion_velo_speed": partial_corr(
                centered, "peak_wrist_flexion_velo_deg_s", SPEED, CONTROLS
            ),
        }

    between_res = bootstrap_estimates(sample, "between", main_metric).assign(section="main")
    within_res = bootstrap_estimates(sample, "within", main_metric).assign(section="main")

    # Step 4: Split-half within (sorted sessions, np.random.default_rng(50)) for stronger partial r.
    partial_terms = {
        "partial_r_flexion_change_speed": "wrist_flexion_change_deg",
        "partial_r_peak_flexion_velo_speed": "peak_wrist_flexion_velo_deg_s",
    }
    within_partial = within_res.loc[within_res["term"].isin(partial_terms)].set_index("term")
    stronger_term = str(within_partial["estimate"].abs().idxmax())
    stronger_col = partial_terms[stronger_term]
    full_within_est = float(within_partial.at[stronger_term, "estimate"])

    within_sample = sample.loc[sample[SESSION].isin(counts[counts >= 2].index)].copy()
    roster = np.sort(within_sample[SESSION].unique())
    first_half, check_half = np.array_split(np.random.default_rng(SPLIT_SEED).permutation(roster), 2)

    per_pitch["split"] = pd.Series("", index=per_pitch.index, dtype="string")
    per_pitch.loc[per_pitch["within_included"] & per_pitch[SESSION].isin(first_half), "split"] = "first"
    per_pitch.loc[per_pitch["within_included"] & per_pitch[SESSION].isin(check_half), "split"] = "check"

    def split_metric(centered):
        return {stronger_term: partial_corr(centered, stronger_col, SPEED, CONTROLS)}

    split_frames = []
    for label, half_sessions in (("within_first", first_half), ("within_check", check_half)):
        sub = within_sample.loc[within_sample[SESSION].isin(half_sessions)]
        res = bootstrap_estimates(sub, "within", split_metric)
        res["mode"] = label
        res["section"] = "split_half"
        split_frames.append(res)

    split_res = pd.concat(split_frames, ignore_index=True).set_index("mode")
    direction = float(np.sign(full_within_est))
    est_first = float(split_res.at["within_first", "estimate"])
    est_check = float(split_res.at["within_check", "estimate"])
    low_check = float(split_res.at["within_check", "low"])
    high_check = float(split_res.at["within_check", "high"])
    split_confirmed = bool(
        direction != 0.0
        and direction * est_first > 0.0
        and direction * est_check > 0.0
        and (low_check > 0.0 if direction > 0.0 else high_check < 0.0)
    )

    summary = pd.concat([between_res, within_res, split_res.reset_index()], ignore_index=True)
    summary["stronger_partial_term"] = stronger_term
    summary["split_confirmed"] = split_confirmed
    summary = summary[
        [
            "section",
            "mode",
            "term",
            "estimate",
            "low",
            "high",
            "pitches",
            "pitchers",
            "stronger_partial_term",
            "split_confirmed",
        ]
    ]

    per_pitch.reset_index().to_csv(OUT / "per_pitch.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)

    desc = sample[["wrist_flexion_change_deg", "peak_wrist_flexion_velo_deg_s", *CONTROLS]]
    print(
        f"Descriptives (n={len(sample)}/{len(counts)}): "
        f"flex_chg={desc['wrist_flexion_change_deg'].mean():.1f}+/-{desc['wrist_flexion_change_deg'].std():.1f} deg, "
        f"peak_vel={desc['peak_wrist_flexion_velo_deg_s'].mean():.0f}+/-{desc['peak_wrist_flexion_velo_deg_s'].std():.0f} deg/s, "
        f"br_vx={desc['br_wrist_x_m_s'].mean():.2f}+/-{desc['br_wrist_x_m_s'].std():.2f} m/s, "
        f"mer_br={desc['mer_br_ms'].mean():.1f}+/-{desc['mer_br_ms'].std():.1f} ms",
        flush=True,
    )
    for row in summary.itertuples(index=False):
        print(
            f"{row.section:10s} | {row.mode:12s} | {row.term:34s} | "
            f"r={row.estimate:+.4f} [{row.low:+.4f}, {row.high:+.4f}] ({row.pitches}/{row.pitchers})",
            flush=True,
        )
    print(
        f"SplitHalfSummary: stronger={stronger_term}, seed={SPLIT_SEED}, "
        f"n_sessions=({len(first_half)},{len(check_half)}), confirmed={split_confirmed}",
        flush=True,
    )
    print(f"Outputs: {OUT} (axis_validation.csv, per_pitch.csv, summary.csv)", flush=True)


if __name__ == "__main__":
    main()
