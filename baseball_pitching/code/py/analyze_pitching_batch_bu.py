"""BU: screen fixed candidates against BT's between-session OOF speed residuals."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

from analyze_pitching_batch_bt import C_NOABS, DATA, ID, OUT as BT_OUT, PY, SPEED, build, loo, r2

OUT = PY / "pitching_batch_bu_outputs"
KINEMATICS = [
    "max_shoulder_external_rotation", "elbow_flexion_fp", "elbow_flexion_mer",
    "max_elbow_extension_velo", "max_shoulder_internal_rotational_velo",
]
TRANSFERS = ["shoulder_transfer_fp_br", "elbow_transfer_fp_br"]
CANDIDATES = [
    *(f"{name}_Jkg" for name in TRANSFERS), *KINEMATICS,
    "shoulder_abduction_br_deg", "fp_br_ms", "torso_minus_pelvis_peak_ms", "age_yrs",
]


def signal(filename, columns):
    return pd.read_csv(DATA / "full_sig" / filename, usecols=[ID, "time", *columns],
                       dtype={ID: str}).sort_values([ID, "time"])


def pitch_candidates(bt):
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", dtype={ID: str},
                      usecols=[ID, "session", "fp_poi_time", *TRANSFERS, *KINEMATICS]).set_index(ID)
    meta = pd.read_csv(DATA / "metadata.csv", dtype={ID: str},
                       usecols=[ID, "session", "age_yrs"]).set_index(ID).reindex(poi.index)
    assert poi.session.equals(meta.session)
    assert meta.groupby("session").age_yrs.nunique().eq(1).all()
    poi["age_yrs"] = meta.age_yrs
    for name in TRANSFERS:
        poi[f"{name}_Jkg"] = poi[name] / bt.mass_kg
    angles = signal("joint_angles.csv", ["BR_time", "shoulder_angle_y"])
    velocities = signal("joint_velos.csv", [
        "pkh_time", "fp_poi_time", "BR_time", "pelvis_velo_z", "torso_velo_z",
    ])
    events = velocities.groupby(ID)[["pkh_time", "fp_poi_time", "BR_time"]].first()
    assert set(events.index) == set(poi.index) == set(angles[ID])
    assert np.allclose(events.fp_poi_time.reindex(poi.index), poi.fp_poi_time, rtol=0, atol=1e-9)
    assert np.allclose(angles.groupby(ID).BR_time.first().reindex(events.index),
                       events.BR_time, rtol=0, atol=1e-9)
    assert (events.BR_time > events.fp_poi_time).all()
    poi["fp_br_ms"] = 1000 * (events.BR_time - events.fp_poi_time)
    shoulder = {}
    for pitch, g in angles.groupby(ID):
        t = g.time.to_numpy()
        br = events.at[pitch, "BR_time"]
        assert t[0] <= br <= t[-1] and np.all(np.diff(t) > 0)
        shoulder[pitch] = np.interp(br, t, g.shoulder_angle_y)
    poi["shoulder_abduction_br_deg"] = pd.Series(shoulder)
    window = velocities.loc[velocities.time.between(velocities.pkh_time, velocities.BR_time)]
    by_pitch = window.groupby(ID)
    peak_times = {}
    for part in ["pelvis", "torso"]:
        col = f"{part}_velo_z"
        peak = window.loc[by_pitch[col].idxmax()].set_index(ID)
        peak_times[part] = peak.time
        expected = bt[f"{part}_peak_velo"]
        print(f"{part} peak magnitude vs POI r = {peak[col].reindex(expected.index).corr(expected):.4f}")
    poi["torso_minus_pelvis_peak_ms"] = 1000 * (peak_times["torso"] - peak_times["pelvis"])
    return poi


def bootstrap_indices(n):
    return np.random.default_rng(0).integers(n, size=(2000, n))


def screen(pitchers, candidates):
    rows = []
    for name in candidates:
        x, y = pitchers[[name, "residual_mph"]].dropna().to_numpy().T
        draws = bootstrap_indices(len(x))
        xb, yb = x[draws], y[draws]
        xc = xb - xb.mean(axis=1, keepdims=True)
        yc = yb - yb.mean(axis=1, keepdims=True)
        rs = (xc * yc).sum(axis=1) / np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
        assert np.isfinite(rs).all()
        r, p = pearsonr(x, y)
        lo, hi = np.quantile(rs, [.025, .975])
        rows.append(dict(candidate=name, n=len(x), r=r, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows).set_index("candidate")


def main():
    bt, means = build()
    x, y = means[C_NOABS].to_numpy(), means[SPEED].to_numpy()
    pred, base = loo(x, y)
    baseline = r2(y, pred, base, np.arange(len(y)))
    prior = pd.read_csv(BT_OUT / "pitcher_predictions.csv").set_index("session")
    assert prior.index.equals(means.index)
    np.testing.assert_allclose(pred, prior["pred_C minus absorption"], rtol=0, atol=1e-9)
    assert round(baseline, 3) == .404

    pitches = pitch_candidates(bt)
    pitchers = means[[SPEED]].join(pitches.groupby("session")[CANDIDATES].mean())
    pitchers["pred_model_c_mph"] = pred
    pitchers["residual_mph"] = y - pred
    full = screen(pitchers, CANDIDATES)
    full["q_bh"] = multipletests(full.p, method="fdr_bh")[1]
    full["n_pitches"] = pitches[CANDIDATES].count()
    full = full.sort_values("r", key=abs, ascending=False, kind="stable")

    order = np.random.default_rng(1).permutation(len(pitchers))
    split = len(order) // 2
    pitchers["half"] = 2
    pitchers.iloc[order[:split], pitchers.columns.get_loc("half")] = 1
    first = screen(pitchers.loc[pitchers.half.eq(1)], CANDIDATES)
    first = first.sort_values("r", key=abs, ascending=False, kind="stable").head(3)
    second = screen(pitchers.loc[pitchers.half.eq(2)], list(first.index))
    halves = first.add_suffix("_half1").join(second.add_suffix("_half2"))
    halves["confirmed"] = ((halves.r_half1 * halves.r_half2 > 0)
                           & (halves.lo_half2 * halves.hi_half2 > 0))
    confirmed = halves.index[halves.confirmed].tolist()
    rows = []
    sets = [[name] for name in confirmed]
    if len(confirmed) > 1:
        sets.append(confirmed)
    for names in sets:
        matched = means.join(pitchers[names]).dropna(subset=names)
        target = matched[SPEED].to_numpy()
        old, ref = loo(matched[C_NOABS].to_numpy(), target)
        new, _ = loo(matched[C_NOABS + names].to_numpy(), target)
        idx = np.arange(len(matched))
        old_r2, new_r2 = r2(target, old, ref, idx), r2(target, new, ref, idx)
        boot = [r2(target, new, ref, d) - r2(target, old, ref, d)
                for d in bootstrap_indices(len(matched))]
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append([" + ".join(names), len(matched), old_r2, new_r2, new_r2 - old_r2, lo, hi])

    OUT.mkdir(exist_ok=True)
    full.to_csv(OUT / "candidate_screen.csv")
    halves.to_csv(OUT / "split_half_top3.csv")
    pitchers.to_csv(OUT / "pitcher_residuals_candidates.csv")
    cv = pd.DataFrame(rows, columns=["added", "n", "baseline_cv_r2", "added_cv_r2", "increment", "lo", "hi"])
    cv.to_csv(OUT / "cv_increment.csv", index=False)
    print(f"baseline {baseline:.6f}; residual RMSE {np.sqrt(np.mean((y - pred)**2)):.3f} mph")
    print(full[["n", "n_pitches", "r", "lo", "hi", "q_bh"]].round(4).to_string())
    print(halves[["r_half1", "r_half2", "lo_half2", "hi_half2", "confirmed"]].round(4).to_string())
    print(cv.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
