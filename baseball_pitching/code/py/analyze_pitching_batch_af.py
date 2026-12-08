"""AF: five fixed-definition analyses from the OBP gap map."""
import numpy as np
import pandas as pd

from analyze_pitching_batch_ae import GRF, HEIGHT, MASS, TORSO, estimates, partial
from analyze_pitching_batch_t import (
    BR, FP, ID, MIR, OUT as T_OUT, PY, SHOULDER, SPEED, groups, load, positive, window,
)
from analyze_forearm_swing_joint_decomposition import unit

OUT = PY / "pitching_batch_af_outputs"
PKH = "pkh_time"
GRF_KG = "grf_Nkg"
LEVEL = "playing_level"
LEVELS = ("high_school", "independent", "milb")


def xyz(stem):
    return [f"{stem}_{axis}" for axis in "xyz"]


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def emit(frame, name):
    save(frame, f"{name}_summary")
    print(name, frame.round(4).to_string(index=False), flush=True)


def relations(name, frame, source, target):
    complete = frame[[source, target]].notna().all(axis=1)
    frame = frame.assign(included=complete)
    save(frame.reset_index(), f"{name}_pitches")
    sample = frame.loc[complete, ["session", source, target]]

    def measure(centered):
        return {"pearson_r": partial(centered, source, target)}

    emit(pd.concat([estimates(sample, mode, measure) for mode in ("between", "within")]), name)


def markers(poi):
    wrist = xyz("glove_wrist_jc")
    shoulder = xyz("shoulder_jc")
    glove = xyz("glove_shoulder_jc")
    thorax = xyz("thorax_dist")
    data = groups("landmarks", PKH, FP, BR, "centerofmass_x", *wrist, *shoulder, *glove, *thorax)
    assert set(data) == set(poi.index)
    rows = []
    for key, g in data.items():
        t = g.time.to_numpy()
        events = g[[PKH, FP, BR]].iloc[0].to_numpy()
        pkh, fp, br = np.abs(t[:, None] - events).argmin(axis=0)
        assert np.max(np.abs(t[[pkh, fp, br]] - events)) < .00015
        assert pkh < fp < br
        com = g.centerofmass_x.to_numpy()
        v = np.nan
        if pkh > 0:
            v = (com[pkh + 1] - com[pkh - 1]) / (t[pkh + 1] - t[pkh - 1])
            assert np.isfinite(v)
        endpoints = g.iloc[[fp, br]]
        s, gs = endpoints[shoulder].to_numpy(), endpoints[glove].to_numpy()
        across = unit(s - gs)
        medial = ((endpoints[wrist].to_numpy() - endpoints[thorax].to_numpy()) * across).sum(axis=1)
        rows.append({ID: key, "pkh_com_m_s": v, "br_shoulder_x_m": s[1, 0],
                     "glove_medial_m": medial[1] - medial[0]})
    frame = pd.DataFrame(rows).set_index(ID, verify_integrity=True)
    assert np.isfinite(frame[["br_shoulder_x_m", "glove_medial_m"]]).all().all()
    reference = pd.read_csv(T_OUT / "release_pitches.csv", usecols=[ID, "shoulder_x_m"]).set_index(ID)
    np.testing.assert_allclose(frame.br_shoulder_x_m, reference.reindex(frame.index).shoulder_x_m,
                               rtol=0, atol=1e-10)
    return frame


def braking(poi, marker):
    force = groups("force_plate", FP, BR, "lead_force_x")
    assert set(force) <= set(poi.index)
    rows = []
    for key, g in force.items():
        fp, br = g[[FP, BR]].iloc[0]
        assert abs(fp - poi.at[key, FP]) < .00015
        t, p = window(g, fp, br, ["lead_force_x"])
        rows.append({ID: key, "braking_Ns_kg": positive(t, p[:, 0]) / poi.at[key, MASS]})
    data = poi[["session"]].join(marker[["pkh_com_m_s"]]).join(pd.DataFrame(rows).set_index(ID))
    data["exclusion_reason"] = np.where(data.braking_Ns_kg.isna(), "no_force_plate", "")
    data.loc[data.pkh_com_m_s.isna(), "exclusion_reason"] = "no_pre_PKH_sample"
    relations("q66_braking", data, "pkh_com_m_s", "braking_Ns_kg")


def shoulder_validation(poi):
    moment, velocity = xyz("shoulder_upper_arm_moment"), xyz("shoulder_velo")
    energy = groups("energy_flow", BR, MIR, SHOULDER)
    torque = groups("forces_moments", *moment)
    rates = groups("joint_velos", *velocity)
    assert set(energy) == set(torque) == set(rates) == set(poi.index)
    rows, frames = [], []
    for key, official in energy.items():
        row = {ID: key, "session": poi.at[key, "session"], "hand": poi.at[key, "p_throws"]}
        br, mir = official[[BR, MIR]].iloc[0]
        assert br < mir
        aligned = official.merge(torque[key][["time", *moment]], on="time", validate="one_to_one")
        aligned = aligned.merge(rates[key][["time", *velocity]], on="time", validate="one_to_one")
        assert len(aligned) == len(official) == len(torque[key]) == len(rates[key])
        raw_t = aligned.time.to_numpy()
        raw = aligned[[SHOULDER, *moment, *velocity]].to_numpy()
        # Include both support samples for interpolated endpoints.
        lo = max(0, np.searchsorted(raw_t, br, side="right") - 1)
        hi = min(len(raw_t), np.searchsorted(raw_t, mir, side="left") + 1)
        if not np.isfinite(raw[lo:hi]).all():
            rows.append(dict(row, exclusion_reason="missing_BR_MIR_signal"))
            continue
        sign = {"L": np.array([-1., 1., -1.]), "R": np.ones(3)}[row["hand"]]
        combined = aligned.assign(**dict(zip("xyz",
            (raw[:, 1:4] * np.radians(raw[:, 4:] * sign)).T)))
        t, power = window(combined, br, mir, [SHOULDER, *"xyz"])
        measured, candidate = power[:, 0], power[:, 1:].sum(axis=1)
        mass = poi.at[key, MASS]
        rows.append(dict(row, exclusion_reason="", frames=len(t),
                         official_Jkg=positive(t, -measured)/mass,
                         candidate_Jkg=positive(t, -candidate)/mass))
        frames.append(pd.DataFrame({"hand": row["hand"], "official": measured, "candidate": candidate}))

    pitches = pd.DataFrame(rows)
    ref = pd.read_csv(T_OUT / "decel_pitches.csv", usecols=[ID, "shoulder_abs_Jkg"]).set_index(ID)
    valid = pitches.dropna(subset=["official_Jkg"]).set_index(ID)
    precalculated = ref.reindex(valid.index).shoulder_abs_Jkg.dropna()
    np.testing.assert_allclose(valid.loc[precalculated.index, "official_Jkg"], precalculated,
                               rtol=0, atol=1e-10)
    save(pitches, "q67_shoulder_pitches")
    validation = []
    for hand, signal in pd.concat(frames).groupby("hand"):
        y, x = signal.official.to_numpy(), signal.candidate.to_numpy()
        r = np.corrcoef(x, y)[0, 1]
        nrmse = np.sqrt(np.mean((x-y)**2) / np.mean(y**2))
        validation.append(dict(hand=hand, frames=len(y), pitches=(valid.hand == hand).sum(),
                               frame_r=r, nrmse=nrmse, passed=r >= .95 and nrmse <= .10))
    emit(pd.DataFrame(validation), "q67_shoulder")

    def metric(frame):
        return {"candidate_vs_official_absorption_r": partial(frame, "candidate_Jkg", "official_Jkg")}

    emit(pd.concat([estimates(valid[["session", "candidate_Jkg", "official_Jkg"]], mode, metric)
                    for mode in ("between", "within")]), "q67_shoulder_absorption")


def levels(poi):
    covariates = [HEIGHT, MASS, SPEED]
    assert poi.groupby("session")[[LEVEL, HEIGHT, MASS]].nunique().eq(1).all().all()
    data = poi[["session", LEVEL, *covariates, GRF]].copy()
    data[GRF_KG] = data[GRF] / data[MASS]
    assert data[[*covariates, LEVEL]].notna().all().all()
    data["grf_available"] = data[GRF_KG].notna()
    means = data.groupby("session")[[*covariates, GRF_KG]].mean().join(
        data.groupby("session")[LEVEL].first()).dropna(subset=[GRF_KG])
    results = []
    for level in LEVELS:
        pair = means.loc[means[LEVEL].isin(["college", level])]
        by_level = pair.groupby(LEVEL)[covariates]
        lo, hi = by_level.min().max(), by_level.max().min()
        inside = (pair[covariates].ge(lo) & pair[covariates].le(hi)).all(axis=1)
        after = pair.loc[inside]
        data[f"overlap_{level}"] = data.session.isin(after.index)
        a = after.loc[after[LEVEL] == level, GRF_KG].to_numpy()
        b = after.loc[after[LEVEL] == "college", GRF_KG].to_numpy()
        row = dict(comparison=f"{level} minus college", level_before=(pair[LEVEL] == level).sum(),
                   college_before=(pair[LEVEL] == "college").sum(), level_n=len(a), college_n=len(b),
                   **{f"{c}_{side}": bounds[c] for side, bounds in (("lo", lo), ("hi", hi))
                      for c in covariates})
        if len(a) >= 2 and len(b) >= 2:
            rng = np.random.default_rng(0)
            draws = (rng.choice(a, size=(2000, len(a))).mean(axis=1)
                     - rng.choice(b, size=(2000, len(b))).mean(axis=1))
            low, high = np.quantile(draws, [.025, .975])
            row.update(estimate_Nkg=a.mean()-b.mean(), low=low, high=high, status="estimated")
        else:
            row.update(status="insufficient_overlap")
        results.append(row)
    save(data.join(means[covariates].add_prefix("pitcher_mean_"), on="session").reset_index(),
         "q70_levels_pitches")
    summary = pd.DataFrame(results)
    save(summary, "q70_levels_summary")
    print("q70", summary.drop(columns=[c for c in summary if c.endswith(("_lo", "_hi"))])
          .round(3).to_string(index=False), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    poi = load("poi/poi_metrics.csv", "session", "p_throws", FP, SPEED, TORSO, GRF).set_index(
        ID, verify_integrity=True)
    metadata = load("metadata.csv", LEVEL, MASS, HEIGHT).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100 and set(poi.index) == set(metadata.index)
    poi = poi.join(metadata)
    assert poi[MASS].gt(0).all()
    marker = markers(poi)
    braking(poi, marker)
    shoulder_validation(poi)
    relations("q68_glove", poi[["session", TORSO]].join(marker), "glove_medial_m", TORSO)
    release = poi[["session"]].join(marker[["pkh_com_m_s", "br_shoulder_x_m"]])
    release["exclusion_reason"] = np.where(release.pkh_com_m_s.isna(), "no_pre_PKH_sample", "")
    relations("q69_release", release, "pkh_com_m_s", "br_shoulder_x_m")
    levels(poi)


if __name__ == "__main__":
    main()
