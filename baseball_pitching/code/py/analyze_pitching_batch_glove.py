"""Fixed Q2–Q4 endpoints for FP-to-thorax-peak glove shoulder power."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_jfp_force_speed_alignment import M0
from analyze_pitching_batch_q import bootstrap
from analyze_pitching_batch_s import angular_velocity
from analyze_pitching_batch_t import BR, DATA, FP, ID, SPEED, OUT as PRIOR, groups, load

PY = Path(__file__).resolve().parent
OUT = PY / "pitching_batch_glove_outputs"
POWER = "pre_Wkg"
MASS = "session_mass_kg"
Q2 = ["sep_max", "sep_fp", "avg_close"]
Q3 = ["lead_grf_mag_max_per_kg", "com_drop"]
Q4 = ["max_torso_rotational_velo", "thorax_rot_ke_gain_Jkg",
      "shoulder_transfer_Jkg", "elbow_transfer_Jkg", "peak_hand_m_s"]
AXES = "xyz"


def read(folder, name, *columns):
    return pd.read_csv(PY / folder / name, usecols=[ID, *columns], dtype={ID: str}).set_index(ID)


def rotation_gain(pitches):
    inertia = pd.read_csv(DATA / "poi/thorax_inertia_estimates.csv").set_index("session")
    points = ["thorax_prox", "thorax_dist", "thorax_ap"]
    landmarks = groups("landmarks", FP, BR, *(f"{p}_{a}" for p in points for a in AXES))
    result = {}
    for key, row in pitches.iterrows():
        g = landmarks[key]
        t = g.time.to_numpy()
        fp = g[FP].iloc[0]
        peak = fp + row.peak_ms / 1000
        assert t[1] <= fp < peak <= min(t[-2], g[BR].iloc[0])
        top, bottom, ap_point = [g[[f"{p}_{a}" for a in AXES]].to_numpy() for p in points]
        axial = top - bottom
        axial /= np.linalg.norm(axial, axis=1, keepdims=True)
        ap = ap_point - (top + bottom) / 2
        ap -= (ap * axial).sum(axis=1, keepdims=True) * axial
        ap /= np.linalg.norm(ap, axis=1, keepdims=True)
        frame = np.stack([np.cross(ap, axial), ap, axial], axis=-1) @ M0
        np.testing.assert_allclose(np.linalg.det(frame), 1, atol=1e-9)
        local = np.einsum("nji,nj->ni", frame, angular_velocity(frame))
        model = inertia.loc[row.session]
        np.testing.assert_allclose(model.body_mass_kg, row[MASS])
        diagonal = model[[f"rta_i{a}{a}_kg_m2" for a in AXES]].to_numpy(float)
        assert (diagonal > 0).all()
        energy = 0.5 * (local**2 @ diagonal) / row[MASS]
        start, end = np.interp([fp, peak], t, energy)
        result[key] = end - start
    return pd.Series(result, name=Q4[1])


def assemble():
    poi = load("poi/poi_metrics.csv", "session", SPEED, Q4[0],
               "shoulder_transfer_fp_br", "elbow_transfer_fp_br").set_index(ID)
    prior = read(PRIOR, "glove_pitches.csv", POWER, "peak_ms", "session", SPEED)
    mass = load("metadata.csv", MASS).set_index(ID)
    data = prior.join(mass, validate="one_to_one")
    np.testing.assert_array_equal(data.session, poi.loc[data.index, "session"])
    np.testing.assert_allclose(data[SPEED], poi.loc[data.index, SPEED])
    data = data.join(poi.drop(columns=["session", SPEED]), validate="one_to_one")
    data = data.join(read("external_hss_claims_outputs", "item3_per_pitch.csv", *Q2),
                     validate="one_to_one")
    data = data.join(read("lead_grf_sources_outputs", "per_pitch.csv", *Q3, MASS)
                     .rename(columns={MASS: "grf_mass"}), validate="one_to_one")
    np.testing.assert_allclose(data.grf_mass, data[MASS])
    data = data.join(read("hand_velocity_link_chain_outputs", "link_terms_at_br.csv", "hand_vx")
                     .rename(columns={"hand_vx": Q4[4]}), validate="one_to_one")
    data = data.join(rotation_gain(data), validate="one_to_one")
    for joint in ("shoulder", "elbow"):
        data[f"{joint}_transfer_Jkg"] = data[f"{joint}_transfer_fp_br"] / data[MASS]
    assert np.isfinite(data[[POWER, SPEED, *Q2, *Q3, *Q4]]).all().all()
    excluded = read(PRIOR, "glove_excluded.csv", "reason")
    assert not data.index.intersection(excluded.index).size
    assert data.index.union(excluded.index).equals(poi.index.sort_values())
    return data.drop(columns="grf_mass"), excluded


def correlations(values):
    matrix = np.corrcoef(values, rowvar=False)
    return {"power_metric_r": matrix[0, 1], "metric_speed_r": matrix[1, 2]}


def mediation(values):
    x, m, y = values.T
    x = x / x.std()
    m = m / m.std()
    a = x @ m / (x @ x)
    direct, b = np.linalg.lstsq(np.column_stack([x, m]), y, rcond=None)[0]
    return dict(a=a, b=b, indirect=a*b, direct=direct, total=x @ y / (x @ x))


def main():
    data, excluded = assemble()
    sessions = np.sort(data.session.unique())
    first, second = np.array_split(np.random.default_rng(0).permutation(sessions), 2)
    data["half"] = np.where(data.session.isin(first), "selection", "check")
    repeated = data.loc[data.groupby("session").session.transform("size") >= 2]
    selection = repeated.loc[repeated.half.eq("selection")]
    check = repeated.loc[repeated.half.eq("check")]
    stats = []
    for question, targets in enumerate([Q2, Q3, Q4], start=2):
        for target in targets:
            for sample, subset, levels in [
                ("full", data, ("between",)), ("full", repeated, ("within",)),
                ("selection", selection, ("within",)), ("check", check, ("within",)),
            ]:
                stats.append(bootstrap(subset, [POWER, target, SPEED], correlations, levels)
                             .assign(question=question, target=target, sample=sample))
    stats = pd.concat(stats, ignore_index=True)
    screen = stats.query("question == 4 and sample == 'selection' and metric == 'power_metric_r'")
    chosen = screen.loc[screen.estimate.idxmax(), "target"]
    paths = bootstrap(check, [POWER, chosen, SPEED], mediation, ("within",)).assign(target=chosen)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "per_pitch.csv")
    excluded.to_csv(OUT / "excluded.csv")
    stats.to_csv(OUT / "correlations.csv", index=False)
    paths.to_csv(OUT / "mediation_check.csv", index=False)
    print(f"{len(data)} pitches, {data.session.nunique()} sessions, {len(excluded)} exclusions")
    print(f"Selection: {len(selection)}/{selection.session.nunique()} pitches/sessions; "
          f"check: {len(check)}/{check.session.nunique()}; mediator: {chosen}")


if __name__ == "__main__":
    main()
