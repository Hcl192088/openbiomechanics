"""Pitcher-cluster bootstrap for research items G–I and trunk-base follow-up."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from analyze_lead_grf_sources import read_signal

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
ID = "session_pitch"
SPEED = "pitch_speed_mph"
MASS = "session_mass_kg"
HEIGHT = "session_height_m"
GRF = "lead_grf_x_max"


def load(path, columns):
    return pd.read_csv(path, usecols=[ID, *columns]).set_index(ID, verify_integrity=True)


def output(folder, file, columns):
    return load(HERE / f"{folder}_outputs" / f"{file}.csv", columns)


def fit(x, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0][1:]


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def summarize(df, columns, statistic, label, levels=("between", "within")):
    assert np.isfinite(df[columns].to_numpy()).all(), (label, df[columns].isna().sum())
    rows = []
    for level in levels:
        groups = df.groupby("session")[columns]
        if level == "between":
            blocks = groups.mean().to_numpy()[:, None, :]
        else:
            centered = df[columns] - groups.transform("mean")
            # Time-invariant height enters only through a within-pitcher interaction.
            for column in df.attrs.get("constant_columns", []):
                if column in columns:
                    centered[column] = df[column]
            blocks = [g.to_numpy() for _, g in centered.groupby(df.session)]
        rng = np.random.default_rng(0)
        size = len(blocks)
        draws = rng.integers(size, size=(2000, size))
        point = statistic(np.concatenate(blocks), level)
        samples = [list(statistic(np.concatenate([blocks[i] for i in draw]), level).values())
                   for draw in draws]
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        for index, (term, estimate) in enumerate(point.items()):
            rows.append(dict(model=label, level=level, term=term, estimate=estimate,
                             low=low[index], high=high[index], pitchers=size, pitches=len(df)))
    return rows


def mediation(df, exposure, mediators, label, scale=None):
    def statistic(values, level):
        x, y, mass = values[:, :3].T
        x = x / (x.std() if scale is None else scale)
        m = values[:, 3:]
        d = x[:, None]
        if level == "between":
            d = np.column_stack([d, mass])
        a = fit(d, m)[0]
        coef = fit(np.column_stack([d, m]), y)
        b = coef[-len(mediators):]
        total = fit(d, y)[0]
        indirect = a * b
        np.testing.assert_allclose(total, coef[0] + indirect.sum(), atol=1e-8)
        result = {"total": total, "direct": coef[0], "indirect_sum": indirect.sum()}
        for name, ai, bi, effect in zip(mediators, a, b, indirect):
            result.update({f"a:{name}": ai, f"b:{name}": bi, f"ab:{name}": effect})
        return result
    return summarize(df, [exposure, SPEED, MASS, *mediators], statistic, label)


def windows():
    events = ["pkh_time", "fp_poi_time", "BR_time"]
    velocity = read_signal("joint_velos", ["torso_velo_z", "pelvis_velo_z", *events])
    rows = []
    for pitch, signal in velocity.groupby(ID):
        pkh, fp, br = signal[events].iloc[0]
        phase = signal.sort_values("time").loc[lambda d: d.time.between(pkh, br)]
        torso = phase.loc[phase.torso_velo_z.idxmax()]
        pelvis = phase.loc[phase.pelvis_velo_z.idxmax()]
        rows.append({ID: pitch, "torso_peak": torso.torso_velo_z,
                     "torso_ms": 1000 * (torso.time - fp),
                     "peak_gap_ms": 1000 * (torso.time - pelvis.time)})
    return pd.DataFrame(rows).set_index(ID)


def part_g(poi):
    early = output("early_pelvis_rotation_separation", "per_pitch", ["w_m20f"])
    lumbar = output("external_hss_claims", "item6_per_pitch", ["neg_J", "net_J"])
    assert lumbar.net_J.corr(poi.pelvis_lumbar_transfer_fp_br) < -.9
    lumbar["lumbar_to_thorax_J"] = -lumbar.neg_J
    hand_cols = ["COM", "COM->pelvis", "pelvis->lower_trunk", "lower->upper_trunk",
                 "upper_trunk->shoulder", "upper_arm", "forearm", "hand"]
    hand = output("hand_velocity_link_chain", "link_terms_at_br", ["hand_vx", *hand_cols])
    fore_cols = ["trunk", "shoulder_spin", "shoulder_swing", "elbow"]
    fore = output("forearm_swing_joint_decomposition", "terms_at_peak", fore_cols)
    np.testing.assert_allclose(hand[hand_cols].sum(axis=1), hand.hand_vx)
    np.testing.assert_allclose(fore[fore_cols].sum(axis=1), hand.forearm.reindex(fore.index))
    df = poi.join([early, lumbar, hand, fore, windows()])
    assert df.torso_peak.corr(df.max_torso_rotational_velo) > .95
    separation = "max_rotation_hip_shoulder_separation"
    def separation_stat(values, level):
        x, maximum, fp = values.T
        return {"r_early_max": corr(x, maximum), "r_early_fp": corr(x, fp),
                "r_max_fp": corr(maximum, fp)}
    rows = summarize(df, ["w_m20f", separation, "rotation_hip_shoulder_separation_fp"],
                     separation_stat, "separation")
    for name in [separation, "torso_peak", "torso_ms", "peak_gap_ms",
                 "hand_vx", *hand_cols, *fore_cols]:
        rows += mediation(df, "w_m20f", [name], name, scale=100)
    energy = df.loc[df.lumbar_to_thorax_J.notna()]
    rows += mediation(energy, "w_m20f", ["lumbar_to_thorax_J"], "lumbar", scale=100)
    # Keep total hand speed separate from its algebraically dependent components.
    rows += mediation(energy, "w_m20f", ["torso_peak", "peak_gap_ms", "lumbar_to_thorax_J",
                                    "hand_vx"], "parallel", scale=100)
    lever_cols = [f"lead_lever_c0_{window}_{sign}"
                  for window in ["fp_peak", "peak_br"] for sign in ["pos", "neg"]]
    lever = output("pelvis_rotation_force_lever", "per_pitch", lever_cols)
    lever_net = lever.sum(axis=1, min_count=len(lever_cols)).rename("lead_lever_net_J")
    df = df.join(lever_net)
    lever_sample = df.loc[df.lead_lever_net_J.notna()]
    rows += mediation(lever_sample, "w_m20f", ["lead_lever_net_J"], "lead_lever", scale=100)
    return df, rows


def part_h(poi):
    force = read_signal("force_plate", ["lead_force_x", "fp_poi_time", "BR_time"])
    phase = force.loc[force.time.between(force.fp_poi_time, force.BR_time)]
    raw_peak = phase.groupby(ID).lead_force_x.max().rename("native_braking_peak_N")
    full_peak = force.groupby(ID).lead_force_x.max()
    com = output("lead_grf_sources", "per_pitch", ["com_drop", "nearest_force_time_ms"])
    assert set(raw_peak.index) == set(com.index)
    tilt = output("pelvis_tilt_drivers", "per_pitch", ["jfp_pelvis_tilt", "vx_pelvis_tilt"])
    hand = output("hand_velocity_link_chain", "link_terms_at_br", ["hand_vx"])
    df = poi.join(raw_peak, how="inner").join([com, tilt, hand])
    np.testing.assert_allclose(df[GRF], full_peak.reindex(df.index), atol=.001, rtol=0)
    assert df.nearest_force_time_ms.max() < .001
    rows = []
    for exposure in [GRF, "native_braking_peak_N"]:
        for lean in ["jfp_pelvis_tilt", "vx_pelvis_tilt"]:
            mediators = [lean, "com_drop", "max_torso_rotational_velo", "hand_vx"]
            rows += mediation(df, exposure, mediators, f"{exposure}/{lean}")
    return df, rows


def part_i(poi):
    sep = output("external_hss_claims", "item3_per_pitch", ["sep_max", "avg_close", "peak_close"])
    df = poi.join(sep)
    np.testing.assert_allclose(df.sep_max, df.max_rotation_hip_shoulder_separation, atol=.001)
    df["height_in_centered"] = df[HEIGHT] / .0254 - 73
    df.attrs["constant_columns"] = ["height_in_centered"]
    assert (df.groupby("session")[HEIGHT].nunique() == 1).all()
    height = df[HEIGHT]
    groups = {"<72": height < 1.8288, "72–74": height.between(1.8288, 1.8796),
              ">74": height > 1.8796}
    rows = []
    for group, mask in groups.items():
        for metric in ["sep_max", "avg_close", "peak_close"]:
            def correlation(values, level):
                r = corr(*values.T)
                return {"r": r, "r_squared": r**2}
            rows += summarize(df.loc[mask], [metric, SPEED], correlation, f"{group}/{metric}")
    for metric, scale in [("sep_max", 10), ("avg_close", 100), ("peak_close", 100)]:
        def interaction(values, level):
            x, height_in, y, mass, age = values.T
            x = x / scale
            base = np.column_stack([x, x * height_in])
            if level == "between":
                base = np.column_stack([base, height_in, mass, age])
            slope, interaction_coef = fit(base, y)[:2]
            return {"slope_at_73in": slope, "height_interaction_per_in": interaction_coef}
        rows += summarize(df, [metric, "height_in_centered", SPEED, MASS, "age_yrs"],
                          interaction, metric)
    return df, rows


def part_j(poi):
    column = "trunk_base_vx_loss_fp_br"
    trunk = output("trunk_base_ahead_of_com", "per_pitch", [column])
    df = poi.join(trunk)
    df = df.loc[df[GRF].notna()].copy()
    def statistic(values, level):
        x, torso, grf, mass, y = values.T
        base = np.column_stack([torso, grf, mass] if level == "between" else [torso, grf])
        reduced = y - fit(base, y) @ base.T
        exposure = x - fit(base, x) @ base.T
        return {"partial_r": corr(exposure, reduced),
                "mph_per_m_s": fit(np.column_stack([x, base]), y)[0]}
    rows = summarize(df, [column, "max_torso_rotational_velo", GRF, MASS, SPEED],
                     statistic, "controlled")
    return df, rows


def main():
    cols = ["session", SPEED, GRF,
            "max_torso_rotational_velo", "max_rotation_hip_shoulder_separation",
            "rotation_hip_shoulder_separation_fp", "pelvis_lumbar_transfer_fp_br"]
    poi = load(DATA / "poi/poi_metrics.csv", cols)
    meta = load(DATA / "metadata.csv", [MASS, HEIGHT, "age_yrs"])
    poi = poi.join(meta)
    functions = {"g": part_g, "h": part_h, "i": part_i, "j": part_j}
    for part in sys.argv[1:]:
        frame, rows = functions[part](poi)
        folder = HERE / f"pitching_batch_{part}_outputs"
        folder.mkdir(exist_ok=True)
        frame.to_csv(folder / "per_pitch.csv")
        pd.DataFrame(rows).to_csv(folder / "estimates.csv", index=False)
        print(f"{part.upper()}: {len(frame)} pitches, {frame.session.nunique()} pitchers, {len(rows)} estimates")


if __name__ == "__main__":
    main()
