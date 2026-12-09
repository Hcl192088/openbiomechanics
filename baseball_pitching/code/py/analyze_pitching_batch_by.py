"""BY: lead horizontal braking, lumbar segment work and thorax kinetic energy."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_lead_grf_sources import ID, MASS, ROOT, read_signal
from analyze_pitching_batch_def import phase_signal

OUT = Path(__file__).with_name("pitching_batch_by_outputs")
FP, MER, BR = "fp_poi_time", "MER_time", "BR_time"
AXES = "xyz"
OMEGA = [f"torso_velo_{axis}" for axis in AXES]
INERTIA = [f"rta_i{axis}{axis}_kg_m2" for axis in AXES]
POWER = ["thorax_prox_seg_pwr", "pelvis_thorax_seg_pwr"]
BRAKES = ["brake_impulse_kg", "brake_peak_kg"]
PEAK, SPEED = "max_torso_rotational_velo", "pitch_speed_mph"
PARTS = ["ke_x_j", "ke_y_j", "ke_z_j", "ke_translation_j"]
OUTCOMES = ["lumbar_thorax_j", "lumbar_pelvis_j", "pelvis_slowing", PEAK, *PARTS, "ke_total_j"]


def slope(t, position):
    t = t - t.mean()
    return t @ position / (t @ t)


def pitches():
    data = ROOT / "data"
    poi = pd.read_csv(data / "poi/poi_metrics.csv", usecols=[ID, "session", PEAK, SPEED, "lead_grf_x_max"])
    mass = pd.read_csv(data / "metadata.csv", usecols=[ID, MASS])
    props = pd.read_csv(data / "poi/thorax_inertia_estimates.csv",
                        usecols=["session", "body_mass_kg", "rta_mass_kg", *INERTIA])
    ref = poi.merge(mass, validate="one_to_one").merge(props, validate="many_to_one").set_index(ID)
    np.testing.assert_allclose(ref[MASS], ref.body_mass_kg)
    points = [[f"thorax_{end}_{axis}" for axis in AXES] for end in ("prox", "dist")]
    markers = read_signal("landmarks", [*sum(points, []), "lead_hip_x", "rear_hip_x"])
    vel = read_signal("joint_velos", [FP, MER, BR, *OMEGA])
    energy = read_signal("energy_flow", POWER)
    signal = vel.merge(markers, on=[ID, "time"], validate="one_to_one")
    signal = signal.merge(energy, on=[ID, "time"], validate="one_to_one")
    assert len(signal) == len(vel) == len(energy) == len(markers)
    force = dict(tuple(read_signal("force_plate", [FP, "lead_force_x"]).groupby(ID)))
    rows = []
    for key, g in signal.groupby(ID):
        g = g.sort_values("time")
        meta = ref.loc[key]
        t = g.time.to_numpy()
        events = g[[FP, MER, BR]].iloc[0].to_numpy()
        fp, mer, br = [np.abs(t - event).argmin() for event in events]
        np.testing.assert_allclose(t[[fp, mer, br]], events, atol=.00015, rtol=0)
        assert np.all(np.diff(t) > 0)
        peak = fp + g[OMEGA[-1]].to_numpy()[fp:br+1].argmax()
        assert peak > fp, key
        cut = (fp + mer) // 2
        lo = (fp + cut) // 2
        pre, post = slice(fp-3, fp), slice(lo-3, lo)
        assert fp >= 3 and post.start >= fp, key
        pelvis = (g.lead_hip_x.to_numpy() + g.rear_hip_x.to_numpy()) / 2
        midpoint = (g[points[0]].to_numpy() + g[points[1]].to_numpy()) / 2
        com_velocity = np.gradient(midpoint, t, axis=0, edge_order=2)
        endpoints = [fp, peak]
        rot_ke = .5 * meta[INERTIA].to_numpy(float) * np.deg2rad(g[OMEGA].to_numpy()[endpoints])**2
        translation_ke = .5 * meta.rta_mass_kg * (com_velocity[endpoints]**2).sum(axis=1)
        delta = np.diff(np.column_stack((rot_ke, translation_ke)), axis=0)[0]
        row = {ID: key, "fp_s": t[fp], "peak_s": t[peak], "window_ms": 1000*(t[peak]-t[fp]),
               "window_peak_deg_s": g[OMEGA[-1]].iloc[peak],
               "pelvis_post_end_s": t[lo-1],
               "pelvis_slowing": slope(t[pre], pelvis[pre]) - slope(t[post], pelvis[post]),
               **dict(zip(PARTS, delta)), "ke_total_j": delta.sum()}
        win = slice(fp, peak+1)
        work = np.trapezoid(g[POWER].to_numpy()[win], t[win], axis=0)
        row.update(zip(("lumbar_thorax_j", "lumbar_pelvis_j"), work))
        if key in force:
            f = force[key].sort_values("time")
            np.testing.assert_allclose(f[FP], events[0], atol=1e-10, rtol=0)
            ft, fx = f.time.to_numpy(), f.lead_force_x.to_numpy()
            ts, fs = phase_signal(ft, fx, t[fp], t[peak])
            # DEF uses the signed x force for impulse and marker-clock force for the peak.
            row[BRAKES[0]] = np.trapezoid(fs, ts) / meta[MASS]
            row[BRAKES[1]] = np.interp(t[win], ft, fx).max() / meta[MASS]
        rows.append(row)
    result = ref.join(pd.DataFrame(rows).set_index(ID), how="outer")
    assert len(result) == 411 and result.session.nunique() == 100
    assert result[BRAKES].notna().sum().eq(403).all()
    assert np.isfinite(result[[PEAK, SPEED, *PARTS, "pelvis_slowing"]]).all().all()
    np.testing.assert_allclose(result.ke_total_j, result[PARTS].sum(axis=1))
    return result


def corr(values):
    return np.corrcoef(values.T)[0, 1]


def serial(values):
    x, w, r, y = values.T
    def fit(outcome, *predictors):
        design = np.column_stack((np.ones(len(values)), *predictors))
        return np.linalg.lstsq(design, outcome, rcond=None)[0][-1]
    a, d, b = fit(w, x), fit(r, x, w), fit(y, x, w, r)
    return np.array([a, d, b, a*d*b])


def estimate(data, columns, level, stat):
    complete = data[["session", *columns]].dropna()
    blocks = [g[columns].to_numpy() for _, g in complete.groupby("session")]
    if level == "between":
        blocks = [v.mean(axis=0, keepdims=True) for v in blocks]
    else:
        blocks = [v - v.mean(axis=0) for v in blocks]
    n = len(blocks)
    samples = np.random.default_rng(0).integers(n, size=(2000, n))
    point = stat(np.concatenate(blocks))
    low, high = np.percentile(
        [stat(np.concatenate([blocks[i] for i in draw])) for draw in samples], [2.5, 97.5], axis=0)
    return point, low, high, len(complete), n


def main():
    data = pitches()
    assert data.window_peak_deg_s.corr(data[PEAK]) > .99
    kinetic = data.dropna(subset=[*BRAKES, "lumbar_thorax_j", "lumbar_pelvis_j"])
    summaries, paths = [], []
    pairs = [(x, y) for x in BRAKES for y in OUTCOMES]
    pairs += [("pelvis_slowing", y) for y in ("lumbar_thorax_j", "lumbar_pelvis_j", "ke_z_j", PEAK)]
    pairs += [("lumbar_thorax_j", PEAK), (PEAK, SPEED)]
    for level in ("between", "within"):
        for x, y in pairs:
            r, low, high, n, groups = estimate(kinetic, [x, y], level, corr)
            summaries.append(dict(level=level, x=x, y=y, r=r, low=low, high=high, pitches=n, pitchers=groups))
    correlations = pd.DataFrame(summaries)
    for x in BRAKES:
        spec = [x, "lumbar_thorax_j", PEAK, SPEED]
        arms = correlations.query("level == 'within'").set_index(["x", "y"])
        eligible = [(x, m) for m in ("lumbar_thorax_j", "ke_z_j", PEAK)]
        passes = all(row.low * row.high > 0 for row in (arms.loc[k] for k in eligible))
        targets = [("between", kinetic)]
        if passes:
            pitchers = np.random.default_rng(6).permutation(sorted(kinetic.session.unique()))
            targets.extend((f"within_half_{i}", kinetic[kinetic.session.isin(half)])
                           for i, half in enumerate(np.array_split(pitchers, 2), 1))
        else:
            paths.append(dict(brake=x, level="within", term="skipped_item_1_ci_crosses_zero"))
        for level, subset in targets:
            value, low, high, n, groups = estimate(subset, spec, level, serial)
            for i, term in enumerate(("a", "d", "b", "serial_indirect")):
                paths.append(dict(brake=x, level=level, term=term, estimate=value[i],
                                  low=low[i], high=high[i], pitches=n, pitchers=groups))

    def composition(values):
        means = values.mean(axis=0)
        return np.r_[means, means[:-1]/means[-1]]

    point, low, high, n, groups = estimate(kinetic, [*PARTS, "ke_total_j"], "between", composition)
    shares = pd.DataFrame(dict(metric=[*PARTS, "ke_total_j", *[f"share_{p}" for p in PARTS]],
                               estimate=point, low=low, high=high, pitches=n, pitchers=groups))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "per_pitch.csv")
    correlations.to_csv(OUT / "correlations.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT / "mediation.csv", index=False)
    shares.to_csv(OUT / "ke_composition.csv", index=False)
    print(f"Source {len(data)} pitches; joint sample {n} pitches/{groups} pitchers;"
          f" window vs POI rotation r={data.window_peak_deg_s.corr(data[PEAK]):.5f};"
          f" median FP→peak {kinetic.window_ms.median():.1f} ms")
    print(f"KE axial share {point[-2]:.3f}; signed total {point[4]:.2f} J")


if __name__ == "__main__":
    main()
