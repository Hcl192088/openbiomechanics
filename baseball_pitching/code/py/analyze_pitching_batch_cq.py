"""CQ: pre-registered between-pitcher stride energy-chain test."""
from ast import literal_eval

import numpy as np
import pandas as pd

from analyze_pelvis_rotation_sources import KEY, OUT as ROT_OUT, integ
from analyze_pitching_batch_cn import DURATION, FP, PKH, SESSION
from analyze_pitching_batch_cp import KNEE
from analyze_pitching_batch_ghi import DATA, HERE, MASS, SPEED, corr, fit, load, output

WORK = "work_j_kg"
REAR = "rear_hip_into_pelvis_j_kg"
LAG = "lead_minus_knee_peak_ms"
KNEE_POWER = ["rear_knee_energy_transfer_stp", "rear_knee_energy_transfer_jfp"]
PELVIS_POWER = "pelvis_rearhip_seg_pwr"
MOMENT = "lead_hip_pelvis_moment_z"
OMEGA = "pelvis_velo_z"
OUT = HERE / "pitching_batch_cq_outputs"


def flight_metrics(pitches):
    rotation = load(ROT_OUT / "per_pitch.csv", ["t_contact_ms"])
    checks = pd.read_csv(ROT_OUT / "checks.csv", index_col=0)["value"]
    signs = {hand: literal_eval(checks[f"lead_{hand}_signs"])[2] for hand in ("R", "L")}
    hand = load(DATA / "poi/poi_metrics.csv", ["p_throws"])["p_throws"]
    fs = DATA / "full_sig"
    energy = pd.read_csv(fs / "energy_flow.csv", usecols=KEY + [PKH, *KNEE_POWER, PELVIS_POWER])
    moments = pd.read_csv(fs / "forces_moments.csv", usecols=KEY + [MOMENT])
    velocity = pd.read_csv(fs / "joint_velos.csv", usecols=KEY + [OMEGA])
    frames = energy.merge(moments, on=KEY, validate="one_to_one").merge(
        velocity, on=KEY, validate="one_to_one")
    assert len(frames) == len(energy)
    rows = []
    for pitch, g in frames[frames.session_pitch.isin(pitches.index)].sort_values(KEY).groupby("session_pitch"):
        fp, mass, work = pitches.loc[pitch, [FP, MASS, WORK]]
        pkh = g[PKH].iloc[0]
        end = min(round(fp + rotation.at[pitch, "t_contact_ms"] / 1000, 10), fp)
        t = g.time.to_numpy()
        window = (t >= pkh) & (t <= end)
        assert window.sum() >= 2
        assert np.isfinite(g.loc[window, [*KNEE_POWER, PELVIS_POWER, MOMENT, OMEGA]]).all().all()
        lead = signs[hand.at[pitch]] * g[MOMENT].to_numpy() * np.radians(g[OMEGA].to_numpy())
        knee = g[KNEE_POWER].sum(axis=1, skipna=False).to_numpy()
        np.testing.assert_allclose(sum(integ(lead, t, window)) / mass, work, atol=1e-10, rtol=0)
        rear = sum(integ(g[PELVIS_POWER].to_numpy(), t, window)) / mass
        knee_peak = t[window][np.argmax(knee[window])]
        lead_peak = t[window][np.argmax(lead[window])]
        rows.append(dict(session_pitch=pitch, flight_end_s=end, knee_peak_s=knee_peak,
                         lead_peak_s=lead_peak, **{LAG: 1000 * (lead_peak - knee_peak), REAR: rear}))
    return pd.DataFrame(rows).set_index("session_pitch", verify_integrity=True)


def paths(values):
    x, m, speed, duration = values.T
    x = x / x.std()
    a = fit(np.column_stack([x, duration]), m)[0]
    direct, b, _ = fit(np.column_stack([x, m, duration]), speed)
    total = fit(np.column_stack([x, duration]), speed)[0]
    np.testing.assert_allclose(direct + a * b, total, atol=1e-9, rtol=0)
    return dict(a=a, b=b, indirect_mph_sd=a * b, direct_mph_sd=direct, total_mph_sd=total)


def summary(model, pitches, columns, statistic):
    values = pitches.groupby(SESSION)[columns].mean().to_numpy()
    n = len(values)
    point = statistic(values)
    draws = np.random.default_rng(0).integers(n, size=(2000, n))
    samples = [list(statistic(values[draw]).values()) for draw in draws]
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return [dict(model=model, term=term, estimate=estimate, low=lo, high=hi,
                 pitches=len(pitches), pitchers=n)
            for (term, estimate), lo, hi in zip(point.items(), low, high)]


def main():
    # CP carries the exact CN Q6 integral and Q airborne work, matched by pitch.
    source = output("pitching_batch_cp", "per_pitch", [SESSION, SPEED, MASS, FP, DURATION, KNEE, WORK, "status"])
    pitches = source.loc[source.status.eq("included")].copy()
    assert len(pitches) == 402 and pitches[SESSION].nunique() == 100
    assert np.isfinite(pitches[[SPEED, MASS, FP, DURATION, KNEE, WORK]]).all().all()
    pitches = pitches.join(flight_metrics(pitches), validate="one_to_one")
    assert pitches[[REAR, LAG]].notna().all().all()
    forward = [KNEE, WORK, SPEED, DURATION]
    rows = summary("forward", pitches, forward, paths)
    rows += summary("reverse", pitches, [WORK, KNEE, SPEED, DURATION], paths)
    rows += summary("pelvis", pitches, [REAR, WORK], lambda v: {"pearson_r": corr(*v.T)})
    rows += summary("timing", pitches, [LAG], lambda v: {"pitcher_mean_lag_median_ms": np.median(v[:, 0])})
    rows.append(dict(model="timing", term="pitch_lag_median_ms", estimate=pitches[LAG].median(),
                     pitches=len(pitches), pitchers=pitches[SESSION].nunique()))
    halves = np.array_split(np.random.default_rng(33).permutation(sorted(pitches[SESSION].unique())), 2)
    for number, half in enumerate(halves, 1):
        mask = pitches[SESSION].isin(half)
        pitches.loc[mask, "cq_half"] = number
        rows += summary(f"forward_half_{number}", pitches.loc[mask], forward, paths)
    pitches["cq_half"] = pitches["cq_half"].astype(int)
    OUT.mkdir(exist_ok=True)
    pitches.to_csv(OUT / "per_pitch.csv")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    for row in rows:
        if row["term"] in {"a", "b", "direct_mph_sd", "total_mph_sd"}:
            continue
        print(f'{row["model"]} {row["term"]}: {row["estimate"]:+.3f} '
              f'[{row.get("low", np.nan):+.3f}, {row.get("high", np.nan):+.3f}] '
              f'({row["pitches"]}/{row["pitchers"]})')


if __name__ == "__main__":
    main()
