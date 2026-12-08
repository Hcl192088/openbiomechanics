"""Lead-leg timing, sagittal lean, and hand-component models (2026-12-08)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_forearm_swing_joint_decomposition import POINTS, angular_velocity, unit
from analyze_lead_grf_sources import EVENTS, ID, MASS, ROOT, read_signal
from analyze_ledger_link_mediation import groups_for_boot, levels

HERE = Path(__file__).resolve().parent
OUT = HERE / "pitching_batch_def_outputs"
Y = "pitch_speed_mph"
TORSO = "max_torso_rotational_velo"
PELVIS = "max_pelvis_rotational_velo"
SESSION = "session"
KNEE = "lead_knee_velo_x"
KNEE_POI = "lead_knee_extension_angular_velo_max"


def poi(columns):
    return pd.read_csv(ROOT / "data/poi/poi_metrics.csv", usecols=[ID, SESSION, Y, *columns])


def merge(left, right, full=True):
    data = left.merge(right, on=ID, how="outer" if full else "inner", validate="one_to_one")
    expected = 411 if full else 403
    if len(data) != expected or data[SESSION].nunique() != 100 or data.isna().any().any():
        raise ValueError("Unexpected pitch coverage or missing measurements")
    return data


def draws(n):
    return np.random.default_rng(0).integers(n, size=(2000, n))


def models(data, specifications, filename):
    rows = []
    for outcome, features in specifications:
        for level, values in levels(data[[*features, outcome]], data[SESSION]).items():
            predictors = [c for c in features if not (level == "within" and c == MASS)]
            values = values[[*predictors, outcome]]
            blocks = groups_for_boot(values, data[SESSION], level)

            def fit(a):
                sd = a.std(axis=0)
                if (sd == 0).any():
                    raise ValueError("Constant model term")
                z = (a - a.mean(axis=0)) / sd
                beta = np.linalg.lstsq(z[:, :-1], z[:, -1], rcond=None)[0]
                return np.stack([beta, beta * sd[-1]])

            beta, effect = fit(values.to_numpy())
            lo, hi = np.percentile(
                [fit(np.concatenate([blocks[i] for i in draw])) for draw in draws(len(blocks))],
                [2.5, 97.5], axis=0)
            for j, name in enumerate(predictors):
                rows.append(dict(level=level, outcome=outcome, predictors="+".join(features),
                                 feature=name, beta=beta[j], low=lo[0,j], high=hi[0,j],
                                 units_per_sd=effect[j], units_low=lo[1,j], units_high=hi[1,j],
                                 pitches=len(data), pitchers=len(blocks)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / filename, index=False)
    return result


def timings(data, cols, filename):
    rows = []
    for col in cols:
        valid = data[[SESSION, col]].dropna()
        blocks = [g[col].to_numpy() for _, g in valid.groupby(SESSION)]
        q = valid[col].quantile([.05, .25, .5, .75, .95])
        boot = [np.median(np.concatenate([blocks[i] for i in d])) for d in draws(len(blocks))]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(metric=col, pitches=len(valid), pitchers=len(blocks), p05=q[.05],
                         q1=q[.25], median=q[.5], q3=q[.75], p95=q[.95], low=low, high=high,
                         positive=(valid[col]>0).sum(), negative=(valid[col]<0).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / filename, index=False)
    return result


def signal_groups(table, columns):
    return {p: g.sort_values("time") for p, g in read_signal(table, columns).groupby(ID)}


def phase_signal(t, signal, fp, br):
    if not t[0] <= fp < br <= t[-1]:
        raise ValueError("Phase outside signal")
    phase = (t > fp) & (t < br)
    return np.r_[fp, t[phase], br], np.r_[np.interp(fp, t, signal), signal[phase], np.interp(br, t, signal)]


def lead_leg():
    cols = [f"lead_force_{axis}" for axis in "xyz"]
    force = signal_groups("force_plate", [*cols, "rear_force_x", *EVENTS])
    marker = signal_groups("landmarks", ["centerofmass_x", *EVENTS])
    velocity = signal_groups("joint_velos", [KNEE])
    angles = signal_groups("joint_angles", ["lead_knee_angle_x"])
    ref = poi([KNEE_POI, "lead_grf_x_max", "lead_grf_z_max"])
    mass = pd.read_csv(ROOT / "data/metadata.csv", usecols=[ID, MASS])
    rows, sign_x, sign_com = [], [], []
    for pitch, f in force.items():
        g, v, a = marker[pitch], velocity[pitch], angles[pitch]
        t, tf = g.time.to_numpy(), f.time.to_numpy()
        np.testing.assert_array_equal(t, v.time)
        np.testing.assert_array_equal(t, a.time)
        fp, br = g[EVENTS].iloc[0]
        np.testing.assert_allclose(f[EVENTS].iloc[0], [fp, br], atol=1e-10, rtol=0)
        assert tf[0] <= fp < br <= tf[-1] and np.all(np.diff(tf)>0)
        phase = (t >= fp) & (t <= br)
        time = t[phase]
        xyz = np.column_stack([np.interp(time, tf, f[c]) for c in cols])
        x, _, z = xyz.T
        nearest = np.searchsorted(tf, time).clip(1, len(tf)-1)
        mismatch = np.minimum(abs(time-tf[nearest]), abs(time-tf[nearest-1]))
        knee = v[KNEE].to_numpy()
        kp = knee[phase]
        angle_rate = np.gradient(a.lead_knee_angle_x.to_numpy(), t)[phase]
        com_v = np.gradient(g.centerofmass_x.to_numpy(), t)
        rear_x = np.interp(time, tf, f.rear_force_x)
        sign_x.extend(x + rear_x)
        sign_com.extend(np.gradient(com_v, t)[phase])
        # Use the last negative-to-positive crossing before peak extension.
        tt, kk = phase_signal(t, knee, fp, br)
        reverse = np.flatnonzero((kk[:-1] < 0) & (kk[1:] >= 0) & (tt[1:] <= time[kp.argmax()]))
        reversal = np.nan
        if reverse.size:
            i = reverse[-1]
            reversal = tt[i] - kk[i]*(tt[i+1]-tt[i])/(kk[i+1]-kk[i])
        # Positive lag means knee extension follows vertical force.
        offsets = np.arange(-11, 12)
        correlations = []
        for lag in offsets:
            z_seg = z[:len(z)-lag] if lag >= 0 else z[-lag:]
            k_seg = kp[lag:] if lag >= 0 else kp[:len(kp)+lag]
            correlations.append(np.corrcoef(z_seg, k_seg)[0,1])
        best = np.nanargmax(correlations)
        peaks = dict(resultant=time[np.linalg.norm(xyz, axis=1).argmax()],
                     vertical=time[z.argmax()], braking=time[x.argmax()],
                     knee_extension=time[kp.argmax()], reversal=reversal)
        row = {ID:pitch, "knee_max":kp.max(), "opposite_knee_max":-kp.min(),
               "angle_rate_r":np.corrcoef(angle_rate,kp)[0,1],
               "lag_ms":1000*offsets[best]*np.median(np.diff(time)),
               "lag_r":correlations[best], "lag_at_limit":abs(offsets[best]) == 11,
               "nearest_ms":1000*mismatch.max(), "x_max":x.max(), "x_min":x.min(), "z_max":z.max()}
        for name, peak in peaks.items():
            row[name+"_ms"] = 1000*(peak-fp)
            row[name+"_pct"] = 100*(peak-fp)/(br-fp)
        for name, col in [("vertical",cols[-1]),("braking",cols[0])]:
            tt, yy = phase_signal(tf, f[col].to_numpy(), fp, br)
            row[name+"_impulse_kg"] = np.trapezoid(yy, tt)
        rows.append(row)
    measurements = pd.DataFrame(rows)
    data = merge(ref, measurements.drop(columns=["reversal_ms","reversal_pct"]).merge(mass,on=ID), full=False)
    data = data.merge(measurements[[ID,"reversal_ms","reversal_pct"]], on=ID, validate="one_to_one")
    checks = {
        "knee_peak_r":data.knee_max.corr(data[KNEE_POI]),
        "opposite_peak_r":data.opposite_knee_max.corr(data[KNEE_POI]),
        "median_knee_vs_angle_rate_r":data.angle_rate_r.median(),
        "braking_positive_peak_vs_poi_r":data.x_max.corr(data.lead_grf_x_max),
        "braking_negative_peak_vs_poi_r":(-data.x_min).corr(data.lead_grf_x_max),
        "vertical_peak_vs_poi_r":data.z_max.corr(data.lead_grf_z_max),
        "combined_force_x_vs_com_accel_r":np.corrcoef(sign_x,sign_com)[0,1],
        "lag_at_limit_n":data.lag_at_limit.sum(), "nearest_max_ms":data.nearest_ms.max(),
    }
    pd.Series(checks).to_csv(OUT / "d_checks.csv", header=["value"])
    print({k:round(v,3) for k,v in checks.items()})
    assert checks["knee_peak_r"] > .9 and checks["median_knee_vs_angle_rate_r"] < -.8
    assert checks["braking_positive_peak_vs_poi_r"] > checks["braking_negative_peak_vs_poi_r"]
    impulse = ["vertical_impulse_kg","braking_impulse_kg"]
    data[impulse] = data[impulse].div(data[MASS], axis=0)
    data["knee_minus_resultant_ms"] = data.knee_extension_ms - data.resultant_ms
    data.to_csv(OUT / "d_pitches.csv", index=False)
    pd.DataFrame({ID:sorted(set(marker)-set(force))}).to_csv(OUT/"d_missing_force.csv",index=False)
    timings(data, [c for c in data if c.endswith(("_ms","_pct","_kg")) and c not in [MASS,"nearest_ms"]],
            "d_timing_and_impulses.csv")
    models(data, [(y,x) for y in ["knee_max",Y] for x in [impulse[:1],impulse[1:],impulse]], "d_models.csv")
    print(f"D: {len(data)} pitches, {data.reversal_ms.notna().sum()} reversals, median lag {data.lag_ms.median():.1f} ms")


def sagittal_lean():
    lean = "vx_sagittal_lean"
    tilt = "vx_pelvis_tilt"
    data = merge(poi([TORSO,PELVIS]), pd.read_csv(
        HERE/"trunk_base_rel_pelvis_sources_outputs/per_pitch.csv",usecols=[ID,lean]))
    data = merge(data,pd.read_csv(HERE/"forward_lean_pelvis_vs_lumbar_outputs/per_pitch.csv",
                                  usecols=[ID,tilt]))
    angle = signal_groups("joint_angles",["pelvis_angle_x","lead_hip_angle_x", *EVENTS])
    rates = []
    for pitch,g in angle.items():
        fp,br = g[EVENTS].iloc[0]
        t = g.time.to_numpy()
        def rate(column):
            return (np.interp(br,t,g[column])-np.interp(fp,t,g[column]))/(br-fp)
        rates.append({ID:pitch,"pelvis_anterior_deg_s":rate("pelvis_angle_x"),
                      "lead_hip_flexion_deg_s":-rate("lead_hip_angle_x")})
    data = merge(data,pd.DataFrame(rates))
    data.to_csv(OUT/"e_pitches.csv",index=False)
    result = models(data, [(Y,[x,*cov]) for x in [lean,tilt,"pelvis_anterior_deg_s","lead_hip_flexion_deg_s"]
                           for cov in [[],[TORSO],[PELVIS]]], "e_models.csv")
    print(result.query("level == 'within' and feature == @lean")[["predictors","units_per_sd","units_low","units_high"]].round(3).to_string(index=False))


def arm_projection(g):
    # Same frame construction and projection as analyze_forearm_swing_joint_decomposition.
    t = g.time.to_numpy()
    fp, br = g[EVENTS].iloc[0]
    shoulder, glove, thorax_dist, elbow, wrist, hand = (
        g[[f"{point}_{axis}" for axis in "xyz"]].to_numpy() for point in POINTS)
    v_hand = np.gradient(hand,t,axis=0)
    speed = np.linalg.norm(v_hand,axis=1)
    candidates = np.flatnonzero((t >= fp) & (t <= br+.010))
    peak = candidates[speed[candidates].argmax()]
    u = v_hand[peak]/speed[peak]
    across = unit(shoulder-glove)
    up = (shoulder+glove)/2-thorax_dist
    up = unit(up - np.sum(up*across,axis=1)[:,None]*across)
    trunk_omega = angular_velocity((across,up,np.cross(across,up)),t)
    r = wrist-elbow
    arm_axis = unit(elbow-shoulder)
    normal = unit(np.cross(arm_axis,r))
    arm_omega = angular_velocity((arm_axis,normal,np.cross(normal,arm_axis)),t)
    spin = np.sum((arm_omega-trunk_omega)*arm_axis,axis=1)[:,None]*arm_axis
    spin_term = np.cross(spin,r) @ u
    elbow_term = (np.gradient(wrist,t,axis=0)-np.gradient(elbow,t,axis=0)-np.cross(arm_omega,r)) @ u
    return peak, speed, spin_term, elbow_term


def hand_components():
    keys = [ID,"hand_vx","peak_ms_from_br","forearm"]
    links = pd.read_csv(HERE/"hand_velocity_link_chain_outputs/link_terms_at_br.csv",
                        usecols=[*keys,"lower->upper_trunk","upper_trunk->shoulder","hand"])
    arm = pd.read_csv(HERE/"forearm_swing_joint_decomposition_outputs/terms_at_peak.csv",
                      usecols=[*keys,"trunk","shoulder_spin","elbow"])
    for key in keys[1:]:
        np.testing.assert_allclose(links.set_index(ID)[key].sort_index(),
                                   arm.set_index(ID)[key].sort_index(), atol=1e-10, rtol=0)
    arm = arm.drop(columns=keys[1:]).set_index(ID)
    predictors = [TORSO,"elbow_transfer_fp_br","shoulder_transfer_fp_br",MASS]
    data = merge(poi(predictors[:-1]),links).join(arm,on=ID,validate="one_to_one")
    data = merge(data,pd.read_csv(ROOT/"data/metadata.csv",usecols=[ID,MASS]))
    assert (data.groupby(SESSION)[MASS].nunique() == 1).all()
    data["trunk_carried"] = data["lower->upper_trunk"]+data["upper_trunk->shoulder"]+data.trunk
    marker = signal_groups("landmarks",[f"{point}_{axis}" for point in POINTS for axis in "xyz"]+EVENTS)
    torso = signal_groups("joint_velos",["torso_velo_z"])
    rows = []
    for pitch,g in marker.items():
        t = g.time.to_numpy()
        fp,br = g[EVENTS].iloc[0]
        np.testing.assert_array_equal(t,torso[pitch].time)
        peak,speed,spin,elbow = arm_projection(g)
        np.testing.assert_allclose([spin[peak],elbow[peak]],arm.loc[pitch,["shoulder_spin","elbow"]],
                                   atol=1e-10,rtol=0)
        phase = (t >= fp) & (t <= br)
        torso_z = torso[pitch].torso_velo_z.to_numpy()
        channels = {"torso":torso_z,"spin":spin,"elbow":elbow}
        row = {ID:pitch,"torso_peak_value":torso_z[phase].max(),
               "torso_opposite_peak_value":-torso_z[phase].min()}
        for name, signal in channels.items():
            delta = t[phase][signal[phase].argmax()]-fp
            row[name+"_ms"] = delta*1000
            row[name+"_pct"] = 100*delta/(br-fp)
        for unit_name in ["ms","pct"]:
            for later,earlier in [("spin","torso"),("elbow","torso"),("spin","elbow")]:
                row[f"{later}_minus_{earlier}_{unit_name}"] = row[f"{later}_{unit_name}"]-row[f"{earlier}_{unit_name}"]
        rows.append(row)
    data = merge(data,pd.DataFrame(rows))
    r = data[TORSO].corr(data.torso_peak_value)
    opposite = data[TORSO].corr(data.torso_opposite_peak_value)
    print(f"F torso velocity peak vs POI: positive r={r:.3f}, negative r={opposite:.3f}")
    assert r > .9 and r > opposite
    data.to_csv(OUT/"f_pitches.csv",index=False)
    timings(data,[c for c in rows[0] if c.endswith(("_ms","_pct"))],"f_timing.csv")
    models(data, [(c,predictors) for c in ["trunk_carried","shoulder_spin","elbow","hand"]], "f_components.csv")
    models(data,[(Y,[c]) for c in data if "_minus_" in c],"f_gaps.csv")
    print(f"F: {len(data)} pitches; torso before both on {((data.spin_minus_torso_ms>0)&(data.elbow_minus_torso_ms>0)).sum()} pitches")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"D":lead_leg, "E":sagittal_lean, "F":hand_components}[sys.argv[1]]()
