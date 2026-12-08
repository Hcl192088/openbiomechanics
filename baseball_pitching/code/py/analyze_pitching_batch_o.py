"""Test shoulder translation sources and the shoulder STP limiting-side definition."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pitching_batch_kn import EVENTS, KEY, MASS, META, POI, SPEED, association, read

HERE = Path(__file__).resolve().parent
OUT = HERE / "pitching_batch_o_outputs"
JFP = "shoulder_energy_transfer_jfp"
STP = "shoulder_energy_transfer_stp"
MOMENTS = [f"shoulder_thorax_moment_{axis}" for axis in "xyz"]
TRANSLATION = ["com", "trunk_base_rel_com", "shoulder_rel_thorax"]
ROTATION = ["trunk_rotation_axial", "trunk_flexion_ml", "trunk_lateral_tilt_ap"]


def stp_pitches():
    energy = read("energy_flow", [*EVENTS, JFP, STP, "thorax_dist_seg_pwr", "upper_arm_prox_seg_pwr"])
    moments = read("forces_moments", MOMENTS)
    velos = read("joint_velos", ["torso_velo_z", *EVENTS]).rename(columns={event: f"{event}_velo" for event in EVENTS})
    data = energy.merge(moments, on=KEY, validate="one_to_one").merge(
        velos, on=KEY, validate="one_to_one")
    assert len(data) == len(energy) == len(moments) == len(velos)
    rows = []
    for pitch, g in data.groupby("session_pitch"):
        g = g.sort_values("time")
        fp, br = g[EVENTS].iloc[0]
        assert abs(fp - POI.loc[pitch, "fp_poi_time"]) < 1e-10
        assert np.allclose(g[[f"{event}_velo" for event in EVENTS]], [fp, br], atol=1e-10, rtol=0)
        assert np.allclose(g[EVENTS], [fp, br], atol=1e-10, rtol=0)
        g = g.loc[g.time.between(fp, br)]
        assert np.isfinite(g.select_dtypes("number")).all().all()
        t = g.time.to_numpy()
        assert len(t) > 1 and max(abs(t[0] - fp), abs(t[-1] - br)) < .0028
        jfp, stp = g[JFP].to_numpy(), g[STP].to_numpy()
        donor = -(g.thorax_dist_seg_pwr.to_numpy() + jfp)
        receiver = g.upper_arm_prox_seg_pwr.to_numpy() - jfp
        forward = (donor > 0) & (receiver > 0)
        reverse = (donor < 0) & (receiver < 0)
        reconstructed = np.where(forward, np.minimum(donor, receiver),
                                 np.where(reverse, np.maximum(donor, receiver), 0))
        limited = forward & (donor <= receiver)
        moment = np.linalg.norm(g[MOMENTS].to_numpy(), axis=1)
        assert limited.any() and (moment[limited] > 0).all()
        axial = g.torso_velo_z.abs().to_numpy()
        rows.append(dict(
            session_pitch=pitch, stp_mae_w=np.abs(reconstructed - stp).mean(),
            stp_max_error_w=np.abs(reconstructed - stp).max(),
            peak_axial_deg_s=axial.max(), br_axial_deg_s=axial[-1],
            drop_axial_deg_s=axial.max() - axial[-1],
            drop_axial_sq=axial.max() ** 2 - axial[-1] ** 2,
            limited_frames=limited.sum(),
            projected_rad_s=np.mean(donor[limited] / moment[limited]),
            moment_nm=moment[limited].mean(), limited_power_w=donor[limited].mean(),
            limited_energy_j=np.trapezoid(np.where(limited, donor, 0), t),
            jfp_official_gate=np.trapezoid(np.where(stp + jfp > 0, jfp, 0), t),
        ))
    return pd.DataFrame(rows).set_index("session_pitch").join(POI[["session", SPEED]]).join(META)


def main():
    stp = stp_pitches()
    cached = pd.read_csv(HERE / "shoulder_speed_sources_outputs/per_pitch.csv").set_index(
        "session_pitch", verify_integrity=True).reindex(stp.index)
    assert len(stp) == 411 and stp.session.nunique() == 100
    assert cached.session.equals(stp.session)
    np.testing.assert_allclose(cached[[SPEED, MASS]], stp[[SPEED, MASS]])
    np.testing.assert_allclose(cached.jfp_jfp_official, stp.jfp_official_gate, atol=1e-8, rtol=0)
    predictors = []
    for prefix in ("speed", "jfp"):
        cols = [f"{prefix}_{term}" for term in TRANSLATION + ROTATION]
        cached[f"{prefix}_rotation_sum"] = cached[cols[3:]].sum(axis=1)
        predictors += cols + [f"{prefix}_rotation_sum"]
    trans_results = pd.DataFrame([row for x in predictors for row in association(cached, x, adjusted=True)])
    stp_results = pd.DataFrame([
        row for x in ("drop_axial_deg_s", "drop_axial_sq", "peak_axial_deg_s", "br_axial_deg_s")
        for y in ("projected_rad_s", "moment_nm", "limited_frames", "limited_power_w", "limited_energy_j")
        for row in association(stp, x, y, adjusted=True)
    ])
    OUT.mkdir(exist_ok=True)
    for name, frame, index in (
        ("stp_per_pitch", stp, True), ("stp_associations", stp_results, False),
        ("translation_associations", trans_results, False),
    ):
        frame.to_csv(OUT / f"{name}.csv", index=index)
    print(f"{len(stp)} pitches / {stp.session.nunique()} pitchers; STP MAE {stp.stp_mae_w.mean():.3f} W; "
          f"max {stp.stp_max_error_w.max():.3f} W; cached JFP verified")
    print(stp_results.loc[stp_results.predictor.eq("drop_axial_sq") &
                          stp_results.outcome.eq("projected_rad_s"),
                          ["level", "estimate", "lo", "hi"]].round(3).to_string(index=False))
    print(trans_results.loc[trans_results.predictor.isin(["jfp_com", "jfp_trunk_base_rel_com"]),
                            ["predictor", "level", "estimate", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

