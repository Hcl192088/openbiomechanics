"""BJ: fixed ball-speed models (gap-map items after BI)."""
import numpy as np
import pandas as pd

import analyze_pitching_batch_av as batch
from analyze_pitching_batch_ae import HEIGHT, MASS, STRIDE, estimates
from analyze_pitching_batch_ao import model
from analyze_pitching_batch_bg import DURATION
from analyze_pitching_batch_ar import samples, event_frames
from analyze_pitching_batch_t import BR, FP, ID, MER, MIR, PY, SPEED, groups, load, positive

OUT = PY / "pitching_batch_bj_outputs"


def main():
    poi = load("poi/poi_metrics.csv", "session", SPEED, FP, STRIDE).set_index(ID, verify_integrity=True)
    assert len(poi) == 411 and poi.session.nunique() == 100
    batch.OUT = OUT
    OUT.mkdir(exist_ok=True)
    # q209 release glove-shoulder abduction, controlling same axis at MER_time
    v = samples(poi, "joint_angles", (BR, MER), ("glove_shoulder_angle_y", "glove_shoulder_angle_y"),
                ("br_glove_abd_deg", "mer_glove_abd_deg"))
    d = poi.join(v.drop(columns=[BR, MER]))
    assert np.isfinite(d[["br_glove_abd_deg", "mer_glove_abd_deg"]]).all().all()
    batch.analyze("q209_br_glove_shoulder_abduction_speed", d, SPEED, "br_glove_abd_deg", "mer_glove_abd_deg")
    # q210 post-release shoulder absorption BR->MIR per kg, controlling window duration
    meta = load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    tr = groups("energy_flow", BR, MIR, "shoulder_energy_generated")
    assert set(tr) == set(poi.index)
    rows = {}
    for k, g in tr.items():
        a, b = g[BR].iat[0], g[MIR].iat[0]
        t = g.time.to_numpy()
        if not (t[0] - .00015 <= a < b <= t[-1] + .00015):
            rows[k] = (np.nan, np.nan); continue
        inside = (t > a) & (t < b)
        tt = np.r_[a, t[inside], b]
        p = np.interp(tt, t, g.shoulder_energy_generated)
        rows[k] = (positive(tt, -p) if np.isfinite(p).all() else np.nan, 1000 * (b - a))
    r = pd.DataFrame(rows, index=["abs", "ms"]).T
    d = poi.join(meta)
    d["post_br_shoulder_absorb_J_kg"] = r["abs"] / d[MASS]
    d["br_mir_ms"] = r["ms"]
    print("q210 missing:", int(d.post_br_shoulder_absorb_J_kg.isna().sum()))
    batch.analyze("q210_post_release_shoulder_absorption_speed", d, SPEED,
                  "post_br_shoulder_absorb_J_kg", "br_mir_ms")
    # q211 ankle path: add height and stride length to the BH ankle model
    a = pd.read_csv(PY / "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv",
                    usecols=[ID, "fp_lead_ankle_deg", "fp_lead_knee_deg"], dtype={ID: str}).set_index(ID)
    h = load("metadata.csv", HEIGHT).set_index(ID, verify_integrity=True)
    d = poi.join(a).join(h)
    # height is constant within pitcher, so it enters the between model only
    cols = ["fp_lead_ankle_deg", "fp_lead_knee_deg", STRIDE]
    complete = d[["session", SPEED, *cols, HEIGHT]].dropna()
    assert len(complete) == 411
    res = [estimates(complete, "between", model(SPEED, *cols, HEIGHT)),
           estimates(complete.drop(columns=HEIGHT), "within", model(SPEED, *cols))]
    res = pd.concat(res, ignore_index=True)
    res.to_csv(OUT / "q211_ankle_controlling_height_stride_summary.csv", index=False)
    for r in res.itertuples():
        print(f"q211 {r.mode} {r.term}: {r.estimate:+.4f} [{r.low:+.4f}, {r.high:+.4f}] {r.pitches}/{r.pitchers}")
    # q212 release lead knee angle (control FP lead knee); q213 FP rear knee (control FP lead knee)
    v = samples(poi, "joint_angles", (BR, FP, FP), ("lead_knee_angle_x", "lead_knee_angle_x", "rear_knee_angle_x"),
                ("br_lead_knee_deg", "fp_lead_knee_deg", "fp_rear_knee_deg"))
    d = poi.join(v.drop(columns=[BR, FP]))
    assert np.isfinite(d[["br_lead_knee_deg", "fp_lead_knee_deg", "fp_rear_knee_deg"]]).all().all()
    batch.analyze("q212_br_lead_knee_speed", d.copy(), SPEED, "br_lead_knee_deg", "fp_lead_knee_deg")
    batch.analyze("q213_fp_rear_knee_speed", d.copy(), SPEED, "fp_rear_knee_deg", "fp_lead_knee_deg")


if __name__ == "__main__":
    main()
