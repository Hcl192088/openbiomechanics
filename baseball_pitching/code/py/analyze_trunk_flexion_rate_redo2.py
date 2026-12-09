"""Redo the remaining torso_velo_x users with the landmark sagittal pitch rate (b) of check_torso_velo_x_flexion.py.

Definition (single, same as analyze_trunk_flexion_rate_redo.py): angle = atan2(dx, dz) of thorax_dist -> thorax_prox in the lab
x-z plane (deg, unwrapped, + leaning toward home plate), differentiated with np.gradient over frame times (deg/s, + = flexion).

The original scripts are re-run unchanged (same windows/models/seeds):
 - analyze_pitching_batch_ar.py  stage first  (q121 support->flexion, q123 flexion->elbow extension; q122 does not use flexion)
 - analyze_pitching_batch_aw.py  stage last   (q149 release flexion -> speed; q150 does not use flexion)
 - analyze_lead_knee_trunk_flexion_mediation.py (flexion peak mediator, FP->BR)
Those scripts take flexion = -torso_velo_x, so the substituted raw column is -(b).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_pitching_batch_t as t
import analyze_pitching_batch_ar as ar
import analyze_pitching_batch_aw as aw
import analyze_lead_knee_trunk_flexion_mediation as lk
import analyze_pitching_batch_as as asb

PY = Path(__file__).resolve().parent
OUT = PY / "trunk_flexion_rate_redo2_outputs"
WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else PY / "trunk_flexion_redo2_work"
_orig = t.groups
_rates = {}


def sagittal_rates():
    if not _rates:
        cols = [f"{p}_{a}" for p in ("thorax_prox", "thorax_dist") for a in "xyz"]
        for key, g in _orig("landmarks", *cols).items():
            vec = g[[f"thorax_prox_{a}" for a in "xyz"]].to_numpy() - g[[f"thorax_dist_{a}" for a in "xyz"]].to_numpy()
            assert np.median(vec[:, 2]) > 0
            angle = np.degrees(np.unwrap(np.arctan2(vec[:, 0], vec[:, 2])))
            _rates[key] = (g.time.to_numpy(), np.gradient(angle, g.time.to_numpy()))
    return _rates


def groups(name, *columns):
    out = _orig(name, *columns)
    if name == "joint_velos" and "torso_velo_x" in columns:
        for key, g in out.items():
            time, rate = sagittal_rates()[key]
            np.testing.assert_array_equal(g.time.to_numpy(), time)
            g["torso_velo_x"] = -rate  # callers negate to get flexion-positive
    return out


def compare(old, new, keys):
    a, b = pd.read_csv(old), pd.read_csv(new)
    return a.merge(b, on=keys, suffixes=("_old", "_new"))


def main():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    ar.groups = groups
    for m, d in ((ar, "ar"), (aw, "aw")):
        (WORK / d).mkdir(exist_ok=True)
        m.OUT = WORK / d
    aw.av.OUT = WORK / "aw"
    sys.argv = ["x", "--stage", "first"]
    ar.main()
    sys.argv = ["x", "last"]
    aw.main()

    rows = []
    for tag, mod, names in (("ar", ar, ("q121_support_flex", "q123_flex_elbow")), ("aw", aw, ("q149_release_flexion_speed",))):
        for n in names:
            c = compare(PY / f"pitching_batch_{tag}_outputs/{n}_summary.csv", mod.OUT / f"{n}_summary.csv", ["term", "mode"])
            rows.append(c.assign(question=n))
    table = pd.concat(rows, ignore_index=True)
    table[["question", "term", "mode", "estimate_old", "low_old", "high_old", "estimate_new", "low_new", "high_new",
           "pitches_new", "pitchers_new"]].to_csv(OUT / "ar_aw_old_vs_new.csv", index=False)
    print(table[["question", "term", "mode", "estimate_old", "low_old", "high_old", "estimate_new", "low_new", "high_new"]].round(3).to_string(index=False))

    # split-half confirmation of q123 (batch AS q126), reading the redone q123 pitches
    (WORK / "as").mkdir(exist_ok=True)
    asb.OUT = WORK / "as"
    original_prior = asb.prior
    asb.prior = lambda path, *cols: original_prior(path if "q124" in path else path.replace("pitching_batch_ar_outputs", str(WORK / "ar")), *cols)  # q124 does not use flexion
    asb.confirm()
    c = compare(PY / "pitching_batch_as_outputs/q126_flex_elbow_summary.csv", asb.OUT / "q126_flex_elbow_summary.csv", ["term", "mode"])
    c = c[c.term == "mer_flex_deg_s"]
    c[["term", "mode", "estimate_old", "low_old", "high_old", "estimate_new", "low_new", "high_new", "confirmation_passed_old", "confirmation_passed_new"]].to_csv(
        OUT / "q126_flex_elbow_confirm_old_vs_new.csv", index=False)
    print(c[["mode", "estimate_old", "low_old", "high_old", "estimate_new", "low_new", "high_new", "confirmation_passed_old", "confirmation_passed_new"]].round(3).to_string(index=False))

    # lead-knee mediation: feed a temp joint_velos with torso_velo_x := -(b)
    lead = groups("joint_velos", "fp_poi_time", "BR_time", "lead_knee_velo_x", "torso_velo_x")
    frames = []
    for key, g in lead.items():
        g = g.copy()
        g["session_pitch"] = key
        frames.append(g)
    (WORK / "lk").mkdir(exist_ok=True)
    tmp = WORK / "lk" / "joint_velos_b.csv"
    pd.concat(frames).to_csv(tmp, index=False)
    lk.JOINT_VELOS_FILE = tmp
    lk.OUTPUT_DIR = WORK / "lk"
    lk.main()
    key = ["analysis", "mediator"]
    cols = ["path_a", "path_b", "indirect_effect", "direct_effect", "total_effect", "proportion_mediated"]
    old = pd.read_csv(PY / "lead_knee_trunk_flexion_mediation_outputs/mediation_results.csv")
    new = pd.read_csv(WORK / "lk/mediation_results.csv")
    keep = key + cols + [c for c in new.columns if c.endswith(("_ci_lower", "_ci_upper")) and c.split("_ci")[0] in cols]
    m = old[keep].merge(new[keep], on=key, suffixes=("_old", "_new"))
    m.to_csv(OUT / "lead_knee_mediation_old_vs_new.csv", index=False)
    show = [k for k in m.columns if k.split("_old")[0].split("_new")[0] in ("path_a", "path_b", "indirect_effect", "path_b_ci_lower", "path_b_ci_upper",
                                                                              "indirect_effect_ci_lower", "indirect_effect_ci_upper")]
    print(m[key + show].round(3).to_string(index=False))
    ts_old = pd.read_csv(PY / "lead_knee_trunk_flexion_mediation_outputs/timing_and_validation_summary.csv")
    ts_new = pd.read_csv(WORK / "lk/timing_and_validation_summary.csv")
    pd.concat([ts_old.assign(version="old"), ts_new.assign(version="new")]).to_csv(OUT / "lead_knee_timing_old_vs_new.csv", index=False)
    print(ts_old[["knee_peak_precedes_trunk_peak_percent", "knee_to_trunk_peak_ms_median"]].round(1).to_string(index=False))
    print(ts_new[["knee_peak_precedes_trunk_peak_percent", "knee_to_trunk_peak_ms_median"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
