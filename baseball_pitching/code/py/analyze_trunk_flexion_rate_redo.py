"""Redo the AA-AE trunk-flexion chain with ONE pre-stated flexion definition.

Old definition (invalid, see check_torso_velo_x_flexion.py): full_sig torso_velo_x (thorax-local-frame angular velocity).
New definition: landmark sagittal pitch rate (b) of check_torso_velo_x_flexion.py: angle = atan2(dx, dz) of the vector
thorax_dist -> thorax_prox in the lab x-z plane (0 upright, + leaning toward home plate), unwrapped, in deg, differentiated
with np.gradient over the frame times (deg/s, + = flexion).  Same function, applied to the whole trace (identical to the
FP->BR padded version inside the window).

Method: the original scripts analyze_pitching_batch_aa / ab / ac / ad / ae are re-run UNCHANGED (same windows, same models, same
split-half seed 0); only the torso_velo_x column delivered by groups("joint_velos", ...) is replaced by (b).  Their per-question
files go to a work folder outside the repo; this script writes the old-vs-new comparison tables to trunk_flexion_rate_redo_outputs/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_pitching_batch_t as t
import analyze_pitching_batch_aa as aa
import analyze_pitching_batch_ab as ab
import analyze_pitching_batch_ac as ac
import analyze_pitching_batch_ad as ad
import analyze_pitching_batch_ae as ae
import analyze_pitching_batch_z as z

PY = Path(__file__).resolve().parent
OUT = PY / "trunk_flexion_rate_redo_outputs"
WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else PY.parent.parent.parent / "trunk_flexion_redo_work"
ID = t.ID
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
        rates = sagittal_rates()
        for key, g in out.items():
            time, rate = rates[key]
            np.testing.assert_array_equal(g.time.to_numpy(), time)
            assert np.isfinite(rate).all()
            g["torso_velo_x"] = rate
    return out


def compare(old, new, keys):
    a, b = pd.read_csv(old), pd.read_csv(new)
    k = [c for c in keys if c in a.columns and c in b.columns]
    val = [c for c in ("estimate", "lo", "hi") if c in a.columns]
    if not val:
        val = [c for c in ("estimate", "low", "high") if c in a.columns]
    m = a.merge(b, on=k, suffixes=("_old", "_new"))
    return m[[*k, *[f"{c}_{s}" for c in val for s in ("old", "new")]]]


def main():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    for mod in (aa, ab):
        mod.groups = groups
    dirs = {m: WORK / n for m, n in ((aa, "aa"), (ab, "ab"), (ac, "ac"), (ad, "ad"), (ae, "ae"))}
    for m, d in dirs.items():
        d.mkdir(exist_ok=True)
        m.OUT = d
    for name, mod in (("aa", aa), ("ab", ab), ("ac", ac), ("ad", ad)):
        print("running", name, flush=True)
        mod.main()
    print("running ae confirm", flush=True)
    original_read = ae.read
    ae.read = lambda folder, name, cols: original_read(ab.OUT if Path(folder).name == "pitching_batch_ab_outputs" else folder, name, cols)
    poi = t.load("poi/poi_metrics.csv", "session", t.SPEED).set_index(ID, verify_integrity=True)
    ae.confirm(poi)

    rows = []
    for tag, mod in (("aa", aa), ("ab", ab), ("ac", ac), ("ad", ad)):
        old_dir = PY / f"pitching_batch_{tag}_outputs"
        for new in sorted(mod.OUT.glob("*_stats.csv")):
            old = old_dir / new.name
            if old.exists():
                c = compare(old, new, ("level", "metric")).assign(batch=tag, question=new.name.replace("_stats.csv", ""))
                rows.append(c)
        for name in ("q46_coefficients.csv", "q46_cv.csv", "q51_calibration_summary.csv"):
            if tag == "ab" and name.startswith("q46"):
                key = ("level", "metric")
                rows.append(compare(old_dir / name, mod.OUT / name, key).assign(batch=tag, question=name[:-4]))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(OUT / "old_vs_new_stats.csv", index=False)
    chain = compare(PY / "pitching_batch_ae_outputs/chain_summary.csv", ae.OUT / "chain_summary.csv", ("split", "term", "mode"))
    chain.to_csv(OUT / "chain_old_vs_new.csv", index=False)
    # per-pitch flexion: old window mean of torso_velo_x vs new landmark rate
    old_p = z.read(PY / "pitching_batch_aa_outputs", "q39_flexion", ("flexion",)).rename(columns={"flexion": "flexion_old_tvx"})
    new_p = z.read(aa.OUT, "q39_flexion", ("flexion",)).rename(columns={"flexion": "flexion_new_rate_b"})
    per = old_p.join(new_p)
    per.to_csv(OUT / "flexion_per_pitch.csv")
    print("flexion window mean old/new (deg/s):", round(per.flexion_old_tvx.mean(), 1), round(per.flexion_new_rate_b.mean(), 1),
          "corr old-new:", round(per.flexion_old_tvx.corr(per.flexion_new_rate_b), 3))
    r = table[table.metric.str.startswith("r_") & table.metric.str.contains("flexion")]
    print(r[["question", "level", "metric", "estimate_old", "estimate_new"]].round(3).to_string(index=False))
    print(chain.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
