"""Is the 'over-rotation is slower' hinge (analyze_torso_rotation_br_speed.py) an artefact of searching for a cut point?

The earlier result scanned 5 cut points (115-135 deg of BR torso rotation, torso_rotation_br) and reported the best
(130 deg p = 0.041, 135 deg p = 0.001) with no correction, on per-pitch data with cluster SE although only 6-16
pitchers sit above those cuts.  Here (2026-12-08):

1. Pitcher level (BR rotation varies 1.4 deg within vs 9.4 deg between, so pitcher means carry the signal).
   y = pitcher-mean speed residualised on mass, height, peak torso rotational velocity (max_torso_rotational_velo)
   -- the same covariates the earlier 'peak-held' hinge used.
2. Scan cuts 115..140 deg every 1 deg (cut must leave >= 4 pitchers above).  For each cut fit
   y ~ rot + max(rot - cut, 0); statistic = most negative t of the hinge term over the scan.
3. Null: permute y across pitchers (Freedman-Lane style on the residualised outcome), redo the whole scan, 5000x.
   Family-wise p = share of permutations whose best t is at least as negative as observed.
   Also the same for the original 5-cut grid, and a naive (no-search) p at 130 deg for comparison.
4. Influence: drop the k slowest above-130 pitchers (k = 1..3) and refit the 130 hinge.
5. Smooth check: natural cubic spline (df 3) vs linear, F test, at pitcher level.
Output: torso_over_rotation_scan_outputs/{pitchers.csv, scan.csv, summary.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "torso_over_rotation_scan_outputs"
NPERM = 5000


def hinge_t(rot, y, cut):
    X = np.c_[np.ones_like(rot), rot, np.clip(rot - cut, 0, None)]
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - 3)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
    return beta[2], beta[2] / se


def scan(rot, y, cuts):
    return np.array([hinge_t(rot, y, c) for c in cuts])


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                             "torso_rotation_br", "max_torso_rotational_velo"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session_mass_kg", "session_height_m"])
    D = poi.merge(meta, on="session_pitch").dropna()
    A = D.groupby("session").mean(numeric_only=True)
    A["y"] = smf.ols("pitch_speed_mph ~ session_mass_kg + session_height_m + max_torso_rotational_velo", A).fit().resid
    rot, y = A.torso_rotation_br.to_numpy(), A.y.to_numpy()
    A.to_csv(OUT / "pitchers.csv")

    grids = {"fine_115_140": [c for c in range(115, 141) if (rot > c).sum() >= 4], "orig_5": [115, 120, 125, 130, 135]}
    rng = np.random.default_rng(0)
    rows, scan_rows = [], []
    for name, cuts in grids.items():
        obs = scan(rot, y, cuts)
        for c, (b, t) in zip(cuts, obs):
            scan_rows.append(dict(grid=name, cut=c, n_above=int((rot > c).sum()), slope=b, t=t))
        best = obs[:, 1].min()
        null = np.array([scan(rot, rng.permutation(y), cuts)[:, 1].min() for _ in range(NPERM)])
        rows.append(dict(test=f"scan {name}: best cut", value=cuts[int(obs[:, 1].argmin())], t=best,
                         p=np.mean(null <= best)))
    # naive single-cut permutation at 130 (what the p would be with no search)
    b130, t130 = hinge_t(rot, y, 130)
    null130 = np.array([hinge_t(rot, rng.permutation(y), 130)[1] for _ in range(NPERM)])
    rows.append(dict(test="single cut 130 (no search)", value=b130, t=t130, p=np.mean(null130 <= t130)))
    # influence of the slowest above-130 pitchers
    above = A[A.torso_rotation_br > 130].sort_values("y")
    for k in (1, 2, 3):
        keep = ~A.index.isin(above.index[:k])
        b, t = hinge_t(rot[keep], y[keep], 130)
        nullk = np.array([hinge_t(rot[keep], rng.permutation(y[keep]), 130)[1] for _ in range(NPERM)])
        rows.append(dict(test=f"cut 130 drop {k} slowest above", value=b, t=t, p=np.mean(nullk <= t)))
    # smooth nonlinearity
    lin = smf.ols("y ~ torso_rotation_br", A).fit()
    spl = smf.ols("y ~ cr(torso_rotation_br, df=3)", A).fit()
    f, p, _ = spl.compare_f_test(lin)
    rows.append(dict(test="spline df3 vs linear (F)", value=f, t=np.nan, p=p))
    rows.append(dict(test="linear slope (mph/deg)", value=lin.params["torso_rotation_br"], t=lin.tvalues.iloc[1],
                     p=lin.pvalues.iloc[1]))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(scan_rows).to_csv(OUT / "scan.csv", index=False)
    print(f"pitchers {len(A)}; above 130: {(rot > 130).sum()}, above 135: {(rot > 135).sum()}")
    for r in S.itertuples():
        print(f"{r.test:34s} value {r.value:+.3f}  t {r.t:+.2f}  p {r.p:.3f}")


if __name__ == "__main__":
    main()
