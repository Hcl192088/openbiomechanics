"""Why does max HSS explain speed in FP pelvis 30-40 deg but not <30 deg?  (follow-up to analyze_hss_by_pelvis_band.py)

Pitcher means (100).  FP = fp_poi_time.  HSS = POI max_rotation_hip_shoulder_separation.
1. Noise check: is the band pattern stable?  (a) bootstrap pitchers, how often is 30-40 the top-R^2 band and
   how often is R^2(30-40) - R^2(<30) >= observed; (b) permutation: shuffle band labels, P(max-min R^2 >= obs);
   (c) cutpoint sensitivity: shift edges +-5 deg.
2. Late-rotation explanation (proposed 2026-12-07, untested): if <30 deg pitchers can't use HSS because their
   pelvis turns late, then (a) speed ~ HSS * w_m20f should show a positive interaction overall, and
   (b) within <30, the HSS slope should rise after adjusting w_m20f.  w_m20f = pelvis_velo_z 20 frames before FP
   (from early_pelvis_rotation_separation_outputs/per_pitch.csv).
3. Composition: within each band, speed ~ pelvis_rotation_fp + torso_rotation_fp (standardised) and SD of each.
Outputs: hss_band_mechanism_outputs/{noise.csv, late_rotation.csv, composition.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "hss_band_mechanism_outputs"
NB = 5000


def r2_by_band(A, edges):
    b = np.digitize(A.pelvis.to_numpy(), edges)
    out = []
    for k in range(len(edges) + 1):
        m = b == k
        out.append(np.corrcoef(A.hss.to_numpy()[m], A.speed.to_numpy()[m])[0, 1] ** 2 if m.sum() > 3 else np.nan)
    return np.array(out)


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "max_rotation_hip_shoulder_separation",
                                                            "pelvis_rotation_fp", "torso_rotation_fp"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph"])
    w20 = pd.read_csv(HERE / "early_pelvis_rotation_separation_outputs/per_pitch.csv",
                      usecols=["session_pitch", "w_m20f"])
    P = poi.merge(meta, on="session_pitch", validate="one_to_one").merge(w20, on="session_pitch", validate="one_to_one")
    A = P.drop(columns="session_pitch").groupby("session").mean().rename(columns={
        "max_rotation_hip_shoulder_separation": "hss", "pelvis_rotation_fp": "pelvis",
        "torso_rotation_fp": "torso", "pitch_speed_mph": "speed"})
    rng = np.random.default_rng(1)

    # 1. noise
    obs = r2_by_band(A, [30, 40])
    gap_obs, spread_obs = obs[1] - obs[0], np.nanmax(obs) - np.nanmin(obs)
    top, ge = 0, 0
    for _ in range(NB):
        s = A.iloc[rng.integers(0, len(A), len(A))]
        r = r2_by_band(s, [30, 40])
        top += np.nanargmax(r) == 1
        ge += (r[1] - r[0]) <= 0
    perm = 0
    for _ in range(NB):
        s = A.assign(pelvis=rng.permutation(A.pelvis.to_numpy()))
        r = r2_by_band(s, [30, 40])
        perm += (np.nanmax(r) - np.nanmin(r)) >= spread_obs
    rows = [dict(test="observed R2 <30/30-40/>40", value=str(np.round(obs * 100, 1))),
            dict(test="bootstrap P(30-40 is top band)", value=top / NB),
            dict(test="bootstrap P(R2 30-40 <= R2 <30)", value=ge / NB),
            dict(test="permutation P(spread >= observed)", value=perm / NB)]
    for lo, hi in [(25, 35), (25, 40), (30, 45), (35, 45), (28, 38), (32, 42)]:
        rows.append(dict(test=f"cutpoints {lo}/{hi} R2 %", value=str(np.round(r2_by_band(A, [lo, hi]) * 100, 1))))
    pd.DataFrame(rows).to_csv(OUT / "noise.csv", index=False)
    for r in rows:
        print("1", r["test"], r["value"])

    # 2. late rotation
    z = (A - A.mean()) / A.std()
    m = smf.ols("speed ~ hss * w_m20f", z).fit()
    lr = [dict(model="all: speed ~ hss*w_m20f", term="hss:w_m20f", beta=m.params["hss:w_m20f"],
               p=m.pvalues["hss:w_m20f"])]
    m = smf.ols("speed ~ hss * pelvis", z).fit()
    lr.append(dict(model="all: speed ~ hss*pelvis", term="hss:pelvis", beta=m.params["hss:pelvis"],
                   p=m.pvalues["hss:pelvis"]))
    lt = A[A.pelvis < 30]
    zl = (lt - lt.mean()) / lt.std()
    for f in ["speed ~ hss", "speed ~ hss + w_m20f"]:
        m = smf.ols(f, zl).fit()
        lr.append(dict(model=f"<30: {f}", term="hss", beta=m.params["hss"], p=m.pvalues["hss"]))
    lr.append(dict(model="mean w_m20f <30 / >=30", term="", beta=lt.w_m20f.mean(),
                   p=A[A.pelvis >= 30].w_m20f.mean()))
    pd.DataFrame(lr).to_csv(OUT / "late_rotation.csv", index=False)
    for r in lr:
        print("2", r["model"], r["term"], round(r["beta"], 2), round(r["p"], 3))

    # 3. composition
    co = []
    A["band"] = pd.cut(A.pelvis, [-np.inf, 30, 40, np.inf], labels=["lt30", "30_40", "gt40"], right=False)
    for b, g in A.groupby("band", observed=True):
        zg = (g[["speed", "pelvis", "torso", "hss"]] - g[["speed", "pelvis", "torso", "hss"]].mean()) / \
            g[["speed", "pelvis", "torso", "hss"]].std()
        m = smf.ols("speed ~ pelvis + torso", zg).fit()
        co.append(dict(band=b, n=len(g), sd_pelvis=g.pelvis.std(), sd_torso=g.torso.std(), sd_hss=g.hss.std(),
                       r_hss_torso=g.hss.corr(g.torso), beta_pelvis=m.params["pelvis"], p_pelvis=m.pvalues["pelvis"],
                       beta_torso=m.params["torso"], p_torso=m.pvalues["torso"], r_torso_speed=g.torso.corr(g.speed)))
    co = pd.DataFrame(co)
    co.to_csv(OUT / "composition.csv", index=False)
    for r in co.itertuples():
        print(f"3 {r.band} n={r.n} SD pel {r.sd_pelvis:.1f} tor {r.sd_torso:.1f} hss {r.sd_hss:.1f} "
              f"r(hss,torso) {r.r_hss_torso:+.2f} b_pel {r.beta_pelvis:+.2f} (p {r.p_pelvis:.2f}) "
              f"b_tor {r.beta_torso:+.2f} (p {r.p_torso:.2f}) r(torso,speed) {r.r_torso_speed:+.2f}")


if __name__ == "__main__":
    main()
