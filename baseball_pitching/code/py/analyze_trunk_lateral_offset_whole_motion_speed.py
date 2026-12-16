"""Does keeping the upper trunk laterally over the pelvis through the whole delivery relate to pitch speed?

Follow-up to analyze_trunk_over_pelvis_speed.py (same offset definition):
  lateral offset = thorax_prox - pelvis centre (mid rear_hip / lead_hip), lab y, throwing-arm side +
  (R: -y, L: +y; sign checked at BR with throwing vs glove shoulder y). landmarks.csv, not mirrored.

Composite metrics per pitch (cm):
  max3     = max |offset| over FP (fp_poi_time), MER_time, BR_time
  pkh_max  = max |offset| over PKH (pkh_time) -> BR_time
  pkh_mean = mean |offset| over PKH -> BR_time
  set_*    = same over recording start -> BR_time, only for pitches whose recording starts still
             (first 0.1 s: mean |pelvis-centre x speed| < STILL_V and mean |lead ankle z speed| < STILL_V,
             and PKH >= MIN_LEAD s after the start). There is no set event in the data set; this
             stillness screen is the stand-in and is reported as such.
  set_offset = signed offset at the first frame (set posture), set subset only.

Stats per metric: between-athlete r with speed on athlete means (athlete = session; bootstrap CI over
athletes), partial r controlling mass and height, body-adjusted speed difference of the smallest-offset
20 % of athletes vs the rest; within-athlete r on session-demeaned pitches.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "trunk_lateral_offset_whole_motion_outputs"
NB = 2000
STILL_V = 0.05   # m/s
MIN_LEAD = 0.3   # s between recording start and PKH
FS = 360


def resid(v, B):
    return v - B @ np.linalg.lstsq(B, v, rcond=None)[0]


def between(A, col, rng):
    a = A.dropna(subset=[col, "pitch_speed_mph", "session_mass_kg", "session_height_m"])
    x, y = a[col].to_numpy(), a["pitch_speed_mph"].to_numpy()
    B = np.column_stack([np.ones(len(a)), a["session_mass_kg"], a["session_height_m"]])
    r = stats.pearsonr(x, y)[0]
    pr = np.corrcoef(resid(x, B), resid(y, B))[0, 1]
    ys = resid(y, B)

    def contrast(i):
        low = x[i] <= np.quantile(x[i], 0.2)
        return ys[i][low].mean() - ys[i][~low].mean()

    boots, cb = [], []
    for _ in range(NB):
        i = rng.integers(0, len(a), len(a))
        if np.std(x[i]) > 0:
            boots.append(np.corrcoef(x[i], y[i])[0, 1])
            cb.append(contrast(i))
    return {"n_athletes": len(a), "r": r, "r_lo": np.percentile(boots, 2.5), "r_hi": np.percentile(boots, 97.5),
            "partial_r_body": pr, "smallest20_minus_rest_mph": contrast(np.arange(len(a))),
            "contrast_lo": np.percentile(cb, 2.5), "contrast_hi": np.percentile(cb, 97.5)}


def within(P, col):
    p = P.dropna(subset=[col, "pitch_speed_mph"])
    p = p[p.groupby("session")[col].transform("size") >= 2]
    dx = p[col] - p.groupby("session")[col].transform("mean")
    dy = p["pitch_speed_mph"] - p.groupby("session")["pitch_speed_mph"].transform("mean")
    r = np.corrcoef(dx, dy)[0, 1]
    df = len(p) - p["session"].nunique() - 1  # demeaning uses one df per athlete
    tval = r * np.sqrt(df / (1 - r ** 2))
    return {"n_pitches_within": len(p), "within_r": r, "within_p": 2 * stats.t.sf(abs(tval), df)}


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    pts = ["thorax_prox", "rear_hip", "lead_hip", "shoulder_jc", "glove_shoulder_jc"]
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "MER_time", "BR_time",
                             "lead_ankle_jc_z"] + [f"{p}_{a}" for p in pts for a in "xy"])
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session", "session_pitch", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    info = poi.merge(meta, on="session_pitch", validate="one_to_one").set_index("session_pitch")
    rows, skipped = [], []
    for sp, g in L.groupby("session_pitch"):
        ev = g[["pkh_time", "fp_poi_time", "MER_time", "BR_time"]].iloc[0]
        if sp not in info.index or ev.isna().any():
            skipped.append((sp, "missing event / metadata"))
            continue
        side = info.at[sp, "p_throws"]
        sgn = -1 if side == "R" else 1
        t = g["time"].to_numpy()
        pel_x = (g["rear_hip_x"] + g["lead_hip_x"]).to_numpy() / 2
        off = 100 * sgn * (g["thorax_prox_y"].to_numpy() - (g["rear_hip_y"] + g["lead_hip_y"]).to_numpy() / 2)
        if np.isnan(off).any():
            skipped.append((sp, "nan landmark"))
            continue
        sh = (g["shoulder_jc_y"] - g["glove_shoulder_jc_y"]).to_numpy()
        if np.sign(np.interp(ev["BR_time"], t, sh)) != sgn:
            raise ValueError(f"lateral sign check failed {sp}")
        pkh, fp, mer, br = ev
        r = {"session_pitch": sp, "p_throws": side}
        for name, te in [("fp", fp), ("mer", mer), ("br", br)]:
            r[f"offset_{name}_cm"] = np.interp(te, t, off)
        r["max3_cm"] = max(abs(r["offset_fp_cm"]), abs(r["offset_mer_cm"]), abs(r["offset_br_cm"]))
        w = (t >= pkh) & (t <= br)
        r["pkh_max_cm"] = np.abs(off[w]).max()
        r["pkh_mean_cm"] = np.abs(off[w]).mean()
        n0 = int(0.1 * FS)
        vx = np.abs(np.gradient(pel_x, t))[:n0].mean()
        vz = np.abs(np.gradient(g["lead_ankle_jc_z"].to_numpy(), t))[:n0].mean()
        still = (vx < STILL_V) and (vz < STILL_V) and (pkh - t[0] >= MIN_LEAD)
        r.update({"start_pelvis_vx": vx, "start_ankle_vz": vz, "start_to_pkh_s": pkh - t[0], "still_start": still})
        if still:
            w = t <= br
            r["set_max_cm"] = np.abs(off[w]).max()
            r["set_mean_cm"] = np.abs(off[w]).mean()
            r["set_offset_cm"] = off[0]
        rows.append(r)
    P = pd.DataFrame(rows).merge(info.reset_index(), on=["session_pitch", "p_throws"])
    P.to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(skipped, columns=["session_pitch", "reason"]).to_csv(OUT / "skipped.csv", index=False)

    metrics = ["max3_cm", "pkh_max_cm", "pkh_mean_cm", "set_max_cm", "set_mean_cm", "set_offset_cm"]
    num = metrics + ["pitch_speed_mph", "session_mass_kg", "session_height_m"]
    res = []
    for m in metrics:
        sub = P.dropna(subset=[m])
        A = sub.groupby("session")[num].mean()
        res.append({"metric": m, "n_pitches": len(sub), "athlete_mean_metric": A[m].mean(),
                    **between(A, m, rng), **within(sub, m)})
    R = pd.DataFrame(res)
    R.to_csv(OUT / "summary.csv", index=False)
    print(f"pitches {len(P)}, skipped {len(skipped)}, still-start {int(P.still_start.sum())} "
          f"pitches / {P[P.still_start].session.nunique()} athletes")
    print(R[["metric", "n_athletes", "athlete_mean_metric", "r", "r_lo", "r_hi", "partial_r_body",
             "smallest20_minus_rest_mph", "contrast_lo", "contrast_hi", "within_r", "within_p"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
