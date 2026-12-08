"""Elbow ahead of the throwing shoulder in the lab frame (toward home plate) vs pitch speed (2026-12-08).

Earlier work (analyze_tread_plane_components_speed.py) measured 'elbow ahead' relative to the shoulder line (a
trunk-referenced angle).  This asks the absolute version: lab +x points to home plate for every pitch (no mirroring
needed for x), so
  elbow_lead_cm = 100 * (elbow_jc_x - shoulder_jc_x)   (+ = elbow closer to home than the throwing shoulder)
at BR (BR_time) and MER (MER_time), nearest 360 Hz frame.
Speed: between (pitcher means; bootstrap r, partial | mass + height, and | mass + height + torso anterior tilt at the
same event from POI), within (mixed model, pitcher random intercept, within-centred predictor).
Also: speed of pitchers whose mean elbow_lead > 0 vs <= 0 at BR.
Output: elbow_ahead_lab_x_outputs/{per_pitch.csv, speed.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_shoulder_transfer_within_cues import mixed
from recompute_transfer_torso_pkh_br import partial

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "elbow_ahead_lab_x_outputs"
NB = 2000


def per_pitch():
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "MER_time", "BR_time", "elbow_jc_x", "shoulder_jc_x"])
    rows = []
    for sp, g in L.groupby("session_pitch"):
        mer, br = g[["MER_time", "BR_time"]].iloc[0]
        if np.isnan([mer, br]).any():
            continue
        t = g.time.to_numpy()
        d = 100 * (g.elbow_jc_x.to_numpy() - g.shoulder_jc_x.to_numpy())
        rows.append(dict(session_pitch=sp, elbow_lead_mer=d[np.argmin(np.abs(t - mer))],
                         elbow_lead_br=d[np.argmin(np.abs(t - br))]))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    P = per_pitch()
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["session_pitch", "session", "pitch_speed_mph",
                                                       "session_mass_kg", "session_height_m"])
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "torso_anterior_tilt_mer",
                                                             "torso_anterior_tilt_br"])
    P = P.merge(meta, on="session_pitch").merge(poi, on="session_pitch")
    P.to_csv(OUT / "per_pitch.csv", index=False)
    A = P.groupby("session").mean(numeric_only=True)
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    rows = []
    for ev in ["mer", "br"]:
        x = f"elbow_lead_{ev}"
        a, b = A[x].to_numpy(), A.pitch_speed_mph.to_numpy()
        rb = [np.corrcoef(a[i], b[i])[0, 1] for i in idx]
        slope = np.polyfit(a, b, 1)[0]
        w = mixed(P, "pitch_speed_mph", x)
        rows.append(dict(event=ev, n_pitch=len(P), n_pitcher=len(A), median_cm=P[x].median(),
                         q25=P[x].quantile(.25), q75=P[x].quantile(.75), frac_ahead=(P[x] > 0).mean(),
                         btw_r=np.corrcoef(a, b)[0, 1], btw_lo=np.quantile(rb, .025), btw_hi=np.quantile(rb, .975),
                         btw_mph_per_10cm=10 * slope,
                         btw_partial_mh=partial(A, x, "pitch_speed_mph", ["session_mass_kg", "session_height_m"]),
                         btw_partial_mh_tilt=partial(A, x, "pitch_speed_mph", ["session_mass_kg", "session_height_m",
                                                                               f"torso_anterior_tilt_{ev}"]),
                         r_tilt=A[x].corr(A[f"torso_anterior_tilt_{ev}"]),
                         within_r=w["within_r"], within_mph_per_sd=w["per_sd"], within_lo=w["lo"],
                         within_hi=w["hi"], within_p=w["p"], within_sd_cm=w["x_within_sd"]))
    R = pd.DataFrame(rows)
    ahead = A.elbow_lead_br > 0
    R["br_speed_ahead_minus_behind"] = A.pitch_speed_mph[ahead].mean() - A.pitch_speed_mph[~ahead].mean()
    R["br_n_pitchers_ahead"] = int(ahead.sum())
    R.to_csv(OUT / "speed.csv", index=False)
    for r in R.itertuples():
        print(f"{r.event.upper():3s} elbow lead median {r.median_cm:+.1f} cm [{r.q25:+.1f},{r.q75:+.1f}], ahead "
              f"{r.frac_ahead:.0%} | btw r {r.btw_r:+.2f} [{r.btw_lo:+.2f},{r.btw_hi:+.2f}] ({r.btw_mph_per_10cm:+.2f}"
              f" mph/10cm) |m,h {r.btw_partial_mh:+.2f} |m,h,tilt {r.btw_partial_mh_tilt:+.2f} (r tilt "
              f"{r.r_tilt:+.2f}) | within {r.within_mph_per_sd:+.2f} mph/SD({r.within_sd_cm:.1f}cm) "
              f"[{r.within_lo:+.2f},{r.within_hi:+.2f}] p {r.within_p:.3f}")
    print(f"BR pitchers mean-ahead {R.br_n_pitchers_ahead.iloc[0]}/{len(A)}, speed ahead-behind "
          f"{R.br_speed_ahead_minus_behind.iloc[0]:+.2f} mph")


if __name__ == "__main__":
    main()
