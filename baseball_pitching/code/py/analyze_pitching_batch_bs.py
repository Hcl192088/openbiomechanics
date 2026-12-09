"""Batch bs: within-pitcher reliability and attenuation ceilings for speed models.
Reuses predictor definitions from analyze_pitching_batch_w (within, 11) and _ae model_pitches.csv (between, 6)."""
import io, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import analyze_pitching_batch_w as W

HERE = Path(__file__).resolve().parent
OUT = HERE / "pitching_batch_bs_outputs"
OUT.mkdir(exist_ok=True)
Y = "pitch_speed_mph"

with contextlib.redirect_stdout(io.StringIO()):
    dw, _ = W.check_and_load()
db = pd.read_csv(HERE / "pitching_batch_ae_outputs" / "model_pitches.csv", dtype={"session_pitch": str})
print("within n", len(dw), "between n", len(db), "between cols", list(db.columns)[:12])
bpred = [c for c in ["session_height_m", "session_mass_kg", "stride_length", "grf_Nkg",
                     "max_pelvis_rotational_velo", "max_torso_rotational_velo"] if c in db.columns]
assert len(bpred) == 6 and Y in db.columns

def order(df):
    df = df.copy()
    df["po"] = df["session_pitch"].str.split("_").str[-1].astype(int)
    return df.sort_values(["session", "po"])

def icc1(df, c):
    g = df.groupby("session")[c]
    n = g.size(); k = len(n); N = n.sum()
    m = g.mean(); gm = df[c].mean()
    msb = (n * (m - gm) ** 2).sum() / (k - 1)
    msw = ((df[c] - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    nbar = N / k
    return icc, np.sqrt(msw), (msb - msw) / msb if msb > 0 else np.nan, n0, nbar, msb, msw

def nb_r(df, c):
    d = df[c] - df.groupby("session")[c].transform("mean")
    d = d.where(df.groupby("session")[c].transform("size") > 1)
    xs, ms, lag_a, lag_b = [], [], [], []
    for _, g in df.assign(d=d).groupby("session"):
        v = g["d"].to_numpy(); po = g["po"].to_numpy()
        if len(v) < 2: continue
        for i in range(len(v)):
            nb = [v[j] for j in (i - 1, i + 1) if 0 <= j < len(v) and abs(po[j] - po[i]) <= 2]
            if len(nb) == 2:
                xs.append(v[i]); ms.append(np.mean(nb))
        for i in range(len(v) - 1):
            if po[i + 1] - po[i] <= 2: lag_a.append(v[i]); lag_b.append(v[i + 1])
    r = np.corrcoef(xs, ms)[0, 1]
    lag = np.corrcoef(lag_a, lag_b)[0, 1]
    # null: shuffle pitch order inside session (centering alone makes neighbours negatively correlated, ~ -1/(n-1))
    rng = np.random.default_rng(0)
    groups = [g[c].to_numpy(float) for _, g in df.groupby("session") if len(g) >= 3]
    nulls = []
    for _ in range(200):
        a, b = [], []
        for v in groups:
            v = rng.permutation(v); v = v - v.mean()
            for i in range(1, len(v) - 1): a.append(v[i]); b.append((v[i - 1] + v[i + 1]) / 2)
        nulls.append(np.corrcoef(a, b)[0, 1])
    null = float(np.mean(nulls)); sd = float(np.std(nulls))
    f = lambda p: p / np.sqrt((1 + p) / 2) - r
    rel = brentq(f, 1e-6, 1.0) if 0 < r < 1 else (0.0 if r <= 0 else 1.0)
    return r, lag, rel, len(xs), null, sd

def within_r(df, c):
    dx = df[c] - df.groupby("session")[c].transform("mean")
    dy = df[Y] - df.groupby("session")[Y].transform("mean")
    return np.corrcoef(dx, dy)[0, 1]

def between_r(df, c):
    m = df.groupby("session")[[c, Y]].mean()
    return np.corrcoef(m[c], m[Y])[0, 1]

dw = order(dw); db = order(db)
ys = icc1(dw, Y)
rows = []
yr, ylag, yrel, yn, ynull, ysd = nb_r(dw, Y)
# speed (within dataset)
print(f"speed(w): ICC1={ys[0]:.3f} within SD={ys[1]:.3f}")
yb = icc1(db, Y)
print(f"speed(b): ICC1={yb[0]:.3f} within SD={yb[1]:.3f} nbar={yb[4]:.2f}")
rel_ymean = yb[0] * yb[4] / (1 + (yb[4] - 1) * yb[0])  # Spearman-Brown ICC(k)
# rounding noise
round_sd = 0.1 / np.sqrt(12)
sd_w = ys[1]
noise = {a: (a, 1 - np.sqrt(max(sd_w**2 - a**2 - round_sd**2, 0)) / sd_w) for a in (0.0, 0.2, 0.3, 0.4)}

def block(df, preds, level, ybundle, yrel_single, rel_ymean_):
    for c in preds:
        ic, wsd, _, n0, nbar, msb, msw = icc1(df, c)
        r_nb, lag, rel, n, null, nsd = nb_r(df, c)
        rec = dict(level=level, var=c, icc1=ic, within_sd=wsd, nb_r=r_nb, null_nb_r=null, nb_excess=r_nb-null, nb_excess_z=(r_nb-null)/nsd, n_nb=n)
        wr = within_r(df, c)
        rec["obs_within_r"] = wr
        rec["min_relx_needed_ry075"] = wr**2 / 0.752   # reliability of x needed for true r=1 when speed within-rel=0.75 (radar SD 0.3)
        for rx in (1.0, 0.5, 0.25):
            rec[f"disatt_r_relx{rx}"] = abs(wr) / np.sqrt(rx * 0.752)
        if ic < 0.999:
            rel_m = ic * nbar / (1 + (nbar - 1) * ic)
            br = between_r(df, c)
            rec.update(obs_between_r=br, ceil_between_r=np.sqrt(rel_m * rel_ymean_),
                       ratio_between=abs(br) / np.sqrt(rel_m * rel_ymean_))
        rows.append(rec)

block(dw, W.PREDICTORS, "within_model_11", None, yrel, rel_ymean)
block(db, bpred, "between_model_6", None, yrel, rel_ymean)
res = pd.DataFrame(rows)
res.to_csv(OUT / "predictor_reliability.csv", index=False)
spd = pd.DataFrame([dict(sample="within_402", icc1=ys[0], within_sd=ys[1], nb_r=yr, lag1_r=ylag, n_pitches=len(dw), n_sessions=dw.session.nunique()),
                    dict(sample="between_403", icc1=yb[0], within_sd=yb[1], rel_session_mean=rel_ymean, n_pitches=len(db), n_sessions=db.session.nunique())])
spd.to_csv(OUT / "speed_summary.csv", index=False)
pd.DataFrame([dict(assumed_radar_sd_mph=a, rounding_sd=round_sd, within_sd=sd_w, true_within_sd=np.sqrt(max(sd_w**2 - a**2 - round_sd**2, 0)),
                   max_within_R2=(1 - (a**2 + round_sd**2) / sd_w**2)) for a in (0, 0.2, 0.3, 0.4)]).to_csv(OUT / "speed_noise_scenarios.csv", index=False)
spd["null_nb_r"] = [ynull, np.nan]; spd["nb_excess_z"] = [(yr - ynull) / ysd, np.nan]
spd.to_csv(OUT / "speed_summary.csv", index=False)
pd.set_option("display.width", 250)
print("speed nb_r", round(yr,3), "null", round(ynull,3), "z", round((yr-ynull)/ysd,1))
print(res.round(3)[res.level=="within_model_11"][["var","icc1","within_sd","nb_r","null_nb_r","nb_excess_z","obs_within_r","min_relx_needed_ry075","disatt_r_relx0.5"]].to_string(index=False))
print(res.round(3)[res.level=="between_model_6"][["var","icc1","obs_between_r","ceil_between_r","ratio_between"]].to_string(index=False))
print("rel speed session mean", round(rel_ymean, 3), "rounding sd", round(round_sd, 3))
print(pd.read_csv(OUT / "speed_noise_scenarios.csv").round(3).to_string(index=False))
