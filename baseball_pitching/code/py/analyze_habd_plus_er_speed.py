"""Does adding shoulder external rotation to horizontal abduction improve
explained variance of pitch speed?

Between-pitcher: session means (equal weight), control body mass + height.
Within-pitcher: pitch values minus session mean.
Metrics: R2, adjusted R2, repeated 10-fold CV R2 (folds by session),
increment of ER over HABD with session bootstrap 95% CI.

Columns (POI):
  shoulder_horizontal_abduction_fp / max_shoulder_horizontal_abduction : Horizontal Ab (+)/Adduction (-)
  shoulder_external_rotation_fp / max_shoulder_external_rotation       : External (+)/Internal (-)
Output: code/py/habd_plus_er_speed_outputs/
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "habd_plus_er_speed_outputs"
OUT.mkdir(exist_ok=True)

poi = pd.read_csv(ROOT / "data/poi/poi_metrics.csv")
meta = pd.read_csv(ROOT / "data/metadata.csv",
                   usecols=["session_pitch", "session_mass_kg", "session_height_m"])
df = poi.merge(meta, on="session_pitch", how="left")

HABD_FP, HABD_MAX = "shoulder_horizontal_abduction_fp", "max_shoulder_horizontal_abduction"
ER_FP, ER_MAX = "shoulder_external_rotation_fp", "max_shoulder_external_rotation"
BODY = ["session_mass_kg", "session_height_m"]
Y = "pitch_speed_mph"
need = [Y, HABD_FP, HABD_MAX, ER_FP, ER_MAX] + BODY
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"missing columns: {missing}")
df = df.dropna(subset=need)

MODELS = {
    "body": [],
    "habd_fp": [HABD_FP],
    "er_max": [ER_MAX],
    "habd_fp+er_max": [HABD_FP, ER_MAX],
    "habd_fp+er_fp": [HABD_FP, ER_FP],
    "habd_fp+er_fp+er_max": [HABD_FP, ER_FP, ER_MAX],
    "habd_max": [HABD_MAX],
    "habd_max+er_max": [HABD_MAX, ER_MAX],
}


def ols_r2(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ b
    return 1 - res @ res / ((y - y.mean()) @ (y - y.mean())), b


def cv_r2(X, y, groups, rng, reps=20, k=10):
    ug = np.unique(groups)
    out = []
    for _ in range(reps):
        perm = rng.permutation(ug)
        fold_of = {g: i % k for i, g in enumerate(perm)}
        f = np.array([fold_of[g] for g in groups])
        pred = np.empty(len(y))
        for i in range(k):
            tr, te = f != i, f == i
            X1 = np.column_stack([np.ones(tr.sum()), X[tr]])
            b, *_ = np.linalg.lstsq(X1, y[tr], rcond=None)
            pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ b
        out.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean(out))


rng = np.random.default_rng(0)
rows = []

# ---------- between-pitcher ----------
sess = df.groupby("session")[need].mean().reset_index()
yb = sess[Y].to_numpy()
gb = sess["session"].to_numpy()
for name, cols in MODELS.items():
    X = sess[BODY + cols].to_numpy()
    r2, b = ols_r2(X, yb)
    n, p = X.shape
    rows.append(dict(level="between", model=name, n=n, r2=r2,
                     adj_r2=1 - (1 - r2) * (n - 1) / (n - p - 1),
                     cv_r2=cv_r2(X, yb, gb, rng)))

# ---------- within-pitcher ----------
w = df.copy()
for c in [Y, HABD_FP, HABD_MAX, ER_FP, ER_MAX]:
    w[c] = w[c] - w.groupby("session")[c].transform("mean")
yw = w[Y].to_numpy()
gw = w["session"].to_numpy()
for name, cols in MODELS.items():
    if not cols:
        continue
    X = w[cols].to_numpy()
    r2, _ = ols_r2(X, yw)
    n, p = X.shape
    rows.append(dict(level="within", model=name, n=n, r2=r2,
                     adj_r2=1 - (1 - r2) * (n - 1) / (n - p - 1),
                     cv_r2=cv_r2(X, yw, gw, rng)))

res = pd.DataFrame(rows)
res.to_csv(OUT / "model_fit.csv", index=False)

# ---------- bootstrap increment of ER over HABD (between) ----------
PAIRS = [("habd_fp", "habd_fp+er_max"), ("habd_fp", "habd_fp+er_fp+er_max"),
         ("habd_max", "habd_max+er_max"), ("er_max", "habd_fp+er_max")]
boot = {pr: [] for pr in PAIRS}
B = 2000
for _ in range(B):
    s = sess.iloc[rng.integers(0, len(sess), len(sess))]
    ys = s[Y].to_numpy()
    for a, c in PAIRS:
        ra, _ = ols_r2(s[BODY + MODELS[a]].to_numpy(), ys)
        rc, _ = ols_r2(s[BODY + MODELS[c]].to_numpy(), ys)
        boot[(a, c)].append(rc - ra)
inc_rows = []
for (a, c), v in boot.items():
    ra = res.query("level=='between' and model==@a").iloc[0]
    rc = res.query("level=='between' and model==@c").iloc[0]
    inc_rows.append(dict(base=a, full=c, d_r2=rc.r2 - ra.r2,
                         ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5),
                         d_cv_r2=rc.cv_r2 - ra.cv_r2))
inc = pd.DataFrame(inc_rows)
inc.to_csv(OUT / "er_increment_between.csv", index=False)

# standardized coefficients of joint model (between)
Z = sess[BODY + [HABD_FP, ER_MAX]]
Z = (Z - Z.mean()) / Z.std()
_, b = ols_r2(Z.to_numpy(), yb)
corr = sess[[HABD_FP, ER_FP, ER_MAX]].corr()

print(f"n pitchers={len(sess)}, pitches={len(df)}")
print(res.round(3).to_string(index=False))
print(inc.round(3).to_string(index=False))
print(f"joint mph/SD: habd_fp={b[3]:+.2f}, er_max={b[4]:+.2f}; "
      f"r(habd_fp,er_max)={corr.loc[HABD_FP, ER_MAX]:+.2f}, "
      f"r(habd_fp,er_fp)={corr.loc[HABD_FP, ER_FP]:+.2f}")
