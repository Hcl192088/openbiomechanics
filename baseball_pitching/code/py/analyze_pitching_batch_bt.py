"""BT: how much of between-pitcher speed is explained? Nested blocks, leave-one-pitcher-out CV.

All predictors are pre-stated and reuse the exact per-pitch outputs of their source scripts
(see SOURCES). Unit = pitcher (session mean). Bootstrap = pitchers, 2000 draws, seed 0.
"""
import numpy as np
import pandas as pd
from pathlib import Path

PY = Path(__file__).resolve().parent
DATA = PY.parents[1] / "data"
OUT = PY / "pitching_batch_bt_outputs"
ID, SPEED = "session_pitch", "pitch_speed_mph"

# name -> (source script, file, column)
SOURCES = {
    "height_m": ("metadata session_height_m", None, None),
    "mass_kg": ("metadata session_mass_kg", None, None),
    "stride_length": ("poi stride_length (batch_ae)", None, None),
    "grf_Nkg": ("batch_ae: lead_grf_mag_max / session_mass_kg", None, None),
    "pelvis_peak_velo": ("poi max_pelvis_rotational_velo (batch_ae)", None, None),
    "torso_peak_velo": ("poi max_torso_rotational_velo (batch_ae)", None, None),
    "glove_abd_br": ("analyze_pitching_batch_bj.py q209", "pitching_batch_bj_outputs/q209_br_glove_shoulder_abduction_speed_pitches.csv", "br_glove_abd_deg"),
    "shoulder_absorb": ("analyze_pitching_batch_bj.py q210 (OUTCOME-SIDE)", "pitching_batch_bj_outputs/q210_post_release_shoulder_absorption_speed_pitches.csv", "post_br_shoulder_absorb_J_kg"),
    "lead_ankle_fp": ("analyze_pitching_batch_bh.py q202", "pitching_batch_bh_outputs/q202_fp_lead_ankle_speed_pitches.csv", "fp_lead_ankle_deg"),
    "avg_close": ("analyze_external_hss_claims.py item3 via batch_ghi (max separation to BR)", "pitching_batch_i_outputs/per_pitch.csv", "avg_close"),
    "early_pelvis_w20": ("analyze_early_pelvis_rotation_separation.py w_m20f", "early_pelvis_rotation_separation_outputs/per_pitch.csv", "w_m20f"),
    "front_hip_work": ("analyze_pitching_batch_q.py airborne work_j_kg", "pitching_batch_q_outputs/airborne_per_pitch.csv", "work_j_kg"),
    "pelvis_tilt_fp": ("analyze_pitching_batch_bf.py q193", "pitching_batch_bf_outputs/q193_fp_pelvis_tilt_speed_pitches.csv", "pelvis_anterior_tilt_fp"),
    "lead_knee_br": ("analyze_pitching_batch_bj.py q212", "pitching_batch_bj_outputs/q212_br_lead_knee_speed_pitches.csv", "br_lead_knee_deg"),
}
A = ["height_m", "mass_kg"]
B = A + ["stride_length", "grf_Nkg", "pelvis_peak_velo", "torso_peak_velo"]
NEW = ["glove_abd_br", "shoulder_absorb", "lead_ankle_fp", "avg_close",
       "early_pelvis_w20", "front_hip_work", "pelvis_tilt_fp", "lead_knee_br"]
C = B + NEW
C_NOABS = [c for c in C if c != "shoulder_absorb"]
C_STRICT = [c for c in C_NOABS if c != "avg_close"]
MODELS = {"A body": A, "B +existing": B, "C +later findings": C,
          "C minus absorption": C_NOABS, "C minus absorption & closing": C_STRICT}


def build():
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", dtype={ID: str},
                      usecols=[ID, "session", SPEED, "stride_length", "lead_grf_mag_max",
                               "max_pelvis_rotational_velo", "max_torso_rotational_velo"]).set_index(ID)
    meta = pd.read_csv(DATA / "metadata.csv", dtype={ID: str},
                       usecols=[ID, "session_mass_kg", "session_height_m"]).set_index(ID)
    assert len(poi) == 411 and poi.session.nunique() == 100 and poi.index.is_unique
    d = poi.join(meta)
    d["mass_kg"], d["height_m"] = d.session_mass_kg, d.session_height_m
    d["grf_Nkg"] = d.lead_grf_mag_max / d.session_mass_kg
    d["pelvis_peak_velo"] = d.max_pelvis_rotational_velo
    d["torso_peak_velo"] = d.max_torso_rotational_velo
    for name, (_, f, col) in SOURCES.items():
        if f is None:
            continue
        s = pd.read_csv(PY / f, dtype={ID: str}, usecols=[ID, col]).set_index(ID)[col]
        assert s.index.is_unique
        d[name] = s.reindex(d.index)
    miss = d[list(SOURCES)].isna().sum()
    print("missing pitches per predictor:", {k: int(v) for k, v in miss.items() if v})
    means = d.groupby("session")[[SPEED, *SOURCES]].mean()
    complete = means.dropna()
    print("pitchers total/complete:", len(means), len(complete))
    return d, complete


def fit_std(x, y):
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / sd
    beta = np.linalg.lstsq(np.c_[np.ones(len(z)), z], y, rcond=None)[0]
    return mu, sd, beta


def loo(x, y):
    pred, base = np.empty(len(y)), np.empty(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu, sd, beta = fit_std(x[tr], y[tr])
        pred[i] = beta[0] + ((x[i] - mu) / sd) @ beta[1:]
        base[i] = y[tr].mean()
    return pred, base


def r2(y, p, b, idx):
    return 1 - ((y[idx] - p[idx]) ** 2).sum() / ((y[idx] - b[idx]) ** 2).sum()


def vif(x):
    z = (x - x.mean(0)) / x.std(0)
    out = []
    for j in range(z.shape[1]):
        o = np.delete(z, j, axis=1)
        res = z[:, j] - o @ np.linalg.lstsq(o, z[:, j], rcond=None)[0]
        out.append(1 / (res @ res / (z[:, j] @ z[:, j])))
    return np.array(out)


def main():
    OUT.mkdir(exist_ok=True)
    _, m = build()
    pd.DataFrame([(k, v[0], v[2]) for k, v in SOURCES.items()],
                 columns=["predictor", "source", "column"]).to_csv(OUT / "predictor_sources.csv", index=False)
    y = m[SPEED].to_numpy()
    n = len(y)
    allidx = np.arange(n)
    rng = np.random.default_rng(0)
    draws = [rng.integers(n, size=n) for _ in range(2000)]
    preds, rows = {}, []
    for name, cols in MODELS.items():
        x = m[cols].to_numpy()
        p, b = loo(x, y)
        preds[name] = (p, b)
        boot = np.array([r2(y, p, b, d) for d in draws])
        mu, sd, beta = fit_std(x, y)
        fitted = beta[0] + ((x - mu) / sd) @ beta[1:]
        rows.append(dict(model=name, k=len(cols), cv_r2=r2(y, p, b, allidx), lo=np.quantile(boot, .025),
                         hi=np.quantile(boot, .975), rmse=np.sqrt(np.mean((y - p) ** 2)),
                         insample_r2=1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                         max_vif=vif(x).max()))
    res = pd.DataFrame(rows)
    pairs = [("B +existing", "A body"), ("C +later findings", "B +existing"),
             ("C minus absorption", "B +existing"), ("C minus absorption & closing", "B +existing"),
             ("C +later findings", "C minus absorption")]
    inc = []
    for name, ref in pairs:
        diff = np.array([r2(y, *preds[name], d) - r2(y, *preds[ref], d) for d in draws])
        inc.append(dict(model=name, vs=ref, increment=r2(y, *preds[name], allidx) - r2(y, *preds[ref], allidx),
                        lo=np.quantile(diff, .025), hi=np.quantile(diff, .975)))
    inc = pd.DataFrame(inc)
    coef_rows = []
    for name in ("B +existing", "C +later findings", "C minus absorption"):
        cols = MODELS[name]
        x = m[cols].to_numpy()
        _, _, beta = fit_std(x, y)
        bs = np.array([fit_std(x[d], y[d])[2][1:] / y[d].std() for d in draws])
        v = vif(x)
        for j, c in enumerate(cols):
            coef_rows.append(dict(model=name, term=c, std_beta=beta[1 + j] / y.std(),
                                  lo=np.quantile(bs[:, j], .025), hi=np.quantile(bs[:, j], .975), vif=v[j]))
    coefs = pd.DataFrame(coef_rows)
    res.to_csv(OUT / "block_cv_summary.csv", index=False)
    inc.to_csv(OUT / "block_increments.csv", index=False)
    coefs.to_csv(OUT / "block_coefficients.csv", index=False)
    pd.DataFrame({"session": m.index, SPEED: y,
                  **{f"pred_{k}": v[0] for k, v in preds.items()}}).to_csv(OUT / "pitcher_predictions.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(inc.round(3).to_string(index=False))
    print(coefs[coefs.model == "C +later findings"].round(2).to_string(index=False))
    print("pitcher speed SD mph:", round(y.std(ddof=1), 2))


if __name__ == "__main__":
    main()
