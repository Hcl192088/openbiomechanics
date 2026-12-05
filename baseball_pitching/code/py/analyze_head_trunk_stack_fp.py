"""Is the head / upper trunk stacked over the pelvis at foot plant?  Relation to the qualitative
`hip_extension` label (experiments/qualitative_mechanics/labels.csv) and to pitch speed.

FP = fp_poi_time. Raw C3D markers (360 Hz, metres, lab +x toward home, +z up; not mirrored for LHP):
  pelvis = mean(LASI, RASI, LPSI, RPSI)
  head   = mean(LFHD, RFHD, LBHD, RBHD)
  upper  = mean(C7, CLAV)  (upper-trunk centre)
Offsets (cm) of head / upper relative to pelvis: forward = lab x (+ toward home);
arm_side = lab y converted to throwing-arm side + (-y for RHP, +y for LHP);
horiz = sqrt(forward^2 + arm_side^2) = distance from being directly above the pelvis.

Alignment checks against landmarks.csv (stop if they fail):
  - C3D pelvis-marker centre vs mid(rear_hip, lead_hip) horizontal position at fp_poi_time, median |diff|
  - C3D frame count and start/end time (t = frame / 360 s) identical to landmarks.csv for every pitch.
    (A velocity-matching lag search was tried and rejected: hip-JC and marker-centre velocities differ during
    pelvis rotation, so it gave scattered spurious lags.)
Label check: non-skipped good / bad pitches, AUC (P(good > bad)) with Mann-Whitney p.
Speed: between-athlete r on athlete means (bootstrap CI), partial for mass + height, within-athlete r.
Outputs: head_trunk_stack_fp_outputs/{per_pitch.csv, summary.csv}
"""
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
LAB = ROOT.parent / "experiments/qualitative_mechanics/labels.csv"
OUT = HERE / "head_trunk_stack_fp_outputs"
NB = 2000
GROUPS = {"pelvis": ["LASI", "RASI", "LPSI", "RPSI"], "head": ["LFHD", "RFHD", "LBHD", "RBHD"],
          "upper": ["C7", "CLAV"]}


def c3d_points(path):
    c = ezc3d.c3d(str(path))
    if c["parameters"]["POINT"]["UNITS"]["value"][0] != "m":
        raise ValueError(f"unexpected units in {path}")
    lab = [str(s).strip() for s in c["parameters"]["POINT"]["LABELS"]["value"]]
    pts = c["data"]["points"][:3]
    fps = float(c["header"]["points"]["frame_rate"])
    t = (np.arange(pts.shape[2]) + int(c["header"]["points"]["first_frame"])) / fps
    out = {}
    for g, names in GROUPS.items():
        missing = [n for n in names if n not in lab]
        if missing:
            return None, f"missing markers {missing}"
        out[g] = np.nanmean(np.stack([pts[:, lab.index(n), :].T for n in names]), axis=0)  # (frames, 3)
    return (t, out), None


def main():
    OUT.mkdir(exist_ok=True)
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "p_throws"])
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["user", "session", "session_pitch", "filename_new",
                                                       "pitch_speed_mph", "session_mass_kg", "session_height_m"])
    L = pd.read_csv(DATA / "full_sig/landmarks.csv",
                    usecols=["session_pitch", "time", "fp_poi_time", "rear_hip_x", "rear_hip_y",
                             "lead_hip_x", "lead_hip_y"])
    info = poi.merge(meta, on="session_pitch", validate="one_to_one").set_index("session_pitch")
    rows, skipped, lags, dpos = [], [], [], []
    for sp, g in L.groupby("session_pitch"):
        fp = g["fp_poi_time"].iloc[0]
        if sp not in info.index or pd.isna(fp):
            skipped.append((sp, "missing fp_poi_time / metadata"))
            continue
        r0 = info.loc[sp]
        path = DATA / "c3d" / f"{int(r0.user):06d}" / str(r0.filename_new)
        if not path.exists():
            skipped.append((sp, "missing c3d"))
            continue
        res, err = c3d_points(path)
        if err:
            skipped.append((sp, err))
            continue
        t, P = res
        # alignment vs landmarks hip-centre
        lt = g["time"].to_numpy()
        lx = ((g["rear_hip_x"] + g["lead_hip_x"]) / 2).to_numpy()
        ly = ((g["rear_hip_y"] + g["lead_hip_y"]) / 2).to_numpy()
        # time axis: same frame count and same start/end time as landmarks.csv
        mism = (len(t) != len(lt) or abs(t[0] - lt.min()) > 0.1 / 360
                or abs(t[-1] - lt.max()) > 0.1 / 360)  # landmarks time is rounded to 4 dp
        lags.append(int(mism))
        if mism:
            skipped.append((sp, f"c3d time axis != landmarks (c3d n={len(t)} end={t[-1]:.4f}; "
                                f"landmarks n={len(lt)} end={lt.max():.4f})"))
            continue
        side = -1 if r0.p_throws == "R" else 1
        rec = {"session_pitch": sp, "session": r0.session}
        pel = np.array([np.interp(fp, t, P["pelvis"][:, a]) for a in range(3)])
        dpos.append(100 * np.hypot(pel[0] - np.interp(fp, lt, lx), pel[1] - np.interp(fp, lt, ly)))
        if np.isnan(pel).any():
            skipped.append((sp, "nan pelvis markers at FP"))
            continue
        bad = False
        for seg in ["head", "upper"]:
            q = np.array([np.interp(fp, t, P[seg][:, a]) for a in range(3)])
            if np.isnan(q).any():
                bad = True
                break
            f, s = 100 * (q[0] - pel[0]), 100 * side * (q[1] - pel[1])
            rec.update({f"{seg}_forward_cm": f, f"{seg}_arm_side_cm": s, f"{seg}_horiz_cm": np.hypot(f, s)})
        if bad:
            skipped.append((sp, "nan head/upper markers at FP"))
            continue
        rows.append(rec)
    lags = np.array(lags)
    print(f"pitches {len(rows)} skipped {len(skipped)} | time-axis mismatches: {lags.sum()} | "
          f"pelvis centre vs hip-JC mid at FP median {np.median(dpos):.1f} cm, p95 {np.percentile(dpos, 95):.1f}")
    if lags.mean() > 0.02 or np.median(dpos) > 5:
        raise ValueError("C3D time axis misaligned with landmarks.csv")
    df = pd.DataFrame(rows).merge(info[["pitch_speed_mph", "session_mass_kg", "session_height_m"]],
                                  left_on="session_pitch", right_index=True)
    df.to_csv(OUT / "per_pitch.csv", index=False)
    pd.DataFrame(skipped, columns=["session_pitch", "reason"]).to_csv(OUT / "skipped.csv", index=False)

    lab = pd.read_csv(LAB, usecols=["session_pitch", "hip_extension", "skipped"])
    lab = lab[(lab["skipped"].astype(str) != "True") & lab["hip_extension"].isin(["good", "bad"])]
    lab = lab.merge(df, on="session_pitch", validate="one_to_one")
    A = df.drop(columns="session_pitch").groupby("session").mean()
    Wc = df.drop(columns="session_pitch").groupby("session").transform(lambda s: s - s.mean())
    y = A["pitch_speed_mph"].to_numpy()
    B = np.column_stack([np.ones(len(A)), A["session_mass_kg"], A["session_height_m"]])
    idx = np.random.default_rng(0).integers(0, len(A), (NB, len(A)))
    res = []
    for c in [f"{s}_{k}" for s in ["head", "upper"] for k in ["forward_cm", "arm_side_cm", "horiz_cm"]]:
        gd, bd = lab.loc[lab.hip_extension == "good", c], lab.loc[lab.hip_extension == "bad", c]
        u = stats.mannwhitneyu(gd, bd)
        v = A[c].to_numpy()
        rv = v - B @ np.linalg.lstsq(B, v, rcond=None)[0]
        ry = y - B @ np.linalg.lstsq(B, y, rcond=None)[0]
        bs = [np.corrcoef(v[i], y[i])[0, 1] for i in idx]
        res.append({"metric": c, "n_good": len(gd), "n_bad": len(bd), "good_mean": gd.mean(),
                    "bad_mean": bd.mean(), "auc_good_higher": u.statistic / (len(gd) * len(bd)), "p_label": u.pvalue,
                    "mean": v.mean(), "between_sd": v.std(ddof=1), "r_speed": np.corrcoef(v, y)[0, 1],
                    "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                    "r_partial_body": np.corrcoef(rv, ry)[0, 1],
                    "r_within": np.corrcoef(Wc[c], Wc["pitch_speed_mph"])[0, 1]})
    out = pd.DataFrame(res)
    out.to_csv(OUT / "summary.csv", index=False)

    # "directly above" vs "the further forward the better": quadratic term (athlete means, body-adjusted)
    # and speed by forward-offset band (athlete means)
    nl = []
    for c in ["head_forward_cm", "upper_forward_cm"]:
        v = A[c].to_numpy()
        vc = v - v.mean()
        X = np.column_stack([B, vc, vc ** 2])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        cov = (e @ e / (len(y) - X.shape[1])) * np.linalg.inv(X.T @ X)
        tq = beta[-1] / np.sqrt(cov[-1, -1])
        p_q = 2 * stats.t.sf(abs(tq), len(y) - X.shape[1])
        ry = y - B @ np.linalg.lstsq(B, y, rcond=None)[0]
        bands = pd.cut(v, [-np.inf, -10, -5, 0, np.inf], labels=["<-10", "-10..-5", "-5..0", ">0"])
        g = pd.DataFrame({"band": bands, "speed_body_adj": ry}).groupby("band", observed=False)["speed_body_adj"]
        rec = {"metric": c, "quad_coef_mph_per_cm2": beta[-1], "quad_p": p_q, "share_ahead_of_pelvis": (v > 0).mean()}
        for b, s in g:
            rec[f"n_{b}"], rec[f"speed_adj_{b}"] = len(s), s.mean()
        nl.append(rec)
        print(f"{c:18s} quad p {p_q:.2f} coef {beta[-1]:+.4f} | ahead {rec['share_ahead_of_pelvis']:.0%} | "
              + " ".join(f"{b}: n{len(s)} {s.mean():+.1f}" for b, s in g))
    pd.DataFrame(nl).to_csv(OUT / "nonlinear.csv", index=False)
    for _, r in out.iterrows():
        print(f"{r.metric:18s} good {r.good_mean:6.1f} bad {r.bad_mean:6.1f} AUC {r.auc_good_higher:.2f} "
              f"p {r.p_label:.2f} | mean {r['mean']:6.1f} sd {r.between_sd:4.1f} r {r.r_speed:+.2f} "
              f"({r.lo:+.2f},{r.hi:+.2f}) body {r.r_partial_body:+.2f} within {r.r_within:+.2f}")


if __name__ == "__main__":
    main()
