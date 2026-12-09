"""BK: split-half confirmation of BJ q209/q210/q212 and of three trunk-flexion-redo links.

Definitions are NOT redefined here:
- q209/q210/q212: frozen per-pitch CSVs of analyze_pitching_batch_bj.py (same windows, covariates, model()).
- flexion redo: analyze_trunk_flexion_rate_redo.py (landmark sagittal pitch rate replaces torso_velo_x); aa/ab/ac are re-run
  unchanged with that patch (cached under the work folder) and the per-pitch tables of q39_flexion, q47_{2,5}_pose, q54_slowing
  are tested with the same partial-r definition (intercept + listed controls) as analyze_pitching_batch_x.report.
Split: sessions sorted, shuffled with default_rng(0).permutation, np.array_split into two halves; estimate in half 1, test in half 2.
Bootstrap: pitcher-cluster, 2000 draws, seed 0 (same as the originals).  Confirmed = same sign in both halves AND half-2 CI excludes 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_pitching_batch_bj as bj
from analyze_pitching_batch_ae import estimates
from analyze_pitching_batch_ao import model
from analyze_pitching_batch_t import ID, PY, SPEED

OUT = PY / "pitching_batch_bk_outputs"
BIG = Path(r"C:\Users\User\AppData\Local\Temp\claude\2f3c48915e220038\f7cf6827-1fac-4041-8918-61378ae1eb2f\scratchpad\sol_frames\bk")
BJ = PY / "pitching_batch_bj_outputs"
BATCH_OLD = {("q39_flexion", "between"), ("q47_2_pose", "within"), ("q47_5_pose", "within"), ("q54_slowing", "within")}


def read(path, **kw):
    return pd.read_csv(path, dtype={ID: str}, **kw)


def halves(sessions):
    roster = np.sort(np.unique(sessions))
    order = np.random.default_rng(0).permutation(roster)
    return np.array_split(order, 2)


# ---------- regression-term tests (bj) ----------
def coef_row(frame, mode, target, term, predictors):
    res = estimates(frame, mode, model(target, *predictors))
    r = res.loc[res.term == term].iloc[0]
    return r.estimate, r.low, r.high, int(r.pitchers), int(r.pitches)


def test_term(name, data, target, predictors, term, h1, h2, mode, old):
    cols = ["session", target, *predictors]
    d = data[cols].dropna()
    out = {}
    for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
        sub = d if sel is None else d[d.session.isin(sel)]
        out[label] = coef_row(sub, mode, target, term, predictors)
    return finish(name, mode, term, old, out)


# ---------- partial-r tests (redo) ----------
def partial_r(values, a, b, controls):
    y = values[[a, b]]
    if controls:
        x = np.column_stack([np.ones(len(values)), values[list(controls)].to_numpy()])
        y = y.to_numpy() - x @ np.linalg.lstsq(x, y.to_numpy(), rcond=None)[0]
    else:
        y = y.to_numpy()
    return np.corrcoef(y[:, 0], y[:, 1])[0, 1]


def r_row(data, a, b, controls, mode):
    cols = list(dict.fromkeys([a, b, *controls]))
    groups = [g[cols].to_numpy(float) for _, g in data.groupby("session")]
    means = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - m for g, m in zip(groups, means)]

    def ev(idx):
        x = means[idx] if mode == "between" else np.concatenate([centered[i] for i in idx])
        return partial_r(pd.DataFrame(x, columns=cols), a, b, controls)

    point = ev(np.arange(len(groups)))
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    lo, hi = np.quantile([ev(d) for d in draws], [.025, .975])
    return point, lo, hi, len(groups), len(data)


def test_r(name, data, a, b, controls, h1, h2, mode, old):
    out = {}
    for label, sel in (("all", None), ("half1", h1), ("half2", h2)):
        sub = data if sel is None else data[data.session.isin(sel)]
        out[label] = r_row(sub, a, b, controls, mode)
    return finish(name, mode, f"r({a},{b})", old, out)


def finish(name, mode, term, old, out):
    e1, e2 = out["half1"][0], out["half2"][0]
    same = np.sign(e1) == np.sign(e2)
    ci_ok = out["half2"][1] > 0 or out["half2"][2] < 0
    old_sign = np.sign(old) == np.sign(e2) if old is not None else np.nan
    row = {"question": name, "mode": mode, "term": term, "old": old}
    for label in ("all", "half1", "half2"):
        e, lo, hi, n_p, n = out[label]
        row.update({f"{label}_est": e, f"{label}_lo": lo, f"{label}_hi": hi, f"{label}_pitchers": n_p, f"{label}_pitches": n})
    row.update(same_sign=bool(same), half2_ci_excludes_0=bool(ci_ok), matches_old_sign=old_sign,
               confirmed=bool(same and ci_ok))
    print(f"{name} {mode}: old {old if old is None else round(old, 3)} | h1 {e1:+.3f} | h2 {e2:+.3f} "
          f"[{out['half2'][1]:+.3f},{out['half2'][2]:+.3f}] -> {'PASS' if same and ci_ok else 'FAIL'}", flush=True)
    return row


def old_bj(file, term, mode):
    s = pd.read_csv(BJ / file)
    return float(s.loc[(s.term == term) & (s["mode"] == mode), "estimate"].iloc[0])


def prep_redo():
    """Re-run aa/ab/ac with the redo's flexion patch into BIG (cached)."""
    work = BIG / "redo_work"
    if (work / "ac" / "q54_slowing_pitches.csv").exists():
        return work
    sys.argv = [sys.argv[0], str(work)]
    import analyze_trunk_flexion_rate_redo as redo
    import analyze_pitching_batch_aa as aa
    import analyze_pitching_batch_ab as ab
    import analyze_pitching_batch_ac as ac
    aa.groups = ab.groups = redo.groups
    for m, n in ((aa, "aa"), (ab, "ab"), (ac, "ac")):
        (work / n).mkdir(parents=True, exist_ok=True)
        m.OUT = work / n
    for m in (aa, ab, ac):
        m.main()
    return work


def main():
    OUT.mkdir(exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    rows = []
    # ----- BJ items -----
    d209 = read(BJ / "q209_br_glove_shoulder_abduction_speed_pitches.csv")
    d210 = read(BJ / "q210_post_release_shoulder_absorption_speed_pitches.csv")
    d212 = read(BJ / "q212_br_lead_knee_speed_pitches.csv")
    sessions = pd.concat([d209.session, d210.session, d212.session]).unique()
    assert len(sessions) == 100
    h1, h2 = halves(sessions)
    pd.DataFrame({"session": np.r_[h1, h2], "half": ["half1"] * len(h1) + ["half2"] * len(h2)}).to_csv(
        OUT / "split_roster.csv", index=False)
    for mode in ("between", "within"):
        rows.append(test_term("q209", d209, SPEED, ["br_glove_abd_deg", "mer_glove_abd_deg"], "br_glove_abd_deg",
                              h1, h2, mode, old_bj("q209_br_glove_shoulder_abduction_speed_summary.csv", "br_glove_abd_deg", mode)))
        rows.append(test_term("q210", d210, SPEED, ["post_br_shoulder_absorb_J_kg", "br_mir_ms"], "post_br_shoulder_absorb_J_kg",
                              h1, h2, mode, old_bj("q210_post_release_shoulder_absorption_speed_summary.csv", "post_br_shoulder_absorb_J_kg", mode)))
        rows.append(test_term("q212", d212, SPEED, ["br_lead_knee_deg", "fp_lead_knee_deg"], "br_lead_knee_deg",
                              h1, h2, mode, old_bj("q212_br_lead_knee_speed_summary.csv", "br_lead_knee_deg", mode)))
    # ----- q210 follow-up: add release hand/wrist speed -----
    wrist = read(PY / "pitching_batch_ao_outputs/q107_braking_pitches.csv", usecols=[ID, "br_wrist_m_s"]).set_index(ID)
    peak = read(PY / "pitching_batch_glove_outputs/per_pitch.csv", usecols=["session_pitch", "peak_hand_m_s"]).rename(
        columns={"session_pitch": ID}).set_index(ID)
    base = d210.set_index(ID).join(wrist).join(peak)
    assert base.br_wrist_m_s.notna().all()
    follow = []
    for cov in ("br_wrist_m_s", "peak_hand_m_s"):
        sub = base.dropna(subset=[cov])
        for mode in ("between", "within"):
            pred = ["post_br_shoulder_absorb_J_kg", "br_mir_ms", cov]
            # same-sample baseline (no covariate) so shrinkage is comparable
            r0 = test_term(f"q210_nocov_n{len(sub)}", sub, SPEED, pred[:2], pred[0], h1, h2, mode, None)
            r1 = test_term(f"q210_plus_{cov}", sub, SPEED, pred, pred[0], h1, h2, mode, None)
            r1["old"] = r0["all_est"]  # 'old' column = same-sample coefficient without the covariate
            r1["ratio_all"] = r1["all_est"] / r0["all_est"]
            r1["ratio_half2"] = r1["half2_est"] / r0["half2_est"]
            follow.append(r0); follow.append(r1)
    pd.DataFrame(follow).to_csv(OUT / "q210_hand_speed_covariate.csv", index=False)
    # ----- flexion redo items -----
    work = prep_redo()
    q39 = read(work / "aa/q39_flexion_pitches.csv")
    redo_old = pd.read_csv(PY / "trunk_flexion_rate_redo_outputs/old_vs_new_stats.csv")

    def new_old(question, level, metric):
        s = redo_old[(redo_old.question == question) & (redo_old.level == level) & (redo_old.metric == metric)]
        return float(s.estimate_new.iloc[0])

    rows.append(test_r("q39_flexion_speed", q39, "flexion", SPEED, ("mer_ms", "axial", "shoulder_x"), h1, h2, "between",
                       new_old("q39_flexion", "between", "r_flexion__pitch_speed_mph")))
    for pct in (2, 5):
        q47 = read(work / f"ab/q47_{pct}_pose_pitches.csv")
        ctrl = (f"onset_{pct}_ms", "mer_ms", "pelvis_angle_x", "torso_angle_x", "pelvis_angle_z", "torso_angle_z", "flex_before")
        rows.append(test_r(f"q47_{pct}_pose", q47, f"brake_{pct}", "flexion", ctrl, h1, h2, "within",
                           new_old(f"q47_{pct}_pose", "within", f"r_brake_{pct}__flexion")))
    q54 = read(work / "ac/q54_slowing_pitches.csv")
    rows.append(test_r("q54_slowing", q54, "pelvis_slowing", "flexion", ("mer_ms", "pelvis_entry"), h1, h2, "within",
                       new_old("q54_slowing", "within", "r_pelvis_slowing__flexion")))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "split_half_summary.csv", index=False)
    print("confirmed:", ", ".join(f"{r.question}/{r.mode}" for r in res.itertuples() if r.confirmed))


if __name__ == "__main__":
    main()
