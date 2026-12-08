"""Is shoulder energy transfer a usable within-pitcher outcome, and which cues raise it on a given pitch?  (2026-12-08)

Shoulder transfer = POI shoulder_transfer_fp_br (J; official, = integral of max(STP + JFP, 0) from fp_poi_time to
BR_time, see 肩部STP分解驗證).  Between pitchers it is also expressed per kg (session_mass_kg); within a pitcher mass
is constant, so J and J/kg give the same within-pitcher r.
A. Outcome check (411 pitches / 100 pitchers): ICC and within-pitcher CV of transfer vs pitch speed; within and
   between r of transfer with speed; mixed model speed ~ transfer_w + transfer_b (+ random intercept).
B. Cue screen: transfer ~ x_w + x_b (+ random intercept), effect per within-SD of x, also as % of within-SD of
   transfer; and the same for speed.  Cues: landing delay, FP pelvis/torso/separation, shoulder horizontal
   abduction (Horizontal Ab (+)/Adduction (-)), glove shoulder abduction, forward lean velocity over the hips
   (vx_sagittal_lean, see 肩關節中心速度來源), peak torso rotational velocity, pelvis velocity 20 frames pre-FP.
Inputs: pelvis_open_torso_closed_outputs/per_pitch.csv, trunk_base_rel_pelvis_sources_outputs/per_pitch.csv, POI.
Output: shoulder_transfer_within_cues_outputs/{outcome_check.csv, cues.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "shoulder_transfer_within_cues_outputs"
CUES = ["pkh_fp_ms", "pelvis_rotation_fp", "torso_rotation_fp", "sep_fp", "shoulder_horizontal_abduction_fp",
        "shoulder_ha_max_pkh_fp", "glove_shoulder_abduction_fp", "vx_sagittal_lean", "max_torso_rotational_velo",
        "w_m20f", "stride_pct_height"]


def icc(d, y):
    g = d.groupby("session")[y]
    w = (d[y] - g.transform("mean")).var(ddof=1)
    return 1 - w / d[y].var(ddof=1), np.sqrt(w)


def mixed(d, y, x):
    d = d[["session", y, x]].dropna().copy()
    d["xb"] = d.groupby("session")[x].transform("mean")
    d["xw"] = d[x] - d.xb
    m = smf.mixedlm(f"{y} ~ xw + xb", d, groups=d.session).fit(reml=True)
    sd = d.xw.std()
    ci = m.conf_int().loc["xw"]
    yw = d[y] - d.groupby("session")[y].transform("mean")
    return dict(per_sd=m.params["xw"] * sd, lo=ci[0] * sd, hi=ci[1] * sd, p=m.pvalues["xw"],
                within_r=np.corrcoef(d.xw, yw)[0, 1], x_within_sd=sd)


def window_transfers():
    """Window check: POI transfer starts at FP, so a pitch whose FP comes later in the motion may lose transfer that
    happened before FP.  Rebuild positive shoulder transfer = integral of max(stp + jfp, 0) over FP->BR (should match
    POI), PKH->BR (FP-independent), and PKH->FP (the part the POI window misses)."""
    E = pd.read_csv(DATA / "full_sig/energy_flow.csv",
                    usecols=["session_pitch", "time", "pkh_time", "fp_poi_time", "BR_time",
                             "shoulder_energy_transfer_stp", "shoulder_energy_transfer_jfp"])
    rows = []
    for sp, g in E.groupby("session_pitch"):
        pkh, fp, br = g[["pkh_time", "fp_poi_time", "BR_time"]].iloc[0]
        if np.isnan([pkh, fp, br]).any():
            continue
        g = g.sort_values("time")
        t = g.time.to_numpy()
        p = np.clip((g.shoulder_energy_transfer_stp + g.shoulder_energy_transfer_jfp).to_numpy(), 0, None)
        i0, i1, i2 = (int(np.argmin(np.abs(t - v))) for v in (pkh, fp, br))
        f = lambda a, b: np.trapezoid(p[a:b + 1], t[a:b + 1])  # noqa: E731
        rows.append(dict(session_pitch=sp, tr_fp_br=f(i1, i2), tr_pkh_br=f(i0, i2), tr_pkh_fp=f(i0, i1),
                         fp_br_ms=1e3 * (br - fp)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    P = pd.read_csv(HERE / "pelvis_open_torso_closed_outputs/per_pitch.csv")
    P["sep_fp"] = P.pelvis_rotation_fp - P.torso_rotation_fp
    lean = pd.read_csv(HERE / "trunk_base_rel_pelvis_sources_outputs/per_pitch.csv",
                       usecols=["session_pitch", "vx_sagittal_lean"])
    poi = pd.read_csv(DATA / "poi/poi_metrics.csv", usecols=["session_pitch", "shoulder_transfer_fp_br",
                                                            "max_torso_rotational_velo"])
    P = P.merge(lean, on="session_pitch", validate="one_to_one").merge(poi, on="session_pitch", validate="one_to_one")
    P = P.merge(window_transfers(), on="session_pitch", validate="one_to_one")
    print(f"check r(tr_fp_br, POI shoulder_transfer_fp_br) = {P.tr_fp_br.corr(P.shoulder_transfer_fp_br):.3f}; "
          f"median PKH->FP part {P.tr_pkh_fp.median():.1f} J of PKH->BR {P.tr_pkh_br.median():.1f} J")
    c = ["tr_pkh_fp", "tr_pkh_br", "fp_br_ms", "torso_rotation_fp", "shoulder_transfer_fp_br"]
    Wc = P[c] - P.groupby("session")[c].transform("mean")
    print("window within r: " + ", ".join(
        f"{a}~{b} {Wc[a].corr(Wc[b]):+.2f}" for a, b in [("shoulder_transfer_fp_br", "fp_br_ms"),
                                                       ("torso_rotation_fp", "fp_br_ms"),
                                                       ("tr_pkh_fp", "torso_rotation_fp"),
                                                       ("tr_pkh_br", "torso_rotation_fp")]))
    # between pitchers (per kg): does the FP-start window also shape between-pitcher associations?
    for c in ["tr_fp_br", "tr_pkh_br"]:
        P[c + "_kg"] = P[c] / P.session_mass_kg
    Ab = P.groupby("session").mean(numeric_only=True)
    btw = pd.DataFrame([dict(outcome=y, predictor=x, between_r=Ab[x].corr(Ab[y]))
                        for y in ["tr_fp_br_kg", "tr_pkh_br_kg"]
                        for x in ["pitch_speed_mph", "torso_rotation_fp", "pelvis_rotation_fp", "sep_fp",
                                  "shoulder_horizontal_abduction_fp", "glove_shoulder_abduction_fp", "fp_br_ms"]])
    btw.to_csv(OUT / "between_window_check.csv", index=False)
    print("between r (FP->BR | PKH->BR per kg): " + ", ".join(
        f"{x} {g.between_r.iloc[0]:+.2f}|{g.between_r.iloc[1]:+.2f}" for x, g in btw.groupby("predictor", sort=False)))
    P["transfer"] = P.shoulder_transfer_fp_br
    P["transfer_per_kg"] = P.transfer / P.session_mass_kg
    P["transfer_pkh_br"] = P.tr_pkh_br

    # A
    rows = []
    for y in ["pitch_speed_mph", "transfer", "transfer_per_kg"]:
        i, sdw = icc(P, y)
        rows.append(dict(var=y, mean=P[y].mean(), icc=i, within_sd=sdw, within_cv_pct=100 * sdw / P[y].mean()))
    A = P.groupby("session")[["transfer_per_kg", "transfer", "pitch_speed_mph"]].mean()
    m = mixed(P, "pitch_speed_mph", "transfer")
    oc = pd.DataFrame(rows)
    oc["between_r_speed"] = [np.nan, A.transfer.corr(A.pitch_speed_mph), A.transfer_per_kg.corr(A.pitch_speed_mph)]
    oc["within_r_speed"] = [np.nan, m["within_r"], m["within_r"]]
    oc["speed_mph_per_within_sd_transfer"] = [np.nan, m["per_sd"], m["per_sd"]]
    oc.to_csv(OUT / "outcome_check.csv", index=False)
    for r in oc.itertuples():
        print(f"A {r.var:16s} mean {r.mean:7.2f} ICC {r.icc:.2f} within SD {r.within_sd:.2f} "
              f"(CV {r.within_cv_pct:.1f}%) btw r {r.between_r_speed:+.2f} win r {r.within_r_speed:+.2f}")
    print(f"A speed per within-SD transfer: {m['per_sd']:+.3f} mph [{m['lo']:+.3f},{m['hi']:+.3f}] p {m['p']:.2g}")

    # B
    sdw_t = icc(P, "transfer")[1]
    cr = []
    m2 = mixed(P, "pitch_speed_mph", "transfer_pkh_br")
    print(f"A PKH->BR transfer: ICC {icc(P, 'transfer_pkh_br')[0]:.2f}, within r speed {m2['within_r']:+.2f}, "
          f"{m2['per_sd']:+.3f} mph/SD p {m2['p']:.2g}")
    for x in CUES:
        t = mixed(P, "transfer", x)
        t2 = mixed(P, "transfer_pkh_br", x)
        s = mixed(P, "pitch_speed_mph", x)
        cr.append(dict(cue=x, x_within_sd=t["x_within_sd"], transfer_within_r=t["within_r"],
                       transfer_J_per_sd=t["per_sd"], t_lo=t["lo"], t_hi=t["hi"], t_p=t["p"],
                       transfer_pct_within_sd=100 * t["per_sd"] / sdw_t,
                       pkh_br_within_r=t2["within_r"], pkh_br_J_per_sd=t2["per_sd"], pkh_br_p=t2["p"],
                       speed_within_r=s["within_r"], speed_mph_per_sd=s["per_sd"], s_p=s["p"]))
    C = pd.DataFrame(cr)
    C.to_csv(OUT / "cues.csv", index=False)
    for r in C.itertuples():
        print(f"B {r.cue:34s} transfer r {r.transfer_within_r:+.2f} {r.transfer_J_per_sd:+5.1f} J/SD "
              f"[{r.t_lo:+5.1f},{r.t_hi:+5.1f}] p {r.t_p:.3f} | PKH-BR r {r.pkh_br_within_r:+.2f} "
              f"{r.pkh_br_J_per_sd:+5.1f} J/SD p {r.pkh_br_p:.3f} | speed r {r.speed_within_r:+.2f} "
              f"{r.speed_mph_per_sd:+.3f} mph/SD p {r.s_p:.3f}")


if __name__ == "__main__":
    main()
