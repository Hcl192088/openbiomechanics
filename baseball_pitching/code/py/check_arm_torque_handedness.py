"""Data-quality check on R vs L handedness differences in pre-FP arm axial torque.

Context:
  `analyze_arm_torque_torso_lag.py` found braking (negative) pre-FP arm axial impulse on
  the thorax, but left-handers had much smaller magnitudes than right-handers (e.g., W3
  pitching shoulder R -15.8 vs L -9.0 rad/s; W2 pitching shoulder R -3.5 vs L +0.7 rad/s;
  W2 moment sum R -6.8 vs L +2.1 rad/s).

Checks performed:
  1. Reproduces the exact per-frame LOPO shoulder force/moment reconstruction by importing
     `analyze_arm_torque_torso_lag.py` (unmodified) and cross-checks bit-for-bit against
     `arm_torque_torso_lag_outputs/per_pitch.csv`. Reports per-handedness W3 = [FP-100ms, FP]
     force-lever (`r x F`) vs joint-moment (`M`) medians for each shoulder, plus the
     per-pitch and per-pitcher distributions and LOPO stability of fitted parameters
     (`force_sign`, `moment_sign`, `q`, `Q_eff[2,2]`, and power correlations).
  2. Independent kinematic inverse-dynamics check for the pitching arm using only
     `landmarks.csv` (`shoulder_jc`, `elbow_jc`, `wrist_jc`, `hand_jc`, `thorax_*`) and
     de Leva (1996) adult male segment masses/COMs — zero moment-polarity fitting.
     Exact moving-centre Newton-Euler torque the arm must receive from the thorax about
     instantaneous thorax midpoint `c(t)`:
       tau_th_on_arm(t) = dH_abs_c/dt + v_c x P_arm - tau_grav_c
                        = sum_i m_i (r_i - c) x (a_i - g)
     Reaction on thorax = -tau_th_on_arm, projected on FP thorax long axis signed toward
     home-plate rotation (`align = B[fp, :, 2] * (+1 if R else -1)`), verified to match
     mirroring L landmarks by `M = diag(1, -1, 1)` (per AGENTS.md) to machine precision.
     Compares per pitch against exported pitching-shoulder total (`r`, `ratio`) by R/L.
  3. Tests whether the R vs L difference survives the independent kinematic estimate
     (pitcher-level medians, bootstrap 95% CI of R-L difference, Mann-Whitney U p).

Outputs (2 CSVs) in `baseball_pitching/code/py/arm_torque_handedness_outputs/`:
  1. per_pitch.csv
  2. handedness_summary.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_arm_torque_torso_lag as lag

OUT_DIR = HERE / "arm_torque_handedness_outputs"
ARM_EXTRA_POINTS = ("elbow_jc", "wrist_jc", "hand_jc")
ALL_POINTS = lag.POINTS + ARM_EXTRA_POINTS
GRAVITY_VEC = np.array([0.0, 0.0, -float(lag.prior.GRAVITY)], dtype=float)
MIRROR_M = np.array([1.0, -1.0, 1.0], dtype=float)

# de Leva (1996) adult male: (name, mass_frac, prox_com_frac, mean_transverse_k_over_L)
# Matches analyze_pitching_batch_s.py / analyze_pitching_batch_u.py exactly.
DE_LEVA_ARM: tuple[tuple[str, float, float, float], ...] = (
    ("upper_arm", 0.0271, 0.5772, 0.2770),
    ("forearm", 0.0162, 0.4574, 0.2705),
    ("hand", 0.0061, 0.7900, 0.5705),
)
BALL_MASS_KG = 0.145
N_BOOT = 2000
BOOT_SEED = 0


def finite_vals(arr: pd.Series | np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=float)
    return v[np.isfinite(v)]


def med_iqr(arr: pd.Series | np.ndarray) -> tuple[float, float, float]:
    v = finite_vals(arr)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    q25, q50, q75 = np.percentile(v, [25.0, 50.0, 75.0])
    return (float(q50), float(q25), float(q75))


def safe_spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    if mask.sum() < 3:
        return np.nan
    if np.std(a_arr[mask]) == 0.0 or np.std(b_arr[mask]) == 0.0:
        return np.nan
    return float(spearmanr(a_arr[mask], b_arr[mask])[0])


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope of y on x."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < 3:
        return np.nan
    xm = x_arr[mask] - np.mean(x_arr[mask])
    denom = float(np.dot(xm, xm))
    if denom <= 0.0:
        return np.nan
    ym = y_arr[mask] - np.mean(y_arr[mask])
    return float(np.dot(xm, ym) / denom)


def rl_pitcher_diff_stats(
    df: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> dict[str, float]:
    """Pitcher-level R vs L median/mean difference, bootstrap 95% CI, and Mann-Whitney U p."""
    sub = df.dropna(subset=[col])
    ath = sub.groupby("session", sort=True).agg(val=(col, "mean"), hand=("p_throws", "first"))
    r_vals = ath.loc[ath["hand"] == "R", "val"].to_numpy(float)
    l_vals = ath.loc[ath["hand"] == "L", "val"].to_numpy(float)
    r_p_med = float(np.median(sub.loc[sub["p_throws"] == "R", col])) if (sub["p_throws"] == "R").any() else np.nan
    l_p_med = float(np.median(sub.loc[sub["p_throws"] == "L", col])) if (sub["p_throws"] == "L").any() else np.nan
    if len(r_vals) < 2 or len(l_vals) < 2:
        return dict(
            n_r_a=float(len(r_vals)),
            n_l_a=float(len(l_vals)),
            r_pitch_med=r_p_med,
            l_pitch_med=l_p_med,
            r_pitcher_med=np.nan,
            l_pitcher_med=np.nan,
            rl_diff_pitch_med=r_p_med - l_p_med,
            rl_diff_pitcher_med=np.nan,
            rl_diff_ci_lo=np.nan,
            rl_diff_ci_hi=np.nan,
            lr_ratio_pitcher_med=np.nan,
            mwu_p=np.nan,
        )
    r_a_med = float(np.median(r_vals))
    l_a_med = float(np.median(l_vals))
    diff_med = r_a_med - l_a_med
    rng = np.random.default_rng(seed)
    r_draws = r_vals[rng.integers(0, len(r_vals), size=(n_boot, len(r_vals)))]
    l_draws = l_vals[rng.integers(0, len(l_vals), size=(n_boot, len(l_vals)))]
    boot_diffs = np.median(r_draws, axis=1) - np.median(l_draws, axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    mwu_p = float(mannwhitneyu(r_vals, l_vals, alternative="two-sided").pvalue)
    lr_ratio = (l_a_med / r_a_med) if abs(r_a_med) > 1e-9 else np.nan
    return dict(
        n_r_a=float(len(r_vals)),
        n_l_a=float(len(l_vals)),
        r_pitch_med=r_p_med,
        l_pitch_med=l_p_med,
        r_pitcher_med=r_a_med,
        l_pitcher_med=l_a_med,
        rl_diff_pitch_med=r_p_med - l_p_med,
        rl_diff_pitcher_med=diff_med,
        rl_diff_ci_lo=float(ci_lo),
        rl_diff_ci_hi=float(ci_hi),
        lr_ratio_pitcher_med=float(lr_ratio),
        mwu_p=mwu_p,
    )


def compute_kinematic_arm_impulse(
    t: np.ndarray,
    top: np.ndarray,
    base_pt: np.ndarray,
    s_jc: np.ndarray,
    e_jc: np.ndarray,
    w_jc: np.ndarray,
    h_jc: np.ndarray,
    align: np.ndarray,
    fp: int,
    br: int,
    win_ix: tuple[int, int] | None,
    body_mass_kg: float,
    izz: float,
) -> dict[str, float]:
    """Independent point-mass/segment inverse dynamics of pitching arm about moving thorax centre.

    Returns axial impulse of pitching-arm REACTION on thorax normalized by `izz` (rad/s;
    + toward home-plate rotation, - braking). Needs no exported force/moment or polarity fit.
    """
    nan_out = {
        "tot": np.nan,
        "tot_acc": np.nan,
        "force": np.nan,
        "mom": np.nan,
        "dH_part": np.nan,
        "vcP_part": np.nan,
        "grav_part": np.nan,
        "tot_spin": np.nan,
        "tot_ball": np.nan,
        "hand_len_m": np.nan,
    }
    if win_ix is None:
        return nan_out
    a, b = win_ix
    sl = slice(a, b + 1)
    if not all(np.isfinite(arr[sl]).all() for arr in (top, base_pt, s_jc, e_jc, w_jc, h_jc)):
        return nan_out
    if not np.isfinite(align).all():
        return nan_out

    vel = lambda x: np.gradient(x, t, axis=0, edge_order=2)
    center = base_pt + 0.5 * (top - base_pt)
    v_c = vel(center)

    n = len(t)
    H_abs_c = np.zeros((n, 3), dtype=float)
    P_arm = np.zeros((n, 3), dtype=float)
    tau_grav_c = np.zeros((n, 3), dtype=float)
    F_th_on_arm = np.zeros((n, 3), dtype=float)
    tau_th_on_arm_acc_c = np.zeros((n, 3), dtype=float)
    M_th_on_arm_acc_s = np.zeros((n, 3), dtype=float)
    H_spin = np.zeros((n, 3), dtype=float)

    seg_endpoints = (
        (s_jc, e_jc),
        (e_jc, w_jc),
        (w_jc, h_jc),
    )
    hand_len_m = np.nan

    for (seg_name, m_frac, com_frac, k_trans), (prox, dist) in zip(DE_LEVA_ARM, seg_endpoints):
        m_i = body_mass_kg * m_frac
        seg_vec = dist - prox
        com_i = prox + com_frac * seg_vec
        v_i = vel(com_i)
        a_i = vel(v_i)
        r_c = com_i - center
        r_s = com_i - s_jc

        H_abs_c += m_i * np.cross(r_c, v_i)
        P_arm += m_i * v_i
        tau_grav_c += m_i * np.cross(r_c, GRAVITY_VEC)
        F_th_on_arm += m_i * (a_i - GRAVITY_VEC)
        tau_th_on_arm_acc_c += m_i * np.cross(r_c, a_i - GRAVITY_VEC)
        M_th_on_arm_acc_s += m_i * np.cross(r_s, a_i - GRAVITY_VEC)

        seg_norm = np.linalg.norm(seg_vec, axis=1)
        seg_len_med = float(np.nanmedian(seg_norm[fp : br + 1]))
        if seg_name == "hand":
            hand_len_m = seg_len_med
        if np.isfinite(seg_len_med) and seg_len_med > 1e-6 and (seg_norm[sl] > 1e-6).all():
            u_i = seg_vec / np.where(seg_norm > 1e-9, seg_norm, np.nan)[:, None]
            du_i = vel(u_i)
            I_perp = m_i * (k_trans * seg_len_med) ** 2
            H_spin += I_perp * np.cross(u_i, du_i)
        else:
            H_spin[:] = np.nan

    # Primary: exact moving-centre angular-momentum integral (avoids 2nd derivative noise):
    #   J_th_on_arm = (H_abs_c[b] - H_abs_c[a]) + int(v_c x P_arm - tau_grav_c) dt
    #   Reaction on thorax = -J_th_on_arm
    ts = t[sl]
    dH_abs = H_abs_c[b] - H_abs_c[a]
    int_vc_x_P = np.trapezoid(np.cross(v_c[sl], P_arm[sl]), ts, axis=0)
    int_grav = np.trapezoid(tau_grav_c[sl], ts, axis=0)
    if not (np.isfinite(dH_abs).all() and np.isfinite(int_vc_x_P).all() and np.isfinite(int_grav).all()):
        return nan_out

    J_arm_on_th = -(dH_abs + int_vc_x_P - int_grav)
    tot = float(J_arm_on_th @ align) / izz
    dH_part = float((-dH_abs) @ align) / izz
    vcP_part = float((-int_vc_x_P) @ align) / izz
    grav_part = float((+int_grav) @ align) / izz

    # Cross-check via direct acceleration integral + exact force-lever vs moment split:
    if np.isfinite(tau_th_on_arm_acc_c[sl]).all():
        tot_acc = float((-np.trapezoid(tau_th_on_arm_acc_c[sl], ts, axis=0)) @ align) / izz
        tau_force_on_th = np.cross(s_jc[sl] - center[sl], -F_th_on_arm[sl])
        force_imp = float(np.trapezoid(tau_force_on_th, ts, axis=0) @ align) / izz
        mom_imp = float((-np.trapezoid(M_th_on_arm_acc_s[sl], ts, axis=0)) @ align) / izz
    else:
        tot_acc = force_imp = mom_imp = np.nan

    # Sensitivity 1: add slender-rod transverse rotational inertia about each segment COM
    if np.isfinite(H_spin[a]).all() and np.isfinite(H_spin[b]).all():
        tot_spin = tot + float((-(H_spin[b] - H_spin[a])) @ align) / izz
    else:
        tot_spin = np.nan

    # Sensitivity 2: add baseball (0.145 kg) at hand_jc
    v_b = vel(h_jc)
    H_ball = BALL_MASS_KG * np.cross(h_jc - center, v_b)
    P_ball = BALL_MASS_KG * v_b
    tau_grav_ball = BALL_MASS_KG * np.cross(h_jc - center, GRAVITY_VEC)
    if (
        np.isfinite(H_ball[[a, b]]).all()
        and np.isfinite(P_ball[sl]).all()
        and np.isfinite(v_c[sl]).all()
        and np.isfinite(tau_grav_ball[sl]).all()
    ):
        J_ball_th = (
            (H_ball[b] - H_ball[a])
            + np.trapezoid(np.cross(v_c[sl], P_ball[sl]) - tau_grav_ball[sl], ts, axis=0)
        )
        tot_ball = tot + float((-J_ball_th) @ align) / izz
    else:
        tot_ball = np.nan

    return {
        "tot": tot,
        "tot_acc": tot_acc,
        "force": force_imp,
        "mom": mom_imp,
        "dH_part": dH_part,
        "vcP_part": vcP_part,
        "grav_part": grav_part,
        "tot_spin": tot_spin,
        "tot_ball": tot_ball,
        "hand_len_m": hand_len_m,
    }


def max_geodesic_spread_deg(rotmats: list[np.ndarray]) -> float:
    """Maximum pairwise geodesic rotation angle (deg) among a pitcher's LOPO fits."""
    if len(rotmats) < 2:
        return np.nan
    best = 0.0
    for i in range(len(rotmats)):
        ri_t = rotmats[i].T
        for k in range(i + 1, len(rotmats)):
            ang = float(np.degrees(Rotation.from_matrix(ri_t @ rotmats[k]).magnitude()))
            if ang > best:
                best = ang
    return best


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (lag.THRESH_PER_PITCH_PATH, lag.THORAX_INERTIA_PATH):
        if not path.exists():
            raise SystemExit(f"STOP: missing required input file: {path}")

    # ---------------- 1. Load base & full-signal tables (exact match to lag script) ----------------
    base_cols = [lag.ID, "session", "p_throws", lag.PKH, lag.FP, lag.BR]
    base = pd.read_csv(
        lag.THRESH_PER_PITCH_PATH,
        usecols=lambda c: c in base_cols,
        dtype={lag.ID: str, "session": str},
    )
    lag.require_cols(base, base_cols, str(lag.THRESH_PER_PITCH_PATH))
    base = base.sort_values(lag.ID).reset_index(drop=True)
    base_idx = base.set_index(lag.ID)
    base_pids = set(base[lag.ID])

    props = pd.read_csv(
        lag.THORAX_INERTIA_PATH,
        usecols=["session", "body_mass_kg", "height_m", "rta_izz_kg_m2"],
        dtype={"session": str},
    ).set_index("session")

    geometry = lag.groups("landmarks", lag.PKH, lag.FP, lag.BR, *lag.arm.xyz(*ALL_POINTS))
    kin_names = [f"{s}_thorax_{k}" for s in lag.SHOULDERS for k in ("force", "moment")]
    kinetics = lag.groups("forces_moments", *lag.arm.xyz(*kin_names))
    energy = lag.groups("energy_flow", *lag.POWERS)

    for src_name, src_dict in (("landmarks", geometry), ("forces_moments", kinetics), ("energy_flow", energy)):
        if set(src_dict.keys()) != base_pids:
            raise SystemExit(f"STOP: session_pitch mismatch between base and {src_name}.csv")

    prepared: dict[str, dict] = {}
    for sp in base[lag.ID]:
        g_geo = geometry[sp].reset_index(drop=True)
        g_kin = kinetics[sp].reset_index(drop=True)
        g_ene = energy[sp].reset_index(drop=True)
        t = g_geo["time"].to_numpy(float)
        np.testing.assert_array_equal(t, g_kin["time"].to_numpy(float))
        np.testing.assert_array_equal(t, g_ene["time"].to_numpy(float))

        kin_cols = [c for c in g_kin.columns if c not in (lag.ID, "time")]
        g = pd.concat([g_geo, g_kin[kin_cols], g_ene[lag.POWERS]], axis=1)

        pkh, fp, br = [lag.prior.event_index(t, float(g[c].iloc[0])) for c in (lag.PKH, lag.FP, lag.BR)]
        fp_time = float(base_idx.at[sp, lag.FP])
        w2_ix = lag.window_indices(
            t, fp_time + lag.W2_START_REL_FP_S, fp_time + lag.W2_END_REL_FP_S, lag.MARKER_TOL_S
        )
        w3_ix = lag.window_indices(
            t, fp_time + lag.W3_START_REL_FP_S, fp_time + lag.W3_END_REL_FP_S, lag.MARKER_TOL_S
        )

        cal_lo = max(0, fp - 1)
        cal_hi = min(len(t) - 1, br + 1)
        req_cols = lag.arm.xyz(*lag.POINTS) + kin_cols + lag.POWERS
        if not np.isfinite(g[req_cols].iloc[cal_lo : cal_hi + 1].to_numpy(float)).all():
            continue

        fits, apply = [], []
        for j, s in enumerate(lag.SHOULDERS):
            replacements = {
                k: g[c]
                for k, c in zip(
                    lag.arm.xyz("shoulder_jc", "shoulder_thorax_force") + [lag.POWERS[0]],
                    lag.arm.xyz(lag.POINTS[3 + j], f"{s}_thorax_force") + [lag.POWERS[j]],
                )
            }
            side = g.assign(**replacements)
            fits.append(lag.prepare(side.assign(**{lag.FP: t[fp], lag.BR: t[br]})))
            apply.append(lag.prepare(side.assign(**{lag.FP: t[0], lag.BR: t[-1]})))

        if not all(
            np.isfinite(p["B"]).all()
            and np.isfinite(p["F"]).all()
            and np.isfinite(p["V"]).all()
            and np.isfinite(p["J"]).all()
            for p in fits
        ):
            continue

        prepared[sp] = dict(g=g, fits=fits, apply=apply, fp=fp, br=br, w2_ix=w2_ix, w3_ix=w3_ix)

    # ---------------- 2. Exact LOPO replay (capturing polarity/q) + kinematic check ----------------
    sessions_map = (
        base.loc[base[lag.ID].isin(prepared)]
        .groupby("session", sort=True)[lag.ID]
        .apply(list)
        .to_dict()
    )

    pitch_rows: list[dict] = []
    session_rotmats: dict[tuple[str, int], list[np.ndarray]] = {}
    max_mirror_err = 0.0
    max_kin_split_err = 0.0
    max_kin_decomp_err = 0.0

    for session, keys in sessions_map.items():
        sample = props.loc[session]
        izz = float(sample["rta_izz_kg_m2"])
        body_mass = float(sample["body_mass_kg"])

        for sp in keys:
            others = [key for key in keys if key != sp]
            if not others:
                continue

            item = prepared[sp]
            g = item["g"]
            apply = item["apply"]
            fp, br = item["fp"], item["br"]
            w2_ix, w3_ix = item["w2_ix"], item["w3_ix"]
            t = g["time"].to_numpy(float)
            handed = str(base_idx.at[sp, "p_throws"])

            pxyz = [lag.arm.point(g, name) for name in lag.POINTS]
            top, base_pt, _, s_jc, glove_jc = pxyz
            e_jc = lag.arm.point(g, "elbow_jc")
            w_jc = lag.arm.point(g, "wrist_jc")
            h_jc = lag.arm.point(g, "hand_jc")

            basis = apply[0]["B"]
            w = lag.safe_angular_velocity(basis)
            vel = lambda x: np.gradient(x, t, axis=0, edge_order=2)
            sl_fpbr = slice(fp, br + 1)

            ext_f: list[np.ndarray] = []
            ext_m: list[np.ndarray] = []
            fit_rec: dict[str, float] = {}

            for j, name in enumerate(lag.SHOULDERS):
                candidates = []
                for sign in ((1,) if j == 0 else (1, -1)):
                    train = [
                        dict(prepared[key]["fits"][j], F=sign * prepared[key]["fits"][j]["F"])
                        for key in others
                    ]
                    q = lag.fit_offset(train)
                    sse = sum(float(np.sum((lag.predict(q, p) - p["J"]) ** 2)) for p in train)
                    candidates.append((sse, sign, q))
                _, sign, q = min(candidates, key=lambda z: z[0])

                R_q = Rotation.from_rotvec(q).as_matrix()
                q_canon = Rotation.from_matrix(R_q).as_rotvec()
                Q_eff = R_q @ lag.M0
                session_rotmats.setdefault((session, j), []).append(R_q)

                force = -sign * lag.map_upper(apply[j], q)
                moment = lag.map_upper(dict(apply[j], F=lag.arm.point(g, f"{name}_thorax_moment")), q)
                jfp = lag.arm.dot(force, vel(pxyz[3 + j]))
                official = g[lag.POWERS[3 + j]].to_numpy(float)
                rotation_power = official - jfp

                train_dot = 0.0
                for key in others:
                    other = prepared[key]
                    og, all_p, aa, bb = other["g"], other["apply"], other["fp"], other["br"]
                    ix = slice(aa, bb + 1)
                    f_o = -sign * lag.map_upper(all_p[j], q)
                    m_o = lag.map_upper(dict(all_p[j], F=lag.arm.point(og, f"{name}_thorax_moment")), q)
                    wo = lag.safe_angular_velocity(all_p[j]["B"] @ lag.M0)
                    resid_o = og[lag.POWERS[3 + j]].to_numpy(float) - lag.arm.dot(
                        f_o, lag.arm.gradient(lag.arm.point(og, lag.POINTS[3 + j]))
                    )
                    train_dot += float(lag.arm.dot(m_o, wo)[ix] @ resid_o[ix])
                if not np.isfinite(train_dot) or train_dot == 0.0:
                    raise SystemExit(f"STOP: degenerate train_dot={train_dot} for {sp} ({name})")
                moment_sign = float(np.sign(train_dot))
                moment = moment * moment_sign
                ext_f.append(force)
                ext_m.append(moment)

                mom_pwr = lag.arm.dot(moment, w)
                off_jfp = g[lag.POWERS[j]].to_numpy(float)
                sh_tag = "pitch" if j == 0 else "glove"
                fit_rec[f"{sh_tag}_force_sign"] = float(sign)
                fit_rec[f"{sh_tag}_moment_sign"] = moment_sign
                fit_rec[f"{sh_tag}_train_dot"] = train_dot
                fit_rec[f"{sh_tag}_q_deg"] = float(np.degrees(np.linalg.norm(q_canon)))
                fit_rec[f"{sh_tag}_qx_deg"] = float(np.degrees(q_canon[0]))
                fit_rec[f"{sh_tag}_qy_deg"] = float(np.degrees(q_canon[1]))
                fit_rec[f"{sh_tag}_qz_deg"] = float(np.degrees(q_canon[2]))
                fit_rec[f"{sh_tag}_q_eff_zz"] = float(Q_eff[2, 2])
                fit_rec[f"{sh_tag}_q_eff_x_ap"] = float(Q_eff[1, 0])
                fit_rec[f"{sh_tag}_q_eff_y_ml"] = float(Q_eff[0, 1])
                fit_rec[f"{sh_tag}_fpbr_force_r"] = lag.safe_pearson_r(-jfp[sl_fpbr], off_jfp[sl_fpbr])
                fit_rec[f"{sh_tag}_fpbr_mom_r"] = lag.safe_pearson_r(mom_pwr[sl_fpbr], rotation_power[sl_fpbr])
                if w3_ix is not None:
                    ws3 = slice(w3_ix[0], w3_ix[1] + 1)
                    fit_rec[f"{sh_tag}_w3_force_r"] = lag.safe_pearson_r(-jfp[ws3], off_jfp[ws3])
                    fit_rec[f"{sh_tag}_w3_mom_r"] = lag.safe_pearson_r(mom_pwr[ws3], rotation_power[ws3])
                else:
                    fit_rec[f"{sh_tag}_w3_force_r"] = np.nan
                    fit_rec[f"{sh_tag}_w3_mom_r"] = np.nan

            hand_sign = 1.0 if handed == "R" else -1.0
            align = basis[fp, :, 2] * hand_sign
            center = base_pt + 0.5 * (top - base_pt)

            tau_pitch_force = np.cross(s_jc - center, ext_f[0])
            tau_pitch_mom = ext_m[0]
            tau_pitch_tot = tau_pitch_force + tau_pitch_mom

            tau_glove_force = np.cross(glove_jc - center, ext_f[1])
            tau_glove_mom = ext_m[1]
            tau_glove_tot = tau_glove_force + tau_glove_mom

            def integ_axial(vec3: np.ndarray, ix: tuple[int, int] | None) -> float:
                if ix is None:
                    return np.nan
                a, b = ix
                seg = vec3[a : b + 1]
                if not np.isfinite(seg).all():
                    return np.nan
                return float(np.trapezoid(seg, t[a : b + 1], axis=0) @ align) / izz

            # Independent kinematic pitching-arm inverse dynamics (W3 primary + W2 reference)
            kin_w3 = compute_kinematic_arm_impulse(
                t, top, base_pt, s_jc, e_jc, w_jc, h_jc, align, fp, br, w3_ix, body_mass, izz
            )
            kin_w2 = compute_kinematic_arm_impulse(
                t, top, base_pt, s_jc, e_jc, w_jc, h_jc, align, fp, br, w2_ix, body_mass, izz
            )

            # Algebraic self-checks on kinematic estimate
            if np.isfinite([kin_w3["dH_part"], kin_w3["vcP_part"], kin_w3["grav_part"], kin_w3["tot"]]).all():
                max_kin_decomp_err = max(
                    max_kin_decomp_err,
                    abs((kin_w3["dH_part"] + kin_w3["vcP_part"] + kin_w3["grav_part"]) - kin_w3["tot"]),
                )
            if np.isfinite([kin_w3["force"], kin_w3["mom"], kin_w3["tot_acc"]]).all():
                max_kin_split_err = max(
                    max_kin_split_err,
                    abs((kin_w3["force"] + kin_w3["mom"]) - kin_w3["tot_acc"]),
                )

            # Left-handed mirroring equivalence check (AGENTS.md: M = diag(1, -1, 1))
            if handed == "L" and np.isfinite(kin_w3["tot"]):
                top_m = top * MIRROR_M
                base_m = base_pt * MIRROR_M
                ax_m = top_m[fp] - base_m[fp]
                ax_m = ax_m / np.linalg.norm(ax_m)
                kin_w3_mir = compute_kinematic_arm_impulse(
                    t,
                    top_m,
                    base_m,
                    s_jc * MIRROR_M,
                    e_jc * MIRROR_M,
                    w_jc * MIRROR_M,
                    h_jc * MIRROR_M,
                    ax_m,
                    fp,
                    br,
                    w3_ix,
                    body_mass,
                    izz,
                )
                max_mirror_err = max(max_mirror_err, abs(kin_w3["tot"] - kin_w3_mir["tot"]))

            w3_exp_p_f = integ_axial(tau_pitch_force, w3_ix)
            w3_exp_p_m = integ_axial(tau_pitch_mom, w3_ix)
            w3_exp_p_t = integ_axial(tau_pitch_tot, w3_ix)
            w3_exp_g_f = integ_axial(tau_glove_force, w3_ix)
            w3_exp_g_m = integ_axial(tau_glove_mom, w3_ix)
            w3_exp_g_t = integ_axial(tau_glove_tot, w3_ix)

            w2_exp_p_f = integ_axial(tau_pitch_force, w2_ix)
            w2_exp_p_m = integ_axial(tau_pitch_mom, w2_ix)
            w2_exp_p_t = integ_axial(tau_pitch_tot, w2_ix)
            w2_exp_g_f = integ_axial(tau_glove_force, w2_ix)
            w2_exp_g_m = integ_axial(tau_glove_mom, w2_ix)
            w2_exp_g_t = integ_axial(tau_glove_tot, w2_ix)

            w3_ratio_tot = (
                w3_exp_p_t / kin_w3["tot"]
                if (np.isfinite(w3_exp_p_t) and np.isfinite(kin_w3["tot"]) and abs(kin_w3["tot"]) >= 1.0)
                else np.nan
            )

            pitch_rows.append(
                {
                    lag.ID: sp,
                    "session": session,
                    "p_throws": handed,
                    "body_mass_kg": body_mass,
                    "rta_izz_kg_m2": izz,
                    **fit_rec,
                    "w3_exp_pitch_force_imp": w3_exp_p_f,
                    "w3_exp_pitch_mom_imp": w3_exp_p_m,
                    "w3_exp_pitch_tot_imp": w3_exp_p_t,
                    "w3_exp_glove_force_imp": w3_exp_g_f,
                    "w3_exp_glove_mom_imp": w3_exp_g_m,
                    "w3_exp_glove_tot_imp": w3_exp_g_t,
                    "w3_exp_arms_force_sum_imp": w3_exp_p_f + w3_exp_g_f,
                    "w3_exp_arms_mom_sum_imp": w3_exp_p_m + w3_exp_g_m,
                    "w3_exp_arms_sum_imp": w3_exp_p_t + w3_exp_g_t,
                    "w3_kin_pitch_tot_imp": kin_w3["tot"],
                    "w3_kin_pitch_tot_acc_imp": kin_w3["tot_acc"],
                    "w3_kin_pitch_force_imp": kin_w3["force"],
                    "w3_kin_pitch_mom_imp": kin_w3["mom"],
                    "w3_kin_pitch_dH_part_imp": kin_w3["dH_part"],
                    "w3_kin_pitch_vcP_part_imp": kin_w3["vcP_part"],
                    "w3_kin_pitch_grav_part_imp": kin_w3["grav_part"],
                    "w3_kin_pitch_tot_spin_imp": kin_w3["tot_spin"],
                    "w3_kin_pitch_tot_ball_imp": kin_w3["tot_ball"],
                    "w3_exp_minus_kin_pitch_tot": w3_exp_p_t - kin_w3["tot"],
                    "w3_exp_over_kin_pitch_tot": w3_ratio_tot,
                    "hand_len_m": kin_w3["hand_len_m"],
                    "w2_exp_pitch_force_imp": w2_exp_p_f,
                    "w2_exp_pitch_mom_imp": w2_exp_p_m,
                    "w2_exp_pitch_tot_imp": w2_exp_p_t,
                    "w2_exp_glove_force_imp": w2_exp_g_f,
                    "w2_exp_glove_mom_imp": w2_exp_g_m,
                    "w2_exp_glove_tot_imp": w2_exp_g_t,
                    "w2_kin_pitch_tot_imp": kin_w2["tot"],
                    "w2_kin_pitch_force_imp": kin_w2["force"],
                    "w2_kin_pitch_mom_imp": kin_w2["mom"],
                    "w2_exp_minus_kin_pitch_tot": w2_exp_p_t - kin_w2["tot"],
                }
            )

    df = pd.DataFrame(pitch_rows).sort_values(lag.ID).reset_index(drop=True)

    # Add per-pitcher LOPO spread of q onto per_pitch.csv for traceability
    spread_map = {
        (sess, j): max_geodesic_spread_deg(mats) for (sess, j), mats in session_rotmats.items()
    }
    df["pitch_q_lopo_spread_deg"] = [spread_map.get((s, 0), np.nan) for s in df["session"]]
    df["glove_q_lopo_spread_deg"] = [spread_map.get((s, 1), np.nan) for s in df["session"]]

    # ---------------- 3. Sanity cross-check vs arm_torque_torso_lag_outputs/per_pitch.csv ----------------
    lag_per_pitch_path = lag.OUT_DIR / "per_pitch.csv"
    lag_match_max_diff = np.nan
    lag_match_n = 0
    if lag_per_pitch_path.exists():
        col_pairs = [
            ("w3_exp_pitch_tot_imp", "w3_pitch_sh_axial_imp"),
            ("w3_exp_pitch_force_imp", "w3_pitch_force_imp"),
            ("w3_exp_pitch_mom_imp", "w3_pitch_mom_imp"),
            ("w3_exp_glove_tot_imp", "w3_glove_sh_axial_imp"),
            ("w3_exp_glove_force_imp", "w3_glove_force_imp"),
            ("w3_exp_glove_mom_imp", "w3_glove_mom_imp"),
            ("w2_exp_pitch_tot_imp", "w2_pitch_sh_axial_imp"),
            ("w2_exp_glove_tot_imp", "w2_glove_sh_axial_imp"),
        ]
        ref = pd.read_csv(
            lag_per_pitch_path,
            usecols=[lag.ID, *[b for _, b in col_pairs]],
            dtype={lag.ID: str},
        )
        chk = df[[lag.ID, *[a for a, _ in col_pairs]]].merge(ref, on=lag.ID, validate="one_to_one")
        lag_match_n = len(chk)
        if lag_match_n > 0:
            lag_match_max_diff = max(
                float(np.nanmax(np.abs(chk[a].to_numpy(float) - chk[b].to_numpy(float))))
                for a, b in col_pairs
            )

    valid_va = df.dropna(subset=["w3_kin_pitch_tot_imp", "w3_kin_pitch_tot_acc_imp"])
    kin_v_vs_acc_med = (
        float(np.median(np.abs(valid_va["w3_kin_pitch_tot_imp"] - valid_va["w3_kin_pitch_tot_acc_imp"])))
        if len(valid_va)
        else np.nan
    )
    kin_v_vs_acc_r = lag.safe_pearson_r(
        valid_va["w3_kin_pitch_tot_imp"].to_numpy(float),
        valid_va["w3_kin_pitch_tot_acc_imp"].to_numpy(float),
    )
    hand_len_med = float(np.nanmedian(df["hand_len_m"]))
    n_p = len(df)
    n_a = int(df["session"].nunique())
    n_r_p = int((df["p_throws"] == "R").sum())
    n_l_p = int((df["p_throws"] == "L").sum())
    sess_hand = df.groupby("session")["p_throws"].first()
    n_r_a = int((sess_hand == "R").sum())
    n_l_a = int((sess_hand == "L").sum())
    n_kin_missing = int(df["w3_kin_pitch_tot_imp"].isna().sum())

    # ---------------- 4. Build handedness_summary.csv ----------------
    summary_rows: list[dict] = []

    def add_row(
        section: str,
        window: str,
        metric: str,
        group: str,
        **kwargs,
    ) -> None:
        base_rec = {
            "section": section,
            "window": window,
            "metric": metric,
            "group": group,
            "n_pitches": np.nan,
            "n_pitchers": np.nan,
            "median": np.nan,
            "iqr_lo": np.nan,
            "iqr_hi": np.nan,
            "mean": np.nan,
            "pitcher_median": np.nan,
            "r_exp_vs_kin": np.nan,
            "rho_exp_vs_kin": np.nan,
            "r_pitcher_exp_vs_kin": np.nan,
            "ratio_med_exp_to_kin": np.nan,
            "med_pitch_ratio_exp_to_kin": np.nan,
            "slope_exp_on_kin": np.nan,
            "rmse_exp_vs_kin": np.nan,
            "rl_diff_pitch_med": np.nan,
            "rl_diff_pitcher_med": np.nan,
            "rl_diff_ci_lo": np.nan,
            "rl_diff_ci_hi": np.nan,
            "lr_ratio_pitcher_med": np.nan,
            "mwu_p_pitcher": np.nan,
            "value_str": "",
            "note": "",
        }
        base_rec.update(kwargs)
        summary_rows.append(base_rec)

    # Sanity checks
    add_row(
        "sanity",
        "all",
        "exact_replay_vs_lag_per_pitch",
        "All",
        n_pitches=lag_match_n,
        n_pitchers=n_a,
        median=lag_match_max_diff,
        value_str=f"n={lag_match_n}, max|diff|={lag_match_max_diff:.2e}",
        note="Bit-consistent reproduction of analyze_arm_torque_torso_lag.py",
    )
    add_row(
        "sanity",
        "W3",
        "left_mirror_M_equivalence",
        "L",
        n_pitches=n_l_p,
        n_pitchers=n_l_a,
        median=max_mirror_err,
        value_str=f"max|lab_align - mirror_M|={max_mirror_err:.2e} rad/s",
        note="Confirms lab-frame projection onto -axial == M=diag(1,-1,1) mirrored +axial",
    )
    add_row(
        "sanity",
        "W3",
        "kin_vel_vs_acc_and_identities",
        "All",
        n_pitches=n_p - n_kin_missing,
        n_pitchers=n_a,
        median=kin_v_vs_acc_med,
        r_exp_vs_kin=kin_v_vs_acc_r,
        value_str=(
            f"v_vs_acc r={kin_v_vs_acc_r:.6f}, med|d|={kin_v_vs_acc_med:.4f} rad/s | "
            f"decomp_err={max_kin_decomp_err:.2e}, split_err={max_kin_split_err:.2e} | "
            f"hand_len_med={hand_len_med:.3f}m, kin_miss={n_kin_missing}"
        ),
        note="Cross-checks velocity-only moving-centre H formula against direct acceleration integral",
    )

    # Part 1A: W3 force-lever vs moment parts per shoulder by handedness
    w3_part_cols = [
        ("w3_exp_pitch_force_imp", "W3", "Pitching shoulder force-lever (r x F) / Izz (rad/s)"),
        ("w3_exp_pitch_mom_imp", "W3", "Pitching shoulder joint-moment (M) / Izz (rad/s)"),
        ("w3_exp_pitch_tot_imp", "W3", "Pitching shoulder total (r x F + M) / Izz (rad/s)"),
        ("w3_exp_glove_force_imp", "W3", "Glove shoulder force-lever (r x F) / Izz (rad/s)"),
        ("w3_exp_glove_mom_imp", "W3", "Glove shoulder joint-moment (M) / Izz (rad/s)"),
        ("w3_exp_glove_tot_imp", "W3", "Glove shoulder total (r x F + M) / Izz (rad/s)"),
        ("w3_exp_arms_force_sum_imp", "W3", "Both shoulders force-lever sum / Izz (rad/s)"),
        ("w3_exp_arms_mom_sum_imp", "W3", "Both shoulders moment sum / Izz (rad/s)"),
        ("w3_exp_arms_sum_imp", "W3", "Both shoulders total sum / Izz (rad/s)"),
        ("w2_exp_pitch_force_imp", "W2", "W2 Pitching shoulder force-lever / Izz (rad/s)"),
        ("w2_exp_pitch_mom_imp", "W2", "W2 Pitching shoulder moment / Izz (rad/s)"),
        ("w2_exp_pitch_tot_imp", "W2", "W2 Pitching shoulder total / Izz (rad/s)"),
    ]
    part_lookup: dict[tuple[str, str], dict] = {}
    for col, win, desc in w3_part_cols:
        rl = rl_pitcher_diff_stats(df, col)
        for grp in ("All", "R", "L"):
            sub = df if grp == "All" else df[df["p_throws"] == grp]
            q50, q25, q75 = med_iqr(sub[col])
            ath_med = float(sub.groupby("session")[col].mean().median())
            mean_v = float(np.nanmean(sub[col]))
            rec = dict(
                n_pitches=int(sub[col].notna().sum()),
                n_pitchers=int(sub.loc[sub[col].notna(), "session"].nunique()),
                median=q50,
                iqr_lo=q25,
                iqr_hi=q75,
                mean=mean_v,
                pitcher_median=ath_med,
                rl_diff_pitch_med=rl["rl_diff_pitch_med"] if grp == "All" else np.nan,
                rl_diff_pitcher_med=rl["rl_diff_pitcher_med"] if grp == "All" else np.nan,
                rl_diff_ci_lo=rl["rl_diff_ci_lo"] if grp == "All" else np.nan,
                rl_diff_ci_hi=rl["rl_diff_ci_hi"] if grp == "All" else np.nan,
                lr_ratio_pitcher_med=rl["lr_ratio_pitcher_med"] if grp == "All" else np.nan,
                mwu_p_pitcher=rl["mwu_p"] if grp == "All" else np.nan,
                value_str=f"med={q50:+.3f} [{q25:+.3f},{q75:+.3f}] | ath_med={ath_med:+.3f}",
                note=desc,
            )
            add_row("w3_components" if win == "W3" else "w2_components", win, col, grp, **rec)
            part_lookup[(col, grp)] = rec

    # Part 1B: Fitted per-pitch / per-pitcher polarity and offset parameters by handedness
    fit_summary_lines: list[str] = []
    for sh_tag in ("pitch", "glove"):
        for grp in ("R", "L"):
            sub = df[df["p_throws"] == grp]
            by_sess = sub.groupby("session", sort=True)
            n_g_p = len(sub)
            n_g_a = len(by_sess)

            # Force sign distribution & per-pitcher stability
            fs_col = f"{sh_tag}_force_sign"
            fs_pos_p = int((sub[fs_col] > 0).sum())
            fs_neg_p = int((sub[fs_col] < 0).sum())
            fs_nu = by_sess[fs_col].nunique()
            fs_mixed_a = int((fs_nu > 1).sum())
            fs_all_pos_a = int(((fs_nu == 1) & (by_sess[fs_col].first() > 0)).sum())
            fs_all_neg_a = int(((fs_nu == 1) & (by_sess[fs_col].first() < 0)).sum())
            add_row(
                "lopo_params",
                "FP_BR",
                f"{sh_tag}_force_sign",
                grp,
                n_pitches=n_g_p,
                n_pitchers=n_g_a,
                mean=float((sub[fs_col] > 0).mean()),
                value_str=(
                    f"pitch +1/-1={fs_pos_p}/{fs_neg_p} ({100*fs_pos_p/n_g_p:.1f}%+1) | "
                    f"pitcher +1/-1/mixed={fs_all_pos_a}/{fs_all_neg_a}/{fs_mixed_a}"
                ),
                note="Force direction sign in LOPO (pitch shoulder fixed +1; glove chooses +1/-1)",
            )

            # Moment sign distribution & per-pitcher stability
            ms_col = f"{sh_tag}_moment_sign"
            ms_pos_p = int((sub[ms_col] > 0).sum())
            ms_neg_p = int((sub[ms_col] < 0).sum())
            ms_nu = by_sess[ms_col].nunique()
            ms_mixed_a = int((ms_nu > 1).sum())
            ms_all_pos_a = int(((ms_nu == 1) & (by_sess[ms_col].first() > 0)).sum())
            ms_all_neg_a = int(((ms_nu == 1) & (by_sess[ms_col].first() < 0)).sum())
            add_row(
                "lopo_params",
                "FP_BR",
                f"{sh_tag}_moment_sign",
                grp,
                n_pitches=n_g_p,
                n_pitchers=n_g_a,
                mean=float((sub[ms_col] > 0).mean()),
                value_str=(
                    f"pitch +1/-1={ms_pos_p}/{ms_neg_p} ({100*ms_pos_p/n_g_p:.1f}%+1) | "
                    f"pitcher +1/-1/mixed={ms_all_pos_a}/{ms_all_neg_a}/{ms_mixed_a}"
                ),
                note="Moment polarity sign(train_dot) in LOPO over FP->BR",
            )

            # q angle magnitude, components, Q_eff[2,2], and within-pitcher LOPO spread
            q_med, q_25, q_75 = med_iqr(sub[f"{sh_tag}_q_deg"])
            q_gt45 = 100.0 * float((sub[f"{sh_tag}_q_deg"] > 45.0).mean())
            q_gt90 = 100.0 * float((sub[f"{sh_tag}_q_deg"] > 90.0).mean())
            zz_med, zz_25, zz_75 = med_iqr(sub[f"{sh_tag}_q_eff_zz"])
            xap_med = float(np.nanmedian(sub[f"{sh_tag}_q_eff_x_ap"]))
            yml_med = float(np.nanmedian(sub[f"{sh_tag}_q_eff_y_ml"]))
            ath_spread = by_sess[f"{sh_tag}_q_lopo_spread_deg"].first()
            sp_med, sp_25, sp_75 = med_iqr(ath_spread)
            sp_fin = finite_vals(ath_spread)
            sp_p95 = float(np.percentile(sp_fin, 95.0)) if len(sp_fin) else np.nan
            qx_med = float(np.nanmedian(sub[f"{sh_tag}_qx_deg"]))
            qy_med = float(np.nanmedian(sub[f"{sh_tag}_qy_deg"]))
            qz_med = float(np.nanmedian(sub[f"{sh_tag}_qz_deg"]))

            add_row(
                "lopo_params",
                "FP_BR",
                f"{sh_tag}_q_offset_deg",
                grp,
                n_pitches=n_g_p,
                n_pitchers=n_g_a,
                median=q_med,
                iqr_lo=q_25,
                iqr_hi=q_75,
                mean=float(np.nanmean(sub[f"{sh_tag}_q_deg"])),
                pitcher_median=float(by_sess[f"{sh_tag}_q_deg"].median().median()),
                value_str=(
                    f"q_deg={q_med:.1f} [{q_25:.1f},{q_75:.1f}] (>45={q_gt45:.0f}%, >90={q_gt90:.0f}%) | "
                    f"qxyz_med=({qx_med:+.1f},{qy_med:+.1f},{qz_med:+.1f}) | "
                    f"Q_eff(zz/xap/yml)={zz_med:+.2f}/{xap_med:+.2f}/{yml_med:+.2f} | "
                    f"lopo_spread={sp_med:.1f} [{sp_25:.1f},{sp_75:.1f}] p95={sp_p95:.1f} deg"
                ),
                note="Principal rotation angle ||q|| (deg), Q_eff=R(q)@M0 alignment, and within-pitcher LOPO geodesic spread",
            )

            fpbr_fr = float(np.nanmedian(sub[f"{sh_tag}_fpbr_force_r"]))
            fpbr_mr = float(np.nanmedian(sub[f"{sh_tag}_fpbr_mom_r"]))
            w3_fr = float(np.nanmedian(sub[f"{sh_tag}_w3_force_r"]))
            w3_mr = float(np.nanmedian(sub[f"{sh_tag}_w3_mom_r"]))
            add_row(
                "lopo_power_r",
                "FP_BR_W3",
                f"{sh_tag}_power_r",
                grp,
                n_pitches=n_g_p,
                n_pitchers=n_g_a,
                median=w3_mr,
                value_str=f"FP_BR(F/M)={fpbr_fr:.3f}/{fpbr_mr:.3f} | W3(F/M)={w3_fr:.3f}/{w3_mr:.3f}",
                note="Median framewise power correlation vs official energy_flow",
            )

            fit_summary_lines.append(
                f"  {sh_tag:5s} {grp} ({n_g_p:3d}p/{n_g_a:2d}a): "
                f"F_sign +1/-1/mix={fs_all_pos_a}/{fs_all_neg_a}/{fs_mixed_a}a | "
                f"M_sign +1/-1/mix={ms_all_pos_a}/{ms_all_neg_a}/{ms_mixed_a}a ({100*ms_pos_p/n_g_p:4.1f}%+1p) | "
                f"q={q_med:5.1f}[{q_25:4.1f},{q_75:5.1f}]deg (>90={q_gt90:4.1f}%) Qzz={zz_med:+.2f} "
                f"spread={sp_med:4.1f}(p95={sp_p95:4.1f})deg | W3_pwr_r F/M={w3_fr:.2f}/{w3_mr:.2f}"
            )

    # Part 2: Independent kinematic check vs exported pitching-shoulder impulse (W3 + W2)
    kin_pairs = [
        ("W3", "pitch_tot_primary", "w3_exp_pitch_tot_imp", "w3_kin_pitch_tot_imp", "W3 pitching-shoulder total vs point-mass kinematic reaction"),
        ("W3", "pitch_force_part", "w3_exp_pitch_force_imp", "w3_kin_pitch_force_imp", "W3 pitching-shoulder force-lever (r x F) vs kinematic force-lever"),
        ("W3", "pitch_mom_part", "w3_exp_pitch_mom_imp", "w3_kin_pitch_mom_imp", "W3 pitching-shoulder joint-moment (M) vs kinematic moment about shoulder"),
        ("W3", "pitch_tot_with_spin", "w3_exp_pitch_tot_imp", "w3_kin_pitch_tot_spin_imp", "W3 sensitivity: kinematic + slender-rod transverse spin"),
        ("W3", "pitch_tot_with_ball", "w3_exp_pitch_tot_imp", "w3_kin_pitch_tot_ball_imp", "W3 sensitivity: kinematic + 0.145 kg ball at hand_jc"),
        ("W2", "pitch_tot_w2_ref", "w2_exp_pitch_tot_imp", "w2_kin_pitch_tot_imp", "W2 reference: pitching-shoulder total vs point-mass kinematic reaction"),
    ]
    kin_lookup: dict[tuple[str, str], dict] = {}

    for win, label, exp_col, kin_col, desc in kin_pairs:
        for grp in ("All", "R", "L"):
            sub = df if grp == "All" else df[df["p_throws"] == grp]
            valid = sub.dropna(subset=[exp_col, kin_col])
            exp_v = valid[exp_col].to_numpy(float)
            kin_v = valid[kin_col].to_numpy(float)
            exp_med, exp_25, exp_75 = med_iqr(exp_v)
            kin_med, kin_25, kin_75 = med_iqr(kin_v)
            r_p = lag.safe_pearson_r(exp_v, kin_v)
            rho_p = safe_spearman_r(exp_v, kin_v)
            ath = valid.groupby("session", sort=True)[[exp_col, kin_col]].mean()
            r_a = lag.safe_pearson_r(ath[exp_col].to_numpy(float), ath[kin_col].to_numpy(float))
            ratio_med = (exp_med / kin_med) if abs(kin_med) > 1e-9 else np.nan
            mask_rat = np.abs(kin_v) >= 1.0
            med_pitch_ratio = float(np.median(exp_v[mask_rat] / kin_v[mask_rat])) if mask_rat.any() else np.nan
            slope = ols_slope(kin_v, exp_v)
            rmse = float(np.sqrt(np.mean((exp_v - kin_v) ** 2))) if len(valid) else np.nan
            med_diff = float(np.median(exp_v - kin_v)) if len(valid) else np.nan

            rec = dict(
                n_pitches=len(valid),
                n_pitchers=len(ath),
                median=kin_med,
                iqr_lo=kin_25,
                iqr_hi=kin_75,
                mean=float(np.mean(kin_v)) if len(valid) else np.nan,
                pitcher_median=float(ath[kin_col].median()) if len(ath) else np.nan,
                r_exp_vs_kin=r_p,
                rho_exp_vs_kin=rho_p,
                r_pitcher_exp_vs_kin=r_a,
                ratio_med_exp_to_kin=ratio_med,
                med_pitch_ratio_exp_to_kin=med_pitch_ratio,
                slope_exp_on_kin=slope,
                rmse_exp_vs_kin=rmse,
                value_str=(
                    f"exp_med={exp_med:+.2f} vs kin_med={kin_med:+.2f} [{kin_25:+.2f},{kin_75:+.2f}] | "
                    f"r_p={r_p:.3f} (rho={rho_p:.3f}, r_a={r_a:.3f}) | "
                    f"ratio(med/pitch)={ratio_med:.3f}/{med_pitch_ratio:.3f} | slope={slope:.3f} | "
                    f"med(exp-kin)={med_diff:+.2f}, rmse={rmse:.2f}"
                ),
                note=desc,
            )
            add_row("kinematic_vs_exported", win, label, grp, **rec)
            kin_lookup[(label, grp)] = {
                **rec,
                "exp_med": exp_med,
                "kin_med": kin_med,
                "med_diff": med_diff,
            }

    # Part 3: Does the R/L difference survive the kinematic estimate?
    survival_specs = [
        ("W3", "w3_exp_pitch_tot_imp", "Exported W3 pitching-shoulder total"),
        ("W3", "w3_kin_pitch_tot_imp", "Kinematic W3 pitching-arm total (point-mass de Leva 1996)"),
        ("W3", "w3_kin_pitch_tot_spin_imp", "Kinematic W3 pitching-arm total (+ transverse spin)"),
        ("W3", "w3_kin_pitch_tot_ball_imp", "Kinematic W3 pitching-arm total (+ 0.145 kg ball)"),
        ("W3", "w3_exp_minus_kin_pitch_tot", "Discrepancy W3 (Exported minus Kinematic)"),
        ("W3", "w3_exp_pitch_force_imp", "Exported W3 pitching-shoulder force-lever"),
        ("W3", "w3_kin_pitch_force_imp", "Kinematic W3 pitching-arm force-lever"),
        ("W3", "w3_exp_pitch_mom_imp", "Exported W3 pitching-shoulder joint-moment"),
        ("W3", "w3_kin_pitch_mom_imp", "Kinematic W3 pitching-arm joint-moment"),
        ("W2", "w2_exp_pitch_tot_imp", "Exported W2 pitching-shoulder total"),
        ("W2", "w2_kin_pitch_tot_imp", "Kinematic W2 pitching-arm total"),
    ]
    surv_lookup: dict[str, dict[str, float]] = {}
    for win, col, desc in survival_specs:
        rl = rl_pitcher_diff_stats(df, col)
        surv_lookup[col] = rl
        add_row(
            "rl_survival",
            win,
            col,
            "R_vs_L",
            n_pitches=int(df[col].notna().sum()),
            n_pitchers=int(rl["n_r_a"] + rl["n_l_a"]),
            rl_diff_pitch_med=rl["rl_diff_pitch_med"],
            rl_diff_pitcher_med=rl["rl_diff_pitcher_med"],
            rl_diff_ci_lo=rl["rl_diff_ci_lo"],
            rl_diff_ci_hi=rl["rl_diff_ci_hi"],
            lr_ratio_pitcher_med=rl["lr_ratio_pitcher_med"],
            mwu_p_pitcher=rl["mwu_p"],
            value_str=(
                f"pitch R/L={rl['r_pitch_med']:+.2f}/{rl['l_pitch_med']:+.2f} | "
                f"pitcher R/L={rl['r_pitcher_med']:+.2f}/{rl['l_pitcher_med']:+.2f} | "
                f"R-L={rl['rl_diff_pitcher_med']:+.2f} [{rl['rl_diff_ci_lo']:+.2f},{rl['rl_diff_ci_hi']:+.2f}] | "
                f"L/R={rl['lr_ratio_pitcher_med']:.3f} | mwu_p={rl['mwu_p']:.4g}"
            ),
            note=desc,
        )

    # Objective survival verdict
    exp_rl = surv_lookup["w3_exp_pitch_tot_imp"]
    kin_rl = surv_lookup["w3_kin_pitch_tot_imp"]
    gap_exp = exp_rl["rl_diff_pitcher_med"]
    gap_kin = kin_rl["rl_diff_pitcher_med"]
    same_dir = np.isfinite(gap_exp) and np.isfinite(gap_kin) and (gap_exp * gap_kin > 0.0)
    retained = (gap_kin / gap_exp) if (np.isfinite(gap_exp) and abs(gap_exp) > 1e-9) else np.nan
    if same_dir and kin_rl["mwu_p"] < 0.05 and abs(gap_kin) >= 0.5 * abs(gap_exp):
        verdict = "SURVIVES_KINEMATIC_CHECK"
    elif same_dir and (kin_rl["mwu_p"] < 0.05 or abs(gap_kin) >= 0.25 * abs(gap_exp)):
        verdict = "PARTIALLY_SURVIVES_ATTENUATED"
    else:
        verdict = "DOES_NOT_SURVIVE_ARTIFACT_SUSPECTED"

    add_row(
        "verdict",
        "W3",
        "rl_difference_survival",
        "R_vs_L",
        n_pitches=n_p - n_kin_missing,
        n_pitchers=n_a,
        rl_diff_pitcher_med=gap_kin,
        rl_diff_ci_lo=kin_rl["rl_diff_ci_lo"],
        rl_diff_ci_hi=kin_rl["rl_diff_ci_hi"],
        lr_ratio_pitcher_med=kin_rl["lr_ratio_pitcher_med"],
        mwu_p_pitcher=kin_rl["mwu_p"],
        value_str=(
            f"{verdict} | exp_gap={gap_exp:+.2f} (L/R={exp_rl['lr_ratio_pitcher_med']:.2f}, p={exp_rl['mwu_p']:.3g}) -> "
            f"kin_gap={gap_kin:+.2f} [{kin_rl['rl_diff_ci_lo']:+.2f},{kin_rl['rl_diff_ci_hi']:+.2f}] "
            f"(L/R={kin_rl['lr_ratio_pitcher_med']:.2f}, p={kin_rl['mwu_p']:.3g}) | retained={retained:.2f}"
        ),
        note="Pitcher-level R-L median difference survival from exported to independent kinematic pitching-arm impulse",
    )

    # ---------------- 5. Save outputs (2 CSVs) ----------------
    summary_df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "per_pitch.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_DIR / "handedness_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------- 6. Compact stdout summary ----------------
    print(
        f"Sanity: n={n_p}p/{n_a}a ({n_r_p}p/{n_r_a}a R, {n_l_p}p/{n_l_a}a L) | "
        f"lag_replay max|d|={lag_match_max_diff:.2e} (n={lag_match_n}) | "
        f"L_mirror max|d|={max_mirror_err:.2e} | "
        f"kin_v_vs_acc r={kin_v_vs_acc_r:.5f} med|d|={kin_v_vs_acc_med:.4f} | "
        f"hand_len_med={hand_len_med:.3f}m | kin_miss={n_kin_missing}"
    )

    print("W3 Exported Components (rad/s; + toward home, - braking; pitch med [IQR]):")
    for col in (
        "w3_exp_pitch_force_imp",
        "w3_exp_pitch_mom_imp",
        "w3_exp_pitch_tot_imp",
        "w3_exp_glove_force_imp",
        "w3_exp_glove_mom_imp",
        "w3_exp_glove_tot_imp",
    ):
        rr = part_lookup[(col, "R")]
        ll = part_lookup[(col, "L")]
        print(
            f"  {col:23s} | R={rr['median']:+6.2f} [{rr['iqr_lo']:+6.2f},{rr['iqr_hi']:+6.2f}] (ath {rr['pitcher_median']:+6.2f}) | "
            f"L={ll['median']:+6.2f} [{ll['iqr_lo']:+6.2f},{ll['iqr_hi']:+6.2f}] (ath {ll['pitcher_median']:+6.2f})"
        )

    print("LOPO Fit Params (FP->BR calibration; F_sign/M_sign pitcher +1/-1/mix; q deg; Q_eff[2,2]; LOPO spread):")
    for line in fit_summary_lines:
        print(line)

    print("Kinematic vs Exported Pitching Shoulder (de Leva 1996 point-mass reaction on thorax, rad/s):")
    for label in ("pitch_tot_primary", "pitch_force_part", "pitch_mom_part", "pitch_tot_with_spin", "pitch_tot_with_ball", "pitch_tot_w2_ref"):
        r_d = kin_lookup[(label, "R")]
        l_d = kin_lookup[(label, "L")]
        a_d = kin_lookup[(label, "All")]
        print(
            f"  {label:19s} | All r={a_d['r_exp_vs_kin']:+.3f} rat={a_d['ratio_med_exp_to_kin']:.2f} | "
            f"R exp/kin={r_d['exp_med']:+6.2f}/{r_d['kin_med']:+6.2f} r={r_d['r_exp_vs_kin']:+.3f} "
            f"rat(med/p)={r_d['ratio_med_exp_to_kin']:.2f}/{r_d['med_pitch_ratio_exp_to_kin']:.2f} | "
            f"L exp/kin={l_d['exp_med']:+6.2f}/{l_d['kin_med']:+6.2f} r={l_d['r_exp_vs_kin']:+.3f} "
            f"rat(med/p)={l_d['ratio_med_exp_to_kin']:.2f}/{l_d['med_pitch_ratio_exp_to_kin']:.2f}"
        )

    disc_rl = surv_lookup["w3_exp_minus_kin_pitch_tot"]
    w2_exp_rl = surv_lookup["w2_exp_pitch_tot_imp"]
    w2_kin_rl = surv_lookup["w2_kin_pitch_tot_imp"]
    print(
        f"RL_Survival(W3): {verdict} | "
        f"exp R/L_ath={exp_rl['r_pitcher_med']:+.2f}/{exp_rl['l_pitcher_med']:+.2f} "
        f"(R-L={gap_exp:+.2f} [{exp_rl['rl_diff_ci_lo']:+.2f},{exp_rl['rl_diff_ci_hi']:+.2f}], L/R={exp_rl['lr_ratio_pitcher_med']:.2f}, p={exp_rl['mwu_p']:.3g}) | "
        f"kin R/L_ath={kin_rl['r_pitcher_med']:+.2f}/{kin_rl['l_pitcher_med']:+.2f} "
        f"(R-L={gap_kin:+.2f} [{kin_rl['rl_diff_ci_lo']:+.2f},{kin_rl['rl_diff_ci_hi']:+.2f}], L/R={kin_rl['lr_ratio_pitcher_med']:.2f}, p={kin_rl['mwu_p']:.3g}) | "
        f"retained={retained:.2f}"
    )
    print(
        f"RL_Discrepancy: W3(exp-kin) R/L_ath={disc_rl['r_pitcher_med']:+.2f}/{disc_rl['l_pitcher_med']:+.2f} "
        f"(R-L={disc_rl['rl_diff_pitcher_med']:+.2f}, p={disc_rl['mwu_p']:.3g}) | "
        f"W2 exp R/L_p={w2_exp_rl['r_pitch_med']:+.2f}/{w2_exp_rl['l_pitch_med']:+.2f} vs "
        f"kin R/L_p={w2_kin_rl['r_pitch_med']:+.2f}/{w2_kin_rl['l_pitch_med']:+.2f} (kin p={w2_kin_rl['mwu_p']:.3g})"
    )
    print(f"Outputs: {OUT_DIR} (2 CSVs: per_pitch.csv, handedness_summary.csv)")


if __name__ == "__main__":
    main()
