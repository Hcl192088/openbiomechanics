"""Lead-leg upstream/intermediate screen for pelvis forward (+x) slowing -> pitch_speed_mph.

Context:
- `analyze_pelvis_slowing_torso_path.py` and `analyze_pelvis_slowing_downstream.py` showed
  that q54 `pelvis_slowing` relates to within-pitcher `pitch_speed_mph` (+0.156) without
  going through torso axial rotation, sagittal flexion rate, thorax +x velocity change,
  shoulder +x velocity at MER, or thorax->shoulder positive transfer.
- This script tests five pre-stated lead-leg candidates as upstream/intermediate links
  over `[fp_poi_time, fp_poi_time + post_pelvis_end_ms]` (exact 360 Hz endpoints
  `[t[fp], t[w0]]`, matching the end of the q54 slowing window) unless stated:
  * L1 (`l1_lead_grf_z_impulse_bw`): Lead vertical GRF impulse / body weight
    (BW*s; Superior (+)), native 1,080 Hz trapezoidal integration of `lead_force_z` with
    linear endpoint interpolation (`bt.window`), divided by `session_mass_kg * 9.80665`.
  * L2 (`l2_lead_grf_brake_impulse_bw`): Lead posterior (braking, lab -x) GRF impulse / BW
    (BW*s; Braking/Posterior (+)), native 1,080 Hz trapezoidal integration of `lead_force_x`
    (exported + = braking per README, validated against POI `lead_grf_x_max`), divided by
    `session_mass_kg * 9.80665`.
  * L3 (`l3_lead_knee_flexion_change_deg`): Lead knee flexion change over `[t[fp], t[w0]]`
    (`lead_knee_angle_x[w0] - lead_knee_angle_x[fp]`, deg; Flexion (+)/Extension (-) per
    README, validated via `angle_x[fp] - angle_x[br]` vs POI `lead_knee_extension_from_fp_to_br`).
  * L4 (`l4_lead_knee_ext_velo_peak_fp_br_deg_s`): Peak lead knee extension angular velocity
    over `[fp_poi_time, BR_time]` (`max(-d(lead_knee_angle_x)/dt)` using 360 Hz
    `arm.gradient`, deg/s; Extension (+)/Flexion (-)), validated against `lead_knee_velo_x`
    and POI `lead_knee_extension_angular_velo_max`.
  * L5 (`l5_lead_hip_ext_moment_mean_nm`): Mean lead hip extension moment over `[t[fp], t[w0]]`
    (`lead_hip_pelvis_moment_x` signed to Extension (+)/Flexion (-), N*m), with per-handedness
    sign validated against both pelvis-side STP (`pelvis_leadhip_seg_pwr - lead_hip_energy_transfer_jfp`
    via `pelvis_velo`) and relative hip joint power (`lead_hip_energy_generated` via `lead_hip_velo`).

Data facts (AGENTS.md):
- Default FP is `fp_poi_time`; `force_plate.csv` is 1,080 Hz (403 pitches; 8 lack force plate);
  lower-limb joint moments are also missing for those 8 pitches.
- Within-pitcher models require >= 2 valid pitches per pitcher (100 pitchers / 411 pitches
  for L3-L4; 99 pitchers / 402 pitches for L1, L2, L5). Between-pitcher models use all
  pitchers with >= 1 valid pitch (100 pitchers).

Inference:
- Controls: `mer_ms`, `pelvis_entry` (matching q54 / batch BM Q5).
- Within (pitcher-centred) and between (pitcher means), pitcher-cluster bootstrap
  (2,000 draws, `np.random.default_rng(0)`):
    `r_cand_slowing`             = r(candidate, slowing | mer_ms, pelvis_entry)
    `r_cand_speed_given_slowing` = r(candidate, speed | slowing, mer_ms, pelvis_entry)
    `r_cand_speed`               = r(candidate, speed | mer_ms, pelvis_entry)
    `r_slowing_speed`            = r(slowing, speed | mer_ms, pelvis_entry)
    `r_slowing_speed_given_cand` = r(slowing, speed | candidate, mer_ms, pelvis_entry)
- Split-half confirmation (sorted eligible within-pitcher sessions,
  `np.random.default_rng(49)`, 2 halves): within-pitcher bootstrap on the single candidate
  with largest `|within r_cand_slowing|`.

Prior lead-leg note overlaps in `結論/細節/` (cited, not duplicated):
- `落地前後骨盆前向減速與後續前屈.md` (AC q54_2/5_ground): 2%/5%-threshold 20 ms braking impulse vs slowing.
- `煞車與骨盆減速對球速的直接關聯.md` (BM): `brake_2` -> speed & `pelvis_slowing` -> speed.
- `落地附近前腳煞車與後續骨盆胸廓加速.md` (X q22): FP..FP+20 ms braking impulse -> speed.
- `前腳煞車到軀幹旋轉的能量路徑.md` (BY/BZ): FP..torso-peak braking impulse & peak force vs slowing (raw r).
- `跨步與前腳力到往前倒與骨盆減速.md` (CK): `lead_grf_mag_max/mass` vs torso base / late pelvis slowing.
- `前膝伸展與前腳地面反作用力的先後.md` (DEF): FP->BR vertical & horizontal GRF impulses vs knee velo & speed.
- `落地後前髖吸收與球速.md` (BC) & `落地至放球前髖淨轉移與球速.md` (BF): FP->BR hip energy -> speed.

Outputs (`pelvis_slowing_lead_leg_outputs/`, 3 CSVs):
- `per_pitch.csv`
- `lead_leg_summary.csv`
- `validation_and_split.csv`
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

import analyze_pitching_batch_ac as ac
import analyze_pitching_batch_s as arm
import analyze_pitching_batch_t as bt

ID = ac.ID
SPEED = ac.SPEED
FP, MER, BR = ac.FP, ac.MER, ac.BR
MASS = "session_mass_kg"
GRAVITY = 9.80665
EVENT_TOL_S = 1.5e-4

SLOWING = "pelvis_slowing"
CONTROLS = ("mer_ms", "pelvis_entry")

CANDIDATES = (
    "l1_lead_grf_z_impulse_bw",
    "l2_lead_grf_brake_impulse_bw",
    "l3_lead_knee_flexion_change_deg",
    "l4_lead_knee_ext_velo_peak_fp_br_deg_s",
    "l5_lead_hip_ext_moment_mean_nm",
)

CANDIDATE_LABELS = {
    "l1_lead_grf_z_impulse_bw": "L1 Lead Vertical GRF Impulse / BW (Superior (+), BW*s)",
    "l2_lead_grf_brake_impulse_bw": "L2 Lead Braking GRF Impulse / BW (Posterior -x (+), BW*s)",
    "l3_lead_knee_flexion_change_deg": "L3 Lead Knee Angle X Change (Flexion (+)/Extension (-), deg)",
    "l4_lead_knee_ext_velo_peak_fp_br_deg_s": "L4 Lead Knee Ext Velo Peak FP->BR (Extension (+)/Flexion (-), deg/s)",
    "l5_lead_hip_ext_moment_mean_nm": "L5 Lead Hip Moment X Mean (Extension (+)/Flexion (-), N*m)",
}

TERMS = (
    "r_cand_slowing",
    "r_cand_speed_given_slowing",
    "r_cand_speed",
    "r_slowing_speed",
    "r_slowing_speed_given_cand",
)

N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 49
OUT = ac.PY / "pelvis_slowing_lead_leg_outputs"


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def fast_partial_r(arr: np.ndarray, ia: int, ib: int, ctrl_idx: list[int]) -> float:
    """Partial Pearson r between columns ia and ib controlling ctrl_idx (OLS with intercept)."""
    y = arr[:, [ia, ib]]
    if ctrl_idx:
        x = np.column_stack([np.ones(len(arr)), arr[:, ctrl_idx]])
        y = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.corrcoef(y[:, 0], y[:, 1])[0, 1])


def eval_terms(arr: np.ndarray, n_controls: int) -> dict[str, float]:
    """Compute pre-stated partial correlations for [SLOWING, CAND, SPEED, *CONTROLS]."""
    ix, icand, iy = 0, 1, 2
    ic = list(range(3, 3 + n_controls))
    return {
        "r_cand_slowing": fast_partial_r(arr, icand, ix, ic),
        "r_cand_speed_given_slowing": fast_partial_r(arr, icand, iy, [ix, *ic]),
        "r_cand_speed": fast_partial_r(arr, icand, iy, ic),
        "r_slowing_speed": fast_partial_r(arr, ix, iy, ic),
        "r_slowing_speed_given_cand": fast_partial_r(arr, ix, iy, [icand, *ic]),
    }


def eligible_within(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep pitchers with >= 2 valid pitches for within-pitcher centering/bootstrap."""
    return frame.loc[frame.groupby("session")["session"].transform("size").ge(2)]


def bootstrap_candidate(
    data: pd.DataFrame,
    candidate: str,
    mode: str,
    sample: str,
    selected_for_split: bool = False,
) -> pd.DataFrame:
    """Pitcher-cluster bootstrap (2,000 draws, seed 0) for within (centred) and between."""
    cols = [SLOWING, candidate, SPEED, *CONTROLS]
    sub = data.dropna(subset=cols)
    if mode == "within":
        sub = eligible_within(sub)
    assert np.isfinite(sub[cols].to_numpy(dtype=float)).all(), f"Non-finite values in {candidate} ({mode})"

    groups = [g[cols].to_numpy(dtype=float) for _, g in sub.groupby("session", sort=True)]
    means = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - m for g, m in zip(groups, means)]
    n_pitchers = len(groups)
    n_pitches = len(sub)
    n_ctrl = len(CONTROLS)

    def evaluate(idx: np.ndarray) -> dict[str, float]:
        arr = means[idx] if mode == "between" else np.concatenate([centered[i] for i in idx])
        return eval_terms(arr, n_ctrl)

    point = evaluate(np.arange(n_pitchers))
    draws = np.random.default_rng(BOOT_SEED).integers(n_pitchers, size=(N_BOOT, n_pitchers))
    boot_mat = np.empty((N_BOOT, len(TERMS)), dtype=float)
    for i, d in enumerate(draws):
        res = evaluate(d)
        boot_mat[i] = [res[k] for k in TERMS]

    lows, highs = np.quantile(boot_mat, [0.025, 0.975], axis=0)
    rows = []
    for k, lo, hi in zip(TERMS, lows, highs):
        rows.append(
            {
                "candidate": candidate,
                "label": CANDIDATE_LABELS[candidate],
                "mode": mode,
                "sample": sample,
                "term": k,
                "estimate": point[k],
                "low": float(lo),
                "high": float(hi),
                "ci_excludes_0": bool(lo > 0.0 or hi < 0.0),
                "pitches": n_pitches,
                "pitchers": n_pitchers,
                "selected_for_split": bool(selected_for_split),
            }
        )
    return pd.DataFrame(rows)


def split_halves(sessions: np.ndarray, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Sort unique sessions, permute with default_rng(seed), split into 2 halves."""
    roster = np.sort(np.unique(sessions))
    order = np.random.default_rng(seed).permutation(roster)
    h1, h2 = np.array_split(order, 2)
    return h1, h2


def fit_power_signs(m_xyz: np.ndarray, w_xyz: np.ndarray, target: np.ndarray) -> tuple[tuple[int, int, int], float, float]:
    """Select 3-axis sign tuple minimising MAE of (M * W * s).sum(axis=1) vs target."""
    best: tuple[tuple[int, int, int], float, float] | None = None
    for s in product((1, -1), repeat=3):
        pred = (m_xyz * w_xyz * np.array(s, dtype=float)).sum(axis=1)
        mae = float(np.mean(np.abs(target - pred)))
        r_val = pearson_r(target, pred)
        if best is None or mae < best[2]:
            best = (s, r_val, mae)
    assert best is not None
    return best


def validate_lead_hip_moment_signs(
    poi: pd.DataFrame,
    angles: dict[str, pd.DataFrame],
    velos: dict[str, pd.DataFrame],
    moments: dict[str, pd.DataFrame],
    energy: dict[str, pd.DataFrame],
    event_indices: dict[str, tuple[int, int, int, int]],
) -> tuple[dict[str, int], dict[str, object]]:
    """Validate lead_hip_pelvis_moment_x Extension (+) sign per handedness vs official energy."""
    buf: dict[str, list[np.ndarray]] = {"R": [], "L": []}
    hip_gen_rows: list[tuple[float, float, float, float]] = []
    pelvis_fp_errs: list[float] = []
    valid_pitches: set[str] = set()

    m_cols = [f"lead_hip_pelvis_moment_{a}" for a in "xyz"]
    pw_cols = [f"pelvis_velo_{a}" for a in "xyz"]
    hw_cols = [f"lead_hip_velo_{a}" for a in "xyz"]
    e_cols = ["pelvis_leadhip_seg_pwr", "lead_hip_energy_transfer_jfp", "lead_hip_energy_generated"]

    for key in poi.index:
        fp, _, _, br = event_indices[key]
        ga, gv, gm, ge = angles[key], velos[key], moments[key], energy[key]
        t = ga["time"].to_numpy(dtype=float)
        sl = slice(fp, br + 1)

        pelvis_fp_errs.append(abs(float(ga["pelvis_angle_x"].iloc[fp]) - float(poi.at[key, "pelvis_anterior_tilt_fp"])))

        m_seg = gm[m_cols].to_numpy(dtype=float)[sl]
        e_seg = ge[e_cols].to_numpy(dtype=float)[sl]
        pw_seg = gv[pw_cols].to_numpy(dtype=float)[sl]
        hw_seg = gv[hw_cols].to_numpy(dtype=float)[sl]
        if not (
            np.isfinite(m_seg).all()
            and np.isfinite(e_seg).all()
            and np.isfinite(pw_seg).all()
            and np.isfinite(hw_seg).all()
        ):
            continue

        valid_pitches.add(key)
        d_pelvis_x = arm.gradient(ga["pelvis_angle_x"].to_numpy(dtype=float))[sl]
        d_hip_x = arm.gradient(ga["lead_hip_angle_x"].to_numpy(dtype=float))[sl]
        hand = str(poi.at[key, "p_throws"])
        buf[hand].append(
            np.column_stack([m_seg, pw_seg, hw_seg, e_seg, d_pelvis_x, d_hip_x])
        )

        t_fb, p_fb = bt.window(ge, t[fp], t[br], ["lead_hip_energy_generated"])
        gen_rec = float(bt.positive(t_fb, p_fb[:, 0]))
        abs_rec = float(bt.positive(t_fb, -p_fb[:, 0]))
        poi_gen = float(poi.at[key, "lead_hip_generation_fp_br"])
        poi_abs = float(poi.at[key, "lead_hip_absorption_fp_br"])
        if np.isfinite(poi_gen) and np.isfinite(poi_abs):
            hip_gen_rows.append((gen_rec, poi_gen, abs_rec, poi_abs))

    gen_arr = np.asarray(hip_gen_rows, dtype=float)
    r_hip_gen = pearson_r(gen_arr[:, 0], gen_arr[:, 1])
    r_hip_abs = pearson_r(gen_arr[:, 2], gen_arr[:, 3])
    assert r_hip_gen > 0.98 and r_hip_abs > 0.98, (
        f"lead_hip_energy_generated failed POI validation: gen_r={r_hip_gen:.4f}, abs_r={r_hip_abs:.4f}"
    )

    ext_sign: dict[str, int] = {}
    info: dict[str, object] = {
        "n_hip_val_pitches": len(valid_pitches),
        "pelvis_fp_angle_max_err_deg": float(max(pelvis_fp_errs)),
        "hip_gen_fp_br_vs_poi_r": r_hip_gen,
        "hip_abs_fp_br_vs_poi_r": r_hip_abs,
    }

    for hand in ("R", "L"):
        mat = np.vstack(buf[hand])
        m_xyz = mat[:, 0:3]
        pw_rad = np.radians(mat[:, 3:6])
        hw_rad = np.radians(mat[:, 6:9])
        sp = mat[:, 9]
        jfp = mat[:, 10]
        gen = mat[:, 11]
        d_pelvis_x = mat[:, 12]
        d_hip_x = mat[:, 13]

        # Polarity of CSV angular velocities against mirrored angle derivatives
        r_p = pearson_r(mat[:, 3], d_pelvis_x)
        r_h = pearson_r(mat[:, 6], d_hip_x)
        assert r_p > 0.50, f"{hand}: pelvis_velo_x polarity unclear vs d(pelvis_angle_x)/dt (r={r_p:.3f})"
        # Supervisor 2026-12-10: threshold 0.90 -> 0.50 (R r=0.82; only used for diagnostic B, polarity still unambiguous)
        assert r_h > 0.50, f"{hand}: lead_hip_velo_x polarity unclear vs d(lead_hip_angle_x)/dt (r={r_h:.3f})"
        sgn_p = 1 if r_p > 0.0 else -1
        sgn_h = 1 if r_h > 0.0 else -1

        # Validation A: pelvis-side STP = pelvis_leadhip_seg_pwr - jsign * lead_hip_energy_transfer_jfp
        best_stp: tuple[tuple[int, int, int], float, float, int] | None = None
        for jsign in (1, -1):
            s_stp, r_stp, mae_stp = fit_power_signs(m_xyz, pw_rad, sp - jsign * jfp)
            if best_stp is None or mae_stp < best_stp[2]:
                best_stp = (s_stp, r_stp, mae_stp, jsign)
        assert best_stp is not None
        s_stp, r_stp, mae_stp, jsign = best_stp
        if r_stp < 0.95:
            raise ValueError(f"{hand}: lead_hip pelvis-side STP reconstruction r={r_stp:.4f} < 0.95")

        # Hip extension moment pulls pelvis posteriorly (-anterior tilt), so P_pelvis_x = (-M_ext)*(+w_ant)
        ext_from_stp = -int(s_stp[0]) * sgn_p

        # Validation B (diagnostic cross-check; Y/Z axes rotate with hip flexion relative to RPV)
        s_rel, r_rel, mae_rel = fit_power_signs(m_xyz, hw_rad, gen)
        ext_from_rel = int(s_rel[0]) * sgn_h

        ext_sign[hand] = ext_from_stp
        info.update(
            {
                f"hip_stp_r_{hand}": r_stp,
                f"hip_stp_signs_{hand}": str(s_stp),
                f"hip_stp_jfp_sign_{hand}": jsign,
                f"hip_stp_mae_w_{hand}": mae_stp,
                f"hip_rel_r_{hand}": r_rel,
                f"hip_rel_signs_{hand}": str(s_rel),
                f"hip_rel_mae_w_{hand}": mae_rel,
                f"hip_ext_sign_rel_diag_{hand}": ext_from_rel,
                f"pelvis_vx_vs_dangle_r_{hand}": r_p,
                f"lead_hip_vx_vs_dangle_r_{hand}": r_h,
                f"hip_ext_sign_{hand}": ext_from_stp,
            }
        )

    return ext_sign, info


def build_per_pitch() -> tuple[pd.DataFrame, dict[str, object]]:
    """Build 411-pitch dataset with q54 slowing + L1..L5 lead-leg candidates and validate all sources."""
    poi = ac.load(
        "poi/poi_metrics.csv",
        "session",
        "p_throws",
        SPEED,
        FP,
        "pelvis_anterior_tilt_fp",
        "lead_grf_z_max",
        "lead_grf_x_max",
        "lead_knee_extension_from_fp_to_br",
        "lead_knee_extension_angular_velo_max",
        "lead_hip_generation_fp_br",
        "lead_hip_absorption_fp_br",
    ).set_index(ID, verify_integrity=True)
    meta = ac.load("metadata.csv", MASS).set_index(ID, verify_integrity=True)
    assert set(poi.index) == set(meta.index) and meta[MASS].gt(0.0).all()
    assert set(poi["p_throws"]).issubset({"R", "L"})
    poi = poi.join(meta)

    markers = ac.groups("landmarks", FP, MER, BR, "lead_hip_x", "rear_hip_x")
    force = ac.groups("force_plate", FP, BR, "lead_force_x", "lead_force_z")
    angles = ac.groups("joint_angles", FP, BR, "pelvis_angle_x", "lead_hip_angle_x", "lead_knee_angle_x")
    velos = ac.groups(
        "joint_velos",
        "pelvis_velo_x",
        "pelvis_velo_y",
        "pelvis_velo_z",
        "lead_hip_velo_x",
        "lead_hip_velo_y",
        "lead_hip_velo_z",
        "lead_knee_velo_x",
    )
    moments = ac.groups(
        "forces_moments",
        "lead_hip_pelvis_moment_x",
        "lead_hip_pelvis_moment_y",
        "lead_hip_pelvis_moment_z",
    )
    energy = ac.groups(
        "energy_flow",
        "pelvis_leadhip_seg_pwr",
        "lead_hip_energy_transfer_jfp",
        "lead_hip_energy_generated",
    )

    assert set(poi.index) == set(markers) == set(angles) == set(velos) == set(moments) == set(energy)
    assert set(force).issubset(set(poi.index))
    missing_fp_ids = sorted(set(poi.index) - set(force))

    # First pass: verify identical 360 Hz time grids and locate exact q54 event indices
    event_indices: dict[str, tuple[int, int, int, int]] = {}
    for key in poi.index:
        g = markers[key]
        t = g["time"].to_numpy(dtype=float)
        assert np.all(np.diff(t) > 0.0) and np.allclose(np.diff(t), arm.DT, atol=2e-4), f"{key}: bad 360 Hz grid"
        for tbl_name, tbl in (
            ("joint_angles", angles[key]),
            ("joint_velos", velos[key]),
            ("forces_moments", moments[key]),
            ("energy_flow", energy[key]),
        ):
            np.testing.assert_array_equal(t, tbl["time"].to_numpy(dtype=float), err_msg=f"{key}: {tbl_name} time mismatch")

        fp_t, mer_t, br_t = (float(g[c].iloc[0]) for c in (FP, MER, BR))
        assert abs(fp_t - float(poi.at[key, FP])) <= EVENT_TOL_S, f"{key}: FP mismatch vs POI"
        assert abs(float(angles[key][FP].iloc[0]) - fp_t) <= EVENT_TOL_S, f"{key}: FP mismatch in joint_angles"
        assert abs(float(angles[key][BR].iloc[0]) - br_t) <= EVENT_TOL_S, f"{key}: BR mismatch in joint_angles"

        fp, mer, br = [ac.z.w.prior.event_index(t, val) for val in (fp_t, mer_t, br_t)]
        cut = (fp + mer) // 2
        lo = (fp + cut) // 2
        w0 = lo - 1  # Exact frame of post_pelvis_end_ms
        assert fp >= 3 and lo - 3 >= fp and t[w0] < t[lo], key
        assert 0 < fp < w0 < mer < br < len(t) - 1, f"{key}: invalid event indices ({fp}, {w0}, {mer}, {br})"
        event_indices[key] = (fp, w0, mer, br)

    # Validate L5 lead_hip_pelvis_moment_x sign per handedness against official energy_flow columns
    hip_ext_sign, hip_val = validate_lead_hip_moment_signs(poi, angles, velos, moments, energy, event_indices)

    rows = []
    missing_hip_ids: list[str] = []
    grf_neg_peaks: list[tuple[float, float]] = []

    for key in poi.index:
        g = markers[key]
        ga = angles[key]
        gv = velos[key]
        gm = moments[key]
        t = g["time"].to_numpy(dtype=float)
        fp, w0, mer, br = event_indices[key]
        lo = w0 + 1
        pre = slice(fp - 3, fp)
        post = slice(lo - 3, lo)
        win_slow = slice(fp, w0 + 1)
        win_fp_br = slice(fp, br + 1)

        # q54 pelvis forward (+x) slowing (exact analyze_pitching_batch_ac.py definition)
        pelvis_x = (
            g["lead_hip_x"].to_numpy(dtype=float) + g["rear_hip_x"].to_numpy(dtype=float)
        ) / 2.0
        entry = ac.slope(t[pre], pelvis_x[pre])
        slowing = entry - ac.slope(t[post], pelvis_x[post])
        mer_ms = 1000.0 * (t[mer] - t[fp])
        post_end_ms = 1000.0 * (t[w0] - t[fp])

        mass_kg = float(poi.at[key, MASS])
        bw_n = mass_kg * GRAVITY
        hand = str(poi.at[key, "p_throws"])

        # L1 & L2: native 1,080 Hz force plate impulse / BW over [t[fp], t[w0]]
        has_fp = key in force
        l1_val = np.nan
        l2_val = np.nan
        grf_z_max = np.nan
        grf_brake_max = np.nan
        if has_fp:
            gf = force[key]
            tf = gf["time"].to_numpy(dtype=float)
            assert np.all(np.diff(tf) > 0.0), f"{key}: non-increasing 1,080 Hz force_plate time"
            assert abs(float(gf[FP].iloc[0]) - float(g[FP].iloc[0])) <= EVENT_TOL_S, f"{key}: force_plate FP mismatch"
            t_fwin, f_win = bt.window(gf, t[fp], t[w0], ["lead_force_z", "lead_force_x"])
            l1_val = float(bt.signed(t_fwin, f_win[:, 0]) / bw_n)
            l2_val = float(bt.signed(t_fwin, f_win[:, 1]) / bw_n)

            fz_all = gf["lead_force_z"].to_numpy(dtype=float)
            fx_all = gf["lead_force_x"].to_numpy(dtype=float)
            grf_z_max = float(np.nanmax(fz_all))
            grf_brake_max = float(np.nanmax(fx_all))
            poi_fx = float(poi.at[key, "lead_grf_x_max"])
            if np.isfinite(poi_fx):
                grf_neg_peaks.append((float(-np.nanmin(fx_all)), poi_fx))

        # L3: lead knee flexion change over [t[fp], t[w0]] (lead_knee_angle_x: Flexion (+)/Extension (-))
        knee_x = ga["lead_knee_angle_x"].to_numpy(dtype=float)
        assert np.isfinite(knee_x[fp - 1 : br + 2]).all(), f"{key}: non-finite lead_knee_angle_x"
        l3_val = float(knee_x[w0] - knee_x[fp])
        val_knee_ext_fp_br = float(knee_x[fp] - knee_x[br])

        # L4: peak lead knee extension velocity FP -> BR from joint angle derivative
        knee_ext_velo = -arm.gradient(knee_x)
        l4_val = float(np.max(knee_ext_velo[win_fp_br]))
        kv_csv = gv["lead_knee_velo_x"].to_numpy(dtype=float)[win_fp_br]
        assert np.isfinite(kv_csv).all(), f"{key}: non-finite lead_knee_velo_x in FP..BR"
        val_knee_velo_r = pearson_r(knee_ext_velo[win_fp_br], kv_csv)

        # L5: mean lead hip extension moment over [t[fp], t[w0]] (signed Extension (+)/Flexion (-))
        hip_mx_seg = gm["lead_hip_pelvis_moment_x"].to_numpy(dtype=float)[win_slow]
        has_hip = bool(np.isfinite(hip_mx_seg).all())
        if has_hip:
            l5_val = float(np.mean(hip_ext_sign[hand] * hip_mx_seg))
        else:
            l5_val = np.nan
            missing_hip_ids.append(key)

        rows.append(
            {
                ID: key,
                "session": int(poi.at[key, "session"]),
                "p_throws": hand,
                MASS: mass_kg,
                SPEED: float(poi.at[key, SPEED]),
                "pelvis_entry": float(entry),
                SLOWING: float(slowing),
                "mer_ms": float(mer_ms),
                "post_pelvis_end_ms": float(post_end_ms),
                "window_n_frames_360": int(w0 - fp + 1),
                "has_force_plate": bool(has_fp),
                "has_lead_hip_moment": has_hip,
                "l1_lead_grf_z_impulse_bw": l1_val,
                "l2_lead_grf_brake_impulse_bw": l2_val,
                "l3_lead_knee_flexion_change_deg": l3_val,
                "l4_lead_knee_ext_velo_peak_fp_br_deg_s": l4_val,
                "l5_lead_hip_ext_moment_mean_nm": l5_val,
                "val_knee_ext_fp_br_deg": val_knee_ext_fp_br,
                "val_knee_velo_trace_r": val_knee_velo_r,
                "val_grf_z_max_n": grf_z_max,
                "val_grf_brake_max_n": grf_brake_max,
            }
        )

    df = pd.DataFrame(rows).set_index(ID, verify_integrity=True)
    assert len(df) == 411 and df["session"].nunique() == 100
    assert np.isfinite(df[[SPEED, SLOWING, *CONTROLS, "l3_lead_knee_flexion_change_deg", "l4_lead_knee_ext_velo_peak_fp_br_deg_s"]].to_numpy(dtype=float)).all()
    assert int(df["has_force_plate"].sum()) == 403 and len(missing_fp_ids) == 8

    # Verification 1: exact q54 reproduction against pelvis_slowing_downstream_outputs/per_pitch.csv
    ref_ds = pd.read_csv(
        ac.PY / "pelvis_slowing_downstream_outputs" / "per_pitch.csv",
        usecols=[ID, "pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms"],
        dtype={ID: str},
    ).set_index(ID, verify_integrity=True).loc[df.index]
    q54_max_err = max(
        float(np.max(np.abs(df[c].to_numpy() - ref_ds[c].to_numpy())))
        for c in ("pelvis_entry", SLOWING, "mer_ms", "post_pelvis_end_ms")
    )
    assert q54_max_err < 1e-10, f"Mismatch vs pelvis_slowing_downstream per_pitch: max_abs_err={q54_max_err}"

    # Verification 2: force-plate GRF polarity & peak match vs POI
    fp_sub = df.loc[df["has_force_plate"]].join(poi[["lead_grf_z_max", "lead_grf_x_max"]])
    fp_sub = fp_sub.dropna(subset=["lead_grf_z_max", "lead_grf_x_max"])
    r_grf_z = pearson_r(fp_sub["val_grf_z_max_n"].to_numpy(), fp_sub["lead_grf_z_max"].to_numpy())
    r_grf_x_pos = pearson_r(fp_sub["val_grf_brake_max_n"].to_numpy(), fp_sub["lead_grf_x_max"].to_numpy())
    neg_arr = np.asarray(grf_neg_peaks, dtype=float)
    r_grf_x_neg = pearson_r(neg_arr[:, 0], neg_arr[:, 1])
    assert r_grf_z > 0.99, f"lead_force_z peak mismatch vs POI: r={r_grf_z:.4f}"
    assert r_grf_x_pos > 0.99 and r_grf_x_pos > r_grf_x_neg, (
        f"lead_force_x braking polarity failed: pos_r={r_grf_x_pos:.4f}, neg_r={r_grf_x_neg:.4f}"
    )

    # Verification 3: lead knee flexion angle sign & derivative extension velocity vs POI & joint_velos
    k_join = df.join(poi[["lead_knee_extension_from_fp_to_br", "lead_knee_extension_angular_velo_max"]])
    r_knee_ang_all = pearson_r(k_join["val_knee_ext_fp_br_deg"].to_numpy(), k_join["lead_knee_extension_from_fp_to_br"].to_numpy())
    r_knee_vel_all = pearson_r(k_join["l4_lead_knee_ext_velo_peak_fp_br_deg_s"].to_numpy(), k_join["lead_knee_extension_angular_velo_max"].to_numpy())
    med_knee_trace_r = float(df["val_knee_velo_trace_r"].median())
    mask_r = k_join["p_throws"] == "R"
    mask_l = k_join["p_throws"] == "L"
    r_knee_ang_r = pearson_r(k_join.loc[mask_r, "val_knee_ext_fp_br_deg"].to_numpy(), k_join.loc[mask_r, "lead_knee_extension_from_fp_to_br"].to_numpy())
    r_knee_ang_l = pearson_r(k_join.loc[mask_l, "val_knee_ext_fp_br_deg"].to_numpy(), k_join.loc[mask_l, "lead_knee_extension_from_fp_to_br"].to_numpy())
    r_knee_vel_r = pearson_r(k_join.loc[mask_r, "l4_lead_knee_ext_velo_peak_fp_br_deg_s"].to_numpy(), k_join.loc[mask_r, "lead_knee_extension_angular_velo_max"].to_numpy())
    r_knee_vel_l = pearson_r(k_join.loc[mask_l, "l4_lead_knee_ext_velo_peak_fp_br_deg_s"].to_numpy(), k_join.loc[mask_l, "lead_knee_extension_angular_velo_max"].to_numpy())
    assert r_knee_ang_all > 0.95 and r_knee_ang_r > 0.95 and r_knee_ang_l > 0.95, (
        f"lead_knee_angle_x sign/POI check failed: all={r_knee_ang_all:.4f}, R={r_knee_ang_r:.4f}, L={r_knee_ang_l:.4f}"
    )
    assert r_knee_vel_all > 0.90 and r_knee_vel_r > 0.90 and r_knee_vel_l > 0.90 and med_knee_trace_r > 0.98, (
        f"L4 knee ext velocity validation failed: all={r_knee_vel_all:.4f}, R={r_knee_vel_r:.4f}, "
        f"L={r_knee_vel_l:.4f}, trace_med_r={med_knee_trace_r:.4f}"
    )

    checks: dict[str, object] = {
        "q54_max_abs_err": q54_max_err,
        "n_force_plate_pitches": int(df["has_force_plate"].sum()),
        "n_missing_force_plate": len(missing_fp_ids),
        "missing_force_plate_ids": ",".join(missing_fp_ids),
        "n_lead_hip_moment_pitches": int(df["has_lead_hip_moment"].sum()),
        "n_missing_lead_hip_moment": len(missing_hip_ids),
        "missing_lead_hip_moment_ids": ",".join(sorted(missing_hip_ids)),
        "missing_sets_identical": bool(set(missing_fp_ids) == set(missing_hip_ids)),
        "grf_z_peak_vs_poi_r": r_grf_z,
        "grf_brake_pos_peak_vs_poi_r": r_grf_x_pos,
        "grf_brake_neg_peak_vs_poi_r": r_grf_x_neg,
        "knee_ext_fp_br_vs_poi_r_all": r_knee_ang_all,
        "knee_ext_fp_br_vs_poi_r_R": r_knee_ang_r,
        "knee_ext_fp_br_vs_poi_r_L": r_knee_ang_l,
        "knee_ext_velo_peak_vs_poi_r_all": r_knee_vel_all,
        "knee_ext_velo_peak_vs_poi_r_R": r_knee_vel_r,
        "knee_ext_velo_peak_vs_poi_r_L": r_knee_vel_l,
        "knee_velo_trace_median_r": med_knee_trace_r,
        **hip_val,
    }
    return df, checks


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df, val = build_per_pitch()

    # Full-sample within (centred) and between bootstrap for L1..L5
    frames: list[pd.DataFrame] = []
    for cand in CANDIDATES:
        for mode in ("within", "between"):
            frames.append(bootstrap_candidate(df, cand, mode, "all", selected_for_split=False))
    full_summary = pd.concat(frames, ignore_index=True)

    # Select top candidate by |within r(candidate, slowing | controls)| for split-half (seed 49)
    within_slow = full_summary[
        (full_summary["mode"] == "within")
        & (full_summary["sample"] == "all")
        & (full_summary["term"] == "r_cand_slowing")
    ].copy()
    assert len(within_slow) == len(CANDIDATES)
    top_cand = str(within_slow.iloc[int(np.argmax(np.abs(within_slow["estimate"].to_numpy())))]["candidate"])

    sub_top = eligible_within(df.dropna(subset=[top_cand, SLOWING, SPEED, *CONTROLS]))
    h1, h2 = split_halves(sub_top["session"].to_numpy(), seed=SPLIT_SEED)
    assert set(h1) | set(h2) == set(sub_top["session"].unique()) and set(h1).isdisjoint(h2)

    df["split_half_seed49"] = ""
    df.loc[df.index.isin(sub_top.index) & df["session"].isin(h1), "split_half_seed49"] = "half1"
    df.loc[df.index.isin(sub_top.index) & df["session"].isin(h2), "split_half_seed49"] = "half2"
    per_pitch_path = OUT / "per_pitch.csv"
    df.reset_index().to_csv(per_pitch_path, index=False)

    full_summary.loc[full_summary["candidate"] == top_cand, "selected_for_split"] = True
    split_frames = [full_summary]
    for label, sel in (("half1", h1), ("half2", h2)):
        sub_h = sub_top[sub_top["session"].isin(sel)]
        split_frames.append(bootstrap_candidate(sub_h, top_cand, "within", label, selected_for_split=True))

    summary = pd.concat(split_frames, ignore_index=True)
    summary_path = OUT / "lead_leg_summary.csv"
    summary.to_csv(summary_path, index=False)

    def get_row(candidate: str, mode: str, sample: str, term: str) -> pd.Series:
        sub = summary[
            (summary["candidate"] == candidate)
            & (summary["mode"] == mode)
            & (summary["sample"] == sample)
            & (summary["term"] == term)
        ]
        assert len(sub) == 1
        return sub.iloc[0]

    # Verify total effect on full 411-pitch sample (L3/L4) matches batch BM Q5
    bm_ref = pd.read_csv(ac.PY / "pitching_batch_bm_outputs" / "q5_braking_pelvis_decel_speed.csv")
    ref_w = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "within")].iloc[0]
    ref_b = bm_ref[(bm_ref["x"] == SLOWING) & (bm_ref["y"] == SPEED) & (bm_ref["mode"] == "between")].iloc[0]
    tot_w = get_row("l3_lead_knee_flexion_change_deg", "within", "all", "r_slowing_speed")
    tot_b = get_row("l3_lead_knee_flexion_change_deg", "between", "all", "r_slowing_speed")
    repro_w_diff = abs(float(tot_w["estimate"]) - float(ref_w["all_r"]))
    repro_b_diff = abs(float(tot_b["estimate"]) - float(ref_b["all_r"]))
    assert repro_w_diff < 1e-6 and repro_b_diff < 1e-6, (
        f"BM Q5 reproduction mismatch: within={repro_w_diff}, between={repro_b_diff}"
    )

    # Build validation_and_split.csv
    checks_rows: list[dict[str, object]] = [
        {"section": "repro", "metric": "n_pitches", "value": int(len(df)), "detail": "411 expected"},
        {"section": "repro", "metric": "n_pitchers", "value": int(df["session"].nunique()), "detail": "100 expected"},
        {"section": "repro", "metric": "q54_max_abs_err", "value": val["q54_max_abs_err"], "detail": "vs pelvis_slowing_downstream_outputs/per_pitch.csv"},
        {"section": "repro", "metric": "bm_q5_within_r_diff", "value": repro_w_diff, "detail": f"est={tot_w['estimate']:+.6f} ref={ref_w['all_r']:+.6f}"},
        {"section": "repro", "metric": "bm_q5_between_r_diff", "value": repro_b_diff, "detail": f"est={tot_b['estimate']:+.6f} ref={ref_b['all_r']:+.6f}"},
        {"section": "coverage", "metric": "n_force_plate_pitches", "value": val["n_force_plate_pitches"], "detail": f"missing={val['n_missing_force_plate']}: {val['missing_force_plate_ids']}"},
        {"section": "coverage", "metric": "n_lead_hip_moment_pitches", "value": val["n_lead_hip_moment_pitches"], "detail": f"missing={val['n_missing_lead_hip_moment']}; same_as_fp={val['missing_sets_identical']}; ids={val['missing_lead_hip_moment_ids']}"},
        {"section": "grf_validation", "metric": "grf_z_peak_vs_poi_r", "value": val["grf_z_peak_vs_poi_r"], "detail": "lead_force_z 1080Hz max vs POI lead_grf_z_max"},
        {"section": "grf_validation", "metric": "grf_brake_pos_peak_vs_poi_r", "value": val["grf_brake_pos_peak_vs_poi_r"], "detail": f"neg_peak_r={val['grf_brake_neg_peak_vs_poi_r']:.4f}; confirms +lead_force_x = posterior braking"},
        {"section": "knee_validation", "metric": "knee_ext_fp_br_vs_poi_r_all", "value": val["knee_ext_fp_br_vs_poi_r_all"], "detail": f"R={val['knee_ext_fp_br_vs_poi_r_R']:.4f}, L={val['knee_ext_fp_br_vs_poi_r_L']:.4f}; confirms +lead_knee_angle_x = flexion"},
        {"section": "knee_validation", "metric": "knee_ext_velo_peak_vs_poi_r_all", "value": val["knee_ext_velo_peak_vs_poi_r_all"], "detail": f"R={val['knee_ext_velo_peak_vs_poi_r_R']:.4f}, L={val['knee_ext_velo_peak_vs_poi_r_L']:.4f}, trace_med_r={val['knee_velo_trace_median_r']:.4f}"},
        {"section": "hip_validation", "metric": "hip_gen_fp_br_vs_poi_r", "value": val["hip_gen_fp_br_vs_poi_r"], "detail": f"abs_r={val['hip_abs_fp_br_vs_poi_r']:.4f}, pelvis_fp_err={val['pelvis_fp_angle_max_err_deg']:.4f}deg, n={val['n_hip_val_pitches']}"},
    ]
    for hand in ("R", "L"):
        checks_rows.append(
            {
                "section": "hip_validation",
                "metric": f"hip_stp_r_{hand}",
                "value": val[f"hip_stp_r_{hand}"],
                "detail": (
                    f"stp_signs={val[f'hip_stp_signs_{hand}']}, jfp_sign={val[f'hip_stp_jfp_sign_{hand}']}, "
                    f"rel_r={val[f'hip_rel_r_{hand}']:.4f}, rel_signs={val[f'hip_rel_signs_{hand}']}, "
                    f"rel_diag_sign={val[f'hip_ext_sign_rel_diag_{hand}']:+d}, "
                    f"r_p={val[f'pelvis_vx_vs_dangle_r_{hand}']:.3f}, r_h={val[f'lead_hip_vx_vs_dangle_r_{hand}']:.3f}, "
                    f"applied_ext_sign={val[f'hip_ext_sign_{hand}']:+d}"
                ),
            }
        )

    for col in ("post_pelvis_end_ms", "mer_ms", "window_n_frames_360"):
        q25, med, q75 = np.quantile(df[col].to_numpy(dtype=float), [0.25, 0.50, 0.75])
        checks_rows.append(
            {
                "section": "window",
                "metric": f"{col}_median",
                "value": float(med),
                "detail": f"IQR=[{q25:.2f}, {q75:.2f}], range=[{df[col].min():.2f}, {df[col].max():.2f}]",
            }
        )

    mask_r = df["p_throws"] == "R"
    mask_l = df["p_throws"] == "L"
    for cand in CANDIDATES:
        vals = df[cand].dropna().to_numpy(dtype=float)
        checks_rows.append(
            {
                "section": "candidate_desc",
                "metric": f"{cand}_mean",
                "value": float(np.mean(vals)),
                "detail": (
                    f"n={len(vals)}, SD={float(np.std(vals, ddof=1)):.3f}, "
                    f"R_mean={float(df.loc[mask_r, cand].mean()):.3f}, "
                    f"L_mean={float(df.loc[mask_l, cand].mean()):.3f}"
                ),
            }
        )

    checks_rows.append(
        {
            "section": f"split_seed{SPLIT_SEED}",
            "metric": "selected_candidate",
            "value": float(abs(get_row(top_cand, "within", "all", "r_cand_slowing")["estimate"])),
            "detail": (
                f"candidate={top_cand}, half1_pitchers={len(h1)}, half2_pitchers={len(h2)}, "
                f"half1_pitches={int((df['split_half_seed49'] == 'half1').sum())}, "
                f"half2_pitches={int((df['split_half_seed49'] == 'half2').sum())}"
            ),
        }
    )
    for term in TERMS:
        r_all = get_row(top_cand, "within", "all", term)
        r1 = get_row(top_cand, "within", "half1", term)
        r2 = get_row(top_cand, "within", "half2", term)
        same = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]))
        h2_ok = bool(r2["ci_excludes_0"])
        checks_rows.append(
            {
                "section": f"split_seed{SPLIT_SEED}_{top_cand}",
                "metric": f"{term}_confirmed",
                "value": int(same and h2_ok),
                "detail": (
                    f"all={r_all['estimate']:+.4f} [{r_all['low']:+.4f},{r_all['high']:+.4f}] | "
                    f"h1={r1['estimate']:+.4f} [{r1['low']:+.4f},{r1['high']:+.4f}] | "
                    f"h2={r2['estimate']:+.4f} [{r2['low']:+.4f},{r2['high']:+.4f}] | "
                    f"same_sign={same}, h2_ci_excl_0={h2_ok}"
                ),
            }
        )

    checks_path = OUT / "validation_and_split.csv"
    pd.DataFrame(checks_rows).to_csv(checks_path, index=False)

    # Compact console output only
    def fmt(row: pd.Series) -> str:
        return f"{row['estimate']:+.4f} [{row['low']:+.4f},{row['high']:+.4f}]"

    print(
        f"VAL    n={len(df)}/{df['session'].nunique()} fp={val['n_force_plate_pitches']} hip={val['n_lead_hip_moment_pitches']} "
        f"q54_err={val['q54_max_abs_err']:.2e} bm_diff=({repro_w_diff:.2e},{repro_b_diff:.2e}) "
        f"grf_r=(z:{val['grf_z_peak_vs_poi_r']:.4f},x:{val['grf_brake_pos_peak_vs_poi_r']:.4f}) "
        f"knee_r=(ang:{val['knee_ext_fp_br_vs_poi_r_all']:.4f},vel:{val['knee_ext_velo_peak_vs_poi_r_all']:.4f}) "
        f"hip_stp_r=(R:{val['hip_stp_r_R']:.4f},L:{val['hip_stp_r_L']:.4f}) "
        f"hip_sign=(R:{val['hip_ext_sign_R']:+d},L:{val['hip_ext_sign_L']:+d})",
        flush=True,
    )
    print(
        f"WINDOW fp -> +{float(df['post_pelvis_end_ms'].median()):.1f}ms "
        f"(med_frames={int(df['window_n_frames_360'].median())}) | "
        f"slowing->speed within r={fmt(tot_w)} between r={fmt(tot_b)}",
        flush=True,
    )
    for cand in CANDIDATES:
        for mode in ("within", "between"):
            rs = get_row(cand, mode, "all", "r_cand_slowing")
            rgs = get_row(cand, mode, "all", "r_cand_speed_given_slowing")
            ry = get_row(cand, mode, "all", "r_cand_speed")
            rdir = get_row(cand, mode, "all", "r_slowing_speed_given_cand")
            tag = "*" if (cand == top_cand and mode == "within") else " "
            print(
                f"{tag}{cand:38s} {mode:7s} n={int(rs['pitches'])}/{int(rs['pitchers'])} "
                f"r(C,slow)={fmt(rs)} r(C,spd|slow)={fmt(rgs)} r(C,spd)={fmt(ry)} r(slow,spd|C)={fmt(rdir)}",
                flush=True,
            )

    for term in ("r_cand_slowing", "r_cand_speed_given_slowing", "r_cand_speed", "r_slowing_speed_given_cand"):
        r_all = get_row(top_cand, "within", "all", term)
        r1 = get_row(top_cand, "within", "half1", term)
        r2 = get_row(top_cand, "within", "half2", term)
        ok = bool(np.sign(r1["estimate"]) == np.sign(r2["estimate"]) and r2["ci_excludes_0"])
        print(
            f"SPLIT49 {top_cand} {term:26s}: all={fmt(r_all)} | h1={fmt(r1)} | h2={fmt(r2)} -> "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    print(f"OUT {per_pitch_path.name}, {summary_path.name}, {checks_path.name} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
