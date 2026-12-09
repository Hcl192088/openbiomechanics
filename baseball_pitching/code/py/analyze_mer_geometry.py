"""Decompose peak shoulder external rotation (MER) into lab-space forearm layback vs thorax tilt.

Motivation:
  POI `max_shoulder_external_rotation` (MER, humerus relative to thorax) correlates
  positively with torso forward tilt at MER (`torso_angle_x` at `MER_time`;
  between-pitcher r ~ +0.52, within-pitcher r ~ +0.32). Because shoulder ER is
  measured relative to the thorax, forward thorax tilt can mechanically raise the
  relative ER angle even if the forearm does not move in lab space.

Coordinate & handedness conventions (per AGENTS.md & README.md):
  - Lab frame: +x toward home plate, +y toward 1st base, +z up.
  - `landmarks.csv` is NOT mirrored for left-handers (`p_throws == "L"`), whereas
    `joint_angles.csv` and `poi_metrics.csv` are mirrored to right-handed convention.
  - Mirror matrix `M = diag(1, -1, 1)` maps raw left-hander landmark positions
    `p_rh = M @ p_lab` into canonical right-handed lab coordinates (+x home, +z up,
    -y throwing side, +y glove side), matching the `M R M` frame-mirroring rule.
    Validated per pitch at `BR_time` against `shoulder_jc_y - glove_shoulder_jc_y`.
  - Foot plant (FP) is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`);
    `session` = prefix of `session_pitch` before '_'.

Exact geometric definitions at `MER_time` (in canonical RH lab coordinates):
  - Humerus long axis (shoulder -> elbow):
      h_hat = unit(elbow_jc - shoulder_jc)
  - Forearm vector (elbow -> wrist) projected into plane Pi_h perpendicular to h_hat:
      f_perp_hat = unit( (wrist_jc - elbow_jc) - ((wrist_jc - elbow_jc) . h_hat) * h_hat )
  - Given any reference "up" axis `u_ref`, define an orthonormal basis in Pi_h:
      u_perp = unit( u_ref - (u_ref . h_hat) * h_hat )     [90 deg ER / "up" direction]
      b_perp = unit( h_hat x u_perp )                      [180 deg ER / backward layback]
    By the right-hand rule about h_hat (pointing toward -y for canonical RHP),
    positive external rotation turns forward (-b_perp) -> up (+u_perp) -> backward
    (+b_perp) -> down (-u_perp). Measuring relative to +b_perp avoids any 180 deg
    branch cut near MER:
      angle(u_ref) = 180 + degrees(atan2(f_perp_hat . (-u_perp), f_perp_hat . b_perp))
  - Lab-referenced forearm layback in space (`layback_lab_deg`):
      u_ref = e_z = [0, 0, 1] (lab vertical up).
      Then b_perp_lab = unit(h_hat x e_z) is strictly lab-horizontal (z = 0), pointing
      toward -x (away from home plate) when the humerus points laterally toward -y.
      90 deg = forearm straight up (projected lab +z); 180 deg = forearm lab-horizontal
      toward -x; >180 deg = laid back below lab-horizontal. Independent of thorax pose.
  - Thorax-referenced shoulder ER (`er_thorax_deg`, validation target):
      Built from the landmark thorax orthonormal frame B_thorax = [e_ml, e_ap, e_sup]
      (`thorax_prox`, `thorax_dist`, `thorax_ap`), using u_ref = e_sup =
      unit(thorax_prox - thorax_dist) (the Z1 longitudinal axis of Visual3D's ZYZ
      shoulder decomposition; Z3 axial rotation is invariant to axial twist about e_sup).
      Must reproduce POI `max_shoulder_external_rotation` with r > 0.95 overall, for R,
      and for L; otherwise validation fails and stops without fallback.
  - Exact geometric identity in Pi_h:
      er_thorax_deg = layback_lab_deg + delta_thorax_proj_deg
      where delta_thorax_proj_deg = degrees(atan2(u_perp_th . (-b_perp_lab),
                                                  u_perp_th . u_perp_lab))
      is the projected forward tilt of the thorax superior axis in Pi_h.

Analyses (pitcher / pitcher-cluster bootstrap N = 2000, seed = 0; split-half seed = 17):
  1. Geometry extraction & validation (handedness mirroring, FP/MER angle checks,
     `er_thorax_deg` vs POI MER r > 0.95 overall / R / L, exact identity check).
  2. Between- and within-pitcher correlations:
     - r(layback_lab_deg, torso_forward_tilt_mer)
     - r(layback_lab_deg, pitch_speed_mph)
     - partial r(MER_POI, torso_forward_tilt_mer | layback_lab_deg)
     - plus baseline / companion pairs & split-half (`np.random.default_rng(17)`).
  3. Variance decomposition: regress pitcher-mean MER (POI) on `layback_lab_deg +
     torso_forward_tilt_mer` (OLS slopes, R^2, LOPO CV R^2, Pratt/covariance shares,
     LMG/Shapley shares, unique & shared R^2 with bootstrap 95% CIs; plus within-pitcher
     OLS and exact-identity companion decompositions).

Outputs (4 CSVs) in:
  baseball_pitching/code/py/mer_geometry_outputs/
    1. checks.csv
    2. per_pitch_mer_geometry.csv
    3. correlations_and_split_half.csv
    4. mer_decomposition.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_mer_sources import (
    ANGLE_MATCH_MAD_TOL,
    ANGLE_MATCH_R_THRESHOLD,
    BOOT_SEED,
    DATA_DIR,
    MER_COL,
    N_BOOT,
    PEAK_MATCH_R_THRESHOLD,
    SPEED_COL,
    _solve_centred_scaled_slopes,
    between_pitcher_joint_ols_ci,
    compute_vifs,
    lopo_cv_ols,
    match_stats,
    near,
    pearson_r,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)
from analyze_mer_varus_within import (
    safe_within_pitcher_partial_r,
    within_pitcher_joint_ols_ci,
)

OUT_DIR = HERE / "mer_geometry_outputs"
SPLIT_SEED = 17
THORAX_ER_VAL_R_THRESHOLD = 0.95
SNAP_MAX_TOL_MS = 2.0
MIRROR_Y = np.diag([1.0, -1.0, 1.0])
LAB_UP = np.array([0.0, 0.0, 1.0], dtype=float)
LAB_NEG_X = np.array([-1.0, 0.0, 0.0], dtype=float)

LANDMARK_POINTS: list[str] = [
    "shoulder_jc",
    "elbow_jc",
    "wrist_jc",
    "glove_shoulder_jc",
    "thorax_prox",
    "thorax_dist",
    "thorax_ap",
]

TORSO_TILT_COL = "torso_forward_tilt_mer"
LAB_LAYBACK_COL = "layback_lab_deg"
THORAX_ER_COL = "er_thorax_deg"
THORAX_PROJ_COL = "delta_thorax_proj_deg"
LAB_LAYBACK_NEGX_COL = "layback_lab_negx_deg"

METRIC_LABELS: dict[str, str] = {
    MER_COL: "Max Shoulder External Rotation POI (External (+)/Internal (-), deg)",
    TORSO_TILT_COL: "Torso Angle X at MER (Flexion (+)/Extension (-), deg)",
    SPEED_COL: "Pitch Speed (mph)",
    LAB_LAYBACK_COL: (
        "Lab-Referenced Forearm Layback at MER "
        "(External/Backward Layback (+), 90 deg = Lab Up, 180 deg = Lab Horizontal Toward -X, deg)"
    ),
    THORAX_ER_COL: (
        "Thorax-Referenced Shoulder ER from Landmarks at MER "
        "(External (+)/Internal (-), deg)"
    ),
    THORAX_PROJ_COL: (
        "Projected Thorax Forward Tilt in Humerus-Perpendicular Plane at MER "
        "(Forward Tilt Raising Relative ER (+), deg)"
    ),
    LAB_LAYBACK_NEGX_COL: (
        "Lab-Referenced Forearm Layback at MER via Direct -X Projection "
        "(External/Backward Layback (+), 180 deg = Projected -X, deg)"
    ),
    "shoulder_angle_z_mer": "Shoulder Angle Z at MER (External (+)/Internal (-), deg)",
    "shoulder_abduction_mer": "Shoulder Angle Y at MER (Abduction (+)/Adduction (-), deg)",
    "shoulder_horizontal_abduction_mer": (
        "Shoulder Angle X at MER (Horizontal Abduction (+)/Adduction (-), deg)"
    ),
    "elbow_flexion_mer": "Elbow Angle X at MER (Flexion (+)/Extension (-), deg)",
    "torso_lateral_tilt_mer": (
        "Torso Angle Y at MER (Glove-Side (+)/Throwing-Side (-) Lateral Flexion, deg)"
    ),
    "torso_rotation_mer": (
        "Torso Angle Z at MER (Axial Rotation Towards (+)/Away (-) from Home Plate, deg)"
    ),
}

ANGLE_FP_VAL_SPECS: list[tuple[str, str]] = [
    ("shoulder_angle_z", "shoulder_external_rotation_fp"),
    ("shoulder_angle_y", "shoulder_abduction_fp"),
    ("shoulder_angle_x", "shoulder_horizontal_abduction_fp"),
    ("elbow_angle_x", "elbow_flexion_fp"),
    ("torso_angle_x", "torso_anterior_tilt_fp"),
    ("torso_angle_y", "torso_lateral_tilt_fp"),
    ("torso_angle_z", "torso_rotation_fp"),
]

ANGLE_MER_VAL_SPECS: list[tuple[str, str]] = [
    ("torso_angle_x", "torso_anterior_tilt_mer"),
    ("torso_angle_y", "torso_lateral_tilt_mer"),
    ("torso_angle_z", "torso_rotation_mer"),
    ("elbow_angle_x", "elbow_flexion_mer"),
]


def unit_vec(v: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    """Return (unit_vector, norm); returns NaN vector if norm <= tol or non-finite."""
    arr = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(arr)):
        return np.full(3, np.nan, dtype=float), np.nan
    nrm = float(np.linalg.norm(arr))
    if not np.isfinite(nrm) or nrm <= tol:
        return np.full(3, np.nan, dtype=float), nrm
    return arr / nrm, nrm


def mirror_point_rh(p: np.ndarray, p_throws: str) -> np.ndarray:
    """Map raw lab landmark point into canonical right-handed lab space using M = diag(1,-1,1)."""
    arr = np.asarray(p, dtype=float)
    if p_throws == "R":
        return arr.copy()
    if p_throws == "L":
        return MIRROR_Y @ arr
    raise ValueError(f"Unexpected p_throws value: {p_throws!r}")


def build_thorax_frame(
    thorax_prox: np.ndarray, thorax_dist: np.ndarray, thorax_ap: np.ndarray
) -> tuple[np.ndarray, float]:
    """Build orthonormal right-handed landmark thorax basis B = [e_ml, e_ap, e_sup].

    Columns are expressed in canonical RH lab coordinates:
      - e_sup = unit(thorax_prox - thorax_dist)          (superior / longitudinal)
      - e_ap  = unit(proj_perp_sup(thorax_ap - mid))     (anterior-posterior)
      - e_ml  = unit(e_ap x e_sup)                       (medio-lateral)
    """
    e_sup, _ = unit_vec(thorax_prox - thorax_dist)
    mid = 0.5 * (thorax_prox + thorax_dist)
    ap_raw = thorax_ap - mid
    ap_perp = ap_raw - float(np.dot(ap_raw, e_sup)) * e_sup
    e_ap, _ = unit_vec(ap_perp)
    e_ml, _ = unit_vec(np.cross(e_ap, e_sup))
    B = np.column_stack([e_ml, e_ap, e_sup])
    det = float(np.linalg.det(B)) if np.all(np.isfinite(B)) else np.nan
    return B, det


def plane_er_from_up_ref(
    h_hat: np.ndarray, f_perp_hat: np.ndarray, u_ref: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute plane-projected forearm layback / ER angle (deg) from reference 'up' axis u_ref.

    In canonical RH lab space (h_hat = shoulder -> elbow, roughly -y):
      u_perp = unit(u_ref - (u_ref . h_hat) * h_hat)   [90 deg ER]
      b_perp = unit(h_hat x u_perp)                    [180 deg ER, backward layback]
      angle  = 180 + atan2(f_perp_hat . (-u_perp), f_perp_hat . b_perp)  [deg]
    """
    u_proj = u_ref - float(np.dot(u_ref, h_hat)) * h_hat
    u_perp, u_proj_norm = unit_vec(u_proj)
    b_perp, _ = unit_vec(np.cross(h_hat, u_perp))
    if not (np.all(np.isfinite(u_perp)) and np.all(np.isfinite(b_perp))):
        return np.nan, u_perp, b_perp, u_proj_norm
    delta_deg = float(
        np.degrees(
            np.arctan2(
                float(np.dot(f_perp_hat, -u_perp)),
                float(np.dot(f_perp_hat, b_perp)),
            )
        )
    )
    return 180.0 + delta_deg, u_perp, b_perp, u_proj_norm


def plane_er_from_backward_ref(
    h_hat: np.ndarray, f_perp_hat: np.ndarray, b_ref: np.ndarray
) -> tuple[float, float]:
    """Sensitivity lab layback angle (deg) projecting a fixed backward axis (e.g. -x) into Pi_h."""
    b_proj = b_ref - float(np.dot(b_ref, h_hat)) * h_hat
    b_perp, b_proj_norm = unit_vec(b_proj)
    u_perp, _ = unit_vec(np.cross(b_perp, h_hat))
    if not (np.all(np.isfinite(b_perp)) and np.all(np.isfinite(u_perp))):
        return np.nan, b_proj_norm
    delta_deg = float(
        np.degrees(
            np.arctan2(
                float(np.dot(f_perp_hat, -u_perp)),
                float(np.dot(f_perp_hat, b_perp)),
            )
        )
    )
    return 180.0 + delta_deg, b_proj_norm


def wrap_deg_signed(deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle difference(s) into [-180, 180) deg."""
    return ((deg + 180.0) % 360.0) - 180.0


def _two_pred_decomp_stats(
    x1: np.ndarray, x2: np.ndarray, y: np.ndarray
) -> dict[str, float] | None:
    """Exact 2-predictor OLS R^2, Pratt/covariance shares, unique/shared R^2, and LMG/Shapley."""
    X = np.column_stack([x1, x2])
    beta = _solve_centred_scaled_slopes(X, y, centre=True)
    if beta is None:
        return None
    y0 = y - y.mean()
    x10 = x1 - x1.mean()
    x20 = x2 - x2.mean()
    tss = float(np.dot(y0, y0))
    if tss <= 0.0 or not np.isfinite(tss):
        return None
    resid = y0 - (beta[0] * x10 + beta[1] * x20)
    r2 = float(1.0 - float(np.dot(resid, resid)) / tss)
    r1 = pearson_r(x1, y)
    r2_y = pearson_r(x2, y)
    r12 = pearson_r(x1, x2)
    if not (np.isfinite(r2) and np.isfinite(r1) and np.isfinite(r2_y)):
        return None

    sd_y = float(np.std(y, ddof=1))
    sd_1 = float(np.std(x1, ddof=1))
    sd_2 = float(np.std(x2, ddof=1))
    bstd1 = float(beta[0] * sd_1 / sd_y) if sd_y > 0.0 else np.nan
    bstd2 = float(beta[1] * sd_2 / sd_y) if sd_y > 0.0 else np.nan

    # Exact Pratt / covariance share of total Var(y): cov(b_j * x_j, y) / var(y) == beta_std_j * r_j
    pratt_var_1 = float(beta[0] * np.dot(x10, y0) / tss)
    pratt_var_2 = float(beta[1] * np.dot(x20, y0) / tss)
    pratt_r2_1 = float(pratt_var_1 / r2) if r2 > 1e-12 else np.nan
    pratt_r2_2 = float(pratt_var_2 / r2) if r2 > 1e-12 else np.nan

    # Sequential unique / shared / LMG (Shapley) R^2
    uniq_1 = float(r2 - r2_y * r2_y)
    uniq_2 = float(r2 - r1 * r1)
    shared_r2 = float(r1 * r1 + r2_y * r2_y - r2)
    lmg_1 = float(0.5 * (r1 * r1 + uniq_1))
    lmg_2 = float(0.5 * (r2_y * r2_y + uniq_2))
    lmg_share_1 = float(lmg_1 / r2) if r2 > 1e-12 else np.nan
    lmg_share_2 = float(lmg_2 / r2) if r2 > 1e-12 else np.nan

    return dict(
        beta_1=float(beta[0]),
        beta_2=float(beta[1]),
        beta_std_1=bstd1,
        beta_std_2=bstd2,
        r_1=r1,
        r_2=r2_y,
        r_12=r12,
        r2=r2,
        resid_var_share=float(1.0 - r2),
        pratt_var_1=pratt_var_1,
        pratt_var_2=pratt_var_2,
        pratt_r2_1=pratt_r2_1,
        pratt_r2_2=pratt_r2_2,
        unique_r2_1=uniq_1,
        unique_r2_2=uniq_2,
        shared_r2=shared_r2,
        lmg_r2_1=lmg_1,
        lmg_r2_2=lmg_2,
        lmg_share_r2_1=lmg_share_1,
        lmg_share_r2_2=lmg_share_2,
        pratt_sum_err=abs((pratt_var_1 + pratt_var_2) - r2),
        lmg_sum_err=abs((lmg_1 + lmg_2) - r2),
    )


def decompose_between_ols(
    ath: pd.DataFrame, ycol: str, x1col: str, x2col: str, model_name: str
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Between-pitcher 2-predictor OLS + Pratt & LMG variance shares with bootstrap 95% CIs."""
    sa = ath.dropna(subset=[ycol, x1col, x2col]).copy()
    n = len(sa)
    y = sa[ycol].to_numpy(dtype=float)
    x1 = sa[x1col].to_numpy(dtype=float)
    x2 = sa[x2col].to_numpy(dtype=float)
    X = np.column_stack([x1, x2])

    ols_fit = between_pitcher_joint_ols_ci(sa, ycol, [x1col, x2col])
    vifs = compute_vifs(X)
    cv = lopo_cv_ols(X, y)
    base = _two_pred_decomp_stats(x1, x2, y)
    if base is None:
        return [], {}

    # Single paired bootstrap draw for all variance-share quantities (seed = BOOT_SEED = 0)
    rng = np.random.default_rng(BOOT_SEED)
    boot_keys = [
        "r2",
        "pratt_var_1",
        "pratt_var_2",
        "pratt_r2_1",
        "pratt_r2_2",
        "unique_r2_1",
        "unique_r2_2",
        "shared_r2",
        "lmg_r2_1",
        "lmg_r2_2",
        "lmg_share_r2_1",
        "lmg_share_r2_2",
    ]
    boot_mat = np.full((N_BOOT, len(boot_keys)), np.nan, dtype=float)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        st = _two_pred_decomp_stats(x1[idx], x2[idx], y[idx])
        if st is not None:
            for j, k in enumerate(boot_keys):
                boot_mat[b, j] = st[k]

    def _ci(key: str) -> tuple[float, float]:
        vals = boot_mat[:, boot_keys.index(key)]
        vals = vals[np.isfinite(vals)]
        if len(vals) <= 20:
            return (np.nan, np.nan)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    r2_lo, r2_hi = _ci("r2")
    sh_lo, sh_hi = _ci("shared_r2")
    rows: list[dict[str, object]] = []
    for idx_p, col in enumerate([x1col, x2col], start=1):
        cinfo = ols_fit["coefs"][col]
        pv_lo, pv_hi = _ci(f"pratt_var_{idx_p}")
        pr_lo, pr_hi = _ci(f"pratt_r2_{idx_p}")
        uq_lo, uq_hi = _ci(f"unique_r2_{idx_p}")
        lm_lo, lm_hi = _ci(f"lmg_r2_{idx_p}")
        ls_lo, ls_hi = _ci(f"lmg_share_r2_{idx_p}")
        rows.append(
            dict(
                model=model_name,
                level="between",
                target=ycol,
                predictor=col,
                label=METRIC_LABELS.get(col, col),
                n_pitchers=n,
                n_pitches=np.nan,
                dfree=int(ols_fit["dfree"]),
                intercept=float(ols_fit["intercept"]),
                beta=float(cinfo["beta"]),
                beta_ci_lo=float(cinfo["ci_lo"]),
                beta_ci_hi=float(cinfo["ci_hi"]),
                beta_se=float(cinfo["se"]),
                beta_p=float(cinfo["p_value"]),
                beta_std=base[f"beta_std_{idx_p}"],
                r_with_target=base[f"r_{idx_p}"],
                r_between_predictors=base["r_12"],
                vif=float(vifs[idx_p - 1]) if len(vifs) >= idx_p else np.nan,
                model_r2=base["r2"],
                model_r2_ci_lo=r2_lo,
                model_r2_ci_hi=r2_hi,
                model_adj_r2=float(ols_fit["adj_r2"]),
                lopo_cv_r2=float(cv["cv_r2"]),
                lopo_cv_rmse_deg=float(cv["cv_rmse"]),
                pratt_share_of_total_var=base[f"pratt_var_{idx_p}"],
                pratt_share_of_total_var_ci_lo=pv_lo,
                pratt_share_of_total_var_ci_hi=pv_hi,
                pratt_share_of_explained_r2=base[f"pratt_r2_{idx_p}"],
                pratt_share_of_explained_r2_ci_lo=pr_lo,
                pratt_share_of_explained_r2_ci_hi=pr_hi,
                unique_delta_r2=base[f"unique_r2_{idx_p}"],
                unique_delta_r2_ci_lo=uq_lo,
                unique_delta_r2_ci_hi=uq_hi,
                shared_r2=base["shared_r2"],
                shared_r2_ci_lo=sh_lo,
                shared_r2_ci_hi=sh_hi,
                lmg_r2=base[f"lmg_r2_{idx_p}"],
                lmg_r2_ci_lo=lm_lo,
                lmg_r2_ci_hi=lm_hi,
                lmg_share_of_explained_r2=base[f"lmg_share_r2_{idx_p}"],
                lmg_share_of_explained_r2_ci_lo=ls_lo,
                lmg_share_of_explained_r2_ci_hi=ls_hi,
                resid_var_share=base["resid_var_share"],
                max_orth_err=float(ols_fit["max_orth_err"]),
                pratt_sum_err=base["pratt_sum_err"],
                lmg_sum_err=base["lmg_sum_err"],
            )
        )
    summary = dict(
        **base,
        n_pitchers=float(n),
        adj_r2=float(ols_fit["adj_r2"]),
        lopo_cv_r2=float(cv["cv_r2"]),
        lopo_cv_rmse=float(cv["cv_rmse"]),
        hat_identity_max_err=float(cv["hat_identity_max_err"]),
        pratt_r2_1_ci_lo=rows[0]["pratt_share_of_explained_r2_ci_lo"],
        pratt_r2_1_ci_hi=rows[0]["pratt_share_of_explained_r2_ci_hi"],
        pratt_r2_2_ci_lo=rows[1]["pratt_share_of_explained_r2_ci_lo"],
        pratt_r2_2_ci_hi=rows[1]["pratt_share_of_explained_r2_ci_hi"],
        lmg_share_1_ci_lo=rows[0]["lmg_share_of_explained_r2_ci_lo"],
        lmg_share_1_ci_hi=rows[0]["lmg_share_of_explained_r2_ci_hi"],
        lmg_share_2_ci_lo=rows[1]["lmg_share_of_explained_r2_ci_lo"],
        lmg_share_2_ci_hi=rows[1]["lmg_share_of_explained_r2_ci_hi"],
    )
    return rows, summary


def decompose_within_ols(
    df: pd.DataFrame, ycol: str, x1col: str, x2col: str, model_name: str
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Within-pitcher (pitcher-centred) 2-predictor OLS + Pratt & LMG shares (cluster boot)."""
    d = df.dropna(subset=[ycol, x1col, x2col, "session"]).copy()
    if d.empty:
        return [], {}
    ols_fit = within_pitcher_joint_ols_ci(d, ycol, [x1col, x2col])
    yc = (d[ycol] - d.groupby("session")[ycol].transform("mean")).to_numpy(dtype=float)
    x1c = (d[x1col] - d.groupby("session")[x1col].transform("mean")).to_numpy(dtype=float)
    x2c = (d[x2col] - d.groupby("session")[x2col].transform("mean")).to_numpy(dtype=float)
    d = d.assign(_yc=yc, _x1c=x1c, _x2c=x2c)

    grams: list[np.ndarray] = []
    for _, g in d.groupby("session", sort=True):
        m = g[["_yc", "_x1c", "_x2c"]].to_numpy(dtype=float)
        grams.append(m.T @ m)
    grams_a = np.asarray(grams, dtype=float)

    def _from_gram(S: np.ndarray) -> dict[str, float] | None:
        syy = float(S[0, 0])
        s11 = float(S[1, 1])
        s22 = float(S[2, 2])
        if syy <= 0.0 or s11 <= 0.0 or s22 <= 0.0:
            return None
        S_xx = S[1:, 1:]
        S_xy = S[1:, 0]
        sc = np.sqrt(np.diag(S_xx))
        corr = S_xx / np.outer(sc, sc)
        if not np.all(np.isfinite(corr)) or float(np.linalg.cond(corr)) > 1e10:
            return None
        try:
            b_sc = np.linalg.solve(corr, S_xy / sc)
        except np.linalg.LinAlgError:
            return None
        beta = b_sc / sc
        r2 = float(np.dot(beta, S_xy) / syy)
        r1 = float(S[0, 1] / np.sqrt(syy * s11))
        r2_y = float(S[0, 2] / np.sqrt(syy * s22))
        r12 = float(S[1, 2] / np.sqrt(s11 * s22))
        bstd1 = float(beta[0] * np.sqrt(s11 / syy))
        bstd2 = float(beta[1] * np.sqrt(s22 / syy))
        pv1 = float(beta[0] * S[0, 1] / syy)
        pv2 = float(beta[1] * S[0, 2] / syy)
        pr1 = float(pv1 / r2) if r2 > 1e-12 else np.nan
        pr2 = float(pv2 / r2) if r2 > 1e-12 else np.nan
        uq1 = float(r2 - r2_y * r2_y)
        uq2 = float(r2 - r1 * r1)
        sh = float(r1 * r1 + r2_y * r2_y - r2)
        lmg1 = float(0.5 * (r1 * r1 + uq1))
        lmg2 = float(0.5 * (r2_y * r2_y + uq2))
        ls1 = float(lmg1 / r2) if r2 > 1e-12 else np.nan
        ls2 = float(lmg2 / r2) if r2 > 1e-12 else np.nan
        return dict(
            beta_1=float(beta[0]),
            beta_2=float(beta[1]),
            beta_std_1=bstd1,
            beta_std_2=bstd2,
            r_1=r1,
            r_2=r2_y,
            r_12=r12,
            r2=r2,
            resid_var_share=float(1.0 - r2),
            pratt_var_1=pv1,
            pratt_var_2=pv2,
            pratt_r2_1=pr1,
            pratt_r2_2=pr2,
            unique_r2_1=uq1,
            unique_r2_2=uq2,
            shared_r2=sh,
            lmg_r2_1=lmg1,
            lmg_r2_2=lmg2,
            lmg_share_r2_1=ls1,
            lmg_share_r2_2=ls2,
            pratt_sum_err=abs((pv1 + pv2) - r2),
            lmg_sum_err=abs((lmg1 + lmg2) - r2),
        )

    base = _from_gram(grams_a.sum(axis=0))
    if base is None:
        return [], {}

    rng = np.random.default_rng(BOOT_SEED)
    n_cl = len(grams_a)
    boot_keys = [
        "r2",
        "pratt_var_1",
        "pratt_var_2",
        "pratt_r2_1",
        "pratt_r2_2",
        "unique_r2_1",
        "unique_r2_2",
        "shared_r2",
        "lmg_r2_1",
        "lmg_r2_2",
        "lmg_share_r2_1",
        "lmg_share_r2_2",
    ]
    boot_mat = np.full((N_BOOT, len(boot_keys)), np.nan, dtype=float)
    for b in range(N_BOOT):
        idx = rng.integers(0, n_cl, n_cl)
        st = _from_gram(grams_a[idx].sum(axis=0))
        if st is not None:
            for j, k in enumerate(boot_keys):
                boot_mat[b, j] = st[k]

    def _ci(key: str) -> tuple[float, float]:
        vals = boot_mat[:, boot_keys.index(key)]
        vals = vals[np.isfinite(vals)]
        if len(vals) <= 20:
            return (np.nan, np.nan)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    r2_lo, r2_hi = _ci("r2")
    sh_lo, sh_hi = _ci("shared_r2")
    vifs = compute_vifs(np.column_stack([x1c, x2c]))
    rows: list[dict[str, object]] = []
    for idx_p, col in enumerate([x1col, x2col], start=1):
        cinfo = ols_fit["coefs"][col]
        pv_lo, pv_hi = _ci(f"pratt_var_{idx_p}")
        pr_lo, pr_hi = _ci(f"pratt_r2_{idx_p}")
        uq_lo, uq_hi = _ci(f"unique_r2_{idx_p}")
        lm_lo, lm_hi = _ci(f"lmg_r2_{idx_p}")
        ls_lo, ls_hi = _ci(f"lmg_share_r2_{idx_p}")
        rows.append(
            dict(
                model=model_name,
                level="within",
                target=ycol,
                predictor=col,
                label=METRIC_LABELS.get(col, col),
                n_pitchers=int(ols_fit["n_pitchers"]),
                n_pitches=int(ols_fit["n_pitches"]),
                dfree=int(ols_fit["dfree"]),
                intercept=0.0,
                beta=float(cinfo["beta"]),
                beta_ci_lo=float(cinfo["ci_lo"]),
                beta_ci_hi=float(cinfo["ci_hi"]),
                beta_se=float(cinfo["se"]),
                beta_p=float(cinfo["p_value"]),
                beta_std=base[f"beta_std_{idx_p}"],
                r_with_target=base[f"r_{idx_p}"],
                r_between_predictors=base["r_12"],
                vif=float(vifs[idx_p - 1]) if len(vifs) >= idx_p else np.nan,
                model_r2=base["r2"],
                model_r2_ci_lo=r2_lo,
                model_r2_ci_hi=r2_hi,
                model_adj_r2=np.nan,
                lopo_cv_r2=np.nan,
                lopo_cv_rmse_deg=np.nan,
                pratt_share_of_total_var=base[f"pratt_var_{idx_p}"],
                pratt_share_of_total_var_ci_lo=pv_lo,
                pratt_share_of_total_var_ci_hi=pv_hi,
                pratt_share_of_explained_r2=base[f"pratt_r2_{idx_p}"],
                pratt_share_of_explained_r2_ci_lo=pr_lo,
                pratt_share_of_explained_r2_ci_hi=pr_hi,
                unique_delta_r2=base[f"unique_r2_{idx_p}"],
                unique_delta_r2_ci_lo=uq_lo,
                unique_delta_r2_ci_hi=uq_hi,
                shared_r2=base["shared_r2"],
                shared_r2_ci_lo=sh_lo,
                shared_r2_ci_hi=sh_hi,
                lmg_r2=base[f"lmg_r2_{idx_p}"],
                lmg_r2_ci_lo=lm_lo,
                lmg_r2_ci_hi=lm_hi,
                lmg_share_of_explained_r2=base[f"lmg_share_r2_{idx_p}"],
                lmg_share_of_explained_r2_ci_lo=ls_lo,
                lmg_share_of_explained_r2_ci_hi=ls_hi,
                resid_var_share=base["resid_var_share"],
                max_orth_err=float(ols_fit["max_orth_err"]),
                pratt_sum_err=base["pratt_sum_err"],
                lmg_sum_err=base["lmg_sum_err"],
            )
        )
    return rows, base


def decompose_exact_identity_between(
    ath: pd.DataFrame, total_col: str, part1_col: str, part2_col: str, model_name: str
) -> list[dict[str, object]]:
    """Exact covariance variance share for total = part1 + part2 on pitcher means."""
    sa = ath.dropna(subset=[total_col, part1_col, part2_col]).copy()
    n = len(sa)
    tot = sa[total_col].to_numpy(dtype=float)
    p1 = sa[part1_col].to_numpy(dtype=float)
    p2 = sa[part2_col].to_numpy(dtype=float)

    def _shares(idx: np.ndarray) -> tuple[float, float]:
        ti, a, b = tot[idx], p1[idx], p2[idx]
        vt = float(np.var(ti, ddof=1))
        if vt <= 0.0 or not np.isfinite(vt):
            return (np.nan, np.nan)
        return (
            float(np.cov(a, ti, ddof=1)[0, 1] / vt),
            float(np.cov(b, ti, ddof=1)[0, 1] / vt),
        )

    s1, s2 = _shares(np.arange(n))
    rng = np.random.default_rng(BOOT_SEED)
    bvals = np.array([_shares(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)

    def _ci(col_idx: int) -> tuple[float, float]:
        v = bvals[:, col_idx]
        v = v[np.isfinite(v)]
        if len(v) <= 20:
            return (np.nan, np.nan)
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    s1_lo, s1_hi = _ci(0)
    s2_lo, s2_hi = _ci(1)
    r12 = pearson_r(p1, p2)
    sd_t = float(np.std(tot, ddof=1))
    rows: list[dict[str, object]] = []
    for col, arr, sh, lo, hi in [
        (part1_col, p1, s1, s1_lo, s1_hi),
        (part2_col, p2, s2, s2_lo, s2_hi),
    ]:
        rows.append(
            dict(
                model=model_name,
                level="between",
                target=total_col,
                predictor=col,
                label=METRIC_LABELS.get(col, col),
                n_pitchers=n,
                n_pitches=np.nan,
                dfree=n - 1,
                intercept=0.0,
                beta=1.0,
                beta_ci_lo=1.0,
                beta_ci_hi=1.0,
                beta_se=0.0,
                beta_p=0.0,
                beta_std=float(np.std(arr, ddof=1) / sd_t) if sd_t > 0.0 else np.nan,
                r_with_target=pearson_r(arr, tot),
                r_between_predictors=r12,
                vif=np.nan,
                model_r2=1.0,
                model_r2_ci_lo=1.0,
                model_r2_ci_hi=1.0,
                model_adj_r2=1.0,
                lopo_cv_r2=1.0,
                lopo_cv_rmse_deg=0.0,
                pratt_share_of_total_var=sh,
                pratt_share_of_total_var_ci_lo=lo,
                pratt_share_of_total_var_ci_hi=hi,
                pratt_share_of_explained_r2=sh,
                pratt_share_of_explained_r2_ci_lo=lo,
                pratt_share_of_explained_r2_ci_hi=hi,
                unique_delta_r2=np.nan,
                unique_delta_r2_ci_lo=np.nan,
                unique_delta_r2_ci_hi=np.nan,
                shared_r2=np.nan,
                shared_r2_ci_lo=np.nan,
                shared_r2_ci_hi=np.nan,
                lmg_r2=np.nan,
                lmg_r2_ci_lo=np.nan,
                lmg_r2_ci_hi=np.nan,
                lmg_share_of_explained_r2=np.nan,
                lmg_share_of_explained_r2_ci_lo=np.nan,
                lmg_share_of_explained_r2_ci_hi=np.nan,
                resid_var_share=0.0,
                max_orth_err=0.0,
                pratt_sum_err=abs((s1 + s2) - 1.0),
                lmg_sum_err=np.nan,
            )
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, status: str) -> None:
        checks.append(dict(check=name, value=str(value), status=status))

    def add_bool_check(name: str, value: object, ok: bool) -> None:
        add_check(name, value, "PASS" if ok else "FAIL")

    def stop_with_checks(msg: str) -> None:
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        print(msg)
        raise SystemExit(msg)

    add_bool_check(
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        N_BOOT == 2000 and BOOT_SEED == 0 and SPLIT_SEED == 17,
    )

    # ---------------- 1. Load POI metrics ----------------
    poi_cols = list(
        dict.fromkeys(
            [
                "session_pitch",
                "session",
                "p_throws",
                SPEED_COL,
                MER_COL,
                "fp_poi_time",
                "fp_poi_range_ms",
                "fp_poi_n",
            ]
            + [pc for _, pc in ANGLE_FP_VAL_SPECS]
            + [pc for _, pc in ANGLE_MER_VAL_SPECS]
        )
    )
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_bool_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)

    poi["session_from_id"] = poi["session_pitch"].str.split("_").str[0]
    sess_match = bool((poi["session"].astype(str) == poi["session_from_id"]).all())
    add_bool_check("session_prefix_matches_poi_session", sess_match, sess_match)
    poi["session"] = poi["session_from_id"]
    poi = poi.drop(columns=["session_from_id"])

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_bool_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    hand_unique = bool((poi.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_bool_check("p_throws_unique_per_session", hand_unique, hand_unique)

    # Rename POI *_mer validation cols to avoid collisions with full-signal MER columns
    poi = poi.rename(columns={pc: f"poi_val_{pc}" for _, pc in ANGLE_MER_VAL_SPECS})

    mer_med_r = float(poi.loc[poi["p_throws"] == "R", MER_COL].median())
    mer_med_l = float(poi.loc[poi["p_throws"] == "L", MER_COL].median())
    mer_sign_ok = bool(
        np.isfinite(mer_med_r) and np.isfinite(mer_med_l) and mer_med_r > 0.0 and mer_med_l > 0.0
    )
    add_bool_check(
        "poi_mer_sign_positive_R_L",
        f"R={mer_med_r:.2f}, L={mer_med_l:.2f} deg",
        mer_sign_ok,
    )
    if not (poi_dup == 0 and sess_match and fp_range_ok and hand_unique and mer_sign_ok):
        stop_with_checks("STOP: POI integrity or handedness sign check failed.")

    poi_pids = set(poi["session_pitch"])

    # ---------------- 2. Load joint_angles.csv & validate FP/MER angles ----------------
    sig_angle_cols = [sc for sc, _ in ANGLE_FP_VAL_SPECS]
    ang_cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"] + sig_angle_cols
    ang = pd.read_csv(
        DATA_DIR / "full_sig" / "joint_angles.csv", usecols=lambda c: c in ang_cols
    )
    require_cols(ang, ang_cols, "joint_angles.csv")
    ang["session_pitch"] = ang["session_pitch"].astype(str)
    ang = ang.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    ang_grp = {k: g for k, g in ang.groupby("session_pitch", sort=False)}
    add_bool_check(
        "joint_angles_session_pitch_matches_poi",
        f"{len(ang_grp)} vs {len(poi_pids)}",
        set(ang_grp.keys()) == poi_pids,
    )
    if set(ang_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and joint_angles.csv.")

    ang_fp_mismatch = 0
    ang_fp_snaps_ms: list[float] = []
    ang_mer_snaps_ms: list[float] = []
    ang_rows: list[dict[str, object]] = []

    for row in poi[["session_pitch", "fp_poi_time"]].itertuples(index=False):
        sp = row.session_pitch
        fp_poi_val = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        g = ang_grp[sp]
        t = g["time"].to_numpy(dtype=float)

        fp_t = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_t = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_t = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan
        if np.isfinite(fp_poi_val) and np.isfinite(fp_t) and abs(fp_poi_val - fp_t) > 1e-4:
            ang_fp_mismatch += 1

        rec: dict[str, object] = dict(
            session_pitch=sp,
            MER_time=mer_t,
            BR_time=br_t,
            t_ang_mer=np.nan,
            shoulder_angle_z_mer=np.nan,
            shoulder_abduction_mer=np.nan,
            shoulder_horizontal_abduction_mer=np.nan,
            elbow_flexion_mer=np.nan,
            torso_forward_tilt_mer=np.nan,
            torso_lateral_tilt_mer=np.nan,
            torso_rotation_mer=np.nan,
        )
        for sc in sig_angle_cols:
            rec[f"{sc}_fp_sig"] = np.nan

        if np.isfinite(fp_t):
            i_fp = near(t, fp_t)
            ang_fp_snaps_ms.append(abs(float(t[i_fp]) - fp_t) * 1000.0)
            for sc in sig_angle_cols:
                rec[f"{sc}_fp_sig"] = float(g[sc].iloc[i_fp])

        if np.isfinite(mer_t):
            i_mer = near(t, mer_t)
            ang_mer_snaps_ms.append(abs(float(t[i_mer]) - mer_t) * 1000.0)
            rec["t_ang_mer"] = float(t[i_mer])
            rec["shoulder_angle_z_mer"] = float(g["shoulder_angle_z"].iloc[i_mer])
            rec["shoulder_abduction_mer"] = float(g["shoulder_angle_y"].iloc[i_mer])
            rec["shoulder_horizontal_abduction_mer"] = float(g["shoulder_angle_x"].iloc[i_mer])
            rec["elbow_flexion_mer"] = float(g["elbow_angle_x"].iloc[i_mer])
            rec[TORSO_TILT_COL] = float(g["torso_angle_x"].iloc[i_mer])
            rec["torso_lateral_tilt_mer"] = float(g["torso_angle_y"].iloc[i_mer])
            rec["torso_rotation_mer"] = float(g["torso_angle_z"].iloc[i_mer])

        ang_rows.append(rec)

    df = poi.merge(pd.DataFrame(ang_rows), on="session_pitch", how="left", validate="one_to_one")
    add_bool_check("fp_poi_time_matches_joint_angles", ang_fp_mismatch == 0, ang_fp_mismatch == 0)
    max_ang_fp_snap = float(np.max(ang_fp_snaps_ms)) if ang_fp_snaps_ms else np.nan
    max_ang_mer_snap = float(np.max(ang_mer_snaps_ms)) if ang_mer_snaps_ms else np.nan
    add_bool_check(
        "joint_angles_fp_snap_max_ms",
        f"{max_ang_fp_snap:.4f}",
        np.isfinite(max_ang_fp_snap) and max_ang_fp_snap < SNAP_MAX_TOL_MS,
    )
    add_bool_check(
        "joint_angles_mer_snap_max_ms",
        f"{max_ang_mer_snap:.4f}",
        np.isfinite(max_ang_mer_snap) and max_ang_mer_snap < SNAP_MAX_TOL_MS,
    )

    # Validate shoulder_angle_z at MER_time vs POI MER (overall, R, L)
    r_shz, mad_shz, n_shz = match_stats(df["shoulder_angle_z_mer"], df[MER_COL])
    r_shz_r, _, _ = match_stats(
        df.loc[df["p_throws"] == "R", "shoulder_angle_z_mer"],
        df.loc[df["p_throws"] == "R", MER_COL],
    )
    r_shz_l, _, _ = match_stats(
        df.loc[df["p_throws"] == "L", "shoulder_angle_z_mer"],
        df.loc[df["p_throws"] == "L", MER_COL],
    )
    shz_ok = bool(
        np.isfinite(r_shz)
        and r_shz > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_shz_r)
        and r_shz_r > PEAK_MATCH_R_THRESHOLD
        and np.isfinite(r_shz_l)
        and r_shz_l > PEAK_MATCH_R_THRESHOLD
    )
    add_bool_check(
        "shoulder_angle_z_at_MER_vs_poi_MER",
        f"r={r_shz:.6f} (R={r_shz_r:.6f}, L={r_shz_l:.6f}), med|d|={mad_shz:.4f} deg (n={n_shz})",
        shz_ok,
    )

    # Validate torso_angle_x at fp_poi_time & MER_time vs POI columns (overall, R, L)
    fp_val_failed: list[str] = []
    for sc, pc in ANGLE_FP_VAL_SPECS:
        col_fp = f"{sc}_fp_sig"
        ra, mada, na = match_stats(df[col_fp], df[pc])
        rr, _, _ = match_stats(df.loc[df["p_throws"] == "R", col_fp], df.loc[df["p_throws"] == "R", pc])
        rl, _, _ = match_stats(df.loc[df["p_throws"] == "L", col_fp], df.loc[df["p_throws"] == "L", pc])
        ok = bool(
            np.isfinite(ra)
            and ra > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(rr)
            and rr > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(rl)
            and rl > ANGLE_MATCH_R_THRESHOLD
            and np.isfinite(mada)
            and mada < ANGLE_MATCH_MAD_TOL
        )
        add_bool_check(
            f"angle_fp_val_{sc}_vs_{pc}",
            f"r={ra:.6f} (R={rr:.6f}, L={rl:.6f}), med|d|={mada:.4f} deg (n={na})",
            ok,
        )
        if not ok:
            fp_val_failed.append(sc)

    mer_col_map = {
        "torso_angle_x": TORSO_TILT_COL,
        "torso_angle_y": "torso_lateral_tilt_mer",
        "torso_angle_z": "torso_rotation_mer",
        "elbow_angle_x": "elbow_flexion_mer",
    }
    mer_val_failed: list[str] = []
    for sc, pc in ANGLE_MER_VAL_SPECS:
        kcol = mer_col_map[sc]
        pcol = f"poi_val_{pc}"
        ra, mada, na = match_stats(df[kcol], df[pcol])
        rr, _, _ = match_stats(df.loc[df["p_throws"] == "R", kcol], df.loc[df["p_throws"] == "R", pcol])
        rl, _, _ = match_stats(df.loc[df["p_throws"] == "L", kcol], df.loc[df["p_throws"] == "L", pcol])
        ok = bool(
            np.isfinite(ra)
            and ra > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(rr)
            and rr > PEAK_MATCH_R_THRESHOLD
            and np.isfinite(rl)
            and rl > PEAK_MATCH_R_THRESHOLD
        )
        add_bool_check(
            f"angle_mer_val_{sc}_vs_{pc}",
            f"r={ra:.6f} (R={rr:.6f}, L={rl:.6f}), med|d|={mada:.4f} deg (n={na})",
            ok,
        )
        if not ok:
            mer_val_failed.append(sc)

    if not shz_ok or fp_val_failed or mer_val_failed:
        stop_with_checks(
            f"STOP: joint_angles validation failed (shz_ok={shz_ok}, "
            f"fp_failed={fp_val_failed}, mer_failed={mer_val_failed})."
        )

    # ---------------- 3. Load landmarks.csv & compute MER 3D geometry ----------------
    lm_coord_cols = [f"{p}_{ax}" for p in LANDMARK_POINTS for ax in "xyz"]
    lm_cols = ["session_pitch", "time", "fp_poi_time", "MER_time", "BR_time"] + lm_coord_cols
    lm = pd.read_csv(DATA_DIR / "full_sig" / "landmarks.csv", usecols=lambda c: c in lm_cols)
    require_cols(lm, lm_cols, "landmarks.csv")
    lm["session_pitch"] = lm["session_pitch"].astype(str)
    lm = lm.sort_values(["session_pitch", "time"]).reset_index(drop=True)
    lm_grp = {k: g for k, g in lm.groupby("session_pitch", sort=False)}
    add_bool_check(
        "landmarks_session_pitch_matches_poi",
        f"{len(lm_grp)} vs {len(poi_pids)}",
        set(lm_grp.keys()) == poi_pids,
    )
    if set(lm_grp.keys()) != poi_pids:
        stop_with_checks("STOP: session_pitch mismatch between POI and landmarks.csv.")

    lm_fp_mismatch = 0
    lm_mer_mismatch = 0
    lm_br_mismatch = 0
    lm_time_grid_mismatch = 0
    lm_mer_snaps_ms: list[float] = []
    raw_hand_br_mismatch = 0
    mirrored_hand_br_mismatch = 0
    n_thorax_det_bad = 0
    n_b_lab_x_nonneg = 0
    n_h_y_nonneg = 0
    n_tsup_z_nonpos = 0
    min_fa_perp_sin = np.inf
    min_u_lab_proj = np.inf
    min_u_th_proj = np.inf
    identity_errs_deg: list[float] = []
    geo_rows: list[dict[str, object]] = []

    for row in df[
        ["session_pitch", "p_throws", "fp_poi_time", "MER_time", "BR_time", "t_ang_mer"]
    ].itertuples(index=False):
        sp = row.session_pitch
        throws = str(row.p_throws)
        fp_ref = float(row.fp_poi_time) if pd.notna(row.fp_poi_time) else np.nan
        mer_ref = float(row.MER_time) if pd.notna(row.MER_time) else np.nan
        br_ref = float(row.BR_time) if pd.notna(row.BR_time) else np.nan
        t_ang_mer = float(row.t_ang_mer) if pd.notna(row.t_ang_mer) else np.nan

        g = lm_grp[sp]
        t_lm = g["time"].to_numpy(dtype=float)
        fp_lm = float(g["fp_poi_time"].dropna().iloc[0]) if g["fp_poi_time"].notna().any() else np.nan
        mer_lm = float(g["MER_time"].dropna().iloc[0]) if g["MER_time"].notna().any() else np.nan
        br_lm = float(g["BR_time"].dropna().iloc[0]) if g["BR_time"].notna().any() else np.nan

        if np.isfinite(fp_ref) and np.isfinite(fp_lm) and abs(fp_ref - fp_lm) > 1e-4:
            lm_fp_mismatch += 1
        if np.isfinite(mer_ref) and np.isfinite(mer_lm) and abs(mer_ref - mer_lm) > 1e-4:
            lm_mer_mismatch += 1
        if np.isfinite(br_ref) and np.isfinite(br_lm) and abs(br_ref - br_lm) > 1e-4:
            lm_br_mismatch += 1

        # Handedness check on raw vs mirrored landmarks at BR_time
        if np.isfinite(br_lm):
            i_br = near(t_lm, br_lm)
            sh_raw_br = np.array(
                [
                    float(g["shoulder_jc_x"].iloc[i_br]),
                    float(g["shoulder_jc_y"].iloc[i_br]),
                    float(g["shoulder_jc_z"].iloc[i_br]),
                ],
                dtype=float,
            )
            gsh_raw_br = np.array(
                [
                    float(g["glove_shoulder_jc_x"].iloc[i_br]),
                    float(g["glove_shoulder_jc_y"].iloc[i_br]),
                    float(g["glove_shoulder_jc_z"].iloc[i_br]),
                ],
                dtype=float,
            )
            dy_raw = float(sh_raw_br[1] - gsh_raw_br[1])
            expected_raw_sign = -1.0 if throws == "R" else 1.0
            if not np.isfinite(dy_raw) or np.sign(dy_raw) != expected_raw_sign:
                raw_hand_br_mismatch += 1
            sh_rh_br = mirror_point_rh(sh_raw_br, throws)
            gsh_rh_br = mirror_point_rh(gsh_raw_br, throws)
            if not (sh_rh_br[1] < gsh_rh_br[1]):
                mirrored_hand_br_mismatch += 1

        rec_g: dict[str, object] = dict(
            session_pitch=sp,
            lm_mer_snap_ms=np.nan,
            layback_lab_deg=np.nan,
            er_thorax_deg=np.nan,
            delta_thorax_proj_deg=np.nan,
            layback_lab_negx_deg=np.nan,
            fa_perp_sin_elbow=np.nan,
            u_lab_proj_norm=np.nan,
            u_th_proj_norm=np.nan,
            h_rh_x=np.nan,
            h_rh_y=np.nan,
            h_rh_z=np.nan,
            f_perp_rh_x=np.nan,
            f_perp_rh_y=np.nan,
            f_perp_rh_z=np.nan,
            thorax_sup_rh_x=np.nan,
            thorax_sup_rh_y=np.nan,
            thorax_sup_rh_z=np.nan,
            b_perp_lab_x=np.nan,
            b_perp_lab_y=np.nan,
            b_perp_lab_z=np.nan,
        )

        if np.isfinite(mer_lm):
            i_mer = near(t_lm, mer_lm)
            snap_ms = abs(float(t_lm[i_mer]) - mer_lm) * 1000.0
            lm_mer_snaps_ms.append(snap_ms)
            rec_g["lm_mer_snap_ms"] = snap_ms
            if np.isfinite(t_ang_mer) and abs(float(t_lm[i_mer]) - t_ang_mer) > 1e-4:
                lm_time_grid_mismatch += 1

            pts_rh: dict[str, np.ndarray] = {}
            for p in LANDMARK_POINTS:
                raw_p = np.array(
                    [
                        float(g[f"{p}_x"].iloc[i_mer]),
                        float(g[f"{p}_y"].iloc[i_mer]),
                        float(g[f"{p}_z"].iloc[i_mer]),
                    ],
                    dtype=float,
                )
                pts_rh[p] = mirror_point_rh(raw_p, throws)

            # Humerus long axis & forearm projected perpendicular to humerus
            h_hat, _ = unit_vec(pts_rh["elbow_jc"] - pts_rh["shoulder_jc"])
            fa_vec = pts_rh["wrist_jc"] - pts_rh["elbow_jc"]
            _, fa_norm = unit_vec(fa_vec)
            fa_perp = fa_vec - float(np.dot(fa_vec, h_hat)) * h_hat
            f_perp_hat, fa_perp_norm = unit_vec(fa_perp)
            fa_sin = float(fa_perp_norm / fa_norm) if (np.isfinite(fa_norm) and fa_norm > 0.0) else np.nan
            if np.isfinite(fa_sin):
                min_fa_perp_sin = min(min_fa_perp_sin, fa_sin)

            # Landmark thorax orthonormal frame in canonical RH lab coordinates
            B_th, det_th = build_thorax_frame(
                pts_rh["thorax_prox"], pts_rh["thorax_dist"], pts_rh["thorax_ap"]
            )
            e_sup = B_th[:, 2]
            if not (np.isfinite(det_th) and abs(det_th - 1.0) < 1e-6):
                n_thorax_det_bad += 1

            # Primary lab-referenced layback (u_ref = lab +z -> b_perp_lab strictly horizontal toward -x)
            lay_lab, u_perp_lab, b_perp_lab, u_lab_nrm = plane_er_from_up_ref(
                h_hat, f_perp_hat, LAB_UP
            )
            # Thorax-relative shoulder ER (u_ref = thorax superior axis e_sup)
            er_th, u_perp_th, _, u_th_nrm = plane_er_from_up_ref(h_hat, f_perp_hat, e_sup)
            # Sensitivity lab layback via direct projection of lab -x into Pi_h
            lay_negx, _ = plane_er_from_backward_ref(h_hat, f_perp_hat, LAB_NEG_X)

            if np.isfinite(u_lab_nrm):
                min_u_lab_proj = min(min_u_lab_proj, u_lab_nrm)
            if np.isfinite(u_th_nrm):
                min_u_th_proj = min(min_u_th_proj, u_th_nrm)
            if np.isfinite(b_perp_lab[0]) and b_perp_lab[0] >= 0.0:
                n_b_lab_x_nonneg += 1
            if np.isfinite(h_hat[1]) and h_hat[1] >= 0.0:
                n_h_y_nonneg += 1
            if np.isfinite(e_sup[2]) and e_sup[2] <= 0.0:
                n_tsup_z_nonpos += 1

            # Exact geometric shift in Pi_h: projected forward tilt of thorax superior axis relative to lab +z
            if np.all(np.isfinite(u_perp_th)) and np.all(np.isfinite(u_perp_lab)) and np.all(np.isfinite(b_perp_lab)):
                delta_proj = float(
                    np.degrees(
                        np.arctan2(
                            float(np.dot(u_perp_th, -b_perp_lab)),
                            float(np.dot(u_perp_th, u_perp_lab)),
                        )
                    )
                )
            else:
                delta_proj = np.nan

            if np.isfinite(er_th) and np.isfinite(lay_lab) and np.isfinite(delta_proj):
                id_err = abs(float(wrap_deg_signed((er_th - lay_lab) - delta_proj)))
                identity_errs_deg.append(id_err)

            rec_g.update(
                layback_lab_deg=lay_lab,
                er_thorax_deg=er_th,
                delta_thorax_proj_deg=delta_proj,
                layback_lab_negx_deg=lay_negx,
                fa_perp_sin_elbow=fa_sin,
                u_lab_proj_norm=u_lab_nrm,
                u_th_proj_norm=u_th_nrm,
                h_rh_x=float(h_hat[0]),
                h_rh_y=float(h_hat[1]),
                h_rh_z=float(h_hat[2]),
                f_perp_rh_x=float(f_perp_hat[0]),
                f_perp_rh_y=float(f_perp_hat[1]),
                f_perp_rh_z=float(f_perp_hat[2]),
                thorax_sup_rh_x=float(e_sup[0]),
                thorax_sup_rh_y=float(e_sup[1]),
                thorax_sup_rh_z=float(e_sup[2]),
                b_perp_lab_x=float(b_perp_lab[0]),
                b_perp_lab_y=float(b_perp_lab[1]),
                b_perp_lab_z=float(b_perp_lab[2]),
            )

        geo_rows.append(rec_g)

    df = df.merge(pd.DataFrame(geo_rows), on="session_pitch", how="left", validate="one_to_one")

    # ---------------- 4. Landmark & Thorax-Frame Validation Checks ----------------
    max_lm_mer_snap = float(np.max(lm_mer_snaps_ms)) if lm_mer_snaps_ms else np.nan
    add_bool_check("fp_poi_time_matches_landmarks", lm_fp_mismatch == 0, lm_fp_mismatch == 0)
    add_bool_check("mer_time_matches_landmarks", lm_mer_mismatch == 0, lm_mer_mismatch == 0)
    add_bool_check("br_time_matches_landmarks", lm_br_mismatch == 0, lm_br_mismatch == 0)
    add_bool_check(
        "landmarks_and_joint_angles_same_mer_sample",
        lm_time_grid_mismatch == 0,
        lm_time_grid_mismatch == 0,
    )
    add_bool_check(
        "landmarks_mer_snap_max_ms",
        f"{max_lm_mer_snap:.4f}",
        np.isfinite(max_lm_mer_snap) and max_lm_mer_snap < SNAP_MAX_TOL_MS,
    )
    add_bool_check(
        "raw_landmarks_handedness_unmirrored_at_BR",
        f"mismatches={raw_hand_br_mismatch}",
        raw_hand_br_mismatch == 0,
    )
    add_bool_check(
        "mirrored_M_diag_1_neg1_1_canonical_RH_at_BR",
        f"mismatches={mirrored_hand_br_mismatch}",
        mirrored_hand_br_mismatch == 0,
    )
    add_bool_check(
        "thorax_frame_orthonormal_det_plus1",
        f"bad={n_thorax_det_bad}",
        n_thorax_det_bad == 0,
    )
    add_bool_check(
        "geometry_conditioning_at_MER",
        f"min_sin_elbow={min_fa_perp_sin:.3f}, min_u_lab_proj={min_u_lab_proj:.3f}, "
        f"min_u_th_proj={min_u_th_proj:.3f}, b_lab_x>=0={n_b_lab_x_nonneg}, "
        f"h_y>=0={n_h_y_nonneg}, tsup_z<=0={n_tsup_z_nonpos}",
        (min_fa_perp_sin > 0.3) and (min_u_lab_proj > 0.3) and (min_u_th_proj > 0.3) and (n_tsup_z_nonpos == 0),
    )

    max_id_err = float(np.max(identity_errs_deg)) if identity_errs_deg else np.nan
    add_bool_check(
        "exact_plane_identity_er_thorax_eq_layback_lab_plus_delta_proj_max_deg",
        f"{max_id_err:.3e}",
        np.isfinite(max_id_err) and max_id_err < 1e-9,
    )

    # Sensitivity check: lab-vertical reference (horizontal b_perp) vs direct -x projection
    r_lab_alt, mad_lab_alt, n_lab_alt = match_stats(df[LAB_LAYBACK_COL], df[LAB_LAYBACK_NEGX_COL])
    add_check(
        "sensitivity_layback_lab_vs_direct_negx_proj",
        f"r={r_lab_alt:.4f}, med|d|={mad_lab_alt:.2f} deg (n={n_lab_alt})",
        "PASS" if np.isfinite(r_lab_alt) and r_lab_alt > 0.90 else "INFO",
    )

    # REQUIRED VALIDATION: thorax-relative ER from landmarks reproduces POI MER (r > 0.95 per handedness)
    r_val_all, mad_val_all, n_val_all = match_stats(df[THORAX_ER_COL], df[MER_COL])
    r_val_r, mad_val_r, n_val_r = match_stats(
        df.loc[df["p_throws"] == "R", THORAX_ER_COL],
        df.loc[df["p_throws"] == "R", MER_COL],
    )
    r_val_l, mad_val_l, n_val_l = match_stats(
        df.loc[df["p_throws"] == "L", THORAX_ER_COL],
        df.loc[df["p_throws"] == "L", MER_COL],
    )
    diff_all = (df[THORAX_ER_COL] - df[MER_COL]).dropna()
    diff_r = (df.loc[df["p_throws"] == "R", THORAX_ER_COL] - df.loc[df["p_throws"] == "R", MER_COL]).dropna()
    diff_l = (df.loc[df["p_throws"] == "L", THORAX_ER_COL] - df.loc[df["p_throws"] == "L", MER_COL]).dropna()

    thorax_val_r_ok = bool(np.isfinite(r_val_r) and r_val_r > THORAX_ER_VAL_R_THRESHOLD)
    thorax_val_l_ok = bool(np.isfinite(r_val_l) and r_val_l > THORAX_ER_VAL_R_THRESHOLD)
    thorax_val_all_ok = bool(
        np.isfinite(r_val_all)
        and r_val_all > THORAX_ER_VAL_R_THRESHOLD
        and thorax_val_r_ok
        and thorax_val_l_ok
    )
    add_bool_check(
        "validate_er_thorax_vs_poi_MER_overall",
        f"r={r_val_all:.4f}, mean_diff={diff_all.mean():+.2f} deg, sd_diff={diff_all.std(ddof=1):.2f} deg, "
        f"med|d|={mad_val_all:.2f} deg (n={n_val_all})",
        np.isfinite(r_val_all) and r_val_all > THORAX_ER_VAL_R_THRESHOLD,
    )
    add_bool_check(
        "validate_er_thorax_vs_poi_MER_RHP",
        f"r={r_val_r:.4f}, mean_diff={diff_r.mean():+.2f} deg, sd_diff={diff_r.std(ddof=1):.2f} deg, "
        f"med|d|={mad_val_r:.2f} deg (n={n_val_r})",
        thorax_val_r_ok,
    )
    add_bool_check(
        "validate_er_thorax_vs_poi_MER_LHP",
        f"r={r_val_l:.4f}, mean_diff={diff_l.mean():+.2f} deg, sd_diff={diff_l.std(ddof=1):.2f} deg, "
        f"med|d|={mad_val_l:.2f} deg (n={n_val_l})",
        thorax_val_l_ok,
    )

    # Cross-check er_thorax_deg vs joint_angles shoulder_angle_z at MER_time
    r_val_sig, mad_val_sig, _ = match_stats(df[THORAX_ER_COL], df["shoulder_angle_z_mer"])
    add_check(
        "validate_er_thorax_vs_shoulder_angle_z_mer",
        f"r={r_val_sig:.4f}, med|d|={mad_val_sig:.2f} deg",
        "PASS" if np.isfinite(r_val_sig) and r_val_sig > THORAX_ER_VAL_R_THRESHOLD else "FAIL",
    )

    if raw_hand_br_mismatch > 0 or mirrored_hand_br_mismatch > 0:
        stop_with_checks(
            f"STOP: landmark handedness check failed at BR (raw={raw_hand_br_mismatch}, "
            f"mirrored={mirrored_hand_br_mismatch})."
        )
    if not thorax_val_all_ok:
        stop_with_checks(
            f"FAIL: thorax-relative landmark ER validation against POI {MER_COL} did NOT meet "
            f"r > {THORAX_ER_VAL_R_THRESHOLD:.2f} per handedness "
            f"(overall r={r_val_all:.4f}, R r={r_val_r:.4f}, L r={r_val_l:.4f})."
        )

    # ---------------- 5. Build pitcher means ----------------
    agg_cols = [
        SPEED_COL,
        MER_COL,
        TORSO_TILT_COL,
        LAB_LAYBACK_COL,
        THORAX_ER_COL,
        THORAX_PROJ_COL,
        LAB_LAYBACK_NEGX_COL,
        "shoulder_angle_z_mer",
        "shoulder_abduction_mer",
        "shoulder_horizontal_abduction_mer",
        "elbow_flexion_mer",
        "torso_lateral_tilt_mer",
        "torso_rotation_mer",
    ]
    ath = df.groupby("session", sort=True)[agg_cols].mean()
    ath_hand = df.groupby("session", sort=True)["p_throws"].first()
    ath["p_throws"] = ath_hand
    n_pitchers = int(len(ath))
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_bool_check(
        "sample_counts",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L)",
        len(df) > 0 and n_pitchers > 0,
    )

    # ---------------- 6. Item 2: Between & Within Correlations + Split-Half (seed=17) ----------------
    # Pre-stated analysis list: (key, xcol, ycol, zcol_or_None, is_primary)
    corr_specs: list[tuple[str, str, str, str | None, bool]] = [
        ("layback_lab_vs_torso_tilt", LAB_LAYBACK_COL, TORSO_TILT_COL, None, True),
        ("layback_lab_vs_speed", LAB_LAYBACK_COL, SPEED_COL, None, True),
        ("mer_poi_vs_torso_tilt_given_layback_lab", MER_COL, TORSO_TILT_COL, LAB_LAYBACK_COL, True),
        ("mer_poi_vs_torso_tilt_raw", MER_COL, TORSO_TILT_COL, None, False),
        ("mer_poi_vs_layback_lab_raw", MER_COL, LAB_LAYBACK_COL, None, False),
        ("mer_poi_vs_layback_lab_given_torso_tilt", MER_COL, LAB_LAYBACK_COL, TORSO_TILT_COL, False),
        ("mer_poi_vs_speed_raw", MER_COL, SPEED_COL, None, False),
        ("torso_tilt_vs_speed_raw", TORSO_TILT_COL, SPEED_COL, None, False),
        ("layback_lab_vs_speed_given_torso_tilt", LAB_LAYBACK_COL, SPEED_COL, TORSO_TILT_COL, False),
        ("delta_thorax_proj_vs_torso_tilt", THORAX_PROJ_COL, TORSO_TILT_COL, None, False),
        ("delta_thorax_proj_vs_layback_lab", THORAX_PROJ_COL, LAB_LAYBACK_COL, None, False),
        ("er_thorax_vs_torso_tilt_raw", THORAX_ER_COL, TORSO_TILT_COL, None, False),
        ("er_thorax_vs_torso_tilt_given_layback_lab", THORAX_ER_COL, TORSO_TILT_COL, LAB_LAYBACK_COL, False),
    ]

    split_keys = {
        "layback_lab_vs_torso_tilt",
        "layback_lab_vs_speed",
        "mer_poi_vs_torso_tilt_given_layback_lab",
        "mer_poi_vs_torso_tilt_raw",
        "mer_poi_vs_layback_lab_raw",
    }

    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups: list[tuple[str, np.ndarray]] = [
        ("full", sessions),
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_bool_check(
        "split_half_sizes_seed17",
        f"H1={len(split_groups[1][1])}, H2={len(split_groups[2][1])}",
        len(split_groups[1][1]) > 0 and len(split_groups[2][1]) > 0,
    )

    corr_rows: list[dict[str, object]] = []
    for sample_name, sess_arr in split_groups:
        sub_ath = ath.loc[sess_arr]
        sub_df = df[df["session"].isin(sess_arr)]
        for key, xcol, ycol, zcol, is_primary in corr_specs:
            if sample_name != "full" and key not in split_keys:
                continue

            req_cols = [xcol, ycol] + ([zcol] if zcol is not None else [])

            # Between pitchers (pitcher means, pitcher bootstrap 2000 seed 0)
            b_cc = sub_ath.dropna(subset=req_cols)
            p_cc = sub_df.dropna(subset=req_cols)
            x_b = b_cc[xcol].to_numpy(dtype=float)
            y_b = b_cc[ycol].to_numpy(dtype=float)
            z_b = b_cc[zcol].to_numpy(dtype=float) if zcol is not None else None
            r_b, lo_b, hi_b, pv_b = safe_boot_r_ci(x_b, y_b, z_b)
            corr_rows.append(
                dict(
                    sample=sample_name,
                    split_seed=np.nan if sample_name == "full" else SPLIT_SEED,
                    level="between",
                    stat_type="partial_r" if zcol is not None else "pearson_r",
                    is_primary=is_primary,
                    pair_key=key,
                    x_col=xcol,
                    y_col=ycol,
                    control_col=zcol if zcol is not None else "",
                    x_label=METRIC_LABELS.get(xcol, xcol),
                    y_label=METRIC_LABELS.get(ycol, ycol),
                    control_label=METRIC_LABELS.get(zcol, zcol) if zcol is not None else "",
                    n_pitchers=int(len(b_cc)),
                    n_pitches=int(len(p_cc)),
                    n_pitchers_ge2=np.nan,
                    r=r_b,
                    ci_lo=lo_b,
                    ci_hi=hi_b,
                    p_value=pv_b,
                )
            )

            # Within pitcher (pitcher-centred, pitcher-cluster bootstrap 2000 seed 0)
            if zcol is None:
                r_w, lo_w, hi_w, n_ge2_w, _ = safe_within_pitcher_r(sub_df, xcol, ycol)
            else:
                r_w, lo_w, hi_w, n_ge2_w = safe_within_pitcher_partial_r(sub_df, xcol, ycol, zcol)
            corr_rows.append(
                dict(
                    sample=sample_name,
                    split_seed=np.nan if sample_name == "full" else SPLIT_SEED,
                    level="within",
                    stat_type="partial_r" if zcol is not None else "pearson_r",
                    is_primary=is_primary,
                    pair_key=key,
                    x_col=xcol,
                    y_col=ycol,
                    control_col=zcol if zcol is not None else "",
                    x_label=METRIC_LABELS.get(xcol, xcol),
                    y_label=METRIC_LABELS.get(ycol, ycol),
                    control_label=METRIC_LABELS.get(zcol, zcol) if zcol is not None else "",
                    n_pitchers=int(p_cc["session"].nunique()),
                    n_pitches=int(len(p_cc)),
                    n_pitchers_ge2=int(n_ge2_w),
                    r=r_w,
                    ci_lo=lo_w,
                    ci_hi=hi_w,
                    p_value=np.nan,
                )
            )

    corr_df = pd.DataFrame(corr_rows)

    # ---------------- 7. Item 3: MER Decomposition ----------------
    decomp_rows: list[dict[str, object]] = []

    # Primary: pitcher-mean OLS of POI MER on lab-referenced layback + torso forward tilt at MER
    rows_btw_main, sum_btw_main = decompose_between_ols(
        ath, MER_COL, LAB_LAYBACK_COL, TORSO_TILT_COL, "between_mer_poi_on_lab_layback_and_torso_tilt"
    )
    decomp_rows.extend(rows_btw_main)

    # Companion 1: within-pitcher OLS of POI MER on lab-referenced layback + torso forward tilt
    rows_wth_main, sum_wth_main = decompose_within_ols(
        df, MER_COL, LAB_LAYBACK_COL, TORSO_TILT_COL, "within_mer_poi_on_lab_layback_and_torso_tilt"
    )
    decomp_rows.extend(rows_wth_main)

    # Companion 2: pitcher-mean OLS of POI MER on exact geometric components (lab layback + projected thorax tilt)
    rows_btw_proj, _ = decompose_between_ols(
        ath, MER_COL, LAB_LAYBACK_COL, THORAX_PROJ_COL, "between_mer_poi_on_lab_layback_and_delta_thorax_proj"
    )
    decomp_rows.extend(rows_btw_proj)

    # Companion 3: exact variance identity of landmark er_thorax_deg = layback_lab_deg + delta_thorax_proj_deg
    rows_id_exact = decompose_exact_identity_between(
        ath, THORAX_ER_COL, LAB_LAYBACK_COL, THORAX_PROJ_COL, "between_er_thorax_exact_identity"
    )
    decomp_rows.extend(rows_id_exact)

    decomp_df = pd.DataFrame(decomp_rows)

    if sum_btw_main:
        add_bool_check(
            "decomp_between_pratt_and_lmg_sum_to_r2",
            f"pratt_err={sum_btw_main['pratt_sum_err']:.2e}, "
            f"lmg_err={sum_btw_main['lmg_sum_err']:.2e}, "
            f"hat_id_err={sum_btw_main['hat_identity_max_err']:.2e}",
            (sum_btw_main["pratt_sum_err"] < 1e-10)
            and (sum_btw_main["lmg_sum_err"] < 1e-10)
            and (
                not np.isfinite(sum_btw_main["hat_identity_max_err"])
                or sum_btw_main["hat_identity_max_err"] < 1e-8
            ),
        )

    # ---------------- 8. Save 4 CSVs ----------------
    per_pitch_cols = [
        "session_pitch",
        "session",
        "p_throws",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        "lm_mer_snap_ms",
        SPEED_COL,
        MER_COL,
        TORSO_TILT_COL,
        LAB_LAYBACK_COL,
        THORAX_ER_COL,
        THORAX_PROJ_COL,
        LAB_LAYBACK_NEGX_COL,
        "shoulder_angle_z_mer",
        "shoulder_abduction_mer",
        "shoulder_horizontal_abduction_mer",
        "elbow_flexion_mer",
        "torso_lateral_tilt_mer",
        "torso_rotation_mer",
        "fa_perp_sin_elbow",
        "u_lab_proj_norm",
        "u_th_proj_norm",
    ]
    checks_df = pd.DataFrame(checks)
    df[per_pitch_cols].to_csv(OUT_DIR / "per_pitch_mer_geometry.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(OUT_DIR / "correlations_and_split_half.csv", index=False, encoding="utf-8-sig")
    decomp_df.to_csv(OUT_DIR / "mer_decomposition.csv", index=False, encoding="utf-8-sig")
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")

    # ---------------- 9. Concise stdout summary ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Sanity: {n_pass} PASS / {n_fail} FAIL (failed={failed}) | "
        f"Data: {len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L)"
    )
    print(
        f"Validation er_thorax_deg vs POI MER: overall r={r_val_all:.4f} (med|d|={mad_val_all:.2f} deg), "
        f"R r={r_val_r:.4f}, L r={r_val_l:.4f} | identity max_err={max_id_err:.2e} deg"
    )
    print(
        f"Means (pitcher-level): MER_POI={ath[MER_COL].mean():.1f} (SD {ath[MER_COL].std(ddof=1):.1f}), "
        f"layback_lab={ath[LAB_LAYBACK_COL].mean():.1f} (SD {ath[LAB_LAYBACK_COL].std(ddof=1):.1f}), "
        f"er_thorax={ath[THORAX_ER_COL].mean():.1f} (SD {ath[THORAX_ER_COL].std(ddof=1):.1f}), "
        f"torso_tilt={ath[TORSO_TILT_COL].mean():.1f} (SD {ath[TORSO_TILT_COL].std(ddof=1):.1f}) deg"
    )

    def _fmt_row(sample: str, level: str, key: str) -> str:
        r = corr_df[
            (corr_df["sample"] == sample)
            & (corr_df["level"] == level)
            & (corr_df["pair_key"] == key)
        ].iloc[0]
        return f"r={r['r']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"

    print("Item 2 Key Correlations (boot N=2000 seed=0; within split-half seed=17):")
    for key in [
        "mer_poi_vs_torso_tilt_raw",
        "layback_lab_vs_torso_tilt",
        "layback_lab_vs_speed",
        "mer_poi_vs_torso_tilt_given_layback_lab",
        "mer_poi_vs_layback_lab_raw",
    ]:
        print(
            f"  {key:40s} | BTW {_fmt_row('full', 'between', key)} | "
            f"WTH {_fmt_row('full', 'within', key)} | "
            f"WTH-H1 {_fmt_row('half_1', 'within', key)} | WTH-H2 {_fmt_row('half_2', 'within', key)}"
        )

    if sum_btw_main:
        print(
            f"Item 3 Pitcher-Mean OLS (MER ~ layback_lab + torso_tilt, n={int(sum_btw_main['n_pitchers'])}): "
            f"R2={sum_btw_main['r2']:.4f} (adj={sum_btw_main['adj_r2']:.4f}, LOPO CV={sum_btw_main['lopo_cv_r2']:.4f})"
        )
        print(
            f"  layback_lab : b={sum_btw_main['beta_1']:+.3f} deg/deg | "
            f"Pratt={100*sum_btw_main['pratt_var_1']:.1f}% var ({100*sum_btw_main['pratt_r2_1']:.1f}% of R2) | "
            f"LMG={100*sum_btw_main['lmg_r2_1']:.1f}% var ({100*sum_btw_main['lmg_share_r2_1']:.1f}% of R2) | "
            f"uniq={100*sum_btw_main['unique_r2_1']:.1f}%"
        )
        print(
            f"  torso_tilt  : b={sum_btw_main['beta_2']:+.3f} deg/deg | "
            f"Pratt={100*sum_btw_main['pratt_var_2']:.1f}% var ({100*sum_btw_main['pratt_r2_2']:.1f}% of R2) | "
            f"LMG={100*sum_btw_main['lmg_r2_2']:.1f}% var ({100*sum_btw_main['lmg_share_r2_2']:.1f}% of R2) | "
            f"uniq={100*sum_btw_main['unique_r2_2']:.1f}% | shared={100*sum_btw_main['shared_r2']:.1f}%"
        )
    if sum_wth_main:
        print(
            f"  Within-pitcher OLS companion: R2={sum_wth_main['r2']:.4f} | "
            f"b_layback={sum_wth_main['beta_1']:+.3f}, b_tilt={sum_wth_main['beta_2']:+.3f} | "
            f"LMG share of R2: layback={100*sum_wth_main['lmg_share_r2_1']:.1f}%, "
            f"tilt={100*sum_wth_main['lmg_share_r2_2']:.1f}%"
        )

    print(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
