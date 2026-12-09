"""Test how body height moderates between-pitcher speed slopes of hip-shoulder separation parts.

Context:
  - Prior notes (`高個子投手為何較少從肩髖分離獲益.md`) found that the between-pitcher
    slope of `pitch_speed_mph` on `sep_max` weakens with body height (negative
    `sep x height` interaction), while four candidate explanations did not account for it.
  - Prior decomposition (`肩髖分離大小的來源.md`) found that `sep_max ~= pelvis_at_maxsep
    - torso_at_maxsep`, that the speed association lives in pelvis-given-torso (and
    torso-given-pelvis), and that separation magnitude relates to torso wait (`d1_wait_angle_10_ms`).

Design (between pitchers only, pitcher means, n~100; pitcher bootstrap N=2000, seed=0):
  - All base variables are standardized (z-scored, sample SD ddof=1). Interaction terms
    are products of z-scored main effects (`z_a * z_b`), re-standardized inside each
    bootstrap draw and within each split-half so CIs propagate standardization uncertainty.
  - Step 1: speed ~ sep + height + sep*height
  - Step 2: speed ~ pelvis + torso + height + pelvis*height + torso*height
  - Step 3: speed ~ sep + d1 + height + sep*height + d1*height
  - Step 4: Step 1 + session_mass_kg + max_torso_rotational_velo
            (plus Step 4b also adding max_pelvis_rotational_velo)
  - Step 5: Height tertiles (`<=q33`, `(q33, q67]`, `>q67`): OLS slope of speed on
            pelvis-given-torso (and torso-given-pelvis) and on sep in each tertile
            using global pitcher z-scores (common SD scale across tertiles) + bootstrap CI.
  - Split-half: sorted session IDs shuffled with `np.random.default_rng(45)` for Step 2
    interactions (marking the larger-|estimate| Step 2 interaction as key) and Step 1 ref.

Outputs (3 CSVs) in `baseball_pitching/code/py/height_separation_parts_outputs/`:
  1. models.csv
  2. tertiles.csv
  3. split_half.csv
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent.parent / "data"
SEP_SRC_CSV = HERE / "separation_sources_outputs" / "per_pitch.csv"
TIMING_CSV = HERE / "separation_threshold_free_timing_outputs" / "per_pitch.csv"
POI_CSV = DATA_DIR / "poi" / "poi_metrics.csv"
META_CSV = DATA_DIR / "metadata.csv"
OUT_DIR = HERE / "height_separation_parts_outputs"

N_BOOT = 2000
BOOT_SEED = 0
SPLIT_SEED = 45

SPEED_COL = "pitch_speed_mph"
HEIGHT_COL = "session_height_m"
MASS_COL = "session_mass_kg"
SEP_COL = "sep_max"
PELVIS_COL = "pelvis_at_maxsep"
TORSO_COL = "torso_at_maxsep"
D1_COL = "d1_wait_angle_10_ms"
TORSO_VELO_COL = "max_torso_rotational_velo"
PELVIS_VELO_COL = "max_pelvis_rotational_velo"

METRIC_CONVENTIONS: dict[str, str] = {
    SPEED_COL: "Pitch Speed (mph)",
    HEIGHT_COL: "Body Height (m)",
    MASS_COL: "Body Mass (kg)",
    SEP_COL: "Torso-Pelvis Angle Z: Hip-Shoulder Separation (+)/Closing (-) at t_maxsep (deg)",
    PELVIS_COL: "Pelvis Angle Z: Axial Rotation Toward (+)/Away (-) from Home Plate at t_maxsep (deg)",
    TORSO_COL: "Torso Angle Z: Axial Rotation Toward (+)/Away (-) from Home Plate at t_maxsep (deg)",
    D1_COL: "Torso-minus-Pelvis +10 deg Angle-Onset Wait Time: Torso Later (+)/Earlier (-) (ms)",
    TORSO_VELO_COL: "POI Peak Torso Rotational Velocity (deg/s)",
    PELVIS_VELO_COL: "POI Peak Pelvis Rotational Velocity (deg/s)",
}


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")


def require_cols(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {label}: {missing}")


def fmt_val(x: float, fmt: str = "+.3f") -> str:
    return f"{x:{fmt}}" if np.isfinite(x) else "  nan"


def fmt_ci(est: float, lo: float, hi: float) -> str:
    return f"{fmt_val(est)} [{fmt_val(lo)},{fmt_val(hi)}]"


def pct_ci(vals: np.ndarray) -> tuple[float, float, float, int]:
    v = vals[np.isfinite(vals)]
    if len(v) <= 20:
        return (np.nan, np.nan, np.nan, int(len(v)))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return (float(lo), float(hi), float(np.std(v, ddof=1)), int(len(v)))


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return np.nan
    xm = x[mask] - np.mean(x[mask])
    ym = y[mask] - np.mean(y[mask])
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-12:
        return np.nan
    return float(np.sum(xm * ym) / denom)


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if int(mask.sum()) < 4:
        return np.nan
    xm, ym, zm = x[mask], y[mask], z[mask]
    A = np.column_stack([np.ones(len(zm)), zm])
    bx, _, _, _ = np.linalg.lstsq(A, xm, rcond=None)
    by, _, _, _ = np.linalg.lstsq(A, ym, rcond=None)
    return pearson_r(xm - A @ bx, ym - A @ by)


def zscore_1d(arr: np.ndarray) -> np.ndarray | None:
    sd = float(np.std(arr, ddof=1))
    if not np.isfinite(sd) or sd <= 1e-12:
        return None
    return (arr - float(np.mean(arr))) / sd


def zscore_cols(mat: np.ndarray) -> np.ndarray | None:
    means = np.mean(mat, axis=0)
    sds = np.std(mat, axis=0, ddof=1)
    if not np.all(np.isfinite(sds)) or np.any(sds <= 1e-12):
        return None
    return (mat - means) / sds


def compute_vifs(X_design: np.ndarray) -> np.ndarray:
    """Compute VIF for each column of X_design (col 0 = intercept -> nan)."""
    k = X_design.shape[1]
    vifs = np.full(k, np.nan, dtype=float)
    for j in range(1, k):
        other = np.delete(X_design, j, axis=1)
        y_j = X_design[:, j]
        coef, _, _, _ = np.linalg.lstsq(other, y_j, rcond=None)
        resid = y_j - other @ coef
        ss_res = float(np.sum(resid * resid))
        ss_tot = float(np.sum((y_j - float(np.mean(y_j))) ** 2))
        if ss_tot <= 1e-12:
            vifs[j] = np.nan
        else:
            r2_j = 1.0 - ss_res / ss_tot
            vifs[j] = np.inf if r2_j >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2_j))
    return vifs


def fit_z_ols_once(
    y: np.ndarray,
    X_base: np.ndarray,
    inter_idx: list[tuple[int, int]],
    restandardize: bool = True,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Fit OLS on z-scored outcome and z-scored main predictors plus product interactions."""
    n = len(y)
    k = 1 + X_base.shape[1] + len(inter_idx)
    if n <= k:
        return (np.full(k, np.nan, dtype=float), np.nan, None)

    if restandardize:
        y_z = zscore_1d(y)
        Z_base = zscore_cols(X_base)
        if y_z is None or Z_base is None:
            return (np.full(k, np.nan, dtype=float), np.nan, None)
    else:
        y_z = y
        Z_base = X_base

    cols = [np.ones(n, dtype=float), Z_base]
    if inter_idx:
        inter_mat = np.column_stack([Z_base[:, a] * Z_base[:, b] for a, b in inter_idx])
        cols.append(inter_mat)
    X_design = np.column_stack(cols)

    coef, _, rank, _ = np.linalg.lstsq(X_design, y_z, rcond=None)
    if rank < k or not np.all(np.isfinite(coef)):
        return (np.full(k, np.nan, dtype=float), np.nan, None)

    resid = y_z - X_design @ coef
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y_z - float(np.mean(y_z))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    return (coef.astype(float), r2, X_design)


def fit_z_ols_boot(
    df: pd.DataFrame,
    model_id: str,
    outcome: str,
    main_cols: list[str],
    interactions: list[tuple[str, str, str]],
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
    restandardize: bool = True,
) -> list[dict]:
    """Fit z-scored OLS with pitcher bootstrap (N=2000, seed=0) and leave-one-out range."""
    req = [outcome] + main_cols
    sub = df.dropna(subset=req)
    n = len(sub)
    y = sub[outcome].to_numpy(dtype=float)
    X_base = sub[main_cols].to_numpy(dtype=float)
    col_pos = {c: i for i, c in enumerate(main_cols)}
    inter_idx = [(col_pos[a], col_pos[b]) for a, b, _ in interactions]
    term_names = ["intercept"] + list(main_cols) + [name for _, _, name in interactions]

    coef, r2, X_design = fit_z_ols_once(y, X_base, inter_idx, restandardize=restandardize)
    vifs = compute_vifs(X_design) if X_design is not None else np.full(len(term_names), np.nan)

    rng = np.random.default_rng(boot_seed)
    draws = rng.integers(0, n, size=(n_boot, n))
    boot_coefs = np.empty((n_boot, len(term_names)), dtype=float)
    for b in range(n_boot):
        idx = draws[b]
        boot_coefs[b], _, _ = fit_z_ols_once(
            y[idx], X_base[idx], inter_idx, restandardize=restandardize
        )

    loo_coefs = np.empty((n, len(term_names)), dtype=float)
    for i in range(n):
        loo_coefs[i], _, _ = fit_z_ols_once(
            np.delete(y, i),
            np.delete(X_base, i, axis=0),
            inter_idx,
            restandardize=restandardize,
        )

    rows = []
    for j, term in enumerate(term_names):
        ci_lo, ci_hi, boot_se, n_valid = pct_ci(boot_coefs[:, j])
        loo_v = loo_coefs[:, j]
        loo_fin = loo_v[np.isfinite(loo_v)]
        loo_min = float(np.min(loo_fin)) if len(loo_fin) else np.nan
        loo_max = float(np.max(loo_fin)) if len(loo_fin) else np.nan
        conv = METRIC_CONVENTIONS.get(term, "z-scored product / intercept")
        rows.append(
            dict(
                model_id=model_id,
                term=term,
                n_pitchers=n,
                estimate=float(coef[j]),
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                boot_se=boot_se,
                n_boot_valid=n_valid,
                loo_min=loo_min,
                loo_max=loo_max,
                vif=float(vifs[j]),
                r2=r2,
                standardization="sample_and_boot_z" if restandardize else "global_z",
                convention=conv,
            )
        )
    return rows


def load_and_validate() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load, merge, cross-check all four per-pitch sources, and compute pitcher means."""
    for p in (SEP_SRC_CSV, TIMING_CSV, POI_CSV, META_CSV):
        require_file(p)

    id_dtypes = {"session": str, "session_pitch": str}
    sep_src = pd.read_csv(SEP_SRC_CSV, dtype=id_dtypes)
    timing = pd.read_csv(TIMING_CSV, dtype=id_dtypes)
    poi = pd.read_csv(POI_CSV, dtype=id_dtypes)
    meta = pd.read_csv(META_CSV, dtype=id_dtypes)

    require_cols(
        sep_src,
        ["session_pitch", "session", SPEED_COL, HEIGHT_COL, SEP_COL, PELVIS_COL, TORSO_COL],
        "separation_sources_outputs/per_pitch.csv",
    )
    require_cols(
        timing,
        ["session_pitch", "session", D1_COL, SEP_COL],
        "separation_threshold_free_timing_outputs/per_pitch.csv",
    )
    require_cols(
        poi,
        [
            "session_pitch",
            "session",
            SPEED_COL,
            "max_rotation_hip_shoulder_separation",
            TORSO_VELO_COL,
            PELVIS_VELO_COL,
        ],
        "poi_metrics.csv",
    )
    require_cols(
        meta,
        ["session_pitch", "session", MASS_COL, HEIGHT_COL],
        "metadata.csv",
    )

    for name, df in (
        ("sep_src", sep_src),
        ("timing", timing),
        ("poi", poi),
        ("meta", meta),
    ):
        if df["session_pitch"].duplicated().any():
            raise ValueError(f"Duplicate session_pitch keys in {name}")

    keys_base = set(sep_src["session_pitch"])
    for name, df in (("timing", timing), ("poi", poi), ("meta", meta)):
        keys_other = set(df["session_pitch"])
        if keys_other != keys_base:
            only_a = len(keys_base - keys_other)
            only_b = len(keys_other - keys_base)
            raise ValueError(
                f"session_pitch key mismatch between sep_src and {name}: "
                f"only_in_sep_src={only_a}, only_in_{name}={only_b}"
            )

    merged = (
        sep_src[
            ["session_pitch", "session", SPEED_COL, HEIGHT_COL, SEP_COL, PELVIS_COL, TORSO_COL]
        ]
        .merge(
            timing[["session_pitch", "session", D1_COL, SEP_COL]],
            on="session_pitch",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_timing"),
        )
        .merge(
            poi[
                [
                    "session_pitch",
                    "session",
                    SPEED_COL,
                    "max_rotation_hip_shoulder_separation",
                    TORSO_VELO_COL,
                    PELVIS_VELO_COL,
                ]
            ],
            on="session_pitch",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_poi"),
        )
        .merge(
            meta[["session_pitch", "session", MASS_COL, HEIGHT_COL]],
            on="session_pitch",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_meta"),
        )
    )

    # Strict cross-source consistency assertions
    for col in ("session_timing", "session_poi", "session_meta"):
        if not (merged["session"] == merged[col]).all():
            raise ValueError(f"Session ID mismatch between sep_src and {col}")

    if not np.allclose(merged[HEIGHT_COL], merged[f"{HEIGHT_COL}_meta"], atol=1e-6):
        raise ValueError("session_height_m mismatch between sep_src and metadata.csv")
    if not np.allclose(merged[SPEED_COL], merged[f"{SPEED_COL}_poi"], atol=1e-6):
        raise ValueError("pitch_speed_mph mismatch between sep_src and poi_metrics.csv")
    if not np.allclose(merged[SEP_COL], merged[f"{SEP_COL}_timing"], atol=1e-6):
        raise ValueError("sep_max mismatch between sep_src and timing per_pitch.csv")
    if not np.allclose(
        merged[SEP_COL], merged["max_rotation_hip_shoulder_separation"], atol=1e-3
    ):
        raise ValueError("sep_max mismatch vs POI max_rotation_hip_shoulder_separation")

    if not (merged.groupby("session")[HEIGHT_COL].nunique() == 1).all():
        raise ValueError("session_height_m is not constant within session")
    if not (merged.groupby("session")[MASS_COL].nunique() == 1).all():
        raise ValueError("session_mass_kg is not constant within session")

    keep_cols = [
        SPEED_COL,
        HEIGHT_COL,
        MASS_COL,
        SEP_COL,
        PELVIS_COL,
        TORSO_COL,
        D1_COL,
        TORSO_VELO_COL,
        PELVIS_VELO_COL,
    ]
    per_pitch = merged[["session_pitch", "session"] + keep_cols].copy()

    pitchers = per_pitch.groupby("session", sort=True)[keep_cols].mean()
    pitchers.index = pitchers.index.astype(str)
    pitchers["n_pitches"] = per_pitch.groupby("session", sort=True).size().astype(int)

    core_cols = [
        SPEED_COL,
        HEIGHT_COL,
        MASS_COL,
        SEP_COL,
        PELVIS_COL,
        TORSO_COL,
        TORSO_VELO_COL,
        PELVIS_VELO_COL,
    ]
    for c in core_cols:
        if not np.isfinite(pitchers[c]).all():
            n_bad = int((~np.isfinite(pitchers[c])).sum())
            raise ValueError(f"Non-finite pitcher means in core column {c}: {n_bad}")

    r_decomp = pearson_r(
        pitchers[SEP_COL].to_numpy(dtype=float),
        (pitchers[PELVIS_COL] - pitchers[TORSO_COL]).to_numpy(dtype=float),
    )
    r_pt = pearson_r(
        pitchers[PELVIS_COL].to_numpy(dtype=float),
        pitchers[TORSO_COL].to_numpy(dtype=float),
    )
    meta_info = dict(
        n_pitches=len(per_pitch),
        n_pitchers=len(pitchers),
        d1_valid_pitches=int(np.isfinite(per_pitch[D1_COL]).sum()),
        d1_valid_pitchers=int(np.isfinite(pitchers[D1_COL]).sum()),
        r_decomp=r_decomp,
        r_pelvis_torso=r_pt,
        sds={c: float(pitchers[c].std(ddof=1)) for c in keep_cols},
    )
    return per_pitch, pitchers, meta_info


def run_tertiles(pitchers: pd.DataFrame) -> pd.DataFrame:
    """Step 5: Height tertiles -> speed slope on sep and on pelvis-given-torso (with CI)."""
    df = pitchers.copy()
    z_cols = [SPEED_COL, SEP_COL, PELVIS_COL, TORSO_COL]
    global_sds: dict[str, float] = {}
    for c in z_cols:
        sd = float(df[c].std(ddof=1))
        global_sds[c] = sd
        df[f"z_{c}"] = (df[c] - float(df[c].mean())) / sd

    h = df[HEIGHT_COL].to_numpy(dtype=float)
    q33, q67 = np.quantile(h, [1.0 / 3.0, 2.0 / 3.0])
    masks = [
        ("T1_short", df[HEIGHT_COL] <= q33),
        ("T2_mid", (df[HEIGHT_COL] > q33) & (df[HEIGHT_COL] <= q67)),
        ("T3_tall", df[HEIGHT_COL] > q67),
    ]
    total_assigned = sum(int(m.sum()) for _, m in masks)
    if total_assigned != len(df):
        raise RuntimeError(
            f"Height tertile partition count mismatch: {total_assigned} != {len(df)}"
        )

    rows = []
    for t_label, mask in masks:
        sub = df.loc[mask]
        n = len(sub)
        h_min_m = float(sub[HEIGHT_COL].min())
        h_max_m = float(sub[HEIGHT_COL].max())
        h_min_in = h_min_m / 0.0254
        h_max_in = h_max_m / 0.0254

        # 5a. speed ~ sep (global-z scale, bootstrap within tertile)
        sep_rows = fit_z_ols_boot(
            sub,
            model_id=f"tertile_{t_label}_sep",
            outcome=f"z_{SPEED_COL}",
            main_cols=[f"z_{SEP_COL}"],
            interactions=[],
            restandardize=False,
        )
        sep_entry = [r for r in sep_rows if r["term"] == f"z_{SEP_COL}"][0]
        raw_sep_slope = sep_entry["estimate"] * (global_sds[SPEED_COL] / global_sds[SEP_COL])
        r_sep = pearson_r(
            sub[SEP_COL].to_numpy(dtype=float), sub[SPEED_COL].to_numpy(dtype=float)
        )
        rows.append(
            dict(
                tertile=t_label,
                height_min_m=h_min_m,
                height_max_m=h_max_m,
                height_min_in=h_min_in,
                height_max_in=h_max_in,
                n_pitchers=n,
                model="speed_on_sep",
                term=SEP_COL,
                slope_z=sep_entry["estimate"],
                ci_lo=sep_entry["ci_lo"],
                ci_hi=sep_entry["ci_hi"],
                boot_se=sep_entry["boot_se"],
                loo_min=sep_entry["loo_min"],
                loo_max=sep_entry["loo_max"],
                slope_raw_mph_per_deg=raw_sep_slope,
                r_or_partial_r_tertile=r_sep,
                r2=sep_entry["r2"],
                convention=METRIC_CONVENTIONS[SEP_COL],
            )
        )

        # 5b. speed ~ pelvis + torso (global-z scale, bootstrap within tertile)
        pt_rows = fit_z_ols_boot(
            sub,
            model_id=f"tertile_{t_label}_pelvis_torso",
            outcome=f"z_{SPEED_COL}",
            main_cols=[f"z_{PELVIS_COL}", f"z_{TORSO_COL}"],
            interactions=[],
            restandardize=False,
        )
        for col, ctrl_col, m_label in (
            (PELVIS_COL, TORSO_COL, "speed_on_pelvis_given_torso"),
            (TORSO_COL, PELVIS_COL, "speed_on_torso_given_pelvis"),
        ):
            entry = [r for r in pt_rows if r["term"] == f"z_{col}"][0]
            raw_slope = entry["estimate"] * (global_sds[SPEED_COL] / global_sds[col])
            pr = partial_r(
                sub[col].to_numpy(dtype=float),
                sub[SPEED_COL].to_numpy(dtype=float),
                sub[ctrl_col].to_numpy(dtype=float),
            )
            rows.append(
                dict(
                    tertile=t_label,
                    height_min_m=h_min_m,
                    height_max_m=h_max_m,
                    height_min_in=h_min_in,
                    height_max_in=h_max_in,
                    n_pitchers=n,
                    model=m_label,
                    term=col,
                    slope_z=entry["estimate"],
                    ci_lo=entry["ci_lo"],
                    ci_hi=entry["ci_hi"],
                    boot_se=entry["boot_se"],
                    loo_min=entry["loo_min"],
                    loo_max=entry["loo_max"],
                    slope_raw_mph_per_deg=raw_slope,
                    r_or_partial_r_tertile=pr,
                    r2=entry["r2"],
                    convention=METRIC_CONVENTIONS[col],
                )
            )

    return pd.DataFrame(rows)


def run_split_half(pitchers: pd.DataFrame, key_step2_term: str) -> pd.DataFrame:
    """Split-half (sorted sessions, default_rng(45)) for Step 2 interactions (+ Step 1 ref)."""
    sessions = np.array(sorted(pitchers.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    halves = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]

    rows = []
    for half_name, sess_arr in halves:
        sub = pitchers.loc[sess_arr]

        s2_rows = fit_z_ols_boot(
            sub,
            model_id="step2_parts_x_height",
            outcome=SPEED_COL,
            main_cols=[PELVIS_COL, TORSO_COL, HEIGHT_COL],
            interactions=[
                (PELVIS_COL, HEIGHT_COL, "pelvis_x_height"),
                (TORSO_COL, HEIGHT_COL, "torso_x_height"),
            ],
        )
        for r in s2_rows:
            if r["term"] in ("pelvis_x_height", "torso_x_height", PELVIS_COL, TORSO_COL):
                r["half"] = half_name
                r["is_key_step2"] = bool(r["term"] == key_step2_term)
                rows.append(r)

        s1_rows = fit_z_ols_boot(
            sub,
            model_id="step1_sep_x_height",
            outcome=SPEED_COL,
            main_cols=[SEP_COL, HEIGHT_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
        for r in s1_rows:
            if r["term"] == "sep_x_height":
                r["half"] = half_name
                r["is_key_step2"] = False
                rows.append(r)

    cols_front = ["half", "model_id", "term", "is_key_step2"]
    df = pd.DataFrame(rows)
    other_cols = [c for c in df.columns if c not in cols_front]
    return df[cols_front + other_cols]


def lookup(df: pd.DataFrame, model_id: str, term: str) -> pd.Series:
    sub = df[(df["model_id"] == model_id) & (df["term"] == term)]
    if len(sub) != 1:
        raise RuntimeError(f"Expected 1 row for ({model_id}, {term}), got {len(sub)}")
    return sub.iloc[0]


def main() -> None:
    _, pitchers, info = load_and_validate()

    # ---------------- Steps 1-4 (z-scored pitcher-level OLS + bootstrap) ----------------
    model_rows: list[dict] = []
    model_rows.extend(
        fit_z_ols_boot(
            pitchers,
            model_id="step1_sep_x_height",
            outcome=SPEED_COL,
            main_cols=[SEP_COL, HEIGHT_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
    )
    model_rows.extend(
        fit_z_ols_boot(
            pitchers,
            model_id="step2_parts_x_height",
            outcome=SPEED_COL,
            main_cols=[PELVIS_COL, TORSO_COL, HEIGHT_COL],
            interactions=[
                (PELVIS_COL, HEIGHT_COL, "pelvis_x_height"),
                (TORSO_COL, HEIGHT_COL, "torso_x_height"),
            ],
        )
    )
    model_rows.extend(
        fit_z_ols_boot(
            pitchers,
            model_id="step3_sep_d1_x_height",
            outcome=SPEED_COL,
            main_cols=[SEP_COL, D1_COL, HEIGHT_COL],
            interactions=[
                (SEP_COL, HEIGHT_COL, "sep_x_height"),
                (D1_COL, HEIGHT_COL, "d1_x_height"),
            ],
        )
    )
    model_rows.extend(
        fit_z_ols_boot(
            pitchers,
            model_id="step4_cov_mass_torso",
            outcome=SPEED_COL,
            main_cols=[SEP_COL, HEIGHT_COL, MASS_COL, TORSO_VELO_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
    )
    model_rows.extend(
        fit_z_ols_boot(
            pitchers,
            model_id="step4b_cov_mass_torso_pelvis",
            outcome=SPEED_COL,
            main_cols=[SEP_COL, HEIGHT_COL, MASS_COL, TORSO_VELO_COL, PELVIS_VELO_COL],
            interactions=[(SEP_COL, HEIGHT_COL, "sep_x_height")],
        )
    )
    models_df = pd.DataFrame(model_rows)

    s2_ph = lookup(models_df, "step2_parts_x_height", "pelvis_x_height")
    s2_th = lookup(models_df, "step2_parts_x_height", "torso_x_height")
    key_step2_term = (
        "pelvis_x_height"
        if abs(float(s2_ph["estimate"])) >= abs(float(s2_th["estimate"]))
        else "torso_x_height"
    )

    # ---------------- Step 5 (Height tertiles) & Split-half ----------------
    tertiles_df = run_tertiles(pitchers)
    split_df = run_split_half(pitchers, key_step2_term)

    # ---------------- Write 3 CSVs ----------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models_df.to_csv(OUT_DIR / "models.csv", index=False, encoding="utf-8-sig")
    tertiles_df.to_csv(OUT_DIR / "tertiles.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half.csv", index=False, encoding="utf-8-sig")

    # ---------------- Compact stdout summary ----------------
    sds = info["sds"]
    print(
        f"Sanity: PASS | n={info['n_pitches']} pitches, {info['n_pitchers']} pitchers | "
        f"d1_valid={info['d1_valid_pitches']}/{info['n_pitches']}p ({info['d1_valid_pitchers']}/{info['n_pitchers']}ath) | "
        f"r(sep,P-T)={info['r_decomp']:.5f} r(P,T)={info['r_pelvis_torso']:+.3f} | "
        f"SD(spd/H_m/sep/P/T)={sds[SPEED_COL]:.2f}/{sds[HEIGHT_COL]:.3f}/"
        f"{sds[SEP_COL]:.2f}/{sds[PELVIS_COL]:.2f}/{sds[TORSO_COL]:.2f}"
    )

    s1_sep = lookup(models_df, "step1_sep_x_height", SEP_COL)
    s1_h = lookup(models_df, "step1_sep_x_height", HEIGHT_COL)
    s1_sh = lookup(models_df, "step1_sep_x_height", "sep_x_height")
    print(
        f"Step1 (sep+H+sep*H, n={int(s1_sh['n_pitchers'])}): "
        f"sep*H={fmt_ci(s1_sh['estimate'], s1_sh['ci_lo'], s1_sh['ci_hi'])} "
        f"LOO [{fmt_val(s1_sh['loo_min'])},{fmt_val(s1_sh['loo_max'])}] | "
        f"sep={fmt_val(s1_sep['estimate'])} H={fmt_val(s1_h['estimate'])} R2={s1_sh['r2']:.3f}"
    )

    s2_p = lookup(models_df, "step2_parts_x_height", PELVIS_COL)
    s2_t = lookup(models_df, "step2_parts_x_height", TORSO_COL)
    s2_h = lookup(models_df, "step2_parts_x_height", HEIGHT_COL)
    print(
        f"Step2 (P+T+H+P*H+T*H, n={int(s2_ph['n_pitchers'])}): "
        f"P={fmt_ci(s2_p['estimate'], s2_p['ci_lo'], s2_p['ci_hi'])} | "
        f"T={fmt_ci(s2_t['estimate'], s2_t['ci_lo'], s2_t['ci_hi'])} | "
        f"H={fmt_val(s2_h['estimate'])} R2={s2_ph['r2']:.3f}"
    )
    print(
        f"  Step2 inter: P*H={fmt_ci(s2_ph['estimate'], s2_ph['ci_lo'], s2_ph['ci_hi'])} "
        f"LOO [{fmt_val(s2_ph['loo_min'])},{fmt_val(s2_ph['loo_max'])}] VIF={s2_ph['vif']:.1f} | "
        f"T*H={fmt_ci(s2_th['estimate'], s2_th['ci_lo'], s2_th['ci_hi'])} "
        f"LOO [{fmt_val(s2_th['loo_min'])},{fmt_val(s2_th['loo_max'])}] VIF={s2_th['vif']:.1f} | "
        f"key={key_step2_term}"
    )

    s3_sep = lookup(models_df, "step3_sep_d1_x_height", SEP_COL)
    s3_d1 = lookup(models_df, "step3_sep_d1_x_height", D1_COL)
    s3_sh = lookup(models_df, "step3_sep_d1_x_height", "sep_x_height")
    s3_dh = lookup(models_df, "step3_sep_d1_x_height", "d1_x_height")
    print(
        f"Step3 (sep+d1+H+sep*H+d1*H, n={int(s3_sh['n_pitchers'])}): "
        f"sep*H={fmt_ci(s3_sh['estimate'], s3_sh['ci_lo'], s3_sh['ci_hi'])} | "
        f"d1*H={fmt_ci(s3_dh['estimate'], s3_dh['ci_lo'], s3_dh['ci_hi'])} | "
        f"sep={fmt_val(s3_sep['estimate'])} d1={fmt_val(s3_d1['estimate'])} R2={s3_sh['r2']:.3f}"
    )

    s4_sh = lookup(models_df, "step4_cov_mass_torso", "sep_x_height")
    s4_sep = lookup(models_df, "step4_cov_mass_torso", SEP_COL)
    s4_m = lookup(models_df, "step4_cov_mass_torso", MASS_COL)
    s4_tv = lookup(models_df, "step4_cov_mass_torso", TORSO_VELO_COL)
    print(
        f"Step4 (+mass+torso_v, n={int(s4_sh['n_pitchers'])}): "
        f"sep*H={fmt_ci(s4_sh['estimate'], s4_sh['ci_lo'], s4_sh['ci_hi'])} "
        f"LOO [{fmt_val(s4_sh['loo_min'])},{fmt_val(s4_sh['loo_max'])}] | "
        f"sep={fmt_val(s4_sep['estimate'])} mass={fmt_val(s4_m['estimate'])} "
        f"torso_v={fmt_val(s4_tv['estimate'])} R2={s4_sh['r2']:.3f}"
    )

    s4b_sh = lookup(models_df, "step4b_cov_mass_torso_pelvis", "sep_x_height")
    s4b_pv = lookup(models_df, "step4b_cov_mass_torso_pelvis", PELVIS_VELO_COL)
    print(
        f"Step4b (+mass+torso_v+pelvis_v, n={int(s4b_sh['n_pitchers'])}): "
        f"sep*H={fmt_ci(s4b_sh['estimate'], s4b_sh['ci_lo'], s4b_sh['ci_hi'])} "
        f"LOO [{fmt_val(s4b_sh['loo_min'])},{fmt_val(s4b_sh['loo_max'])}] | "
        f"pelvis_v={fmt_val(s4b_pv['estimate'])} R2={s4b_sh['r2']:.3f}"
    )

    print("Step5 Height tertiles (global-z slope [95% CI]; raw mph/deg; r or partial r):")
    for t_label in ("T1_short", "T2_mid", "T3_tall"):
        sub_t = tertiles_df[tertiles_df["tertile"] == t_label]
        r_s = sub_t[sub_t["model"] == "speed_on_sep"].iloc[0]
        r_pt = sub_t[sub_t["model"] == "speed_on_pelvis_given_torso"].iloc[0]
        r_tp = sub_t[sub_t["model"] == "speed_on_torso_given_pelvis"].iloc[0]
        print(
            f"  {t_label:8s} (n={int(r_s['n_pitchers']):2d}, "
            f"{r_s['height_min_in']:.1f}-{r_s['height_max_in']:.1f}in): "
            f"sep={fmt_ci(r_s['slope_z'], r_s['ci_lo'], r_s['ci_hi'])} "
            f"(raw={r_s['slope_raw_mph_per_deg']:+.3f}, r={r_s['r_or_partial_r_tertile']:+.2f}) | "
            f"P|T={fmt_ci(r_pt['slope_z'], r_pt['ci_lo'], r_pt['ci_hi'])} "
            f"(raw={r_pt['slope_raw_mph_per_deg']:+.3f}, pr={r_pt['r_or_partial_r_tertile']:+.2f}) | "
            f"T|P={fmt_val(r_tp['slope_z'])} (pr={r_tp['r_or_partial_r_tertile']:+.2f})"
        )

    n_h1 = int(split_df[split_df["half"] == "half_1"]["n_pitchers"].iloc[0])
    n_h2 = int(split_df[split_df["half"] == "half_2"]["n_pitchers"].iloc[0])
    print(f"SplitHalf (seed={SPLIT_SEED}, n={n_h1}/{n_h2}):")
    order_terms = [
        ("step2_parts_x_height", key_step2_term, "KEY"),
        (
            "step2_parts_x_height",
            "torso_x_height" if key_step2_term == "pelvis_x_height" else "pelvis_x_height",
            "ALT",
        ),
        ("step1_sep_x_height", "sep_x_height", "REF"),
    ]
    for m_id, term, tag in order_terms:
        h1 = split_df[
            (split_df["half"] == "half_1")
            & (split_df["model_id"] == m_id)
            & (split_df["term"] == term)
        ].iloc[0]
        h2 = split_df[
            (split_df["half"] == "half_2")
            & (split_df["model_id"] == m_id)
            & (split_df["term"] == term)
        ].iloc[0]
        print(
            f"  [{tag}] {term:16s}: "
            f"H1={fmt_ci(h1['estimate'], h1['ci_lo'], h1['ci_hi'])} | "
            f"H2={fmt_ci(h2['estimate'], h2['ci_lo'], h2['ci_hi'])}"
        )

    print(f"Outputs: {OUT_DIR} (3 CSVs: models.csv, tertiles.csv, split_half.csv)")


if __name__ == "__main__":
    main()
