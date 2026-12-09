"""Redo elbow-varus and pitch-speed MER analyses with MER split into lab layback and torso tilt.

Context (`結論/細節/最大外旋的幾何拆解.md`):
  POI `max_shoulder_external_rotation` (MER, humerus relative to thorax) combines:
    1. Lab-referenced forearm layback at MER (`layback_lab_deg`, independent of thorax pose).
    2. Thorax forward tilt at MER (`torso_forward_tilt_mer`, `torso_angle_x` at `MER_time`).

Input data:
  - Per-pitch MER geometry from `mer_geometry_outputs/per_pitch_mer_geometry.csv`
    (produced by `analyze_mer_geometry.py`).
  - POI `elbow_varus_moment` (and validation columns) from `data/poi/poi_metrics.csv`.
  - Pitcher anthropometrics (`session_height_m`, `session_mass_kg`) from `data/metadata.csv`.
  - Foot plant is strictly `fp_poi_time` (never `fp_10_time` / `fp_100_time`);
    `session` = prefix of `session_pitch` before '_'.

Analyses (pitcher / pitcher-cluster bootstrap N = 2000, seed = 0; split-half seed = 19):
  1. Elbow varus (`elbow_varus_moment`, Nm):
     - Between pitchers (pitcher means): `varus ~ speed + height + mass + layback_lab + torso_tilt_mer`
       (plus `varus ~ speed + height + mass + MER` baseline and partial-r companions).
     - Within pitcher (pitcher-centred, cluster bootstrap; height/mass drop out):
       `varus ~ speed + layback_lab + torso_tilt_mer` (plus `varus ~ speed + MER` baseline).
  2. Pitch speed (`pitch_speed_mph`, mph):
     - Between pitchers (pitcher means): `speed ~ layback_lab + torso_tilt_mer + height + mass`
       (plus unadjusted `speed ~ layback_lab + torso_tilt_mer` and MER-alone OLS & `r` comparisons).
     - Within pitcher (pitcher-centred, cluster bootstrap): `speed ~ layback_lab + torso_tilt_mer`
       compared against MER alone (`r` and OLS).
  3. Split-half for between-pitcher varus coefficients (sorted sessions shuffled with
     `np.random.default_rng(19)`): coefficient + 95% bootstrap CI per half
     (with MER-baseline and within-pitcher split-half logged as companions).

Outputs (3 CSVs) in:
  baseball_pitching/code/py/mer_split_redo_outputs/
    1. checks.csv
    2. regressions_and_comparisons.csv
    3. split_half_between_varus.csv
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_elbow_varus_efficiency import (
    BOOT_SEED,
    DATA_DIR,
    N_BOOT,
    SPEED_COL,
    VARUS_COL,
    require_cols,
    safe_boot_r_ci,
    safe_within_pitcher_r,
)
from analyze_mer_geometry import (
    LAB_LAYBACK_COL,
    METRIC_LABELS as GEOM_METRIC_LABELS,
    OUT_DIR as MER_GEOM_OUT_DIR,
    TORSO_TILT_COL,
)
from analyze_mer_varus_within import (
    HEIGHT_COL,
    LOCAL_LABELS as VARUS_LOCAL_LABELS,
    MASS_COL,
    MER_COL,
    between_pitcher_joint_ols_ci,
    safe_within_pitcher_partial_r,
    within_pitcher_joint_ols_ci,
)

OUT_DIR = HERE / "mer_split_redo_outputs"
GEOM_PER_PITCH_PATH = MER_GEOM_OUT_DIR / "per_pitch_mer_geometry.csv"
SPLIT_SEED = 19

METRIC_LABELS: dict[str, str] = {
    **VARUS_LOCAL_LABELS,
    **GEOM_METRIC_LABELS,
}

VARUS_COEF_UNITS: dict[str, str] = {
    LAB_LAYBACK_COL: "Nm per deg",
    TORSO_TILT_COL: "Nm per deg",
    MER_COL: "Nm per deg",
    SPEED_COL: "Nm per mph",
    HEIGHT_COL: "Nm per m",
    MASS_COL: "Nm per kg",
}

SPEED_COEF_UNITS: dict[str, str] = {
    LAB_LAYBACK_COL: "mph per deg",
    TORSO_TILT_COL: "mph per deg",
    MER_COL: "mph per deg",
    HEIGHT_COL: "mph per m",
    MASS_COL: "mph per kg",
}


def _append_ols_rows(
    rows: list[dict[str, object]],
    *,
    item: str,
    level: str,
    outcome: str,
    model: str,
    subset: str,
    fit: dict[str, object],
    terms: list[str],
    units_map: dict[str, str],
    n_pitches: int,
    extra: dict[str, object] | None = None,
) -> None:
    """Append tidy OLS coefficient rows from a between- or within-pitcher fit dict."""
    coefs: dict[str, dict[str, float]] = fit["coefs"]  # type: ignore[assignment]
    for term in terms:
        cinfo = coefs[term]
        row: dict[str, object] = dict(
            item=item,
            level=level,
            outcome=outcome,
            model=model,
            subset=subset,
            term=term,
            term_label=METRIC_LABELS.get(term, term),
            units=units_map.get(term, ""),
            stat_type="ols_coef",
            estimate=cinfo["beta"],
            ci_lo=cinfo["ci_lo"],
            ci_hi=cinfo["ci_hi"],
            analytic_se=cinfo["se"],
            analytic_p=cinfo["p_value"],
            r2=fit["r2"],
            adj_r2=fit.get("adj_r2", np.nan),
            n_pitches=n_pitches,
            n_pitchers=fit["n_pitchers"],
            n_pitchers_ge2=fit.get("n_pitchers_ge2", np.nan),
        )
        if extra:
            row.update(extra)
        rows.append(row)


def _append_r_row(
    rows: list[dict[str, object]],
    *,
    item: str,
    level: str,
    outcome: str,
    model: str,
    subset: str,
    term: str,
    stat_type: str,
    estimate: float,
    ci_lo: float,
    ci_hi: float,
    analytic_p: float,
    n_pitches: int,
    n_pitchers: int,
    n_pitchers_ge2: float | int = np.nan,
) -> None:
    """Append a tidy Pearson r or partial r comparison row."""
    rows.append(
        dict(
            item=item,
            level=level,
            outcome=outcome,
            model=model,
            subset=subset,
            term=term,
            term_label=METRIC_LABELS.get(term, term),
            units=stat_type,
            stat_type=stat_type,
            estimate=estimate,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            analytic_se=np.nan,
            analytic_p=analytic_p,
            r2=estimate * estimate if (stat_type == "pearson_r" and np.isfinite(estimate)) else np.nan,
            adj_r2=np.nan,
            n_pitches=n_pitches,
            n_pitchers=n_pitchers,
            n_pitchers_ge2=n_pitchers_ge2,
        )
    )


def _fmt_est(val: float, lo: float, hi: float, prec: int = 3) -> str:
    """Format estimate and 95% CI compactly."""
    if not np.isfinite(val):
        return "nan"
    f = f"{{:+.{prec}f}}"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{f.format(val)} [{f.format(lo)}, {f.format(hi)}]"
    return f"{f.format(val)} [nan, nan]"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    def add_check(name: str, value: object, ok: bool) -> None:
        checks.append(dict(check=name, value=str(value), status="PASS" if ok else "FAIL"))

    add_check(
        "bootstrap_and_split_config",
        f"N_BOOT={N_BOOT}, BOOT_SEED={BOOT_SEED}, SPLIT_SEED={SPLIT_SEED}",
        (N_BOOT == 2000) and (BOOT_SEED == 0) and (SPLIT_SEED == 19),
    )

    # ---------------- 1. Load & validate MER geometry, POI, and metadata ----------------
    if not GEOM_PER_PITCH_PATH.exists():
        add_check("geom_per_pitch_exists", str(GEOM_PER_PITCH_PATH), False)
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(
            f"STOP: missing prerequisite file {GEOM_PER_PITCH_PATH}. "
            "Run analyze_mer_geometry.py first."
        )

    geom_cols = [
        "session_pitch",
        "session",
        "p_throws",
        "fp_poi_time",
        "MER_time",
        "BR_time",
        SPEED_COL,
        MER_COL,
        LAB_LAYBACK_COL,
        TORSO_TILT_COL,
    ]
    geom = pd.read_csv(GEOM_PER_PITCH_PATH, usecols=lambda c: c in geom_cols)
    require_cols(geom, geom_cols, str(GEOM_PER_PITCH_PATH.name))
    geom["session_pitch"] = geom["session_pitch"].astype(str)
    geom["session"] = geom["session"].astype(str)

    geom_dup = int(geom["session_pitch"].duplicated().sum())
    add_check("geom_session_pitch_unique", geom_dup == 0, geom_dup == 0)
    geom_sess_ok = bool((geom["session"] == geom["session_pitch"].str.split("_").str[0]).all())
    add_check("geom_session_matches_prefix", geom_sess_ok, geom_sess_ok)

    poi_cols = [
        "session_pitch",
        "session",
        "p_throws",
        SPEED_COL,
        VARUS_COL,
        MER_COL,
        "fp_poi_time",
        "fp_poi_range_ms",
        "fp_poi_n",
    ]
    poi = pd.read_csv(DATA_DIR / "poi" / "poi_metrics.csv", usecols=lambda c: c in poi_cols)
    require_cols(poi, poi_cols, "poi_metrics.csv")
    poi["session_pitch"] = poi["session_pitch"].astype(str)
    poi["session"] = poi["session"].astype(str)

    poi_dup = int(poi["session_pitch"].duplicated().sum())
    add_check("poi_session_pitch_unique", poi_dup == 0, poi_dup == 0)
    poi_sess_ok = bool((poi["session"] == poi["session_pitch"].str.split("_").str[0]).all())
    add_check("poi_session_matches_prefix", poi_sess_ok, poi_sess_ok)

    fp_range_ok = bool((poi["fp_poi_range_ms"].dropna() == 0.0).all())
    add_check("fp_poi_range_ms_zero", fp_range_ok, fp_range_ok)

    same_pitch_set = set(geom["session_pitch"]) == set(poi["session_pitch"])
    add_check(
        "geom_matches_poi_pitch_set",
        f"geom={len(geom)}, poi={len(poi)}, equal={same_pitch_set}",
        same_pitch_set and len(geom) == len(poi),
    )

    poi_ren = poi.rename(
        columns={
            "session": "poi_session",
            "p_throws": "poi_p_throws",
            SPEED_COL: "poi_speed",
            MER_COL: "poi_mer",
            "fp_poi_time": "poi_fp_poi_time",
        }
    )
    df = geom.merge(poi_ren, on="session_pitch", how="inner", validate="one_to_one")

    geom_poi_align = bool(
        (df["session"] == df["poi_session"]).all()
        and (df["p_throws"] == df["poi_p_throws"]).all()
        and np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["poi_speed"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
        and np.allclose(
            df[MER_COL].to_numpy(dtype=float),
            df["poi_mer"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
        and np.allclose(
            df["fp_poi_time"].to_numpy(dtype=float),
            df["poi_fp_poi_time"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
    )
    add_check("geom_poi_columns_exact_match", geom_poi_align, geom_poi_align)
    df = df.drop(columns=["poi_session", "poi_p_throws", "poi_speed", "poi_mer", "poi_fp_poi_time"])

    meta_cols = ["session_pitch", "session", HEIGHT_COL, MASS_COL, SPEED_COL]
    meta = pd.read_csv(DATA_DIR / "metadata.csv", usecols=lambda c: c in meta_cols)
    require_cols(meta, meta_cols, "metadata.csv")
    meta["session_pitch"] = meta["session_pitch"].astype(str)
    meta["session"] = meta["session"].astype(str)
    meta_dup = int(meta["session_pitch"].duplicated().sum())
    add_check("meta_session_pitch_unique", meta_dup == 0, meta_dup == 0)
    meta = meta.rename(columns={"session": "meta_session", SPEED_COL: "meta_speed"})

    df = df.merge(meta, on="session_pitch", how="left", validate="one_to_one")
    meta_align = bool(
        (df["session"] == df["meta_session"]).all()
        and np.allclose(
            df[SPEED_COL].to_numpy(dtype=float),
            df["meta_speed"].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
    )
    add_check("meta_session_and_speed_match", meta_align, meta_align)
    df = df.drop(columns=["meta_session", "meta_speed"])

    hm_ok = bool(
        df[HEIGHT_COL].notna().all()
        and df[MASS_COL].notna().all()
        and (df[HEIGHT_COL] > 0).all()
        and (df[MASS_COL] > 0).all()
    )
    add_check("meta_height_mass_complete_positive", hm_ok, hm_ok)

    h_const = bool((df.groupby("session")[HEIGHT_COL].nunique(dropna=True) <= 1).all())
    m_const = bool((df.groupby("session")[MASS_COL].nunique(dropna=True) <= 1).all())
    add_check("height_mass_constant_within_session", h_const and m_const, h_const and m_const)

    hand_unique = bool((df.groupby("session")["p_throws"].nunique(dropna=True) == 1).all())
    add_check("p_throws_unique_per_session", hand_unique, hand_unique)

    core_cols = [
        VARUS_COL,
        SPEED_COL,
        MER_COL,
        LAB_LAYBACK_COL,
        TORSO_TILT_COL,
        HEIGHT_COL,
        MASS_COL,
    ]
    n_missing_core = {c: int(df[c].isna().sum()) for c in core_cols}
    add_check(
        "core_columns_non_null",
        ", ".join(f"{k}:{v}" for k, v in n_missing_core.items()),
        all(v == 0 for v in n_missing_core.values()),
    )

    # Handedness sign consistency checks
    varus_r = float(df.loc[df["p_throws"] == "R", VARUS_COL].median())
    varus_l = float(df.loc[df["p_throws"] == "L", VARUS_COL].median())
    varus_sign_ok = bool(np.isfinite(varus_r) and np.isfinite(varus_l) and varus_r > 0 and varus_l > 0)
    add_check("varus_sign_positive_R_L", f"R={varus_r:.2f}, L={varus_l:.2f} Nm", varus_sign_ok)

    mer_r = float(df.loc[df["p_throws"] == "R", MER_COL].median())
    mer_l = float(df.loc[df["p_throws"] == "L", MER_COL].median())
    mer_sign_ok = bool(np.isfinite(mer_r) and np.isfinite(mer_l) and mer_r > 0 and mer_l > 0)
    add_check("mer_sign_positive_R_L", f"R={mer_r:.2f}, L={mer_l:.2f} deg", mer_sign_ok)

    lay_r = float(df.loc[df["p_throws"] == "R", LAB_LAYBACK_COL].median())
    lay_l = float(df.loc[df["p_throws"] == "L", LAB_LAYBACK_COL].median())
    lay_sign_ok = bool(np.isfinite(lay_r) and np.isfinite(lay_l) and lay_r > 0 and lay_l > 0)
    add_check("layback_lab_positive_R_L", f"R={lay_r:.2f}, L={lay_l:.2f} deg", lay_sign_ok)

    if not (same_pitch_set and geom_poi_align and meta_align and varus_sign_ok and mer_sign_ok and lay_sign_ok):
        pd.DataFrame(checks).to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: data alignment or handedness sign validation failed; see checks.csv.")

    # Pitcher-mean table (sorted deterministically by session)
    ath = df.groupby("session", sort=True)[core_cols].mean()
    ath["p_throws"] = df.groupby("session", sort=True)["p_throws"].first()
    ath["n_pitches"] = df.groupby("session", sort=True).size().astype(int)

    n_pitchers = int(len(ath))
    n_r = int((ath["p_throws"] == "R").sum())
    n_l = int((ath["p_throws"] == "L").sum())
    add_check(
        "sample_counts",
        f"pitches={len(df)}, pitchers={n_pitchers} ({n_r}R/{n_l}L)",
        len(df) > 0 and n_pitchers > 0,
    )

    # ---------------- 2. Items 1 & 2: Varus & Speed Regressions and Comparisons ----------------
    reg_rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("all", ath, df),
        ("R", ath[ath["p_throws"] == "R"], df[df["p_throws"] == "R"]),
        ("L", ath[ath["p_throws"] == "L"], df[df["p_throws"] == "L"]),
    ]

    varus_btw_split_x = [SPEED_COL, HEIGHT_COL, MASS_COL, LAB_LAYBACK_COL, TORSO_TILT_COL]
    varus_btw_mer_x = [SPEED_COL, HEIGHT_COL, MASS_COL, MER_COL]
    varus_wth_split_x = [SPEED_COL, LAB_LAYBACK_COL, TORSO_TILT_COL]
    varus_wth_mer_x = [SPEED_COL, MER_COL]

    speed_btw_split_adj_x = [LAB_LAYBACK_COL, TORSO_TILT_COL, HEIGHT_COL, MASS_COL]
    speed_btw_split_raw_x = [LAB_LAYBACK_COL, TORSO_TILT_COL]
    speed_btw_mer_adj_x = [MER_COL, HEIGHT_COL, MASS_COL]
    speed_btw_mer_raw_x = [MER_COL]
    speed_wth_split_x = [LAB_LAYBACK_COL, TORSO_TILT_COL]
    speed_wth_mer_x = [MER_COL]

    for subset_name, sub_ath, sub_df in subsets:
        # ---- Item 1: Elbow varus (Nm) ----
        v_btw_split = between_pitcher_joint_ols_ci(sub_ath, VARUS_COL, varus_btw_split_x)
        _append_ols_rows(
            reg_rows,
            item="item1_varus_between_split",
            level="between_pitchers",
            outcome=VARUS_COL,
            model="varus ~ speed + height + mass + layback_lab + torso_tilt_mer",
            subset=subset_name,
            fit=v_btw_split,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL, SPEED_COL, HEIGHT_COL, MASS_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[VARUS_COL] + varus_btw_split_x).shape[0]),
        )

        v_btw_mer = between_pitcher_joint_ols_ci(sub_ath, VARUS_COL, varus_btw_mer_x)
        _append_ols_rows(
            reg_rows,
            item="item1_varus_between_mer_baseline",
            level="between_pitchers",
            outcome=VARUS_COL,
            model="varus ~ speed + height + mass + MER",
            subset=subset_name,
            fit=v_btw_mer,
            terms=[MER_COL, SPEED_COL, HEIGHT_COL, MASS_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[VARUS_COL] + varus_btw_mer_x).shape[0]),
        )

        # Partial-r companions for Item 1 between
        sa_v = sub_ath.dropna(subset=core_cols)
        n_p_v = int(sub_df.dropna(subset=core_cols).shape[0])
        if len(sa_v) >= 8:
            y_v = sa_v[VARUS_COL].to_numpy(dtype=float)
            pr_lay_v = safe_boot_r_ci(
                sa_v[LAB_LAYBACK_COL].to_numpy(dtype=float),
                y_v,
                sa_v[[SPEED_COL, HEIGHT_COL, MASS_COL, TORSO_TILT_COL]].to_numpy(dtype=float),
            )
            pr_tilt_v = safe_boot_r_ci(
                sa_v[TORSO_TILT_COL].to_numpy(dtype=float),
                y_v,
                sa_v[[SPEED_COL, HEIGHT_COL, MASS_COL, LAB_LAYBACK_COL]].to_numpy(dtype=float),
            )
            pr_mer_v = safe_boot_r_ci(
                sa_v[MER_COL].to_numpy(dtype=float),
                y_v,
                sa_v[[SPEED_COL, HEIGHT_COL, MASS_COL]].to_numpy(dtype=float),
            )
        else:
            pr_lay_v = pr_tilt_v = pr_mer_v = (np.nan, np.nan, np.nan, np.nan)

        for mname, tcol, vals in (
            ("r(layback_lab, varus | speed, height, mass, torso_tilt_mer)", LAB_LAYBACK_COL, pr_lay_v),
            ("r(torso_tilt_mer, varus | speed, height, mass, layback_lab)", TORSO_TILT_COL, pr_tilt_v),
            ("r(MER, varus | speed, height, mass)", MER_COL, pr_mer_v),
        ):
            _append_r_row(
                reg_rows,
                item="item1_varus_between_partial_r",
                level="between_pitchers",
                outcome=VARUS_COL,
                model=mname,
                subset=subset_name,
                term=tcol,
                stat_type="partial_r",
                estimate=vals[0],
                ci_lo=vals[1],
                ci_hi=vals[2],
                analytic_p=vals[3],
                n_pitches=n_p_v,
                n_pitchers=len(sa_v),
            )

        # Item 1 within-pitcher (height/mass drop out)
        v_wth_split = within_pitcher_joint_ols_ci(sub_df, VARUS_COL, varus_wth_split_x)
        _append_ols_rows(
            reg_rows,
            item="item1_varus_within_split",
            level="within_pitcher",
            outcome=VARUS_COL,
            model="varus ~ speed + layback_lab + torso_tilt_mer (pitcher-centred)",
            subset=subset_name,
            fit=v_wth_split,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL, SPEED_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(v_wth_split["n_pitches"]),
        )

        v_wth_mer = within_pitcher_joint_ols_ci(sub_df, VARUS_COL, varus_wth_mer_x)
        _append_ols_rows(
            reg_rows,
            item="item1_varus_within_mer_baseline",
            level="within_pitcher",
            outcome=VARUS_COL,
            model="varus ~ speed + MER (pitcher-centred)",
            subset=subset_name,
            fit=v_wth_mer,
            terms=[MER_COL, SPEED_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(v_wth_mer["n_pitches"]),
        )

        # ---- Item 2: Pitch speed (mph) ----
        s_btw_split_adj = between_pitcher_joint_ols_ci(sub_ath, SPEED_COL, speed_btw_split_adj_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_between_split_adj",
            level="between_pitchers",
            outcome=SPEED_COL,
            model="speed ~ layback_lab + torso_tilt_mer + height + mass",
            subset=subset_name,
            fit=s_btw_split_adj,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL, HEIGHT_COL, MASS_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[SPEED_COL] + speed_btw_split_adj_x).shape[0]),
        )

        s_btw_split_raw = between_pitcher_joint_ols_ci(sub_ath, SPEED_COL, speed_btw_split_raw_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_between_split_unadj",
            level="between_pitchers",
            outcome=SPEED_COL,
            model="speed ~ layback_lab + torso_tilt_mer",
            subset=subset_name,
            fit=s_btw_split_raw,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[SPEED_COL] + speed_btw_split_raw_x).shape[0]),
        )

        s_btw_mer_adj = between_pitcher_joint_ols_ci(sub_ath, SPEED_COL, speed_btw_mer_adj_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_between_mer_adj",
            level="between_pitchers",
            outcome=SPEED_COL,
            model="speed ~ MER + height + mass",
            subset=subset_name,
            fit=s_btw_mer_adj,
            terms=[MER_COL, HEIGHT_COL, MASS_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[SPEED_COL] + speed_btw_mer_adj_x).shape[0]),
        )

        s_btw_mer_raw = between_pitcher_joint_ols_ci(sub_ath, SPEED_COL, speed_btw_mer_raw_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_between_mer_alone",
            level="between_pitchers",
            outcome=SPEED_COL,
            model="speed ~ MER",
            subset=subset_name,
            fit=s_btw_mer_raw,
            terms=[MER_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[SPEED_COL, MER_COL]).shape[0]),
        )

        # Between-pitcher r & partial r comparisons vs MER alone
        sa_s = sub_ath.dropna(subset=[SPEED_COL, MER_COL, LAB_LAYBACK_COL, TORSO_TILT_COL, HEIGHT_COL, MASS_COL])
        n_p_s = int(
            sub_df.dropna(
                subset=[SPEED_COL, MER_COL, LAB_LAYBACK_COL, TORSO_TILT_COL, HEIGHT_COL, MASS_COL]
            ).shape[0]
        )
        if len(sa_s) >= 7:
            y_s = sa_s[SPEED_COL].to_numpy(dtype=float)
            r_mer_s = safe_boot_r_ci(sa_s[MER_COL].to_numpy(dtype=float), y_s)
            r_lay_s = safe_boot_r_ci(sa_s[LAB_LAYBACK_COL].to_numpy(dtype=float), y_s)
            r_tilt_s = safe_boot_r_ci(sa_s[TORSO_TILT_COL].to_numpy(dtype=float), y_s)
            pr_mer_hm = safe_boot_r_ci(
                sa_s[MER_COL].to_numpy(dtype=float),
                y_s,
                sa_s[[HEIGHT_COL, MASS_COL]].to_numpy(dtype=float),
            )
            pr_lay_hmt = safe_boot_r_ci(
                sa_s[LAB_LAYBACK_COL].to_numpy(dtype=float),
                y_s,
                sa_s[[HEIGHT_COL, MASS_COL, TORSO_TILT_COL]].to_numpy(dtype=float),
            )
            pr_tilt_hml = safe_boot_r_ci(
                sa_s[TORSO_TILT_COL].to_numpy(dtype=float),
                y_s,
                sa_s[[HEIGHT_COL, MASS_COL, LAB_LAYBACK_COL]].to_numpy(dtype=float),
            )
        else:
            r_mer_s = r_lay_s = r_tilt_s = (np.nan, np.nan, np.nan, np.nan)
            pr_mer_hm = pr_lay_hmt = pr_tilt_hml = (np.nan, np.nan, np.nan, np.nan)

        for mname, tcol, stype, vals in (
            ("r(MER, speed) between", MER_COL, "pearson_r", r_mer_s),
            ("r(layback_lab, speed) between", LAB_LAYBACK_COL, "pearson_r", r_lay_s),
            ("r(torso_tilt_mer, speed) between", TORSO_TILT_COL, "pearson_r", r_tilt_s),
            ("r(MER, speed | height, mass) between", MER_COL, "partial_r", pr_mer_hm),
            ("r(layback_lab, speed | height, mass, torso_tilt_mer) between", LAB_LAYBACK_COL, "partial_r", pr_lay_hmt),
            ("r(torso_tilt_mer, speed | height, mass, layback_lab) between", TORSO_TILT_COL, "partial_r", pr_tilt_hml),
        ):
            _append_r_row(
                reg_rows,
                item="item2_speed_between_r_comparison",
                level="between_pitchers",
                outcome=SPEED_COL,
                model=mname,
                subset=subset_name,
                term=tcol,
                stat_type=stype,
                estimate=vals[0],
                ci_lo=vals[1],
                ci_hi=vals[2],
                analytic_p=vals[3],
                n_pitches=n_p_s,
                n_pitchers=len(sa_s),
            )

        # Within-pitcher speed regressions & MER-alone r comparison
        s_wth_split = within_pitcher_joint_ols_ci(sub_df, SPEED_COL, speed_wth_split_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_within_split",
            level="within_pitcher",
            outcome=SPEED_COL,
            model="speed ~ layback_lab + torso_tilt_mer (pitcher-centred)",
            subset=subset_name,
            fit=s_wth_split,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(s_wth_split["n_pitches"]),
        )

        s_wth_mer = within_pitcher_joint_ols_ci(sub_df, SPEED_COL, speed_wth_mer_x)
        _append_ols_rows(
            reg_rows,
            item="item2_speed_within_mer_alone",
            level="within_pitcher",
            outcome=SPEED_COL,
            model="speed ~ MER (pitcher-centred)",
            subset=subset_name,
            fit=s_wth_mer,
            terms=[MER_COL],
            units_map=SPEED_COEF_UNITS,
            n_pitches=int(s_wth_mer["n_pitches"]),
        )

        n_pitchers_sub = int(sub_df["session"].nunique())
        for mname, tcol in (
            ("r(MER, speed) within", MER_COL),
            ("r(layback_lab, speed) within", LAB_LAYBACK_COL),
            ("r(torso_tilt_mer, speed) within", TORSO_TILT_COL),
        ):
            rw, rw_lo, rw_hi, n_ge2_w, _ = safe_within_pitcher_r(sub_df, tcol, SPEED_COL)
            _append_r_row(
                reg_rows,
                item="item2_speed_within_r_comparison",
                level="within_pitcher",
                outcome=SPEED_COL,
                model=mname,
                subset=subset_name,
                term=tcol,
                stat_type="pearson_r",
                estimate=rw,
                ci_lo=rw_lo,
                ci_hi=rw_hi,
                analytic_p=np.nan,
                n_pitches=int(sub_df.dropna(subset=[tcol, SPEED_COL]).shape[0]),
                n_pitchers=n_pitchers_sub,
                n_pitchers_ge2=n_ge2_w,
            )

        for mname, tcol, ctrl in (
            ("r(layback_lab, speed | torso_tilt_mer) within", LAB_LAYBACK_COL, TORSO_TILT_COL),
            ("r(torso_tilt_mer, speed | layback_lab) within", TORSO_TILT_COL, LAB_LAYBACK_COL),
        ):
            prw, prw_lo, prw_hi, n_ge2_pw = safe_within_pitcher_partial_r(sub_df, tcol, SPEED_COL, ctrl)
            _append_r_row(
                reg_rows,
                item="item2_speed_within_r_comparison",
                level="within_pitcher",
                outcome=SPEED_COL,
                model=mname,
                subset=subset_name,
                term=tcol,
                stat_type="partial_r",
                estimate=prw,
                ci_lo=prw_lo,
                ci_hi=prw_hi,
                analytic_p=np.nan,
                n_pitches=int(sub_df.dropna(subset=[tcol, SPEED_COL, ctrl]).shape[0]),
                n_pitchers=n_pitchers_sub,
                n_pitchers_ge2=n_ge2_pw,
            )

        if subset_name == "all":
            orth_checks = [
                ("item1_varus_btw_split_orth", v_btw_split["max_orth_err"]),
                ("item1_varus_wth_split_orth", v_wth_split["max_orth_err"]),
                ("item2_speed_btw_split_adj_orth", s_btw_split_adj["max_orth_err"]),
                ("item2_speed_wth_split_orth", s_wth_split["max_orth_err"]),
            ]
            for cname, err in orth_checks:
                err_f = float(err)
                add_check(cname, f"max|X'e|={err_f:.2e}", np.isfinite(err_f) and err_f < 1e-7)

    reg_df = pd.DataFrame(reg_rows)

    # ---------------- 3. Item 3: Split-half (seed=19) for between varus coefficients ----------------
    sessions = np.array(sorted(ath.index.astype(str)))
    rng_split = np.random.default_rng(SPLIT_SEED)
    rng_split.shuffle(sessions)
    half_n = len(sessions) // 2
    split_groups: list[tuple[str, np.ndarray]] = [
        ("half_1", sessions[:half_n]),
        ("half_2", sessions[half_n:]),
    ]
    add_check(
        "split_half_sizes_seed19",
        f"H1={len(split_groups[0][1])}, H2={len(split_groups[1][1])}",
        len(split_groups[0][1]) > 0 and len(split_groups[1][1]) > 0,
    )

    split_rows: list[dict[str, object]] = []
    for half_name, sess_arr in split_groups:
        sub_ath = ath.loc[sess_arr]
        sub_df = df[df["session"].isin(sess_arr)]
        extra_meta = dict(split_seed=SPLIT_SEED, half=half_name)

        # Primary: between-pitcher varus split model
        sh_btw_split = between_pitcher_joint_ols_ci(sub_ath, VARUS_COL, varus_btw_split_x)
        _append_ols_rows(
            split_rows,
            item="item3_split_half_between_varus_split",
            level="between_pitchers",
            outcome=VARUS_COL,
            model="varus ~ speed + height + mass + layback_lab + torso_tilt_mer",
            subset=half_name,
            fit=sh_btw_split,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL, SPEED_COL, HEIGHT_COL, MASS_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[VARUS_COL] + varus_btw_split_x).shape[0]),
            extra=extra_meta,
        )

        # Companion: between-pitcher MER baseline
        sh_btw_mer = between_pitcher_joint_ols_ci(sub_ath, VARUS_COL, varus_btw_mer_x)
        _append_ols_rows(
            split_rows,
            item="item3_split_half_between_varus_mer_baseline",
            level="between_pitchers",
            outcome=VARUS_COL,
            model="varus ~ speed + height + mass + MER",
            subset=half_name,
            fit=sh_btw_mer,
            terms=[MER_COL, SPEED_COL, HEIGHT_COL, MASS_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(sub_df.dropna(subset=[VARUS_COL] + varus_btw_mer_x).shape[0]),
            extra=extra_meta,
        )

        # Companion: within-pitcher varus split model
        sh_wth_split = within_pitcher_joint_ols_ci(sub_df, VARUS_COL, varus_wth_split_x)
        _append_ols_rows(
            split_rows,
            item="item3_split_half_within_varus_split_companion",
            level="within_pitcher",
            outcome=VARUS_COL,
            model="varus ~ speed + layback_lab + torso_tilt_mer (pitcher-centred)",
            subset=half_name,
            fit=sh_wth_split,
            terms=[LAB_LAYBACK_COL, TORSO_TILT_COL, SPEED_COL],
            units_map=VARUS_COEF_UNITS,
            n_pitches=int(sh_wth_split["n_pitches"]),
            extra=extra_meta,
        )

    split_df = pd.DataFrame(split_rows)

    # ---------------- 4. Save 3 CSVs ----------------
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "checks.csv", index=False, encoding="utf-8-sig")
    reg_df.to_csv(OUT_DIR / "regressions_and_comparisons.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(OUT_DIR / "split_half_between_varus.csv", index=False, encoding="utf-8-sig")

    # ---------------- 5. Compact stdout table only ----------------
    n_pass = int((checks_df["status"] == "PASS").sum())
    n_fail = int((checks_df["status"] == "FAIL").sum())
    failed = checks_df.loc[checks_df["status"] == "FAIL", "check"].tolist()
    print(
        f"Checks: {n_pass} PASS / {n_fail} FAIL (failed={failed}) | "
        f"n={len(df)} pitches, {n_pitchers} pitchers ({n_r}R/{n_l}L) | "
        f"boot={N_BOOT} seed={BOOT_SEED} | split_seed={SPLIT_SEED}"
    )

    def _pick(frame: pd.DataFrame, **conds: object) -> pd.Series:
        m = pd.Series(True, index=frame.index)
        for k, v in conds.items():
            m &= frame[k] == v
        return frame.loc[m].iloc[0]

    def _row_line(tag: str, r: pd.Series, prec: int = 3) -> str:
        r2_s = f"{r['r2']:.3f}" if np.isfinite(r["r2"]) else "  -  "
        n_s = (
            f"{int(r['n_pitches'])}/{int(r['n_pitchers'])}p"
            if r["level"] == "within_pitcher"
            else f"{int(r['n_pitchers'])}p"
        )
        return (
            f"{tag:<40s} | {n_s:<9s} | "
            f"{_fmt_est(float(r['estimate']), float(r['ci_lo']), float(r['ci_hi']), prec):<28s} | "
            f"{str(r['units']):<11s} | R2={r2_s}"
        )

    print("-" * 106)
    print(f"{'Analysis / Model / Term':<40s} | {'N':<9s} | {'Est [95% CI]':<28s} | {'Units':<11s} | Fit")
    print("-" * 106)

    # Item 1: Elbow varus (Nm)
    for tag, item, model, term in [
        ("1a BTW varus~spd+h+m+lay+tilt: layback", "item1_varus_between_split", "varus ~ speed + height + mass + layback_lab + torso_tilt_mer", LAB_LAYBACK_COL),
        ("1a BTW varus~spd+h+m+lay+tilt: tilt", "item1_varus_between_split", "varus ~ speed + height + mass + layback_lab + torso_tilt_mer", TORSO_TILT_COL),
        ("1a BTW varus~spd+h+m+lay+tilt: speed", "item1_varus_between_split", "varus ~ speed + height + mass + layback_lab + torso_tilt_mer", SPEED_COL),
        ("1a BTW baseline varus~spd+h+m+MER: MER", "item1_varus_between_mer_baseline", "varus ~ speed + height + mass + MER", MER_COL),
        ("1b WTH varus~spd+lay+tilt: layback", "item1_varus_within_split", "varus ~ speed + layback_lab + torso_tilt_mer (pitcher-centred)", LAB_LAYBACK_COL),
        ("1b WTH varus~spd+lay+tilt: tilt", "item1_varus_within_split", "varus ~ speed + layback_lab + torso_tilt_mer (pitcher-centred)", TORSO_TILT_COL),
        ("1b WTH varus~spd+lay+tilt: speed", "item1_varus_within_split", "varus ~ speed + layback_lab + torso_tilt_mer (pitcher-centred)", SPEED_COL),
        ("1b WTH baseline varus~spd+MER: MER", "item1_varus_within_mer_baseline", "varus ~ speed + MER (pitcher-centred)", MER_COL),
    ]:
        print(_row_line(tag, _pick(reg_df, item=item, model=model, subset="all", term=term), prec=3))

    print("-" * 106)
    # Item 2: Pitch speed (mph)
    for tag, item, model, term in [
        ("2a BTW spd~lay+tilt+h+m: layback", "item2_speed_between_split_adj", "speed ~ layback_lab + torso_tilt_mer + height + mass", LAB_LAYBACK_COL),
        ("2a BTW spd~lay+tilt+h+m: tilt", "item2_speed_between_split_adj", "speed ~ layback_lab + torso_tilt_mer + height + mass", TORSO_TILT_COL),
        ("2a BTW spd~lay+tilt (unadj): layback", "item2_speed_between_split_unadj", "speed ~ layback_lab + torso_tilt_mer", LAB_LAYBACK_COL),
        ("2a BTW spd~lay+tilt (unadj): tilt", "item2_speed_between_split_unadj", "speed ~ layback_lab + torso_tilt_mer", TORSO_TILT_COL),
        ("2a BTW cmp r(MER, speed)", "item2_speed_between_r_comparison", "r(MER, speed) between", MER_COL),
        ("2a BTW cmp r(layback_lab, speed)", "item2_speed_between_r_comparison", "r(layback_lab, speed) between", LAB_LAYBACK_COL),
        ("2a BTW cmp r(torso_tilt_mer, speed)", "item2_speed_between_r_comparison", "r(torso_tilt_mer, speed) between", TORSO_TILT_COL),
        ("2a BTW cmp r(MER, speed | h, m)", "item2_speed_between_r_comparison", "r(MER, speed | height, mass) between", MER_COL),
        ("2b WTH spd~lay+tilt: layback", "item2_speed_within_split", "speed ~ layback_lab + torso_tilt_mer (pitcher-centred)", LAB_LAYBACK_COL),
        ("2b WTH spd~lay+tilt: tilt", "item2_speed_within_split", "speed ~ layback_lab + torso_tilt_mer (pitcher-centred)", TORSO_TILT_COL),
        ("2b WTH cmp r(MER, speed)", "item2_speed_within_r_comparison", "r(MER, speed) within", MER_COL),
        ("2b WTH cmp r(layback_lab, speed)", "item2_speed_within_r_comparison", "r(layback_lab, speed) within", LAB_LAYBACK_COL),
        ("2b WTH cmp r(torso_tilt_mer, speed)", "item2_speed_within_r_comparison", "r(torso_tilt_mer, speed) within", TORSO_TILT_COL),
    ]:
        print(_row_line(tag, _pick(reg_df, item=item, model=model, subset="all", term=term), prec=3))

    print("-" * 106)
    # Item 3: Split-half (seed=19) for between varus coefficients
    for half_name in ("half_1", "half_2"):
        h_lbl = "H1" if half_name == "half_1" else "H2"
        for term, tshort in ((LAB_LAYBACK_COL, "layback"), (TORSO_TILT_COL, "tilt")):
            r_sh = _pick(
                split_df,
                item="item3_split_half_between_varus_split",
                half=half_name,
                term=term,
            )
            print(_row_line(f"3  Split19 {h_lbl} BTW varus: {tshort}", r_sh, prec=3))

    print("-" * 106)
    print(f"Outputs (3 CSVs): {OUT_DIR}")


if __name__ == "__main__":
    main()
