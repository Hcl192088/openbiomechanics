"""Check whether full_sig torso_velo_x is a valid trunk flexion-rate measure and check its sign.

References:
- CMO.v3s L465-484: TORSO_ANGULAR_VELOCITY is resolved in the thorax LOCAL frame (RTA).
- analyze_pitching_batch_aa.py L48-49, L62-66: exact pre-cut flexion window is
  cut = (fp + mer) // 2, lo = (fp + cut) // 2, sl = slice(lo, cut).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PY_DIR = Path(__file__).resolve().parent
DATA_DIR = PY_DIR.parents[1] / "data"
FULL_SIG_DIR = DATA_DIR / "full_sig"
POI_PATH = DATA_DIR / "poi" / "poi_metrics.csv"
OUT_DIR = PY_DIR / "torso_velo_x_check_outputs"

ID_COL = "session_pitch"
EVENT_COLS = ("fp_poi_time", "MER_time", "BR_time")
LANDMARK_POINTS = ("thorax_prox", "thorax_dist", "shoulder_jc", "glove_shoulder_jc")
EVENT_TOL_S = 0.00015


def xyz_cols(*names: str) -> list[str]:
    return [f"{name}_{axis}" for name in names for axis in ("x", "y", "z")]


def load_grouped(csv_path: Path, columns: list[str]) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(
        csv_path,
        usecols=[ID_COL, "time", *columns],
        dtype={ID_COL: str},
    )
    if df.duplicated([ID_COL, "time"]).any():
        raise ValueError(f"Duplicate ({ID_COL}, time) rows found in {csv_path.name}")
    return {
        key: grp.sort_values("time", kind="mergesort")
        for key, grp in df.groupby(ID_COL, sort=False)
    }


def event_index(t: np.ndarray, event_time: float, label: str, pitch_id: str) -> int:
    if not np.isfinite(event_time):
        raise ValueError(f"{pitch_id}: non-finite {label}")
    idx = int(np.argmin(np.abs(t - event_time)))
    if abs(t[idx] - event_time) > EVENT_TOL_S:
        raise ValueError(
            f"{pitch_id}: {label}={event_time} differs from nearest frame {t[idx]} "
            f"by > {EVENT_TOL_S}s"
        )
    return idx


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    dx = x[mask] - np.mean(x[mask])
    dy = y[mask] - np.mean(y[mask])
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    return float(np.dot(dx, dy) / denom) if denom > 0.0 else float("nan")


def median_ratio(num: np.ndarray, den: np.ndarray, eps: float = 1e-6) -> float:
    mask = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    if not np.any(mask):
        return float("nan")
    return float(np.median(num[mask] / den[mask]))


def frac_positive(values: pd.Series) -> float:
    arr = values.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr > 0.0)) if len(arr) else float("nan")


def summarize_group(label: str, df: pd.DataFrame) -> dict[str, object]:
    return {
        "group": label,
        "n_pitches": int(len(df)),
        "med_r_tvx_vs_a": float(np.nanmedian(df["r_tvx_vs_a"])),
        "frac_pos_r_tvx_vs_a": frac_positive(df["r_tvx_vs_a"]),
        "med_ratio_tvx_vs_a": float(np.nanmedian(df["med_ratio_tvx_vs_a"])),
        "med_r_tvx_vs_b": float(np.nanmedian(df["r_tvx_vs_b"])),
        "frac_pos_r_tvx_vs_b": frac_positive(df["r_tvx_vs_b"]),
        "med_ratio_tvx_vs_b": float(np.nanmedian(df["med_ratio_tvx_vs_b"])),
        "med_r_neg_tvx_vs_a": float(np.nanmedian(df["r_neg_tvx_vs_a"])),
        "frac_pos_r_neg_tvx_vs_a": frac_positive(df["r_neg_tvx_vs_a"]),
        "med_ratio_neg_tvx_vs_a": float(np.nanmedian(df["med_ratio_neg_tvx_vs_a"])),
        "med_r_neg_tvx_vs_b": float(np.nanmedian(df["r_neg_tvx_vs_b"])),
        "frac_pos_r_neg_tvx_vs_b": frac_positive(df["r_neg_tvx_vs_b"]),
        "med_ratio_neg_tvx_vs_b": float(np.nanmedian(df["med_ratio_neg_tvx_vs_b"])),
        "med_r_a_vs_b": float(np.nanmedian(df["r_a_vs_b"])),
        "frac_pos_r_a_vs_b": frac_positive(df["r_a_vs_b"]),
        "med_ratio_a_vs_b": float(np.nanmedian(df["med_ratio_a_vs_b"])),
        "aa_win_mean_tvx_mean": float(np.nanmean(df["aa_win_mean_tvx"])),
        "aa_win_mean_a_mean": float(np.nanmean(df["aa_win_mean_a"])),
        "aa_win_mean_b_mean": float(np.nanmean(df["aa_win_mean_b"])),
        "aa_win_mean_tvx_med": float(np.nanmedian(df["aa_win_mean_tvx"])),
        "aa_win_mean_a_med": float(np.nanmedian(df["aa_win_mean_a"])),
        "aa_win_mean_b_med": float(np.nanmedian(df["aa_win_mean_b"])),
        "tvz_pre_mean_tvx_mean": float(np.nanmean(df["tvz_pre_mean_tvx"])),
        "tvz_pre_mean_a_mean": float(np.nanmean(df["tvz_pre_mean_a"])),
        "tvz_pre_mean_b_mean": float(np.nanmean(df["tvz_pre_mean_b"])),
    }


def main() -> None:
    poi = pd.read_csv(POI_PATH, usecols=[ID_COL, "p_throws"], dtype={ID_COL: str})
    if not poi[ID_COL].is_unique:
        raise ValueError("Duplicate session_pitch in poi_metrics.csv")
    if not set(poi["p_throws"]).issubset({"R", "L"}):
        raise ValueError(f"Unexpected p_throws values: {set(poi['p_throws'])}")
    poi = poi.set_index(ID_COL)

    velos = load_grouped(
        FULL_SIG_DIR / "joint_velos.csv",
        ["torso_velo_x", "torso_velo_y", "torso_velo_z"],
    )
    angles = load_grouped(FULL_SIG_DIR / "joint_angles.csv", ["torso_angle_x"])
    landmarks = load_grouped(
        FULL_SIG_DIR / "landmarks.csv",
        [*EVENT_COLS, *xyz_cols(*LANDMARK_POINTS)],
    )

    pitch_ids = set(poi.index)
    for name, table in (("joint_velos", velos), ("joint_angles", angles), ("landmarks", landmarks)):
        if set(table.keys()) != pitch_ids:
            raise ValueError(f"Pitch set mismatch between poi_metrics.csv and {name}.csv")

    rows: list[dict[str, object]] = []
    for pitch_id in poi.index:
        hand = str(poi.at[pitch_id, "p_throws"])
        gv = velos[pitch_id]
        ga = angles[pitch_id]
        gl = landmarks[pitch_id]

        t = gl["time"].to_numpy(dtype=float)
        if not (np.array_equal(t, gv["time"].to_numpy(dtype=float))
                and np.array_equal(t, ga["time"].to_numpy(dtype=float))):
            raise ValueError(f"{pitch_id}: time grids disagree across full_sig tables")
        if not np.all(np.diff(t) > 0):
            raise ValueError(f"{pitch_id}: non-increasing time grid")

        fp_t, mer_t, br_t = (float(gl[col].iloc[0]) for col in EVENT_COLS)
        fp_idx = event_index(t, fp_t, "fp_poi_time", pitch_id)
        mer_idx = event_index(t, mer_t, "MER_time", pitch_id)
        br_idx = event_index(t, br_t, "BR_time", pitch_id)
        if not (0 < fp_idx < mer_idx < br_idx < len(t) - 1):
            raise ValueError(f"{pitch_id}: invalid event order ({fp_idx}, {mer_idx}, {br_idx})")

        # Exact window from analyze_pitching_batch_aa.py (L48-49, L62-66):
        # cut = (fp + mer) // 2, lo = (fp + cut) // 2, sl = slice(lo, cut).
        aa_cut = (fp_idx + mer_idx) // 2
        aa_lo = (fp_idx + aa_cut) // 2
        if not (fp_idx <= aa_lo < aa_cut < mer_idx):
            raise ValueError(f"{pitch_id}: invalid aa window ({fp_idx}, {aa_lo}, {aa_cut}, {mer_idx})")

        pad = slice(fp_idx - 1, br_idx + 2)
        win = slice(fp_idx, br_idx + 1)

        t_pad = t[pad]
        torso_angle_x_pad = ga["torso_angle_x"].to_numpy(dtype=float)[pad]
        prox_pad = gl[xyz_cols("thorax_prox")].to_numpy(dtype=float)[pad]
        dist_pad = gl[xyz_cols("thorax_dist")].to_numpy(dtype=float)[pad]
        tvx = gv["torso_velo_x"].to_numpy(dtype=float)[win]
        tvz = gv["torso_velo_z"].to_numpy(dtype=float)[win]

        if not (
            np.isfinite(torso_angle_x_pad).all()
            and np.isfinite(prox_pad).all()
            and np.isfinite(dist_pad).all()
            and np.isfinite(tvx).all()
            and np.isfinite(tvz).all()
        ):
            raise ValueError(f"{pitch_id}: missing/non-finite values in FP->BR window")

        # (a) d(torso_angle_x)/dt in deg/s using central differences over padded FP->BR window.
        rate_a = np.gradient(torso_angle_x_pad, t_pad)[1:-1]

        # (b) Landmark sagittal pitch rate: thorax_dist -> thorax_prox in lab x-z plane.
        # Lab +x is toward home plate and +z is up (unaffected by left-hander y mirroring);
        # atan2(vx, vz) is 0 upright and positive when leaning forward toward home plate.
        thorax_vec = prox_pad - dist_pad
        if float(np.median(thorax_vec[:, 2])) <= 0.0:
            raise ValueError(f"{pitch_id}: thorax_prox is not above thorax_dist")
        sag_angle_deg = np.degrees(np.unwrap(np.arctan2(thorax_vec[:, 0], thorax_vec[:, 2])))
        rate_b = np.gradient(sag_angle_deg, t_pad)[1:-1]

        # Optional context from shoulder landmarks (loaded per spec): shoulder-line yaw at FP/BR.
        sh = gl[xyz_cols("shoulder_jc")].to_numpy(dtype=float)[win]
        glv = gl[xyz_cols("glove_shoulder_jc")].to_numpy(dtype=float)[win]
        if np.isfinite(sh[[0, -1]]).all() and np.isfinite(glv[[0, -1]]).all():
            sh_vec_fp = sh[0] - glv[0]
            sh_vec_br = sh[-1] - glv[-1]
            sh_yaw_fp_deg = float(np.degrees(np.arctan2(sh_vec_fp[1], sh_vec_fp[0])))
            sh_yaw_br_deg = float(np.degrees(np.arctan2(sh_vec_br[1], sh_vec_br[0])))
        else:
            sh_yaw_fp_deg = float("nan")
            sh_yaw_br_deg = float("nan")

        neg_tvx = -tvx
        aa_rel = slice(aa_lo - fp_idx, aa_cut - fp_idx)

        tvz_peak_rel = int(np.argmax(tvz))
        tvz_peak_val = float(tvz[tvz_peak_rel])
        if tvz_peak_rel > 0 and tvz_peak_val > 0.0:
            tvz_pre_tvx = float(np.mean(tvx[:tvz_peak_rel]))
            tvz_pre_a = float(np.mean(rate_a[:tvz_peak_rel]))
            tvz_pre_b = float(np.mean(rate_b[:tvz_peak_rel]))
        else:
            tvz_pre_tvx = float("nan")
            tvz_pre_a = float("nan")
            tvz_pre_b = float("nan")

        rows.append({
            ID_COL: pitch_id,
            "p_throws": hand,
            "fp_poi_time": fp_t,
            "MER_time": mer_t,
            "BR_time": br_t,
            "n_frames_fp_br": int(len(tvx)),
            "aa_lo_time": float(t[aa_lo]),
            "aa_cut_time": float(t[aa_cut]),
            "aa_n_frames": int(aa_cut - aa_lo),
            "tvz_peak_time": float(t[fp_idx + tvz_peak_rel]),
            "tvz_peak_deg_s": tvz_peak_val,
            "tvz_pre_n_frames": int(tvz_peak_rel),
            "r_tvx_vs_a": pearson_r(tvx, rate_a),
            "med_ratio_tvx_vs_a": median_ratio(tvx, rate_a),
            "r_tvx_vs_b": pearson_r(tvx, rate_b),
            "med_ratio_tvx_vs_b": median_ratio(tvx, rate_b),
            "r_neg_tvx_vs_a": pearson_r(neg_tvx, rate_a),
            "med_ratio_neg_tvx_vs_a": median_ratio(neg_tvx, rate_a),
            "r_neg_tvx_vs_b": pearson_r(neg_tvx, rate_b),
            "med_ratio_neg_tvx_vs_b": median_ratio(neg_tvx, rate_b),
            "r_a_vs_b": pearson_r(rate_a, rate_b),
            "med_ratio_a_vs_b": median_ratio(rate_a, rate_b),
            "mean_tvx_fp_br": float(np.mean(tvx)),
            "mean_a_fp_br": float(np.mean(rate_a)),
            "mean_b_fp_br": float(np.mean(rate_b)),
            "aa_win_mean_tvx": float(np.mean(tvx[aa_rel])),
            "aa_win_mean_a": float(np.mean(rate_a[aa_rel])),
            "aa_win_mean_b": float(np.mean(rate_b[aa_rel])),
            "tvz_pre_mean_tvx": tvz_pre_tvx,
            "tvz_pre_mean_a": tvz_pre_a,
            "tvz_pre_mean_b": tvz_pre_b,
            "shoulder_line_yaw_fp_deg": sh_yaw_fp_deg,
            "shoulder_line_yaw_br_deg": sh_yaw_br_deg,
        })

    per_pitch_df = pd.DataFrame(rows)
    summary_rows = [
        summarize_group("R", per_pitch_df.loc[per_pitch_df["p_throws"] == "R"]),
        summarize_group("L", per_pitch_df.loc[per_pitch_df["p_throws"] == "L"]),
        summarize_group("ALL", per_pitch_df),
    ]
    summary_df = pd.DataFrame(summary_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_pitch_path = OUT_DIR / "per_pitch.csv"
    summary_path = OUT_DIR / "summary.csv"
    per_pitch_df.to_csv(per_pitch_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    s = summary_df.set_index("group")
    r_row, l_row = s.loc["R"], s.loc["L"]
    print(
        f"Pitches={int(s.loc['ALL', 'n_pitches'])} (R={int(r_row['n_pitches'])}, "
        f"L={int(l_row['n_pitches'])}); window=fp_poi_time->BR_time; "
        "aa_pre=slice(lo,cut) with cut=(fp+mer)//2, lo=(fp+cut)//2"
    )
    print(
        f"Sanity (a) vs (b): R med_r={r_row['med_r_a_vs_b']:.3f} frac>0={r_row['frac_pos_r_a_vs_b']:.3f} "
        f"ratio={r_row['med_ratio_a_vs_b']:.3f} | L med_r={l_row['med_r_a_vs_b']:.3f} "
        f"frac>0={l_row['frac_pos_r_a_vs_b']:.3f} ratio={l_row['med_ratio_a_vs_b']:.3f}"
    )
    print(
        f"torso_velo_x vs (a) [R]: med_r={r_row['med_r_tvx_vs_a']:.3f}, "
        f"frac(r>0)={r_row['frac_pos_r_tvx_vs_a']:.3f}, med_ratio={r_row['med_ratio_tvx_vs_a']:.3f}"
    )
    print(
        f"torso_velo_x vs (a) [L]: med_r={l_row['med_r_tvx_vs_a']:.3f}, "
        f"frac(r>0)={l_row['frac_pos_r_tvx_vs_a']:.3f}, med_ratio={l_row['med_ratio_tvx_vs_a']:.3f}"
    )
    print(
        f"torso_velo_x vs (b) [R]: med_r={r_row['med_r_tvx_vs_b']:.3f}, "
        f"frac(r>0)={r_row['frac_pos_r_tvx_vs_b']:.3f}, med_ratio={r_row['med_ratio_tvx_vs_b']:.3f}"
    )
    print(
        f"torso_velo_x vs (b) [L]: med_r={l_row['med_r_tvx_vs_b']:.3f}, "
        f"frac(r>0)={l_row['frac_pos_r_tvx_vs_b']:.3f}, med_ratio={l_row['med_ratio_tvx_vs_b']:.3f}"
    )
    print(
        f"-torso_velo_x vs (a) [R/L]: R med_r={r_row['med_r_neg_tvx_vs_a']:.3f} "
        f"frac>0={r_row['frac_pos_r_neg_tvx_vs_a']:.3f} ratio={r_row['med_ratio_neg_tvx_vs_a']:.3f} | "
        f"L med_r={l_row['med_r_neg_tvx_vs_a']:.3f} frac>0={l_row['frac_pos_r_neg_tvx_vs_a']:.3f} "
        f"ratio={l_row['med_ratio_neg_tvx_vs_a']:.3f}"
    )
    print(
        f"-torso_velo_x vs (b) [R/L]: R med_r={r_row['med_r_neg_tvx_vs_b']:.3f} "
        f"frac>0={r_row['frac_pos_r_neg_tvx_vs_b']:.3f} ratio={r_row['med_ratio_neg_tvx_vs_b']:.3f} | "
        f"L med_r={l_row['med_r_neg_tvx_vs_b']:.3f} frac>0={l_row['frac_pos_r_neg_tvx_vs_b']:.3f} "
        f"ratio={l_row['med_ratio_neg_tvx_vs_b']:.3f}"
    )
    print(
        f"aa_pre slice(lo,cut) mean (deg/s): R tvx={r_row['aa_win_mean_tvx_mean']:.1f}, "
        f"(a)={r_row['aa_win_mean_a_mean']:.1f}, (b)={r_row['aa_win_mean_b_mean']:.1f} | "
        f"L tvx={l_row['aa_win_mean_tvx_mean']:.1f}, (a)={l_row['aa_win_mean_a_mean']:.1f}, "
        f"(b)={l_row['aa_win_mean_b_mean']:.1f}"
    )
    print(
        f"fp->tvz_peak mean (deg/s): R tvx={r_row['tvz_pre_mean_tvx_mean']:.1f}, "
        f"(a)={r_row['tvz_pre_mean_a_mean']:.1f}, (b)={r_row['tvz_pre_mean_b_mean']:.1f} | "
        f"L tvx={l_row['tvz_pre_mean_tvx_mean']:.1f}, (a)={l_row['tvz_pre_mean_a_mean']:.1f}, "
        f"(b)={l_row['tvz_pre_mean_b_mean']:.1f}"
    )
    print(f"Outputs: {per_pitch_path} | {summary_path}")


if __name__ == "__main__":
    main()
