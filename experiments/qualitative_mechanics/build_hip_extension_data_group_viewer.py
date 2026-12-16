#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data-defined groups for the `hip_extension` label, rendered as a phone-friendly skeleton viewer.

Grouping metrics (all 411 pitches, thresholds = tertiles of the full data set):
  t_max_flex     ms relative to FP (= fp_poi_time) of the deepest rear-hip flexion (min rear_hip_angle_x,
                 Extension (+)/Flexion (-)), i.e. when rear-hip extension starts; window PKH -> BR.
                 Source: baseball_pitching/code/py/hip_extension_direction_outputs/per_pitch_timing_force.csv
  pelvis_lat_50  pelvis-centre lateral offset (cm) at 50 % of PKH -> FP, + = throwing-arm side, - = glove side.
                 Source: baseball_pitching/code/py/hip_path_lateral_outputs/per_pitch.csv
Clips: the 30 rater-labelled pitches + per metric and end 5 typical pitches (3rd-15th / 85th-97th percentile,
one per pitcher). Skeleton from C3D markers, window PKH - 0.1 s -> BR + 0.15 s, 120 fps.
Left-handers are mirrored laterally and L/R marker names swapped so every clip reads as a right-hander.
Time base check: C3D frame i is matched to full_sig time i / fps by lag search against landmarks.csv lead ankle centre.
Output: hip_extension_data_groups/{hip_extension_data_groups.html, clips.csv, agreement.csv}
"""
from __future__ import annotations

import json
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd

from qualitative_mechanics_experiment import SKELETON_CONNECTIONS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "baseball_pitching"
DATA = ROOT / "data"
PY = ROOT / "code" / "py"
OUT = HERE / "hip_extension_data_groups"
STEP = 3
PRE, POST = 0.10, 0.15
N_PROTO = 5


def swap_lr(name: str) -> str:
    if name.startswith("L"):
        return "R" + name[1:]
    if name.startswith("R"):
        return "L" + name[1:]
    return name


MARKERS = sorted({m for pair in SKELETON_CONNECTIONS for m in pair})


def load_tables() -> pd.DataFrame:
    t = pd.read_csv(PY / "hip_extension_direction_outputs/per_pitch_timing_force.csv",
                    usecols=["session_pitch", "p_throws", "pitch_speed_mph", "t_max_flex"])
    p = pd.read_csv(PY / "hip_path_lateral_outputs/per_pitch.csv", usecols=["session_pitch", "pelvis_lat_50"])
    ev = (pd.read_csv(DATA / "full_sig/joint_angles.csv",
                      usecols=["session_pitch", "pkh_time", "fp_poi_time", "BR_time"])
          .groupby("session_pitch").first().reset_index())
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["user", "session_pitch", "filename_new"])
    d = t.merge(p, on="session_pitch").merge(ev, on="session_pitch").merge(meta, on="session_pitch")
    if len(d) != 411 or d[["t_max_flex", "pelvis_lat_50", "pkh_time", "fp_poi_time", "BR_time"]].isna().any().any():
        raise RuntimeError(f"Unexpected join: {len(d)} rows or missing values")
    d["pitcher"] = d["user"].astype(int).map(lambda u: f"{u:06d}")
    d["c3d"] = [DATA / "c3d" / u / f for u, f in zip(d["pitcher"], d["filename_new"])]
    lab = pd.read_csv(HERE / "labels.csv", usecols=["session_pitch", "hip_extension", "skipped"])
    lab = lab[(lab["skipped"].astype(str) != "True") & lab["hip_extension"].isin(["good", "bad"])]
    lab = lab.drop_duplicates("session_pitch", keep="last")[["session_pitch", "hip_extension"]]
    return d.merge(lab, on="session_pitch", how="left")


def tertile(series: pd.Series, lo_name: str, hi_name: str) -> tuple[pd.Series, tuple[float, float]]:
    q1, q2 = series.quantile([1 / 3, 2 / 3])
    g = np.where(series <= q1, lo_name, np.where(series >= q2, hi_name, "mid"))
    return pd.Series(g, index=series.index), (float(q1), float(q2))


def prototypes(d: pd.DataFrame, col: str, low_end: bool) -> list[str]:
    lo, hi = d[col].quantile([0.03, 0.15]) if low_end else d[col].quantile([0.85, 0.97])
    c = d[(d[col] >= lo) & (d[col] <= hi)].copy()
    c["dist"] = (c[col] - (d[col].quantile(0.09 if low_end else 0.91))).abs()
    c = c.sort_values("dist").drop_duplicates("pitcher")
    return c["session_pitch"].head(N_PROTO).tolist()


def read_c3d(path: Path):
    c = ezc3d.c3d(str(path))
    labels = [x.strip() for x in c["parameters"]["POINT"]["LABELS"]["value"]]
    unit = c["parameters"]["POINT"]["UNITS"]["value"][0].strip().lower()
    scale = 1000.0 if unit == "m" else 1.0 if unit == "mm" else None
    if scale is None:
        raise RuntimeError(f"Unsupported unit {unit} in {path}")
    return c["data"]["points"][:3] * scale, labels, float(c["header"]["points"]["frame_rate"])


def check_time_base(d: pd.DataFrame, sps: list[str]) -> list[int]:
    """Lead-ankle malleolus midpoint (C3D, mm) vs landmarks.csv lead_ankle_jc (m), x and z; best lag by residual SD.
    (ASIS centroid vs hip-centre midpoint is not usable: its offset changes with pelvis rotation.)"""
    lm = pd.read_csv(DATA / "full_sig/landmarks.csv",
                     usecols=["session_pitch", "lead_ankle_jc_x", "lead_ankle_jc_z"])
    lm = lm[lm["session_pitch"].isin(sps)]
    lags = []
    for sp in sps:
        row = d.loc[d.session_pitch == sp].iloc[0]
        pts, labels, fps = read_c3d(row["c3d"])
        pre = "L" if row["p_throws"] == "R" else "R"
        a = pts[:, [labels.index(pre + "ANK"), labels.index(pre + "MANK")], :].copy()
        a[a == 0] = np.nan
        m = np.nanmean(a, axis=1)[[0, 2]]
        g = lm[lm.session_pitch == sp]
        h = np.vstack([g["lead_ankle_jc_x"], g["lead_ankle_jc_z"]]) * 1000
        if m.shape[1] != h.shape[1]:
            raise RuntimeError(f"{sp}: C3D {m.shape[1]} frames vs full_sig {h.shape[1]} rows")
        n = m.shape[1]

        def sd_at(k: int) -> float:
            e = (m[:, max(0, k):n + min(0, k)] - h[:, max(0, -k):n - max(0, k)]).ravel()
            e = e[~np.isnan(e)]
            return float(np.std(e))

        lags.append(min(range(-6, 7), key=sd_at))
    return lags


def export_clip(row: pd.Series) -> dict:
    pts, labels, fps = read_c3d(row["c3d"])
    lefty = row["p_throws"] == "L"
    t0, t1 = row["pkh_time"] - PRE, row["BR_time"] + POST
    frames = [i for i in range(0, pts.shape[2], STEP) if t0 <= i / fps <= t1]
    names, data = [], []
    for m in MARKERS:
        src = swap_lr(m) if lefty else m
        if src not in labels:
            continue
        k = labels.index(src)
        xyz = pts[:, k, frames]
        bad = np.isnan(xyz).any(0) | (xyz == 0).any(0)
        lat = -xyz[1] * (-1 if lefty else 1)  # + = throwing-arm side
        arr = np.vstack([xyz[0], xyz[2], lat]).T.round().astype(int).tolist()
        for j in np.where(bad)[0]:
            arr[j] = None
        names.append(m)
        data.append(arr)
    fp = row["fp_poi_time"]
    return {"sp": row["session_pitch"], "t": [round((i / fps - fp) * 1000) for i in frames], "m": names, "p": data,
            "pkh": round((row["pkh_time"] - fp) * 1000), "br": round((row["BR_time"] - fp) * 1000),
            "ext": round(float(row["t_max_flex"])), "lat": round(float(row["pelvis_lat_50"]), 1),
            "mph": float(row["pitch_speed_mph"]), "hand": row["p_throws"], "pitcher": row["pitcher"],
            "label": row["hip_extension"] if isinstance(row["hip_extension"], str) else None,
            "gA": row["gA"], "gB": row["gB"]}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = load_tables()
    d["gA"], qa = tertile(d["t_max_flex"], "early", "late")
    d["gB"], qb = tertile(d["pelvis_lat_50"], "lateral", "straight")
    labelled = d[d["hip_extension"].notna()]
    if len(labelled) != 30:
        raise RuntimeError(f"Expected 30 labelled pitches, got {len(labelled)}")

    lags = check_time_base(d, labelled["session_pitch"].head(12).tolist())
    print("C3D vs full_sig time lag (frames) over 12 pitches:", sorted(set(lags)), "| all zero:", all(l == 0 for l in lags))
    if any(l != 0 for l in lags):
        raise RuntimeError("C3D frames not aligned with full_sig time; stop.")

    proto = {("A", "early"): prototypes(d, "t_max_flex", True), ("A", "late"): prototypes(d, "t_max_flex", False),
             ("B", "lateral"): prototypes(d, "pelvis_lat_50", True), ("B", "straight"): prototypes(d, "pelvis_lat_50", False)}
    proto_rows = [dict(metric=k[0], end=k[1], session_pitch=sp) for k, v in proto.items() for sp in v]
    sel = sorted(set(labelled["session_pitch"]) | {r["session_pitch"] for r in proto_rows})

    agree = []
    for g, col in (("gA", "t_max_flex"), ("gB", "pelvis_lat_50")):
        ct = pd.crosstab(labelled[g], labelled["hip_extension"])
        for grp, r in ct.iterrows():
            agree.append(dict(metric=col, data_group=grp, good=int(r.get("good", 0)), bad=int(r.get("bad", 0))))
    pd.DataFrame(agree).to_csv(OUT / "agreement.csv", index=False)

    clips = [export_clip(d.loc[d.session_pitch == sp].iloc[0]) for sp in sel]
    pd.DataFrame([{k: c[k] for k in ("sp", "pitcher", "hand", "mph", "ext", "lat", "gA", "gB", "label")} for c in clips]
                 ).to_csv(OUT / "clips.csv", index=False)
    payload = {"clips": clips, "conn": SKELETON_CONNECTIONS, "proto": proto_rows, "agree": agree,
               "q": {"A": qa, "B": qb}, "n_all": len(d)}
    html = (HERE / "hip_extension_data_group_viewer_template.html").read_text(encoding="utf-8")
    out = OUT / "hip_extension_data_groups.html"
    out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")
    print("clips:", len(clips), "| html MB:", round(out.stat().st_size / 1e6, 2))
    print("tertiles A t_max_flex ms:", [round(x) for x in qa], "| B pelvis_lat_50 cm:", [round(x, 1) for x in qb])
    for a in agree:
        print(a)


if __name__ == "__main__":
    main()
