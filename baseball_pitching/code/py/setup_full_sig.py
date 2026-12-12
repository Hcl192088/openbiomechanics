"""Rebuild the gitignored full-signal CSVs from the tracked upstream zips.

Local full_sig/*.csv files differ from the upstream zips only by three
per-pitch columns appended at the end: fp_poi_time, fp_poi_range_ms, fp_poi_n.
Their source of truth is baseball_pitching/data/poi/poi_metrics.csv (tracked).
linear_kinematics.csv has no zip; it is derived from landmarks.csv by
generate_linear_kinematics.py and then gets the same three columns.

Source columns are copied as raw text (no float re-formatting). A pitch that
is missing from POI stops the build instead of being filled.

Usage:
    python baseball_pitching/code/py/setup_full_sig.py            # write into data/full_sig
    python baseball_pitching/code/py/setup_full_sig.py --out-dir X
    python baseball_pitching/code/py/setup_full_sig.py --verify-against data/full_sig --out-dir X
"""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "baseball_pitching/data"
FULL_SIG = DATA / "full_sig"
POI = DATA / "poi/poi_metrics.csv"
FP_COLS = ["fp_poi_time", "fp_poi_range_ms", "fp_poi_n"]
ZIPPED = ["joint_angles", "joint_velos", "landmarks", "energy_flow", "forces_moments", "force_plate"]

sys.path.insert(0, str(HERE))


def load_fp_lookup():
    poi = pd.read_csv(POI, usecols=["session_pitch"] + FP_COLS, dtype=str, keep_default_na=False)
    if poi["session_pitch"].duplicated().any():
        raise ValueError("duplicate session_pitch in poi_metrics.csv")
    return {r.session_pitch: [r.fp_poi_time, r.fp_poi_range_ms, r.fp_poi_n] for r in poi.itertuples()}


def append_fp(lines, out_path, lookup, name):
    """Stream CSV text lines, append FP columns looked up by session_pitch."""
    header = next(lines).rstrip("\r\n")
    cols = next(csv.reader([header]))
    if any(c in cols for c in FP_COLS):
        raise ValueError(f"{name}: source already has fp_poi columns")
    sp_idx = cols.index("session_pitch")
    missing, n = set(), 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write(header + "," + ",".join(FP_COLS) + "\n")
        for line in lines:
            line = line.rstrip("\r\n")
            if not line:
                continue
            sp = line.split(",", sp_idx + 1)[sp_idx]
            vals = lookup.get(sp)
            if vals is None:
                missing.add(sp)
                continue
            out.write(line + "," + ",".join(vals) + "\n")
            n += 1
    if missing:
        out_path.unlink()
        raise ValueError(f"{name}: {len(missing)} session_pitch not in POI, e.g. {sorted(missing)[:3]}")
    return n


def build(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    lookup = load_fp_lookup()
    for name in ZIPPED:
        with zipfile.ZipFile(FULL_SIG / f"{name}.zip") as z:
            members = [m for m in z.namelist() if m.endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{name}.zip: expected 1 csv, found {members}")
            with z.open(members[0]) as raw:
                n = append_fp(io.TextIOWrapper(raw, encoding="utf-8"), out_dir / f"{name}.csv", lookup, name)
        print(f"{name}: {n} rows")

    from generate_linear_kinematics import generate_linear_kinematics
    generate_linear_kinematics(out_dir)
    lk = out_dir / "linear_kinematics.csv"
    tmp = out_dir / "linear_kinematics.base.csv"
    lk.replace(tmp)
    with open(tmp, encoding="utf-8") as f:
        n = append_fp(f, lk, lookup, "linear_kinematics")
    tmp.unlink()
    print(f"linear_kinematics: {n} rows")


def verify(out_dir, ref_dir):
    ok = True
    for name in ZIPPED + ["linear_kinematics"]:
        a = pd.read_csv(out_dir / f"{name}.csv", low_memory=False)
        b = pd.read_csv(ref_dir / f"{name}.csv", low_memory=False)
        same_cols = list(a.columns) == list(b.columns)
        same_shape = a.shape == b.shape
        max_diff, text_diff = 0.0, 0
        if same_cols and same_shape:
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                    x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                    nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
                    d = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else 0.0
                    max_diff = max(max_diff, float(d), float(nan_mismatch))
                else:
                    text_diff += int((a[c].astype(str) != b[c].astype(str)).sum())
        good = same_cols and same_shape and max_diff < 1e-9 and text_diff == 0
        ok &= good
        print(f"{name}: {'PASS' if good else 'FAIL'} cols={same_cols} shape={a.shape} max_num_diff={max_diff:.3g} text_diff={text_diff}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=FULL_SIG)
    ap.add_argument("--verify-against", type=Path)
    args = ap.parse_args()
    build(args.out_dir)
    if args.verify_against:
        sys.exit(0 if verify(args.out_dir, args.verify_against) else 1)


if __name__ == "__main__":
    main()
