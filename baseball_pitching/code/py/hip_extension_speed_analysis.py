#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rear Hip Extension vs Trunk Forward Lean Analysis

1. Scatter plots: rear hip extension at FP/BR vs trunk anterior tilt at BR
2. Time-series: rear hip extension for different speed groups on the same chart (aligned to FP)

Notes
- rear_hip_angle_x: positive = extension, negative = flexion
- torso_angle_x: positive = flexion (forward lean), negative = extension
- Time events: pkh_time, fp_10_time, fp_100_time (FP), MER_time, BR_time, MIR_time
"""

import os
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')

# Plot style
plt.style.use('seaborn-v0_8')
sns.set_palette('deep')
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[2]  # directory: baseball_pitching/
PITCH_DIR = ROOT
DATA_DIR = PITCH_DIR / 'data'
IMG_DIR = PITCH_DIR / 'imgs'
IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load joint angles and metadata.

    Returns
    - angles: joint_angles.csv with pitch speed merged
    - metadata: metadata.csv
    """
    # angles
    angles_zip = DATA_DIR / 'full_sig' / 'joint_angles.zip'
    if angles_zip.exists():
        with zipfile.ZipFile(angles_zip, 'r') as zf:
            angles = pd.read_csv(zf.open('joint_angles.csv'))
    else:
        angles_csv = DATA_DIR / 'full_sig' / 'joint_angles.csv'
        angles = pd.read_csv(angles_csv)

    # metadata
    metadata = pd.read_csv(DATA_DIR / 'metadata.csv')

    # merge pitch speed
    keep_cols = ['session_pitch', 'pitch_speed_mph']
    angles = angles.merge(metadata[keep_cols], on='session_pitch', how='left')

    # filter valid
    angles = angles[angles['pitch_speed_mph'].notna()].copy()

    return angles, metadata


def compute_per_pitch_metrics(angles: pd.DataFrame) -> pd.DataFrame:
    """Compute rear hip extension and trunk flexion metrics per pitch.

    Metrics
    - hip_ext_fp: rear_hip_angle_x at fp_100_time
    - hip_ext_br: rear_hip_angle_x at BR_time
    - torso_flexion_br: torso_angle_x at BR_time (trunk forward lean)
    - torso_flexion_fp: torso_angle_x at fp_100_time
    """
    results = []
    needed = {'session_pitch', 'time', 'rear_hip_angle_x', 'torso_angle_x',
              'fp_100_time', 'BR_time', 'pitch_speed_mph'}

    missing = needed - set(angles.columns)
    if missing:
        raise KeyError(f"Missing columns in angles: {missing}")

    for session_pitch, group in angles.groupby('session_pitch'):
        if len(group) == 0:
            continue
        pitch_speed = group['pitch_speed_mph'].iloc[0]

        fp_time = group['fp_100_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        if pd.isna(fp_time) or pd.isna(br_time):
            continue

        # index near events
        fp_idx = int(np.argmin(np.abs(group['time'].values - fp_time)))
        br_idx = int(np.argmin(np.abs(group['time'].values - br_time)))

        # rear hip extension at FP and BR
        hip_ext_fp = group['rear_hip_angle_x'].iloc[fp_idx]
        hip_ext_br = group['rear_hip_angle_x'].iloc[br_idx]

        # trunk flexion at FP and BR
        torso_flexion_fp = group['torso_angle_x'].iloc[fp_idx]
        torso_flexion_br = group['torso_angle_x'].iloc[br_idx]

        results.append({
            'session_pitch': session_pitch,
            'pitch_speed_mph': pitch_speed,
            'hip_ext_fp': hip_ext_fp,
            'hip_ext_br': hip_ext_br,
            'torso_flexion_fp': torso_flexion_fp,
            'torso_flexion_br': torso_flexion_br,
        })

    return pd.DataFrame(results)


def create_scatter_plots(metrics: pd.DataFrame) -> dict[str, Path]:
    """Scatter plots: rear hip extension at FP/BR vs trunk flexion at BR."""
    out_paths: dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ---- Plot 1: Hip Extension at FP vs Trunk Flexion at BR ----
    ax = axes[0]
    valid = metrics[['hip_ext_fp', 'torso_flexion_br', 'pitch_speed_mph']].dropna()
    if len(valid) >= 10:
        r_p, pval = pearsonr(valid['hip_ext_fp'], valid['torso_flexion_br'])
        r_s, _ = spearmanr(valid['hip_ext_fp'], valid['torso_flexion_br'])

        scatter = ax.scatter(valid['hip_ext_fp'], valid['torso_flexion_br'],
                             c=valid['pitch_speed_mph'], cmap='RdYlGn',
                             alpha=0.6, edgecolors='white', linewidth=0.3, s=40)
        # regression line
        z = np.polyfit(valid['hip_ext_fp'], valid['torso_flexion_br'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(valid['hip_ext_fp'].min(), valid['hip_ext_fp'].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, alpha=0.8)

        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
        cbar.set_label('Pitch Speed (mph)', fontsize=10)
        ax.set_xlabel('Rear Hip Extension at FP (deg)', fontsize=12)
        ax.set_ylabel('Trunk Forward Lean at BR (deg)', fontsize=12)
        ax.set_title(f'Hip Ext at FP vs Trunk Lean at BR\n'
                     f'r={r_p:.3f} (p={pval:.3g}), n={len(valid)}',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"[Scatter 1] Hip Ext FP vs Trunk Lean BR: r={r_p:.3f}, p={pval:.3g}, n={len(valid)}")

    # ---- Plot 2: Hip Extension at BR vs Trunk Flexion at BR ----
    ax = axes[1]
    valid = metrics[['hip_ext_br', 'torso_flexion_br', 'pitch_speed_mph']].dropna()
    if len(valid) >= 10:
        r_p, pval = pearsonr(valid['hip_ext_br'], valid['torso_flexion_br'])
        r_s, _ = spearmanr(valid['hip_ext_br'], valid['torso_flexion_br'])

        scatter = ax.scatter(valid['hip_ext_br'], valid['torso_flexion_br'],
                             c=valid['pitch_speed_mph'], cmap='RdYlGn',
                             alpha=0.6, edgecolors='white', linewidth=0.3, s=40)
        # regression line
        z = np.polyfit(valid['hip_ext_br'], valid['torso_flexion_br'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(valid['hip_ext_br'].min(), valid['hip_ext_br'].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, alpha=0.8)

        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
        cbar.set_label('Pitch Speed (mph)', fontsize=10)
        ax.set_xlabel('Rear Hip Extension at BR (deg)', fontsize=12)
        ax.set_ylabel('Trunk Forward Lean at BR (deg)', fontsize=12)
        ax.set_title(f'Hip Ext at BR vs Trunk Lean at BR\n'
                     f'r={r_p:.3f} (p={pval:.3g}), n={len(valid)}',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"[Scatter 2] Hip Ext BR vs Trunk Lean BR: r={r_p:.3f}, p={pval:.3g}, n={len(valid)}")

    fig.suptitle('Rear Hip Extension vs Trunk Forward Lean at Ball Release',
                 fontsize=14, fontweight='bold', y=1.02)
    out_path = IMG_DIR / 'hip_ext_vs_trunk_lean_scatter.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    out_paths['scatter_combined'] = out_path
    return out_paths


def create_time_series_plot(angles: pd.DataFrame, metrics: pd.DataFrame) -> Path:
    """Time-series: rear hip extension for different speed groups aligned to FP.

    All speed groups on the SAME chart with event markers for FP, MER, BR.
    """
    speeds = metrics['pitch_speed_mph']
    if speeds.empty:
        return None
    q1, q3 = np.percentile(speeds.dropna(), [25, 75])

    groups = [
        (metrics['pitch_speed_mph'] <= q1,
         f'Low  (≤{q1:.1f} mph, n={{n}})', '#2196F3'),
        ((metrics['pitch_speed_mph'] > q1) & (metrics['pitch_speed_mph'] < q3),
         f'Mid  ({q1:.1f}-{q3:.1f} mph, n={{n}})', '#FF9800'),
        (metrics['pitch_speed_mph'] >= q3,
         f'High (≥{q3:.1f} mph, n={{n}})', '#4CAF50'),
    ]

    # Use 0-100% normalised time from FP to BR
    time_grid = np.linspace(-200, 200, 400)  # ms around FP

    fig, ax = plt.subplots(figsize=(10, 6))

    for mask, label_tmpl, color in groups:
        sel = metrics[mask]
        if sel.empty:
            continue
        curves = []
        br_offsets = []
        mer_offsets = []
        for sp in sel['session_pitch']:
            g = angles[angles['session_pitch'] == sp]
            if g.empty:
                continue
            fp_time = g['fp_100_time'].iloc[0]
            br_time = g['BR_time'].iloc[0]
            mer_time = g['MER_time'].iloc[0] if 'MER_time' in g.columns else np.nan
            if pd.isna(fp_time):
                continue
            t_ms = (g['time'].values - fp_time) * 1000.0
            y = g['rear_hip_angle_x'].values
            if np.sum(np.isfinite(t_ms)) < 10 or np.sum(np.isfinite(y)) < 10:
                continue
            try:
                y_interp = np.interp(time_grid, t_ms, y)
                curves.append(y_interp)
                if not pd.isna(br_time):
                    br_offsets.append((br_time - fp_time) * 1000.0)
                if not pd.isna(mer_time):
                    mer_offsets.append((mer_time - fp_time) * 1000.0)
            except Exception:
                continue
        if curves:
            arr = np.vstack(curves)
            mean_curve = np.nanmean(arr, axis=0)
            std_curve = np.nanstd(arr, axis=0)
            n = len(curves)
            label = label_tmpl.format(n=n)
            ax.plot(time_grid, mean_curve, color=color, linewidth=2.5, label=label)
            ax.fill_between(time_grid, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.15)

    # Event markers
    ax.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='FP (Foot Plant)')

    # Typical BR offset (global average)
    all_br = []
    for sp in metrics['session_pitch']:
        g = angles[angles['session_pitch'] == sp]
        if g.empty:
            continue
        fp_t = g['fp_100_time'].iloc[0]
        br_t = g['BR_time'].iloc[0]
        if not pd.isna(fp_t) and not pd.isna(br_t):
            all_br.append((br_t - fp_t) * 1000.0)
    if all_br:
        avg_br_offset = np.nanmean(all_br)
        ax.axvline(avg_br_offset, color='red', linestyle=':', linewidth=1.5, alpha=0.7,
                   label=f'Avg BR ({avg_br_offset:.0f} ms)')

    # Typical MER offset
    all_mer = []
    for sp in metrics['session_pitch']:
        g = angles[angles['session_pitch'] == sp]
        if g.empty:
            continue
        fp_t = g['fp_100_time'].iloc[0]
        mer_t = g['MER_time'].iloc[0] if 'MER_time' in g.columns else np.nan
        if not pd.isna(fp_t) and not pd.isna(mer_t):
            all_mer.append((mer_t - fp_t) * 1000.0)
    if all_mer:
        avg_mer_offset = np.nanmean(all_mer)
        ax.axvline(avg_mer_offset, color='purple', linestyle='-.', linewidth=1.5, alpha=0.7,
                   label=f'Avg MER ({avg_mer_offset:.0f} ms)')

    ax.set_xlabel('Time from Foot Plant (ms)', fontsize=13)
    ax.set_ylabel('Rear Hip Extension (deg)', fontsize=13)
    ax.set_title('Rear Hip Extension Time Series by Speed Group\n(Mean ± SD, aligned to Foot Plant)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    out_path = IMG_DIR / 'hip_extension_time_series_by_speed.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    return out_path


def print_summary(metrics: pd.DataFrame):
    """Print correlation summary."""
    print("\n" + "="*60)
    print("CORRELATION SUMMARY")
    print("="*60)

    pairs = [
        ('hip_ext_fp', 'torso_flexion_br', 'Hip Ext at FP vs Trunk Lean at BR'),
        ('hip_ext_br', 'torso_flexion_br', 'Hip Ext at BR vs Trunk Lean at BR'),
        ('hip_ext_fp', 'pitch_speed_mph', 'Hip Ext at FP vs Pitch Speed'),
        ('hip_ext_br', 'pitch_speed_mph', 'Hip Ext at BR vs Pitch Speed'),
        ('torso_flexion_br', 'pitch_speed_mph', 'Trunk Lean at BR vs Pitch Speed'),
    ]

    for col1, col2, label in pairs:
        valid = metrics[[col1, col2]].dropna()
        if len(valid) >= 10:
            r, pval = pearsonr(valid[col1], valid[col2])
            rho, _ = spearmanr(valid[col1], valid[col2])
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
            print(f"  {label}: r={r:.3f}, p={pval:.3g} {sig}, rho={rho:.3f}, n={len(valid)}")
        else:
            print(f"  {label}: insufficient data (n={len(valid)})")

    # Descriptive stats
    print("\nDESCRIPTIVE STATS")
    print("-"*40)
    for col, label in [('hip_ext_fp', 'Hip Ext at FP (deg)'),
                        ('hip_ext_br', 'Hip Ext at BR (deg)'),
                        ('torso_flexion_fp', 'Trunk Lean at FP (deg)'),
                        ('torso_flexion_br', 'Trunk Lean at BR (deg)')]:
        vals = metrics[col].dropna()
        print(f"  {label}: {vals.mean():.1f} ± {vals.std():.1f} (range {vals.min():.1f} to {vals.max():.1f})")


def main():
    print('Loading data...')
    angles, _ = load_data()
    print(f"Angles: {len(angles):,} rows from {angles['session_pitch'].nunique()} pitches")

    print('Computing per-pitch metrics...')
    metrics = compute_per_pitch_metrics(angles)
    print(f"Computed metrics for {len(metrics)} pitches")

    print('\nCreating scatter plots (hip ext vs trunk lean)...')
    scatter_paths = create_scatter_plots(metrics)
    for k, p in scatter_paths.items():
        print(f"  Saved: {p}")

    print('\nCreating time-series plot (hip ext by speed group)...')
    ts_path = create_time_series_plot(angles, metrics)
    if ts_path:
        print(f"  Saved: {ts_path}")

    print_summary(metrics)
    print('\nDone.')


if __name__ == '__main__':
    main()
