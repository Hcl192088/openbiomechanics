#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ground Reaction Force and Knee Extension Velocity Combinations Analysis

Analyzing pitch speed for three combinations:
1. Top 25% GRF + Bottom 25% Knee Extension Velocity
2. Top 25% GRF + Top 25% Knee Extension Velocity
3. Bottom 25% GRF + Top 25% Knee Extension Velocity

GRF: lead_grf_mag_max (lead leg ground reaction force magnitude)
Knee Extension: lead_knee_extension_angular_velo_max
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind

warnings.filterwarnings('ignore')

# Plot style
plt.style.use('seaborn-v0_8')
sns.set_palette('deep')
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[2]
PITCH_DIR = ROOT
DATA_DIR = PITCH_DIR / 'data'
IMG_DIR = PITCH_DIR / 'imgs'
IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    """Load POI metrics data."""
    poi_path = DATA_DIR / 'poi' / 'poi_metrics.csv'
    if not poi_path.exists():
        raise FileNotFoundError(f"POI data not found at {poi_path}")
    
    df = pd.read_csv(poi_path)
    return df


def analyze_combinations(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Analyze three combinations of GRF and knee extension velocity.
    
    Returns:
    - combined_df: DataFrame with group labels
    - stats_dict: Dictionary with statistics for each group
    """
    # Key variables
    grf_col = 'lead_grf_mag_max'
    knee_col = 'lead_knee_extension_angular_velo_max'
    speed_col = 'pitch_speed_mph'
    
    # Filter valid data
    valid_df = df[[grf_col, knee_col, speed_col]].dropna()
    print(f"Valid data: {len(valid_df)} pitches")
    
    # Calculate quartiles
    grf_q25 = valid_df[grf_col].quantile(0.25)
    grf_q75 = valid_df[grf_col].quantile(0.75)
    knee_q25 = valid_df[knee_col].quantile(0.25)
    knee_q75 = valid_df[knee_col].quantile(0.75)
    
    print(f"\nGRF Quartiles:")
    print(f"  Q25: {grf_q25:.1f} N")
    print(f"  Q75: {grf_q75:.1f} N")
    print(f"\nKnee Extension Velocity Quartiles:")
    print(f"  Q25: {knee_q25:.1f} deg/s")
    print(f"  Q75: {knee_q75:.1f} deg/s")
    
    # Create groups
    # Group 1: Top 25% GRF + Bottom 25% Knee Extension
    group1_mask = (valid_df[grf_col] >= grf_q75) & (valid_df[knee_col] <= knee_q25)
    # Group 2: Top 25% GRF + Top 25% Knee Extension
    group2_mask = (valid_df[grf_col] >= grf_q75) & (valid_df[knee_col] >= knee_q75)
    # Group 3: Bottom 25% GRF + Top 25% Knee Extension
    group3_mask = (valid_df[grf_col] <= grf_q25) & (valid_df[knee_col] >= knee_q75)
    
    # Assign group labels
    valid_df = valid_df.copy()
    valid_df['group'] = 'Other'
    valid_df.loc[group1_mask, 'group'] = 'High GRF + Low Knee Ext'
    valid_df.loc[group2_mask, 'group'] = 'High GRF + High Knee Ext'
    valid_df.loc[group3_mask, 'group'] = 'Low GRF + High Knee Ext'
    
    # Calculate statistics for each group
    stats_dict = {}
    for group_name in ['High GRF + Low Knee Ext', 'High GRF + High Knee Ext', 'Low GRF + High Knee Ext']:
        group_data = valid_df[valid_df['group'] == group_name][speed_col]
        stats_dict[group_name] = {
            'n': len(group_data),
            'mean': group_data.mean(),
            'std': group_data.std(),
            'median': group_data.median(),
            'min': group_data.min(),
            'max': group_data.max()
        }
    
    return valid_df, stats_dict


def perform_posthoc_tests(combined_df: pd.DataFrame, stats_dict: dict):
    """Perform pairwise t-tests between groups."""
    speed_col = 'pitch_speed_mph'
    groups = list(stats_dict.keys())
    
    print("\n" + "="*80)
    print("POST-HOC PAIRWISE COMPARISONS (Independent t-tests)")
    print("="*80)
    
    # Create all pairwise combinations
    comparisons = []
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            group1_name = groups[i]
            group2_name = groups[j]
            
            group1_data = combined_df[combined_df['group'] == group1_name][speed_col].values
            group2_data = combined_df[combined_df['group'] == group2_name][speed_col].values
            
            # Perform t-test
            t_stat, p_val = ttest_ind(group1_data, group2_data)
            
            # Calculate mean difference
            mean_diff = stats_dict[group1_name]['mean'] - stats_dict[group2_name]['mean']
            
            # Calculate effect size (Cohen's d)
            pooled_std = np.sqrt(((len(group1_data)-1)*np.var(group1_data, ddof=1) + 
                                   (len(group2_data)-1)*np.var(group2_data, ddof=1)) / 
                                  (len(group1_data) + len(group2_data) - 2))
            cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
            
            # Determine significance level
            if p_val < 0.001:
                sig = "***"
                sig_text = "極顯著"
            elif p_val < 0.01:
                sig = "**"
                sig_text = "非常顯著"
            elif p_val < 0.05:
                sig = "*"
                sig_text = "顯著"
            else:
                sig = "ns"
                sig_text = "不顯著"
            
            comparisons.append({
                'group1': group1_name,
                'group2': group2_name,
                'mean_diff': mean_diff,
                't_stat': t_stat,
                'p_val': p_val,
                'cohens_d': cohens_d,
                'sig': sig,
                'sig_text': sig_text
            })
            
            print(f"\n{group1_name} vs {group2_name}:")
            print(f"  平均差異: {mean_diff:.2f} mph")
            print(f"  t統計量: {t_stat:.3f}")
            print(f"  p值: {p_val:.4f} {sig}")
            print(f"  效果量 (Cohen's d): {cohens_d:.3f}")
            print(f"  結論: {sig_text}")
    
    return comparisons


def print_statistics(stats_dict: dict):
    """Print statistics summary."""
    print("\n" + "="*80)
    print("PITCH SPEED STATISTICS BY GROUP")
    print("="*80)
    
    for group_name, stats in stats_dict.items():
        print(f"\n{group_name}:")
        print(f"  N:      {stats['n']}")
        print(f"  Mean:   {stats['mean']:.2f} mph")
        print(f"  SD:     {stats['std']:.2f} mph")
        print(f"  Median: {stats['median']:.2f} mph")
        print(f"  Range:  {stats['min']:.1f} - {stats['max']:.1f} mph")
    
    # ANOVA test
    print("\n" + "-"*80)
    print("Statistical Comparison (ANOVA)")
    print("-"*80)
    group_names = list(stats_dict.keys())
    if len(group_names) >= 2:
        print(f"Comparing: {', '.join(group_names)}")
        print(f"Null hypothesis: All groups have equal mean pitch speed")


def create_scatter_plot(combined_df: pd.DataFrame) -> Path:
    """Create scatter plot showing GRF vs Knee Extension colored by group."""
    grf_col = 'lead_grf_mag_max'
    knee_col = 'lead_knee_extension_angular_velo_max'
    speed_col = 'pitch_speed_mph'
    
    # Filter only the three groups
    plot_df = combined_df[combined_df['group'] != 'Other'].copy()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Define colors for each group
    colors = {
        'High GRF + Low Knee Ext': '#E74C3C',  # Red
        'High GRF + High Knee Ext': '#27AE60',  # Green
        'Low GRF + High Knee Ext': '#3498DB'   # Blue
    }
    
    # Plot each group
    for group_name, color in colors.items():
        group_data = plot_df[plot_df['group'] == group_name]
        if len(group_data) > 0:
            scatter = ax.scatter(
                group_data[grf_col],
                group_data[knee_col],
                c=group_data[speed_col],
                cmap='RdYlGn',
                s=100,
                alpha=0.7,
                edgecolors='white',
                linewidth=1.5,
                label=f'{group_name} (n={len(group_data)})',
                marker='o' if 'High GRF' in group_name else 's'
            )
    
    # Add quartile lines
    grf_q25 = combined_df[grf_col].quantile(0.25)
    grf_q75 = combined_df[grf_col].quantile(0.75)
    knee_q25 = combined_df[knee_col].quantile(0.25)
    knee_q75 = combined_df[knee_col].quantile(0.75)
    
    ax.axvline(grf_q25, color='gray', linestyle='--', alpha=0.5, linewidth=1, label='GRF Q25/Q75')
    ax.axvline(grf_q75, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(knee_q25, color='gray', linestyle=':', alpha=0.5, linewidth=1, label='Knee Ext Q25/Q75')
    ax.axhline(knee_q75, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Pitch Speed (mph)', fontsize=12)
    
    ax.set_xlabel('Lead Leg GRF Magnitude (N)', fontsize=13)
    ax.set_ylabel('Lead Knee Extension Angular Velocity (deg/s)', fontsize=13)
    ax.set_title('Ground Reaction Force vs Knee Extension Velocity\nGrouped by Quartile Combinations',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    out_path = IMG_DIR / 'grf_knee_extension_combinations_scatter.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    return out_path


def create_boxplot(combined_df: pd.DataFrame, stats_dict: dict) -> Path:
    """Create boxplot comparing pitch speeds across groups."""
    speed_col = 'pitch_speed_mph'
    
    # Filter only the three groups
    plot_df = combined_df[combined_df['group'] != 'Other'].copy()
    
    # Order groups by mean speed
    group_order = sorted(stats_dict.keys(), key=lambda x: stats_dict[x]['mean'], reverse=True)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Create boxplot
    bp = ax.boxplot(
        [plot_df[plot_df['group'] == g][speed_col].values for g in group_order],
        labels=[f"{g}\n(n={stats_dict[g]['n']})" for g in group_order],
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker='D', markerfacecolor='red', markersize=8, label='Mean'),
        medianprops=dict(color='black', linewidth=2),
        boxprops=dict(facecolor='lightblue', alpha=0.7),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5)
    )
    
    # Add mean values as text
    for i, group_name in enumerate(group_order, 1):
        mean_val = stats_dict[group_name]['mean']
        ax.text(i, mean_val, f'{mean_val:.1f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Pitch Speed (mph)', fontsize=13)
    ax.set_title('Pitch Speed Distribution by GRF and Knee Extension Combinations',
                 fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Statistical comparison
    group_data = [plot_df[plot_df['group'] == g][speed_col].values for g in group_order]
    if len(group_data) == 3:
        try:
            f_stat, p_val = stats.f_oneway(*group_data)
            ax.text(0.5, 0.98, f'ANOVA: F={f_stat:.2f}, p={p_val:.4f}',
                   transform=ax.transAxes, ha='center', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=11)
        except:
            pass
    
    out_path = IMG_DIR / 'grf_knee_extension_combinations_boxplot.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    return out_path


def create_comparison_barplot(stats_dict: dict) -> Path:
    """Create bar plot comparing mean speeds with error bars."""
    groups = list(stats_dict.keys())
    means = [stats_dict[g]['mean'] for g in groups]
    stds = [stats_dict[g]['std'] for g in groups]
    ns = [stats_dict[g]['n'] for g in groups]
    
    # Calculate standard errors
    ses = [stds[i] / np.sqrt(ns[i]) for i in range(len(groups))]
    
    # Sort by mean speed
    sorted_indices = np.argsort(means)[::-1]
    groups = [groups[i] for i in sorted_indices]
    means = [means[i] for i in sorted_indices]
    ses = [ses[i] for i in sorted_indices]
    ns = [ns[i] for i in sorted_indices]
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Create bars
    colors = ['#27AE60', '#F39C12', '#3498DB']
    bars = ax.bar(range(len(groups)), means, yerr=ses, capsize=10,
                   color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for i, (bar, mean, n) in enumerate(zip(bars, means, ns)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{mean:.2f} mph\n(n={n})',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylabel('Mean Pitch Speed (mph)', fontsize=13)
    ax.set_title('Mean Pitch Speed Comparison Across GRF-Knee Extension Groups\n(Error bars: ±1 SEM)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Set y-axis limits with some padding
    y_min = min(means) - max(ses) - 2
    y_max = max(means) + max(ses) + 2
    ax.set_ylim([y_min, y_max])
    
    out_path = IMG_DIR / 'grf_knee_extension_combinations_barplot.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    return out_path


def export_group_samples(combined_df: pd.DataFrame, df: pd.DataFrame):
    """Export sample pitches from each group with their metadata."""
    print("\n" + "="*80)
    print("SAMPLE PITCHES FROM EACH GROUP")
    print("="*80)
    
    grf_col = 'lead_grf_mag_max'
    knee_col = 'lead_knee_extension_angular_velo_max'
    speed_col = 'pitch_speed_mph'
    
    for group_name in ['High GRF + Low Knee Ext', 'High GRF + High Knee Ext', 'Low GRF + High Knee Ext']:
        group_data = combined_df[combined_df['group'] == group_name].copy()
        if len(group_data) == 0:
            continue
            
        # Merge with original df to get session_pitch
        group_data = group_data.merge(
            df[['lead_grf_mag_max', 'lead_knee_extension_angular_velo_max', 'pitch_speed_mph', 'session_pitch']],
            on=[grf_col, knee_col, speed_col],
            how='left'
        )
        
        print(f"\n{group_name} (n={len(group_data)}):")
        print("-" * 60)
        
        # Show top 5 samples sorted by speed
        samples = group_data.nlargest(min(5, len(group_data)), speed_col)
        for idx, row in samples.iterrows():
            print(f"  {row['session_pitch']}: {row[speed_col]:.1f} mph, "
                  f"GRF={row[grf_col]:.0f}N, KneeExt={row[knee_col]:.0f}°/s")
    
    # Return Low GRF + High Knee Ext samples for visualization
    low_grf_high_knee = combined_df[combined_df['group'] == 'Low GRF + High Knee Ext'].copy()
    low_grf_high_knee = low_grf_high_knee.merge(
        df[['lead_grf_mag_max', 'lead_knee_extension_angular_velo_max', 'pitch_speed_mph', 'session_pitch']],
        on=[grf_col, knee_col, speed_col],
        how='left'
    )
    
    return low_grf_high_knee


def main():
    print('='*80)
    print('GRF and Knee Extension Velocity Combinations Analysis')
    print('='*80)
    
    print('\nLoading data...')
    df = load_data()
    print(f"Total pitches: {len(df)}")
    
    print('\nAnalyzing combinations...')
    combined_df, stats_dict = analyze_combinations(df)
    
    print_statistics(stats_dict)
    
    print('\nPerforming post-hoc tests...')
    comparisons = perform_posthoc_tests(combined_df, stats_dict)
    
    # Export sample pitches
    low_grf_samples = export_group_samples(combined_df, df)
    
    print('\n\nCreating visualizations...')
    
    print('  - Scatter plot...')
    scatter_path = create_scatter_plot(combined_df)
    print(f'    Saved: {scatter_path}')
    
    print('  - Box plot...')
    box_path = create_boxplot(combined_df, stats_dict)
    print(f'    Saved: {box_path}')
    
    print('  - Bar plot...')
    bar_path = create_comparison_barplot(stats_dict)
    print(f'    Saved: {bar_path}')
    
    print('\n' + '='*80)
    print('Analysis complete!')
    print('='*80)
    
    return low_grf_samples


if __name__ == '__main__':
    low_grf_samples = main()
    
    # Save low GRF samples to CSV for visualization
    if low_grf_samples is not None and len(low_grf_samples) > 0:
        output_csv = DATA_DIR / 'low_grf_high_knee_samples.csv'
        low_grf_samples.to_csv(output_csv, index=False)
        print(f"\nLow GRF + High Knee Ext samples saved to: {output_csv}")
