#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rear Leg Knee and Hip Flexion vs Pitch Velocity Analysis
分析後腳knee和hip flexion與投球速度的關係
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

def load_data():
    """載入關節角度和元數據"""
    print("Loading joint angles and metadata...")
    
    # Load joint angles data
    joint_angles = pd.read_csv('../../data/full_sig/joint_angles.csv')
    
    # Load metadata
    metadata = pd.read_csv('../../data/metadata.csv')
    
    # Merge data
    data = joint_angles.merge(
        metadata[['session_pitch', 'pitch_speed_mph']], 
        on='session_pitch', 
        how='left'
    )
    
    # Filter valid data
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"Loaded {len(data)} data points from {data['session_pitch'].nunique()} pitches")
    print(f"Pitch speed range: {data['pitch_speed_mph'].min():.1f} - {data['pitch_speed_mph'].max():.1f} mph")
    
    return data

def extract_key_metrics(data):
    """提取關鍵時間點的後腳knee和hip flexion數據"""
    print("Extracting key metrics at foot plant and ball release...")
    
    metrics = []
    
    for session_pitch in data['session_pitch'].unique():
        pitch_data = data[data['session_pitch'] == session_pitch].copy()
        
        if len(pitch_data) == 0:
            continue
            
        # Get pitch info
        pitch_speed = pitch_data['pitch_speed_mph'].iloc[0]
        
        # Get key time points
        fp_time = pitch_data['fp_100_time'].iloc[0]  # Foot plant
        br_time = pitch_data['BR_time'].iloc[0]      # Ball release
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
            
        # Find closest time indices
        fp_idx = np.argmin(np.abs(pitch_data['time'] - fp_time))
        br_idx = np.argmin(np.abs(pitch_data['time'] - br_time))
        
        # Extract rear leg metrics at foot plant
        rear_knee_fp = pitch_data['rear_knee_angle_x'].iloc[fp_idx]  # Flexion (+)
        rear_hip_fp = pitch_data['rear_hip_angle_x'].iloc[br_idx]    # Extension (+), so -value = flexion
        
        # Extract rear leg metrics at ball release
        rear_knee_br = pitch_data['rear_knee_angle_x'].iloc[br_idx]
        rear_hip_br = pitch_data['rear_hip_angle_x'].iloc[br_idx]
        
        # Calculate maximum flexion during pitch
        rear_knee_max = np.max(pitch_data['rear_knee_angle_x'].dropna())
        rear_hip_min = np.min(pitch_data['rear_hip_angle_x'].dropna())  # Min extension = max flexion
        
        metrics.append({
            'session_pitch': session_pitch,
            'pitch_speed_mph': pitch_speed,
            'rear_knee_flexion_fp': rear_knee_fp,
            'rear_hip_extension_fp': rear_hip_fp,
            'rear_hip_flexion_fp': -rear_hip_fp,  # Convert to flexion
            'rear_knee_flexion_br': rear_knee_br,
            'rear_hip_extension_br': rear_hip_br,
            'rear_hip_flexion_br': -rear_hip_br,  # Convert to flexion
            'rear_knee_max_flexion': rear_knee_max,
            'rear_hip_max_flexion': -rear_hip_min  # Convert to flexion
        })
    
    metrics_df = pd.DataFrame(metrics)
    print(f"Extracted metrics for {len(metrics_df)} pitches")
    
    return metrics_df

def create_scatter_plots(metrics_df):
    """創建散布圖顯示關係"""
    print("Creating scatter plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Rear Leg Kinematics vs Pitch Velocity', fontsize=16, fontweight='bold')
    
    # Rear knee flexion plots
    variables = [
        ('rear_knee_flexion_fp', 'Rear Knee Flexion at Foot Plant (deg)'),
        ('rear_knee_flexion_br', 'Rear Knee Flexion at Ball Release (deg)'),
        ('rear_knee_max_flexion', 'Maximum Rear Knee Flexion (deg)'),
        ('rear_hip_flexion_fp', 'Rear Hip Flexion at Foot Plant (deg)'),
        ('rear_hip_flexion_br', 'Rear Hip Flexion at Ball Release (deg)'),
        ('rear_hip_max_flexion', 'Maximum Rear Hip Flexion (deg)')
    ]
    
    correlations = []
    
    for i, (var, title) in enumerate(variables):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        # Remove NaN values
        valid_data = metrics_df[['pitch_speed_mph', var]].dropna()
        
        if len(valid_data) < 10:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            continue
        
        x = valid_data['pitch_speed_mph']
        y = valid_data[var]
        
        # Create scatter plot
        ax.scatter(x, y, alpha=0.6, s=50)
        
        # Add trend line
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), "r--", alpha=0.8, linewidth=2)
        
        # Calculate correlation
        corr, p_val = pearsonr(x, y)
        correlations.append({
            'variable': var,
            'correlation': corr,
            'p_value': p_val,
            'n_samples': len(valid_data)
        })
        
        # Set labels and title
        ax.set_xlabel('Pitch Speed (mph)')
        ax.set_ylabel(title.split(' (')[0])
        ax.set_title(f'{title}\nr = {corr:.3f}, p = {p_val:.3f}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../../imgs/rear_leg_velocity_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return correlations

def create_time_series_plots(data, metrics_df):
    """創建時序圖顯示投球過程中的角度變化"""
    print("Creating time series plots...")
    
    # Select representative pitches from different speed ranges
    speed_ranges = [
        (metrics_df['pitch_speed_mph'] < 85, 'Slow (<85 mph)', 'blue'),
        ((metrics_df['pitch_speed_mph'] >= 85) & (metrics_df['pitch_speed_mph'] < 92), 'Medium (85-92 mph)', 'green'),
        (metrics_df['pitch_speed_mph'] >= 92, 'Fast (≥92 mph)', 'red')
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Rear Leg Kinematics Throughout Pitching Motion', fontsize=16, fontweight='bold')
    
    for speed_mask, speed_label, color in speed_ranges:
        if not speed_mask.any():
            continue
            
        # Get sample pitches from this speed range
        sample_pitches = metrics_df[speed_mask]['session_pitch'].sample(min(5, speed_mask.sum()), random_state=42)
        
        for session_pitch in sample_pitches:
            pitch_data = data[data['session_pitch'] == session_pitch].copy()
            
            if len(pitch_data) == 0:
                continue
            
            # Normalize time to foot plant
            fp_time = pitch_data['fp_100_time'].iloc[0]
            br_time = pitch_data['BR_time'].iloc[0]
            
            if pd.isna(fp_time) or pd.isna(br_time):
                continue
                
            time_normalized = (pitch_data['time'] - fp_time) * 1000  # Convert to ms
            
            # Plot rear knee flexion
            axes[0, 0].plot(time_normalized, pitch_data['rear_knee_angle_x'], 
                          color=color, alpha=0.3, linewidth=1)
            
            # Plot rear hip extension (flip to show flexion)
            axes[0, 1].plot(time_normalized, -pitch_data['rear_hip_angle_x'], 
                          color=color, alpha=0.3, linewidth=1)
    
    # Calculate average curves for each speed group
    for speed_mask, speed_label, color in speed_ranges:
        if not speed_mask.any():
            continue
            
        sample_pitches = metrics_df[speed_mask]['session_pitch']
        
        # Collect data for averaging
        knee_curves = []
        hip_curves = []
        
        for session_pitch in sample_pitches:
            pitch_data = data[data['session_pitch'] == session_pitch].copy()
            
            if len(pitch_data) == 0:
                continue
                
            fp_time = pitch_data['fp_100_time'].iloc[0]
            if pd.isna(fp_time):
                continue
                
            time_normalized = (pitch_data['time'] - fp_time) * 1000
            
            # Resample to common time grid
            time_grid = np.linspace(-200, 200, 200)  # -200ms to +200ms around foot plant
            
            if len(time_normalized) > 10:
                knee_interp = np.interp(time_grid, time_normalized, pitch_data['rear_knee_angle_x'])
                hip_interp = np.interp(time_grid, time_normalized, -pitch_data['rear_hip_angle_x'])
                
                knee_curves.append(knee_interp)
                hip_curves.append(hip_interp)
        
        if knee_curves:
            knee_mean = np.mean(knee_curves, axis=0)
            hip_mean = np.mean(hip_curves, axis=0)
            
            axes[1, 0].plot(time_grid, knee_mean, color=color, linewidth=3, label=speed_label)
            axes[1, 1].plot(time_grid, hip_mean, color=color, linewidth=3, label=speed_label)
    
    # Set up plots
    axes[0, 0].set_title('Individual Rear Knee Flexion Curves')
    axes[0, 0].set_xlabel('Time from Foot Plant (ms)')
    axes[0, 0].set_ylabel('Rear Knee Flexion (deg)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axvline(0, color='black', linestyle='--', alpha=0.5, label='Foot Plant')
    
    axes[0, 1].set_title('Individual Rear Hip Flexion Curves')
    axes[0, 1].set_xlabel('Time from Foot Plant (ms)')
    axes[0, 1].set_ylabel('Rear Hip Flexion (deg)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axvline(0, color='black', linestyle='--', alpha=0.5, label='Foot Plant')
    
    axes[1, 0].set_title('Average Rear Knee Flexion by Speed Group')
    axes[1, 0].set_xlabel('Time from Foot Plant (ms)')
    axes[1, 0].set_ylabel('Rear Knee Flexion (deg)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axvline(0, color='black', linestyle='--', alpha=0.5, label='Foot Plant')
    axes[1, 0].legend()
    
    axes[1, 1].set_title('Average Rear Hip Flexion by Speed Group')
    axes[1, 1].set_xlabel('Time from Foot Plant (ms)')
    axes[1, 1].set_ylabel('Rear Hip Flexion (deg)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axvline(0, color='black', linestyle='--', alpha=0.5, label='Foot Plant')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('../../imgs/rear_leg_time_series.png', dpi=300, bbox_inches='tight')
    plt.show()

def statistical_analysis(metrics_df, correlations):
    """進行統計分析"""
    print("\n" + "="*50)
    print("STATISTICAL ANALYSIS RESULTS")
    print("="*50)
    
    # Correlation analysis
    print("\nCorrelation Analysis:")
    print("-" * 30)
    for corr_data in correlations:
        var = corr_data['variable']
        corr = corr_data['correlation']
        p_val = corr_data['p_value']
        n = corr_data['n_samples']
        
        significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        
        print(f"{var}: r = {corr:.3f}, p = {p_val:.3f}{significance} (n = {n})")
    
    # Speed group comparison
    print("\nSpeed Group Comparison:")
    print("-" * 30)
    
    # Define speed groups
    metrics_df['speed_group'] = pd.cut(
        metrics_df['pitch_speed_mph'], 
        bins=[0, 85, 92, 100], 
        labels=['Slow (<85)', 'Medium (85-92)', 'Fast (≥92)']
    )
    
    for var in ['rear_knee_flexion_fp', 'rear_knee_flexion_br', 'rear_hip_flexion_fp', 'rear_hip_flexion_br']:
        print(f"\n{var}:")
        group_stats = metrics_df.groupby('speed_group')[var].agg(['mean', 'std', 'count']).round(2)
        print(group_stats)
        
        # ANOVA test
        groups = [group[var].dropna() for name, group in metrics_df.groupby('speed_group')]
        groups = [g for g in groups if len(g) > 0]
        
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"ANOVA: F = {f_stat:.3f}, p = {p_val:.3f}{significance}")
    
    # Summary statistics
    print(f"\nSummary Statistics:")
    print("-" * 30)
    print(f"Total pitches analyzed: {len(metrics_df)}")
    print(f"Pitch speed range: {metrics_df['pitch_speed_mph'].min():.1f} - {metrics_df['pitch_speed_mph'].max():.1f} mph")
    print(f"Mean pitch speed: {metrics_df['pitch_speed_mph'].mean():.1f} ± {metrics_df['pitch_speed_mph'].std():.1f} mph")
    
    return metrics_df

def write_conclusions(correlations, metrics_df):
    """寫入統計結論到ult_mechanics.md"""
    print("Writing conclusions to ult_mechanics.md...")
    
    # Find strongest correlations
    significant_corr = [c for c in correlations if c['p_value'] < 0.05]
    
    if significant_corr:
        strongest = max(significant_corr, key=lambda x: abs(x['correlation']))
        conclusion = f"Rear leg analysis: {strongest['variable']} shows strongest correlation with velocity (r={strongest['correlation']:.3f}, p<0.05)"
    else:
        conclusion = "Rear leg analysis: No significant correlations found between rear leg kinematics and pitch velocity"
    
    # Read existing content
    try:
        with open('../../ult_mechanics.md', 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        content = "# Ultimate Mechanics Analysis Results\n\n"
    
    # Add new conclusion
    content += f"\n- {conclusion}\n"
    
    # Write back
    with open('../../ult_mechanics.md', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"Conclusion written: {conclusion}")

def main():
    """主函數"""
    print("Rear Leg Kinematics vs Pitch Velocity Analysis")
    print("="*50)
    
    # Load data
    data = load_data()
    
    # Extract key metrics
    metrics_df = extract_key_metrics(data)
    
    # Create visualizations
    correlations = create_scatter_plots(metrics_df)
    create_time_series_plots(data, metrics_df)
    
    # Statistical analysis
    final_metrics = statistical_analysis(metrics_df, correlations)
    
    # Write conclusions
    write_conclusions(correlations, final_metrics)
    
    print("\nAnalysis completed successfully!")
    print("Results saved to:")
    print("- ../../imgs/rear_leg_velocity_scatter.png")
    print("- ../../imgs/rear_leg_time_series.png")
    print("- ../../ult_mechanics.md")

if __name__ == "__main__":
    main()
