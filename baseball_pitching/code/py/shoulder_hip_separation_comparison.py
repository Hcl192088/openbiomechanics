import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
import os

def load_data():
    """Load pitching data including joint angles and metadata"""
    # Load metadata (contains pitch speed)
    metadata_path = 'baseball_pitching/data/metadata.csv'
    metadata = pd.read_csv(metadata_path)
    
    # Load joint angles
    joint_angles_path = 'baseball_pitching/data/full_sig/joint_angles.csv'
    joint_angles = pd.read_csv(joint_angles_path)
    
    return metadata, joint_angles

def calculate_shoulder_hip_separation_metrics(joint_angles):
    """Calculate shoulder-hip separation maximum and combined metric"""
    results = []
    
    # Group by session_pitch to process each pitch separately
    for session_pitch, group in joint_angles.groupby('session_pitch'):
        # Calculate shoulder-hip separation (torso_pelvis_angle_z represents shoulder-hip separation)
        shoulder_hip_sep = group['torso_pelvis_angle_z'].values
        
        # Get shoulder horizontal abduction (shoulder_angle_x represents horizontal abduction)
        shoulder_horizontal_abd = group['shoulder_angle_x'].values
        
        # Find maximum shoulder-hip separation
        max_shoulder_hip_sep = np.max(np.abs(shoulder_hip_sep))
        
        # Calculate combined metric at foot plant (fp)
        # Find foot plant time (fp_100_time)
        fp_time = group['fp_100_time'].iloc[0]
        if not pd.isna(fp_time):
            # Find the closest time point to foot plant
            time_diff = np.abs(group['time'] - fp_time)
            fp_idx = np.argmin(time_diff)
            
            # Get shoulder-hip separation at foot plant
            shoulder_hip_sep_fp = shoulder_hip_sep[fp_idx]
            # Get shoulder horizontal abduction at foot plant
            shoulder_horizontal_abd_fp = shoulder_horizontal_abd[fp_idx]
            
            # Combined metric: shoulder-hip separation + shoulder horizontal abduction
            combined_metric = shoulder_hip_sep_fp + shoulder_horizontal_abd_fp
        else:
            combined_metric = np.nan
        
        results.append({
            'session_pitch': session_pitch,
            'max_shoulder_hip_separation': max_shoulder_hip_sep,
            'combined_metric_fp': combined_metric
        })
    
    return pd.DataFrame(results)

def perform_correlation_analysis(merged_data):
    """Perform correlation analysis and significance testing"""
    # Remove NaN values
    clean_data = merged_data.dropna(subset=['pitch_speed_mph', 'max_shoulder_hip_separation', 'combined_metric_fp'])
    
    # Calculate correlations
    corr_max_sep, p_val_max_sep = pearsonr(clean_data['pitch_speed_mph'], clean_data['max_shoulder_hip_separation'])
    corr_combined, p_val_combined = pearsonr(clean_data['pitch_speed_mph'], clean_data['combined_metric_fp'])
    
    return {
        'max_separation': {
            'correlation': corr_max_sep,
            'p_value': p_val_max_sep,
            'significant': p_val_max_sep < 0.05
        },
        'combined_metric': {
            'correlation': corr_combined,
            'p_value': p_val_combined,
            'significant': p_val_combined < 0.05
        },
        'clean_data': clean_data
    }

def create_scatter_plots(analysis_results):
    """Create scatter plots with correlation information"""
    clean_data = analysis_results['clean_data']
    
    # Set up the plot style
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Maximum Shoulder-Hip Separation vs Pitch Speed
    ax1.scatter(clean_data['max_shoulder_hip_separation'], clean_data['pitch_speed_mph'], 
                alpha=0.6, color='blue', s=50)
    
    # Add trend line
    z1 = np.polyfit(clean_data['max_shoulder_hip_separation'], clean_data['pitch_speed_mph'], 1)
    p1 = np.poly1d(z1)
    ax1.plot(clean_data['max_shoulder_hip_separation'], p1(clean_data['max_shoulder_hip_separation']), 
             "r--", alpha=0.8, linewidth=2)
    
    # Add correlation and significance info
    corr1 = analysis_results['max_separation']['correlation']
    p_val1 = analysis_results['max_separation']['p_value']
    sig1 = analysis_results['max_separation']['significant']
    sig_text1 = "Significant" if sig1 else "Not Significant"
    
    ax1.set_xlabel('Maximum Shoulder-Hip Separation (degrees)', fontsize=12)
    ax1.set_ylabel('Pitch Speed (mph)', fontsize=12)
    ax1.set_title(f'Maximum Shoulder-Hip Separation vs Pitch Speed\nr = {corr1:.3f}, p = {p_val1:.3f}\n{sig_text1}', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Combined Metric vs Pitch Speed
    ax2.scatter(clean_data['combined_metric_fp'], clean_data['pitch_speed_mph'], 
                alpha=0.6, color='green', s=50)
    
    # Add trend line
    z2 = np.polyfit(clean_data['combined_metric_fp'], clean_data['pitch_speed_mph'], 1)
    p2 = np.poly1d(z2)
    ax2.plot(clean_data['combined_metric_fp'], p2(clean_data['combined_metric_fp']), 
             "r--", alpha=0.8, linewidth=2)
    
    # Add correlation and significance info
    corr2 = analysis_results['combined_metric']['correlation']
    p_val2 = analysis_results['combined_metric']['p_value']
    sig2 = analysis_results['combined_metric']['significant']
    sig_text2 = "Significant" if sig2 else "Not Significant"
    
    ax2.set_xlabel('Shoulder-Hip Separation + Shoulder Horizontal Abd (degrees)', fontsize=12)
    ax2.set_ylabel('Pitch Speed (mph)', fontsize=12)
    ax2.set_title(f'Combined Metric vs Pitch Speed\nr = {corr2:.3f}, p = {p_val2:.3f}\n{sig_text2}', 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('baseball_pitching/imgs/shoulder_hip_separation_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def print_summary(analysis_results):
    """Print summary of the analysis"""
    print("="*60)
    print("SHOULDER-HIP SEPARATION ANALYSIS SUMMARY")
    print("="*60)
    
    max_sep = analysis_results['max_separation']
    combined = analysis_results['combined_metric']
    
    print(f"\n1. Maximum Shoulder-Hip Separation:")
    print(f"   Correlation with Pitch Speed: r = {max_sep['correlation']:.4f}")
    print(f"   P-value: {max_sep['p_value']:.4f}")
    print(f"   Statistical Significance: {'YES' if max_sep['significant'] else 'NO'}")
    
    print(f"\n2. Combined Metric (Shoulder-Hip Sep + Shoulder Horizontal Abd):")
    print(f"   Correlation with Pitch Speed: r = {combined['correlation']:.4f}")
    print(f"   P-value: {combined['p_value']:.4f}")
    print(f"   Statistical Significance: {'YES' if combined['significant'] else 'NO'}")
    
    # Determine which metric is better
    abs_corr_max = abs(max_sep['correlation'])
    abs_corr_combined = abs(combined['correlation'])
    
    if abs_corr_combined > abs_corr_max:
        better_metric = "Combined Metric"
        improvement = abs_corr_combined - abs_corr_max
    else:
        better_metric = "Maximum Shoulder-Hip Separation"
        improvement = abs_corr_max - abs_corr_combined
    
    print(f"\n3. Comparison:")
    print(f"   Better predictor: {better_metric}")
    print(f"   Improvement in correlation: {improvement:.4f}")
    
    print(f"\n4. Sample Size: {len(analysis_results['clean_data'])} pitches")
    print("="*60)

def main():
    """Main analysis function"""
    print("Loading data...")
    metadata, joint_angles = load_data()
    
    print("Calculating shoulder-hip separation metrics...")
    metrics_df = calculate_shoulder_hip_separation_metrics(joint_angles)
    
    print("Merging with metadata...")
    merged_data = pd.merge(metrics_df, metadata[['session_pitch', 'pitch_speed_mph']], 
                          on='session_pitch', how='inner')
    
    print("Performing correlation analysis...")
    analysis_results = perform_correlation_analysis(merged_data)
    
    print("Creating scatter plots...")
    create_scatter_plots(analysis_results)
    
    print("Analysis complete!")
    print_summary(analysis_results)

if __name__ == "__main__":
    main() 