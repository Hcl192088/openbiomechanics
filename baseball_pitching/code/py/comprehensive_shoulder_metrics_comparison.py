import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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

def calculate_comprehensive_metrics(joint_angles):
    """Calculate all shoulder-hip separation and shoulder horizontal abduction metrics"""
    results = []
    
    # Group by session_pitch to process each pitch separately
    for session_pitch, group in joint_angles.groupby('session_pitch'):
        # Get event times
        fp_time = group['fp_100_time'].iloc[0]  # Foot plant time
        
        if pd.isna(fp_time):
            continue
            
        # Calculate shoulder-hip separation (torso_pelvis_angle_z represents shoulder-hip separation)
        shoulder_hip_sep = group['torso_pelvis_angle_z'].values
        
        # Get shoulder horizontal abduction (shoulder_angle_x represents horizontal abduction)
        shoulder_horizontal_abd = group['shoulder_angle_x'].values
        
        # Find maximum values during the pitch
        max_shoulder_hip_sep = np.max(np.abs(shoulder_hip_sep))
        
        # For shoulder horizontal abduction, only consider positive values (true abduction)
        # Negative values represent adduction, which is the opposite movement
        positive_shoulder_abd = shoulder_horizontal_abd[shoulder_horizontal_abd > 0]
        if len(positive_shoulder_abd) > 0:
            max_shoulder_horizontal_abd = np.max(positive_shoulder_abd)
        else:
            max_shoulder_horizontal_abd = 0  # If no abduction occurs
            
        max_combined = max_shoulder_hip_sep + max_shoulder_horizontal_abd
        
        # Find values at foot plant (fp_100)
        time_diff = np.abs(group['time'].values - fp_time)
        fp_idx = np.argmin(time_diff)
        
        fp_shoulder_hip_sep = abs(shoulder_hip_sep[fp_idx])
        
        # For foot plant, also use the actual value (could be negative for adduction)
        fp_shoulder_horizontal_abd_raw = shoulder_horizontal_abd[fp_idx]
        fp_shoulder_horizontal_abd = max(0, fp_shoulder_horizontal_abd_raw)  # Only positive values
        
        fp_combined = fp_shoulder_hip_sep + fp_shoulder_horizontal_abd
        
        # Store results
        results.append({
            'session_pitch': session_pitch,
            'max_shoulder_hip_sep': max_shoulder_hip_sep,
            'max_shoulder_horizontal_abd': max_shoulder_horizontal_abd,
            'max_combined': max_combined,
            'fp_shoulder_hip_sep': fp_shoulder_hip_sep,
            'fp_shoulder_horizontal_abd': fp_shoulder_horizontal_abd,
            'fp_combined': fp_combined
        })
    
    return pd.DataFrame(results)

def perform_comprehensive_correlation_analysis(merged_data):
    """Perform correlation analysis for all metrics"""
    metrics = [
        'max_shoulder_hip_sep',
        'max_shoulder_horizontal_abd', 
        'max_combined',
        'fp_shoulder_hip_sep',
        'fp_shoulder_horizontal_abd',
        'fp_combined'
    ]
    
    results = {}
    
    for metric in metrics:
        # Remove NaN values for this specific metric
        clean_data = merged_data.dropna(subset=['pitch_speed_mph', metric])
        
        if len(clean_data) > 0:
            corr, p_val = pearsonr(clean_data['pitch_speed_mph'], clean_data[metric])
            results[metric] = {
                'correlation': corr,
                'p_value': p_val,
                'significant': p_val < 0.05,
                'sample_size': len(clean_data),
                'clean_data': clean_data
            }
        else:
            results[metric] = {
                'correlation': np.nan,
                'p_value': np.nan,
                'significant': False,
                'sample_size': 0,
                'clean_data': pd.DataFrame()
            }
    
    return results

def create_comprehensive_scatter_plots(analysis_results):
    """Create comprehensive scatter plots for all metrics"""
    # Set up the plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    metrics_info = [
        ('max_shoulder_hip_sep', 'Max Shoulder-Hip Separation', 'blue'),
        ('max_shoulder_horizontal_abd', 'Max Shoulder Horizontal Abd', 'green'),
        ('max_combined', 'Max Combined Metric', 'red'),
        ('fp_shoulder_hip_sep', 'FP Shoulder-Hip Separation', 'cyan'),
        ('fp_shoulder_horizontal_abd', 'FP Shoulder Horizontal Abd', 'magenta'),
        ('fp_combined', 'FP Combined Metric', 'orange')
    ]
    
    for i, (metric_key, title, color) in enumerate(metrics_info):
        ax = axes[i]
        result = analysis_results[metric_key]
        clean_data = result['clean_data']
        
        if len(clean_data) > 0:
            # Scatter plot
            ax.scatter(clean_data[metric_key], clean_data['pitch_speed_mph'], 
                      alpha=0.6, color=color, s=30)
            
            # Trend line
            z = np.polyfit(clean_data[metric_key], clean_data['pitch_speed_mph'], 1)
            p = np.poly1d(z)
            ax.plot(clean_data[metric_key], p(clean_data[metric_key]), 
                   "r--", alpha=0.8, linewidth=2)
            
            # Add correlation info
            corr = result['correlation']
            p_val = result['p_value']
            sig_text = "Significant" if result['significant'] else "Not Significant"
            
            ax.set_xlabel(f'{title} (degrees)', fontsize=10)
            ax.set_ylabel('Pitch Speed (mph)', fontsize=10)
            ax.set_title(f'{title}\nr = {corr:.3f}, p = {p_val:.3f}\n{sig_text}', 
                        fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No Data Available', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(title)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('baseball_pitching/imgs/comprehensive_shoulder_metrics_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def create_correlation_comparison_chart(analysis_results):
    """Create a bar chart comparing all correlations"""
    metrics_labels = [
        'Max Shoulder-Hip Sep',
        'Max Shoulder H-Abd',
        'Max Combined',
        'FP Shoulder-Hip Sep', 
        'FP Shoulder H-Abd',
        'FP Combined'
    ]
    
    correlations = []
    p_values = []
    significance = []
    
    metric_keys = [
        'max_shoulder_hip_sep',
        'max_shoulder_horizontal_abd',
        'max_combined',
        'fp_shoulder_hip_sep',
        'fp_shoulder_horizontal_abd',
        'fp_combined'
    ]
    
    for key in metric_keys:
        result = analysis_results[key]
        correlations.append(abs(result['correlation']) if not np.isnan(result['correlation']) else 0)
        p_values.append(result['p_value'] if not np.isnan(result['p_value']) else 1)
        significance.append(result['significant'])
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['darkgreen' if sig else 'lightcoral' for sig in significance]
    bars = ax.bar(metrics_labels, correlations, color=colors, alpha=0.7)
    
    # Add correlation values on bars
    for i, (bar, corr, p_val) in enumerate(zip(bars, correlations, p_values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{corr:.3f}\np={p_val:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Absolute Correlation Coefficient', fontsize=12)
    ax.set_title('Comparison of All Shoulder Metrics with Pitch Speed\n(Green = Significant, Red = Not Significant)', 
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(correlations) * 1.2)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/correlation_comparison_chart.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def print_comprehensive_summary(analysis_results):
    """Print comprehensive summary of all analyses"""
    print("="*80)
    print("COMPREHENSIVE SHOULDER METRICS ANALYSIS SUMMARY")
    print("="*80)
    
    metric_names = {
        'max_shoulder_hip_sep': 'Maximum Shoulder-Hip Separation',
        'max_shoulder_horizontal_abd': 'Maximum Shoulder Horizontal Abduction',
        'max_combined': 'Maximum Combined Metric',
        'fp_shoulder_hip_sep': 'Foot Plant Shoulder-Hip Separation',
        'fp_shoulder_horizontal_abd': 'Foot Plant Shoulder Horizontal Abduction',
        'fp_combined': 'Foot Plant Combined Metric'
    }
    
    # Sort metrics by absolute correlation
    sorted_metrics = sorted(analysis_results.items(), 
                           key=lambda x: abs(x[1]['correlation']) if not np.isnan(x[1]['correlation']) else 0, 
                           reverse=True)
    
    print(f"\nRanking by Correlation Strength (Absolute Value):")
    print("-" * 60)
    
    for rank, (metric_key, result) in enumerate(sorted_metrics, 1):
        metric_name = metric_names[metric_key]
        corr = result['correlation']
        p_val = result['p_value']
        sig = result['significant']
        sample_size = result['sample_size']
        
        sig_text = "YES" if sig else "NO"
        
        print(f"{rank}. {metric_name}:")
        print(f"   Correlation: r = {corr:.4f}")
        print(f"   P-value: {p_val:.4f}")
        print(f"   Significant: {sig_text}")
        print(f"   Sample Size: {sample_size}")
        print()
    
    # Find the best predictor
    best_metric_key = sorted_metrics[0][0]
    best_metric_name = metric_names[best_metric_key]
    best_corr = sorted_metrics[0][1]['correlation']
    
    print("="*60)
    print(f"BEST PREDICTOR: {best_metric_name}")
    print(f"Correlation: r = {best_corr:.4f}")
    print("="*60)

def main():
    """Main analysis function"""
    print("Loading data...")
    metadata, joint_angles = load_data()
    
    print("Calculating comprehensive metrics...")
    metrics_df = calculate_comprehensive_metrics(joint_angles)
    
    print("Merging with metadata...")
    merged_data = pd.merge(metrics_df, metadata[['session_pitch', 'pitch_speed_mph']], 
                          on='session_pitch', how='inner')
    
    print("Performing comprehensive correlation analysis...")
    analysis_results = perform_comprehensive_correlation_analysis(merged_data)
    
    print("Creating comprehensive scatter plots...")
    create_comprehensive_scatter_plots(analysis_results)
    
    print("Creating correlation comparison chart...")
    create_correlation_comparison_chart(analysis_results)
    
    print("Analysis complete!")
    print_comprehensive_summary(analysis_results)

if __name__ == "__main__":
    main() 