
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def check_mer_relationship():
    # Load POI metrics
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return
    
    df = pd.read_csv(poi_path)
    
    target = 'torso_anterior_tilt_br'
    
    print("="*80)
    print("Checking Max Shoulder External Rotation (MER) vs BR Trunk Flexion")
    print("="*80)
    
    # Check available MER related variables
    mer_vars = [col for col in df.columns if 'mer' in col.lower() or 'external_rotation' in col.lower()]
    print("\nAvailable MER-related variables:")
    for var in mer_vars:
        print(f"  - {var}")
    
    # Key variables to check
    variables_to_check = [
        'max_shoulder_external_rotation',
        'shoulder_external_rotation_fp',
        'torso_anterior_tilt_mer',
        'elbow_flexion_mer',
    ]
    
    print("\n" + "="*80)
    print("Correlation Analysis")
    print("="*80)
    
    results = []
    
    for var in variables_to_check:
        if var in df.columns:
            valid_data = df[[var, target]].dropna()
            
            if len(valid_data) > 10:
                corr, p_value = pearsonr(valid_data[var], valid_data[target])
                results.append({
                    'variable': var,
                    'correlation': corr,
                    'p_value': p_value,
                    'n_samples': len(valid_data),
                    'r_squared': corr**2
                })
    
    results_df = pd.DataFrame(results)
    results_df['abs_corr'] = results_df['correlation'].abs()
    results_df = results_df.sort_values('abs_corr', ascending=False)
    
    print("\nCorrelations with torso_anterior_tilt_br (sorted by absolute value):")
    print("-"*80)
    for idx, row in results_df.iterrows():
        sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
        print(f"{row['variable']:45s} r={row['correlation']:7.4f}, R-sq={row['r_squared']:.4f}, p={row['p_value']:.6f} {sig} (n={row['n_samples']})")
    
    # Create visualization for max_shoulder_external_rotation
    if 'max_shoulder_external_rotation' in df.columns:
        var = 'max_shoulder_external_rotation'
        valid_data = df[[var, target]].dropna()
        corr, p_value = pearsonr(valid_data[var], valid_data[target])
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Scatter plot
        ax1 = axes[0]
        ax1.scatter(valid_data[var], valid_data[target], alpha=0.5)
        
        # Regression line
        z = np.polyfit(valid_data[var], valid_data[target], 1)
        p = np.poly1d(z)
        x_line = np.linspace(valid_data[var].min(), valid_data[var].max(), 100)
        ax1.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
        
        ax1.set_xlabel('Max Shoulder External Rotation (deg)')
        ax1.set_ylabel('Trunk Flexion at BR (deg)')
        ax1.set_title(f'Max Shoulder ER vs BR Trunk Flexion\nr={corr:.3f}, p<0.001, n={len(valid_data)}')
        ax1.grid(True, alpha=0.3)
        
        # Distribution comparison
        ax2 = axes[1]
        
        # Split into high/low MER groups
        median_mer = valid_data[var].median()
        high_mer = valid_data[valid_data[var] >= median_mer][target]
        low_mer = valid_data[valid_data[var] < median_mer][target]
        
        bp = ax2.boxplot([low_mer, high_mer], labels=['Low MER', 'High MER'], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('lightcoral')
        
        ax2.set_ylabel('Trunk Flexion at BR (deg)')
        ax2.set_title(f'Trunk Flexion by MER Groups (split at {median_mer:.1f}°)')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add mean values
        ax2.text(1, low_mer.mean(), f'μ={low_mer.mean():.1f}°', ha='center', va='bottom', fontweight='bold')
        ax2.text(2, high_mer.mean(), f'μ={high_mer.mean():.1f}°', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('baseball_pitching/imgs/mer_vs_br_trunk_flexion.png', dpi=300)
        plt.close()
        print("\nVisualization saved: mer_vs_br_trunk_flexion.png")
    
    # Check torso_anterior_tilt at MER
    if 'torso_anterior_tilt_mer' in df.columns:
        print("\n" + "="*80)
        print("Special Case: Trunk Flexion at MER vs Trunk Flexion at BR")
        print("="*80)
        
        valid_data = df[['torso_anterior_tilt_mer', target]].dropna()
        corr, p_value = pearsonr(valid_data['torso_anterior_tilt_mer'], valid_data[target])
        
        print(f"\ntorso_anterior_tilt_mer vs torso_anterior_tilt_br")
        print(f"Correlation: r = {corr:.4f}")
        print(f"R-squared: {corr**2:.4f}")
        print(f"P-value: {p_value:.10f}")
        print(f"Samples: {len(valid_data)}")
        
        print("\nInterpretation:")
        print("This shows how trunk flexion changes from MER to BR.")
        if corr > 0.3:
            print("Strong positive correlation suggests trunk flexion is maintained/increases from MER to BR")
        elif corr > 0:
            print("Weak positive correlation suggests some consistency but significant change occurs")
        else:
            print("Negative/no correlation suggests trunk position changes substantially from MER to BR")
    
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print("""
The relationship between shoulder external rotation and trunk flexion at BR
reflects the kinematic coordination between upper and lower body segments.

- If correlation is positive: Greater shoulder ER associates with more trunk flexion
- If correlation is negative: Greater shoulder ER associates with more upright trunk
- If correlation is near zero: These movements are relatively independent

Consider the timing: MER occurs before BR, so the relationship may reflect
either a sequential coupling or a constraint in the kinematic chain.
""")

if __name__ == "__main__":
    check_mer_relationship()
