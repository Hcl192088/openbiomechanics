
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from scipy import stats
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def check_stride_trunk_relationship():
    # Load POI metrics
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return
    
    df = pd.read_csv(poi_path)
    
    target = 'torso_anterior_tilt_br'
    predictor = 'stride_length'
    
    print("="*80)
    print("Stride Length (% body height) vs BR Trunk Flexion Analysis")
    print("="*80)
    
    # Check data availability
    valid_data = df[[predictor, target]].dropna()
    
    print(f"\nTotal samples with both variables: {len(valid_data)}")
    print(f"\nStride Length Statistics:")
    print(f"  Mean: {valid_data[predictor].mean():.2f}% body height")
    print(f"  Std: {valid_data[predictor].std():.2f}%")
    print(f"  Min: {valid_data[predictor].min():.2f}%")
    print(f"  Max: {valid_data[predictor].max():.2f}%")
    print(f"  Median: {valid_data[predictor].median():.2f}%")
    
    print(f"\nBR Trunk Flexion Statistics:")
    print(f"  Mean: {valid_data[target].mean():.2f} degrees")
    print(f"  Std: {valid_data[target].std():.2f} degrees")
    print(f"  Min: {valid_data[target].min():.2f} degrees")
    print(f"  Max: {valid_data[target].max():.2f} degrees")
    
    # Correlation analysis
    print("\n" + "="*80)
    print("Correlation Analysis")
    print("="*80)
    
    # Pearson correlation
    corr_pearson, p_pearson = pearsonr(valid_data[predictor], valid_data[target])
    
    # Spearman correlation (non-parametric)
    corr_spearman, p_spearman = spearmanr(valid_data[predictor], valid_data[target])
    
    print(f"\nPearson Correlation: r = {corr_pearson:.4f}")
    print(f"  P-value: {p_pearson:.10f}")
    print(f"  R-squared: {corr_pearson**2:.4f}")
    
    print(f"\nSpearman Correlation: rho = {corr_spearman:.4f}")
    print(f"  P-value: {p_spearman:.10f}")
    
    # Interpretation
    if abs(corr_pearson) < 0.1:
        strength = "negligible"
    elif abs(corr_pearson) < 0.3:
        strength = "weak"
    elif abs(corr_pearson) < 0.5:
        strength = "moderate"
    elif abs(corr_pearson) < 0.7:
        strength = "strong"
    else:
        strength = "very strong"
    
    direction = "positive" if corr_pearson > 0 else "negative"
    
    print(f"\nInterpretation: {strength} {direction} correlation")
    
    # Group comparison
    print("\n" + "="*80)
    print("Group Comparison (Stride Length Tertiles)")
    print("="*80)
    
    # Split into tertiles
    tertiles = valid_data[predictor].quantile([0.33, 0.67])
    
    short_stride = valid_data[valid_data[predictor] < tertiles[0.33]]
    medium_stride = valid_data[(valid_data[predictor] >= tertiles[0.33]) & (valid_data[predictor] < tertiles[0.67])]
    long_stride = valid_data[valid_data[predictor] >= tertiles[0.67]]
    
    print(f"\nShort Stride (<{tertiles[0.33]:.1f}% BH, n={len(short_stride)}):")
    print(f"  Stride Length: {short_stride[predictor].mean():.2f} ± {short_stride[predictor].std():.2f}%")
    print(f"  Trunk Flexion: {short_stride[target].mean():.2f} ± {short_stride[target].std():.2f} degrees")
    
    print(f"\nMedium Stride ({tertiles[0.33]:.1f}-{tertiles[0.67]:.1f}% BH, n={len(medium_stride)}):")
    print(f"  Stride Length: {medium_stride[predictor].mean():.2f} ± {medium_stride[predictor].std():.2f}%")
    print(f"  Trunk Flexion: {medium_stride[target].mean():.2f} ± {medium_stride[target].std():.2f} degrees")
    
    print(f"\nLong Stride (>{tertiles[0.67]:.1f}% BH, n={len(long_stride)}):")
    print(f"  Stride Length: {long_stride[predictor].mean():.2f} ± {long_stride[predictor].std():.2f}%")
    print(f"  Trunk Flexion: {long_stride[target].mean():.2f} ± {long_stride[target].std():.2f} degrees")
    
    # ANOVA
    f_stat, p_anova = stats.f_oneway(short_stride[target], medium_stride[target], long_stride[target])
    print(f"\nOne-way ANOVA: F={f_stat:.4f}, p={p_anova:.6f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Scatter plot with regression line
    ax1 = axes[0]
    ax1.scatter(valid_data[predictor], valid_data[target], alpha=0.5)
    
    # Regression line
    z = np.polyfit(valid_data[predictor], valid_data[target], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid_data[predictor].min(), valid_data[predictor].max(), 100)
    ax1.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
    
    ax1.set_xlabel('Stride Length (% Body Height)')
    ax1.set_ylabel('Trunk Flexion at BR (deg)')
    ax1.set_title(f'Stride Length vs BR Trunk Flexion\nr={corr_pearson:.3f}, p={p_pearson:.4f}, n={len(valid_data)}')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Box plot by tertiles
    ax2 = axes[1]
    bp = ax2.boxplot([short_stride[target], medium_stride[target], long_stride[target]], 
                      tick_labels=['Short\nStride', 'Medium\nStride', 'Long\nStride'], 
                      patch_artist=True)
    
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax2.set_ylabel('Trunk Flexion at BR (deg)')
    ax2.set_title('Trunk Flexion by Stride Length Groups')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add mean values
    ax2.text(1, short_stride[target].mean(), f'μ={short_stride[target].mean():.1f}°', 
             ha='center', va='bottom', fontweight='bold')
    ax2.text(2, medium_stride[target].mean(), f'μ={medium_stride[target].mean():.1f}°', 
             ha='center', va='bottom', fontweight='bold')
    ax2.text(3, long_stride[target].mean(), f'μ={long_stride[target].mean():.1f}°', 
             ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Distribution comparison
    ax3 = axes[2]
    ax3.hist(short_stride[target], bins=15, alpha=0.5, label='Short Stride', color='lightblue')
    ax3.hist(medium_stride[target], bins=15, alpha=0.5, label='Medium Stride', color='lightgreen')
    ax3.hist(long_stride[target], bins=15, alpha=0.5, label='Long Stride', color='lightcoral')
    
    ax3.set_xlabel('Trunk Flexion at BR (deg)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Trunk Flexion by Stride Groups')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/stride_length_vs_br_trunk_flexion.png', dpi=300)
    plt.close()
    print("\nVisualization saved: stride_length_vs_br_trunk_flexion.png")
    
    # Additional analysis: Check stride_angle
    if 'stride_angle' in df.columns:
        print("\n" + "="*80)
        print("BONUS: Stride Angle vs BR Trunk Flexion")
        print("="*80)
        
        valid_angle = df[['stride_angle', target]].dropna()
        corr_angle, p_angle = pearsonr(valid_angle['stride_angle'], valid_angle[target])
        
        print(f"\nStride Angle vs BR Trunk Flexion:")
        print(f"  Correlation: r = {corr_angle:.4f}")
        print(f"  P-value: {p_angle:.10f}")
        print(f"  R-squared: {corr_angle**2:.4f}")
        print(f"  Samples: {len(valid_angle)}")
    
    print("\n" + "="*80)
    print("Biomechanical Interpretation")
    print("="*80)
    print(f"""
The relationship (r={corr_pearson:.3f}) between stride length and BR trunk flexion
suggests that:

1. KINEMATIC CONSTRAINT:
   - Longer stride may require more trunk flexion to maintain balance
   - Or trunk flexion may enable longer stride through body positioning
   
2. INDIVIDUAL VARIATION:
   - The {strength} correlation suggests stride length is {'' if abs(corr_pearson) > 0.3 else 'NOT '}
     a major determinant of trunk flexion
   - Individual mechanics and coordination patterns may vary
   
3. PRACTICAL IMPLICATIONS:
   - Coaches should consider both variables together
   - Optimal combinations may vary by pitcher
   - Other factors (flexibility, strength, timing) also play roles

4. MECHANISM (if positive correlation):
   - Longer stride → Greater reach → More trunk flexion needed
   - Or: More trunk flexion → Better weight transfer → Longer stride
   
5. MECHANISM (if negative correlation):
   - Longer stride → More upright trunk for control
   - Or: Upright trunk → Better push-off → Longer stride
""")

if __name__ == "__main__":
    check_stride_trunk_relationship()
