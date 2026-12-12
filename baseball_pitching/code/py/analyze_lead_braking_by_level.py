
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from scipy import stats

# Set style
plt.style.use('ggplot')

def analyze_lead_braking_levels():
    # Load data
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    metadata_path = os.path.join('baseball_pitching', 'data', 'metadata.csv')
    
    if not os.path.exists(data_path) or not os.path.exists(metadata_path):
        print("Error: Data files not found.")
        return

    df = pd.read_csv(data_path)
    metadata = pd.read_csv(metadata_path)
    
    # Merge metadata
    if 'session' in metadata.columns:
        # Handle potential duplicates in metadata
        meta_unique = metadata[['session', 'playing_level']].drop_duplicates()
        df = df.merge(meta_unique, on='session', how='left')
    
    target = 'pitch_speed_mph'
    feature = 'lead_grf_x_max'  # Using X as AP Braking Force
    
    # Filter data where we have both values
    plot_df = df.dropna(subset=[feature, target, 'playing_level'])
    
    # Get levels with sufficient data
    levels = plot_df['playing_level'].unique()
    valid_levels = []
    for level in levels:
        if len(plot_df[plot_df['playing_level'] == level]) >= 10:
            valid_levels.append(level)
    
    if not valid_levels:
        print("Not enough data for level analysis.")
        return

    # Create subplots
    num_levels = len(valid_levels)
    cols = 2
    rows = (num_levels + 1) // 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6 * rows))
    axes = axes.flatten()
    
    # Color palette
    colors = sns.color_palette("husl", num_levels)
    
    print(f"Analysis of Lead Leg Braking Force ({feature}) vs Speed:")
    print("-" * 60)

    for i, level in enumerate(valid_levels):
        ax = axes[i]
        level_data = plot_df[plot_df['playing_level'] == level]
        
        # Calculate stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(level_data[feature], level_data[target])
        r_squared = r_value**2
        
        # Plot
        sns.regplot(
            data=level_data, 
            x=feature, 
            y=target, 
            ax=ax, 
            color=colors[i],
            scatter_kws={'alpha': 0.6, 's': 60},
            line_kws={'label': f'$R^2 = {r_squared:.3f}$'}
        )
        
        ax.set_title(f'Level: {level} (n={len(level_data)})')
        ax.set_xlabel('Lead Leg Braking Force (N) [lead_grf_x_max]')
        ax.set_ylabel('Pitch Speed (mph)')
        ax.legend()
        
        # Print correlation for terminal output
        print(f"Level: {level:<15} | n={len(level_data):<3} | R2={r_squared:.4f} | Correlation={r_value:.4f}")

    # Remove empty subplots if any
    for i in range(num_levels, len(axes)):
        fig.delaxes(axes[i])
        
    plt.suptitle('Lead Leg Braking Force vs Pitch Speed by Playing Level', fontsize=16, y=0.98)
    plt.tight_layout()
    
    output_dir = os.path.join('baseball_pitching', 'imgs')
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'lead_braking_vs_speed_by_level.png')
    
    plt.savefig(save_path)
    print(f"\nSaved plot to {save_path}")
    plt.close()

if __name__ == "__main__":
    analyze_lead_braking_levels()





