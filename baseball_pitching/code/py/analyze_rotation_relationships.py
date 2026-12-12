
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def load_data():
    poi_path = '../../data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return None
    return pd.read_csv(poi_path)

def analyze_relationships(df):
    # Define variables
    pelvis_velo = 'max_pelvis_rotational_velo'
    torso_velo = 'max_torso_rotational_velo'
    pitch_speed = 'pitch_speed_mph'
    separation = 'max_rotation_hip_shoulder_separation'
    
    # Filter for clean data
    data = df[[pelvis_velo, torso_velo, pitch_speed, separation]].dropna()
    
    # Calculate Correlations
    corr_matrix = data.corr()
    print("Correlation Matrix:")
    print(corr_matrix)
    
    # Pairs to analyze
    pairs = [
        (pelvis_velo, torso_velo, "Pelvis Velo vs Torso Velo"),
        (torso_velo, pitch_speed, "Torso Velo vs Pitch Speed"),
        (pelvis_velo, pitch_speed, "Pelvis Velo vs Pitch Speed")
    ]
    
    results = {}
    
    plt.figure(figsize=(15, 5))
    
    for i, (x_col, y_col, title) in enumerate(pairs):
        # Stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(data[x_col], data[y_col])
        results[title] = {'r': r_value, 'p': p_value, 'r2': r_value**2}
        
        # Plot
        plt.subplot(1, 3, i+1)
        sns.regplot(x=x_col, y=y_col, data=data, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        plt.title(f'{title}\nR={r_value:.3f}, R²={r_value**2:.3f}')
        plt.xlabel(x_col)
        plt.ylabel(y_col)
    
    plt.tight_layout()
    plt.savefig('../../imgs/rotation_speed_relationships.png')
    plt.close()
    
    # Mediation Analysis / Efficiency
    # Metric: Torso-Pelvis Gain (Torso Velo / Pelvis Velo)
    data['rotation_gain'] = data[torso_velo] / data[pelvis_velo]
    
    # Correlation of Gain vs Pitch Speed
    r_gain, p_gain = stats.pearsonr(data['rotation_gain'], data[pitch_speed])
    print(f"\nRotation Gain (Torso/Pelvis) vs Pitch Speed: R={r_gain:.3f}, p={p_gain:.3f}")
    
    plt.figure(figsize=(6, 6))
    sns.regplot(x='rotation_gain', y=pitch_speed, data=data, scatter_kws={'alpha':0.5}, line_kws={'color':'green'})
    plt.title(f'Rotation Gain (Torso/Pelvis) vs Pitch Speed\nR={r_gain:.3f}')
    plt.xlabel('Rotation Gain (Torso Velo / Pelvis Velo)')
    plt.ylabel('Pitch Speed (mph)')
    plt.tight_layout()
    plt.savefig('../../imgs/rotation_gain_vs_speed.png')
    plt.close()

    return results

def main():
    df = load_data()
    if df is not None:
        results = analyze_relationships(df)
        print("\nSummary of Relationships:")
        for k, v in results.items():
            print(f"{k}: R={v['r']:.3f}, p={v['p']:.4f}")

if __name__ == "__main__":
    main()





