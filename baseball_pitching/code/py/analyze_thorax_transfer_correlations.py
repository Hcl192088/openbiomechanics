
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Set style for plots
plt.style.use('ggplot')

def analyze_thorax_correlations():
    # Load the data
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    if not os.path.exists(data_path):
        print(f"Error: File not found at {data_path}")
        return

    df = pd.read_csv(data_path)

    # Target variable
    target = 'thorax_distal_transfer_fp_br'

    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target from features if present
    if target in numeric_cols:
        numeric_cols.remove(target)
    
    # Remove ID-like columns
    exclude_cols = ['session', 'p_throws', 'pitch_type', 'session_pitch']
    
    # Exclude downstream and outcome variables
    downstream_keywords = ['shoulder', 'elbow', 'wrist', 'hand', 'pitch_speed', 'ball_speed']
    
    filtered_features = []
    for c in numeric_cols:
        if c in exclude_cols:
            continue
        # Check if column name contains any downstream keyword
        if any(keyword in c.lower() for keyword in downstream_keywords):
            continue
        filtered_features.append(c)
        
    features = filtered_features

    # Calculate R-squared for each feature
    r_squared_values = {}
    
    print(f"Analyzing {len(features)} features against {target}...")

    for feature in features:
        # skip if too many NaNs
        if df[feature].isna().sum() > len(df) * 0.5:
            continue
            
        # Calculate correlation
        corr = df[target].corr(df[feature])
        if not pd.isna(corr):
            r_squared_values[feature] = corr**2

    # Sort by R-squared descending
    sorted_r2 = sorted(r_squared_values.items(), key=lambda x: x[1], reverse=True)

    # Print top 10
    print(f"\nTop 10 Predictors for {target} by R-squared:")
    for i, (feature, r2) in enumerate(sorted_r2[:10]):
        print(f"{i+1}. {feature}: {r2:.4f}")

    # --- Plot: Scatter plots for Top 4 features ---
    output_dir = os.path.join('baseball_pitching', 'imgs')
    os.makedirs(output_dir, exist_ok=True)

    top_4 = sorted_r2[:4]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, (feature, r2) in enumerate(top_4):
        ax = axes[i]
        sns.regplot(data=df, x=feature, y=target, ax=ax, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        ax.set_title(f'{feature} vs Thorax Transfer\n$R^2 = {r2:.3f}$')
        ax.set_xlabel(feature)
        ax.set_ylabel('Thorax Distal Transfer (J)')

    plt.tight_layout()
    save_path_scatter = os.path.join(output_dir, 'thorax_transfer_predictors_scatter.png')
    plt.savefig(save_path_scatter)
    print(f"\nSaved scatter plots to {save_path_scatter}")
    plt.close()

if __name__ == "__main__":
    analyze_thorax_correlations()

