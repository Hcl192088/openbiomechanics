
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Set style for plots
plt.style.use('ggplot')

def analyze_correlations(target_var='pitch_speed_mph'):
    # Load the data
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    if not os.path.exists(data_path):
        print(f"Error: File not found at {data_path}")
        return

    df = pd.read_csv(data_path)

    # Target variable
    target = target_var

    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target from features if present
    if target in numeric_cols:
        numeric_cols.remove(target)
    
    # Remove ID-like columns if they are numeric (e.g. session might be int)
    # Based on file content: session_pitch is str (1031_2), session is int (1031). 
    # We should exclude 'session' as it is an ID.
    exclude_cols = ['session', 'p_throws', 'pitch_type', 'session_pitch']
    features = [c for c in numeric_cols if c not in exclude_cols]

    # Calculate R-squared for each feature
    # R-squared = (Correlation Coefficient)^2
    r_squared_values = {}
    
    print(f"Analyzing {len(features)} features...")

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

    # Print all predictors
    print("\nAll Predictors by R-squared:")
    for i, (feature, r2) in enumerate(sorted_r2):
        print(f"{i+1}. {feature}: {r2:.4f}")

    # --- Plot 1: Top 30 R-squared values (Bar Chart) ---
    top_n = 30
    top_features = [x[0] for x in sorted_r2[:top_n]]
    top_scores = [x[1] for x in sorted_r2[:top_n]]

    plt.figure(figsize=(12, 10))
    sns.barplot(x=top_scores, y=top_features, palette='viridis')
    target_name = target.replace('_', ' ').title()
    plt.title(f'Top 30 Features Predictive of {target_name} ($R^2$)')
    plt.xlabel('$R^2$ Value')
    plt.ylabel('Feature')
    plt.tight_layout()
    
    output_dir = os.path.join('baseball_pitching', 'imgs')
    os.makedirs(output_dir, exist_ok=True)
    
    save_path_bar = os.path.join(output_dir, f'{target}_r_squared_ranking.png')
    plt.savefig(save_path_bar)
    print(f"\nSaved R-squared ranking plot to {save_path_bar}")
    plt.close()

    # --- Plot 2: Scatter plots for Top 4 features ---
    # We'll do a 2x2 grid
    top_4 = sorted_r2[:4]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, (feature, r2) in enumerate(top_4):
        ax = axes[i]
        sns.regplot(data=df, x=feature, y=target, ax=ax, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        ax.set_title(f'{feature} vs {target_name}\n$R^2 = {r2:.3f}$')
        ax.set_xlabel(feature)
        ax.set_ylabel(target_name)

    plt.tight_layout()
    save_path_scatter = os.path.join(output_dir, f'{target}_top_predictors_scatter.png')
    plt.savefig(save_path_scatter)
    print(f"Saved scatter plots to {save_path_scatter}")
    plt.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target_var = sys.argv[1]
        analyze_correlations(target_var)
    else:
        # Default to pitch speed
        analyze_correlations('pitch_speed_mph')

