
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Set style for plots
plt.style.use('ggplot')

def analyze_milb_scatter():
    # Load the data
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    metadata_path = os.path.join('baseball_pitching', 'data', 'metadata.csv')
    
    if not os.path.exists(data_path) or not os.path.exists(metadata_path):
        print("Error: Data files not found.")
        return

    df = pd.read_csv(data_path)
    metadata = pd.read_csv(metadata_path)
    
    # Merge metadata
    if 'session' in metadata.columns:
        meta_unique = metadata[['session', 'playing_level']].drop_duplicates()
        df = df.merge(meta_unique, on='session', how='left')
    
    # Filter for MiLB
    milb_df = df[df['playing_level'] == 'milb'].copy()
    print(f"MiLB samples: {len(milb_df)}")
    
    target = 'pitch_speed_mph'
    
    # Find top predictors for MiLB
    numeric_cols = milb_df.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric_cols: numeric_cols.remove(target)
    
    # Exclude IDs
    exclude_cols = ['session', 'p_throws', 'pitch_type', 'session_pitch']
    features = [c for c in numeric_cols if c not in exclude_cols]
    
    r_squared = {}
    for f in features:
        if milb_df[f].isna().sum() > len(milb_df) * 0.5: continue
        if milb_df[f].std() == 0: continue # Constant value
        
        corr = milb_df[f].corr(milb_df[target])
        if not pd.isna(corr):
            r_squared[f] = corr**2
            
    sorted_r2 = sorted(r_squared.items(), key=lambda x: x[1], reverse=True)
    
    # Print top 10 for context
    print("\nTop 10 Predictors for MiLB:")
    for i, (f, r2) in enumerate(sorted_r2[:10]):
        print(f"{i+1}. {f}: {r2:.4f}")
        
    # Plot top 4
    top_4 = sorted_r2[:4]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    output_dir = os.path.join('baseball_pitching', 'imgs')
    os.makedirs(output_dir, exist_ok=True)
    
    for i, (feature, r2) in enumerate(top_4):
        ax = axes[i]
        sns.regplot(data=milb_df, x=feature, y=target, ax=ax, 
                    scatter_kws={'alpha':0.7, 's': 80}, line_kws={'color':'red'})
        ax.set_title(f'MiLB: {feature} vs Speed\n$R^2 = {r2:.3f}$')
        ax.set_xlabel(feature)
        ax.set_ylabel('Pitch Speed (mph)')
        
    plt.suptitle('Top Predictors of Pitch Speed for MiLB Pitchers', fontsize=16)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'milb_predictors_scatter.png')
    plt.savefig(save_path)
    print(f"\nSaved plot to {save_path}")
    plt.close()

if __name__ == "__main__":
    analyze_milb_scatter()


