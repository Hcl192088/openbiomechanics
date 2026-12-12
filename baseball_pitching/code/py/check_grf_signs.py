
import pandas as pd
import numpy as np
import os

def check_correlations_and_signs():
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    metadata_path = os.path.join('baseball_pitching', 'data', 'metadata.csv')
    
    if not os.path.exists(data_path) or not os.path.exists(metadata_path):
        print("Error: Files not found.")
        return

    df = pd.read_csv(data_path)
    metadata = pd.read_csv(metadata_path)
    
    if 'session' in metadata.columns:
        meta_unique = metadata[['session', 'playing_level']].drop_duplicates()
        df = df.merge(meta_unique, on='session', how='left')
    
    milb_df = df[df['playing_level'] == 'milb']
    target = 'pitch_speed_mph'
    
    features = [
        'rear_grf_x_max', 'rear_grf_y_max', 'rear_grf_z_max', 'rear_grf_mag_max',
        'lead_grf_x_max', 'lead_grf_y_max', 'lead_grf_z_max', 'lead_grf_mag_max'
    ]
    
    print(f"Analyzing correlations for MiLB (n={len(milb_df)})...")
    print(f"{'Feature':<20} | {'Corr (r)':<10} | {'R-Squared':<10} | {'Mean Value':<10}")
    print("-" * 60)
    
    for f in features:
        if f not in df.columns: continue
        corr = milb_df[f].corr(milb_df[target])
        r2 = corr ** 2
        mean_val = milb_df[f].mean()
        print(f"{f:<20} | {corr:.4f}     | {r2:.4f}     | {mean_val:.2f}")

if __name__ == "__main__":
    check_correlations_and_signs()


