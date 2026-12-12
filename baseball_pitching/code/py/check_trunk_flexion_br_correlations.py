
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import os

def check_correlations():
    # Load POI metrics
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return
    
    df = pd.read_csv(poi_path)
    
    # Target
    target = 'torso_anterior_tilt_br'
    
    # Key predictors to check
    predictors_to_check = [
        'torso_lateral_tilt_fp',
        'torso_anterior_tilt_fp',
        'pelvis_anterior_tilt_fp',
        'pelvis_lateral_tilt_fp',
        'shoulder_horizontal_abduction_fp',
        'lead_knee_extension_from_fp_to_br',
        'rotation_hip_shoulder_separation_fp',
        'rear_grf_x_max',
        'max_torso_rotational_velo',
        'torso_rotation_fp',
        'pelvis_rotation_fp',
    ]
    
    print(f"=== Correlations with {target} ===\n")
    print(f"Total samples with {target}: {df[target].notna().sum()}\n")
    
    correlations = []
    
    for predictor in predictors_to_check:
        if predictor in df.columns:
            # Remove NaN values
            valid_data = df[[predictor, target]].dropna()
            
            if len(valid_data) > 10:
                corr, p_value = pearsonr(valid_data[predictor], valid_data[target])
                correlations.append({
                    'predictor': predictor,
                    'correlation': corr,
                    'p_value': p_value,
                    'n_samples': len(valid_data)
                })
    
    # Sort by absolute correlation
    correlations_df = pd.DataFrame(correlations)
    correlations_df['abs_corr'] = correlations_df['correlation'].abs()
    correlations_df = correlations_df.sort_values('abs_corr', ascending=False)
    
    print("Ranked by Absolute Correlation:")
    print("-" * 80)
    for idx, row in correlations_df.iterrows():
        sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
        print(f"{row['predictor']:45s} r={row['correlation']:7.4f}, p={row['p_value']:.4f} {sig} (n={row['n_samples']})")
    
    # Specifically highlight pelvis_anterior_tilt_fp
    pelvis_row = correlations_df[correlations_df['predictor'] == 'pelvis_anterior_tilt_fp']
    if not pelvis_row.empty:
        print("\n" + "="*80)
        print(f"*** PELVIS ANTERIOR TILT (FP) ***")
        print(f"Correlation with BR trunk flexion: r={pelvis_row['correlation'].values[0]:.4f}")
        print(f"P-value: {pelvis_row['p_value'].values[0]:.6f}")
        print(f"Samples: {pelvis_row['n_samples'].values[0]}")
        print("="*80)

if __name__ == "__main__":
    check_correlations()
