import pandas as pd
import numpy as np
from scipy import stats
import os

def find_predictors_normalized():
    # 1. Load Linear Kinematics
    lk_path = 'd:/baseball/pitching/obp/baseball_pitching/data/full_sig/linear_kinematics.csv'
    if not os.path.exists(lk_path):
        print("Linear kinematics file not found.")
        return
    lk_df = pd.read_csv(lk_path)
    shoulder_max = lk_df.groupby('session_pitch')['shoulder_linear_velocity'].max().reset_index()
    shoulder_max.columns = ['session_pitch', 'peak_shoulder_linear_velo']

    # 2. Load POI
    poi_path = 'd:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv'
    poi_df = pd.read_csv(poi_path)
    
    # 3. Load Metadata
    meta_path = 'd:/baseball/pitching/obp/baseball_pitching/data/metadata.csv'
    meta_df = pd.read_csv(meta_path)
    
    # 4. Merge All
    merged = poi_df.merge(shoulder_max, on='session_pitch')
    merged = merged.merge(meta_df[['session_pitch', 'session_mass_kg']], on='session_pitch')
    
    # 5. Normalize GRF parameters
    grf_cols = [col for col in merged.columns if 'grf' in col and any(ax in col for ax in ['_x_max', '_y_max', '_z_max', '_mag_max'])]
    
    for col in grf_cols:
        # Normalize by weight (N/kg)
        norm_col = col + '_norm'
        merged[norm_col] = merged[col] / merged['session_mass_kg']
        
        # Also %BW (approx)
        pct_bw_col = col + '_pct_bw'
        merged[pct_bw_col] = (merged[col] / (merged['session_mass_kg'] * 9.81)) * 100

    # 6. Correlation Analysis
    target = 'peak_shoulder_linear_velo'
    cols_to_check = [col for col in merged.columns if '_norm' in col or '_pct_bw' in col or col in grf_cols]
    
    # Add energy transfer for comparison
    cols_to_check.extend(['shoulder_transfer_fp_br', 'thorax_distal_transfer_fp_br', 'pelvis_lumbar_transfer_fp_br'])
    
    corrs = []
    for col in set(cols_to_check):
        valid = merged[[target, col]].dropna()
        if len(valid) < 20: continue
        r, p = stats.pearsonr(valid[target], valid[col])
        corrs.append({'variable': col, 'r': r, 'p': p, 'abs_r': abs(r)})
        
    corrs_df = pd.DataFrame(corrs).sort_values('abs_r', ascending=False)
    
    # Filter for normalized vs non-normalized comparison
    print("\n--- Normalized vs Non-normalized GRF and Energy Transfer ---")
    results = corrs_df.head(40)
    print(results.to_string(index=False))
    
    # Save results
    with open('shoulder_velo_normalized_results.txt', 'w', encoding='utf-8') as f:
        f.write(results.to_string(index=False))

if __name__ == "__main__":
    find_predictors_normalized()
