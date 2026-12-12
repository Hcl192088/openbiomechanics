import pandas as pd
import numpy as np
from scipy import stats
import os

def analyze_energy_transfers():
    # 1. Load Linear Kinematics (Shoulder Velocity)
    lk_path = 'd:/baseball/pitching/obp/baseball_pitching/data/full_sig/linear_kinematics.csv'
    lk_df = pd.read_csv(lk_path)
    shoulder_max = lk_df.groupby('session_pitch')['shoulder_linear_velocity'].max().reset_index()
    shoulder_max.columns = ['session_pitch', 'peak_shoulder_linear_velo']

    # 2. Load POI
    poi_path = 'd:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv'
    poi_df = pd.read_csv(poi_path)
    
    # 3. Merge
    merged = poi_df.merge(shoulder_max, on='session_pitch')
    
    # Identify Energy Transfer metrics
    # Lumbar: out of pelvis to trunk
    # Thorax: out of trunk to shoulder
    # Shoulder: out of shoulder to arm
    # Elbow: out of elbow to forearm
    
    energy_cols = [
        'pelvis_lumbar_transfer_fp_br', 
        'thorax_distal_transfer_fp_br', 
        'shoulder_transfer_fp_br',
        'elbow_transfer_fp_br',
        'lead_hip_transfer_fp_br',
        'lead_knee_transfer_fp_br'
    ]
    
    # Target variables
    targets = ['peak_shoulder_linear_velo', 'pitch_speed_mph']
    
    results = []
    for target in targets:
        for col in energy_cols:
            if col in merged.columns:
                valid = merged[[target, col]].dropna()
                if len(valid) < 20: continue
                r, p = stats.pearsonr(valid[target], valid[col])
                results.append({
                    'Target': target,
                    'Metric': col,
                    'r': r,
                    'p': p
                })
                
    results_df = pd.DataFrame(results).sort_values(['Target', 'r'], ascending=[True, False])
    
    print("\n--- Energy Transfer Correlations ---")
    print(results_df.to_string(index=False))
    
    # Multi-regression to see if they are independent
    import statsmodels.api as sm
    
    X = merged[['pelvis_lumbar_transfer_fp_br', 'thorax_distal_transfer_fp_br', 'shoulder_transfer_fp_br']].dropna()
    y = merged.loc[X.index, 'peak_shoulder_linear_velo']
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    print("\n--- Multi-Regression Analysis (Predicting Peak Shoulder Velo) ---")
    print(model.summary())

if __name__ == "__main__":
    analyze_energy_transfers()
