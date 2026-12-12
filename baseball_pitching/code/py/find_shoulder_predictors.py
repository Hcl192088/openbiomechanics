import pandas as pd
import numpy as np
from scipy import stats
import os

def find_predictors():
    # 1. Load Linear Kinematics
    lk_path = 'd:/baseball/pitching/obp/baseball_pitching/data/full_sig/linear_kinematics.csv'
    if not os.path.exists(lk_path):
        print("Linear kinematics file not found.")
        return
    
    lk_df = pd.read_csv(lk_path)
    
    # Calculate peak shoulder linear velocity per pitch
    shoulder_max = lk_df.groupby('session_pitch')['shoulder_linear_velocity'].max().reset_index()
    shoulder_max.columns = ['session_pitch', 'peak_shoulder_linear_velo']
    
    # Calculate Pelvis Peak Deceleration Rate (Slope)
    # pelvic_decel_rate = max( - d(pelvis_velo)/dt ) during the phase
    def get_max_decel_rate(group):
        # We focus on FP to MER
        fp_time = group['fp_100_time'].iloc[0]
        mer_time = group['MER_time'].iloc[0]
        phase = group[(group['time'] >= fp_time) & (group['time'] <= mer_time)]
        if len(phase) < 5: return np.nan
        
        # Simple derivative
        dv = phase['pelvis_linear_velocity'].diff()
        dt = phase['time'].diff()
        accel = dv / dt
        return -accel.min() # Max deceleration
        
    pelvis_decel_rates = lk_df.groupby('session_pitch').apply(get_max_decel_rate).reset_index()
    pelvis_decel_rates.columns = ['session_pitch', 'pelvis_max_linear_decel_rate']

    # 2. Load POI
    poi_path = 'd:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv'
    poi_df = pd.read_csv(poi_path)
    
    # 3. Merge
    merged = poi_df.merge(shoulder_max, on='session_pitch')
    merged = merged.merge(pelvis_decel_rates, on='session_pitch')
    
    # 4. Correlations
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    corrs = []
    
    target = 'peak_shoulder_linear_velo'
    
    for col in numeric_cols:
        if col == target or 'session' in col:
            continue
        
        valid = merged[[target, col]].dropna()
        if len(valid) < 20:
            continue
            
        r, p = stats.pearsonr(valid[target], valid[col])
        corrs.append({
            'variable': col,
            'r': r,
            'p': p,
            'abs_r': abs(r)
        })
        
    corrs_df = pd.DataFrame(corrs).sort_values('abs_r', ascending=False)
    
    print("\n--- Top Predictors of Peak Shoulder Linear Velocity ---")
    print(corrs_df.head(20).to_string(index=False))
    
    # Save to file
    with open('shoulder_velo_predictors.txt', 'w', encoding='utf-8') as f:
        f.write(corrs_df.head(30).to_string(index=False))

if __name__ == "__main__":
    find_predictors()
