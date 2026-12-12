import pandas as pd
import numpy as np
from scipy import stats
import zipfile
import os

def analyze_hip_flexion_vs_pelvis():
    root = 'baseball_pitching/data/full_sig'
    angles_zip = os.path.join(root, 'joint_angles.zip')
    velos_zip = os.path.join(root, 'joint_velos.zip')
    
    if not os.path.exists(angles_zip) or not os.path.exists(velos_zip):
        print("Data files not found.")
        return

    print("Loading joint angles...")
    with zipfile.ZipFile(angles_zip) as zf:
        angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    print("Loading joint velocities...")
    with zipfile.ZipFile(velos_zip) as zf:
        velos = pd.read_csv(zf.open('joint_velos.csv'))

    results = []
    
    unique_pitches = angles['session_pitch'].unique()
    print(f"Processing {len(unique_pitches)} pitches...")
    
    for sp in unique_pitches:
        # Get angle data for this pitch
        df_a = angles[angles['session_pitch'] == sp]
        if df_a.empty: continue
        
        # Get FP time
        fp_time = df_a['fp_100_time'].iloc[0]
        if pd.isna(fp_time): continue
        
        # Filter angle data before FP
        # For rear_hip_angle_x, positive is usually flexion/extension depending on convention.
        # Based on data_structure.md: rear_hip_angle_x - 後髖關節伸展/屈曲 (正值=伸展)
        # So "flexion" would be negative values? Wait, let's check high flexion values.
        # Usually flexion is positive in many systems but here it says positive=extension.
        # Let's look for the MINIMUM if flexion is negative, or check POI data to correlate.
        # In POI data, max_rear_hip_flexion is a positive number (around 20-30 deg).
        # This implies "flexion" is magnitude or they flipped the sign for the POI report.
        # Let's assume magnitude of negative rear_hip_angle_x if positive=extension.
        
        df_before_fp = df_a[df_a['time'] <= fp_time]
        if df_before_fp.empty: continue
        
        # If positive is extension, then flexion is minimum of the column.
        # We want the "maximum flexion", which would be the most negative value of angle_x.
        # We take the absolute of that or just the min.
        # Let's check max_rear_hip_flexion in POI to see its typical range.
        # It's positive. So we take -min(angle_x) before FP.
        max_flexion_before_fp = -df_before_fp['rear_hip_angle_x'].min()
        
        # Max pelvis rotational velo (global max)
        df_v = velos[velos['session_pitch'] == sp]
        if df_v.empty: continue
        
        # Pelvis rotational velocity is likely pelvis_velo_z (axial)
        # Based on interactive_regression, max_pelvis_rotational_velo is used.
        # Let's use the POI metric for pelvis velo to be consistent with previous analysis.
        # Or calculate it here: max_pelvis_velo = df_v['pelvis_velo_z'].abs().max()
        max_pelvis_velo = df_v['pelvis_velo_z'].abs().max() # Total axial velo
        
        results.append({
            'session_pitch': sp,
            'max_flexion_before_fp': max_flexion_before_fp,
            'max_pelvis_velo': max_pelvis_velo
        })

    res_df = pd.DataFrame(results).dropna()
    if len(res_df) < 10:
        print("Not enough data points.")
        return
        
    r, p = stats.pearsonr(res_df['max_flexion_before_fp'], res_df['max_pelvis_velo'])
    print(f"\nAnalysis Results (n={len(res_df)}):")
    print(f"Variable: Max Rear Hip Flexion before FP")
    print(f"Correlation (r) with Max Pelvis Rotational Velo: {r:.4f}")
    print(f"p-value: {p:.4e}")

if __name__ == "__main__":
    analyze_hip_flexion_vs_pelvis()
