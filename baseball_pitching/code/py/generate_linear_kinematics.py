import pandas as pd
import numpy as np
import os
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[3]
FULL_SIG = ROOT / "baseball_pitching/data/full_sig"

def generate_linear_kinematics(full_sig_dir=FULL_SIG):
    full_sig_dir = Path(full_sig_dir)
    LANDMARK_PATH = full_sig_dir / "landmarks.csv"
    JA_PATH = full_sig_dir / "joint_angles.csv"
    OUTPUT_PATH = full_sig_dir / "linear_kinematics.csv"
    print("Loading landmarks data (this may take a moment)...")
    try:
        landmarks = pd.read_csv(LANDMARK_PATH)
        ja = pd.read_csv(JA_PATH)
    except Exception as e:
        raise RuntimeError(f"Error loading data: {e}") from e

    # Keep only event columns from joint_angles to merge later
    event_cols = ['session_pitch', 'time', 'pkh_time', 'fp_10_time', 'fp_100_time', 'MER_time', 'BR_time', 'MIR_time']
    # If ja has these, we can merge them into the final per-frame results
    events = ja[event_cols].drop_duplicates(['session_pitch', 'time'])

    unique_pitches = landmarks['session_pitch'].unique()
    all_results = []
    
    print(f"Calculating linear velocities for {len(unique_pitches)} pitches...")
    for p in unique_pitches:
        p_data = landmarks[landmarks['session_pitch'] == p].sort_values('time').copy()
        if p_data.empty: continue
        
        # Sampling rate (dt)
        dt = p_data['time'].diff().mean()
        if pd.isna(dt) or dt == 0: continue
        
        # 1. Shoulder Forward Linear Velocity (Shoulder JC X-component)
        p_data['shoulder_linear_velocity'] = p_data[f'shoulder_jc_x'].diff() / dt
        
        # 2. Pelvis Forward Linear Velocity (Midpoint of rear_hip and lead_hip, X-component)
        p_center_x = (p_data[f'rear_hip_x'] + p_data[f'lead_hip_x']) / 2
        p_data['pelvis_linear_velocity'] = p_center_x.diff() / dt
        
        # 3. Thorax Center Forward Linear Velocity (Thorax AP X-component)
        p_data['thorax_linear_velocity'] = p_data[f'thorax_ap_x'].diff() / dt
        
        # Clean up temporary columns
        out_cols = ['session_pitch', 'time', 'shoulder_linear_velocity', 'pelvis_linear_velocity', 'thorax_linear_velocity']
        all_results.append(p_data[out_cols])

    print("Concatenating results...")
    final_df = pd.concat(all_results)
    
    # Merge event columns
    print("Merging event timestamps...")
    final_df = final_df.merge(events, on=['session_pitch', 'time'], how='left')
    
    # Fill event timestamps (they are same for all frames of a session_pitch)
    for col in [c for c in event_cols if c not in ['session_pitch', 'time']]:
        final_df[col] = final_df.groupby('session_pitch')[col].transform('first')

    print(f"Saving to {OUTPUT_PATH}...")
    final_df.to_csv(OUTPUT_PATH, index=False)
    print("Done!")

if __name__ == "__main__":
    generate_linear_kinematics()
