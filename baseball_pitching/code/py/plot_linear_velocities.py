
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def load_poi():
    poi_path = '../../data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        return None
    return pd.read_csv(poi_path)

def load_landmarks(session_pitch_ids):
    zip_path = '../../data/full_sig/landmarks.zip'
    relevant_data = []
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open('landmarks.csv') as f:
                # Read in chunks
                chunk_size = 10000
                for chunk in pd.read_csv(f, chunksize=chunk_size):
                    matches = chunk[chunk['session_pitch'].isin(session_pitch_ids)]
                    if not matches.empty:
                        relevant_data.append(matches)
        
        if relevant_data:
            return pd.concat(relevant_data)
        return pd.DataFrame()
            
    except Exception as e:
        print(f"Error reading landmarks: {e}")
        return pd.DataFrame()

def calculate_velocity(df, pos_cols, time_col='time'):
    # Sort by time
    df = df.sort_values(time_col)
    
    # Time delta
    dt = df[time_col].diff()
    
    velos = {}
    for ax in ['x', 'y', 'z']:
        # Central difference or simple difference? 
        # Simple difference: v[i] = (p[i] - p[i-1]) / dt
        # Smooth slightly?
        
        pos = df[pos_cols[ax]]
        v = pos.diff() / dt
        
        # Simple moving average to smooth noise (e.g. window 3)
        v = v.rolling(window=5, center=True).mean()
        
        velos[ax] = v
        
    # Magnitude
    mag = np.sqrt(velos['x']**2 + velos['y']**2 + velos['z']**2)
    
    return pd.DataFrame({
        'vx': velos['x'],
        'vy': velos['y'],
        'vz': velos['z'],
        'mag': mag,
        'time': df[time_col]
    })

def load_joint_angles(session_pitch_ids):
    zip_path = '../../data/full_sig/joint_angles.zip'
    relevant_data = []
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open('joint_angles.csv') as f:
                # Read in chunks
                chunk_size = 10000
                for chunk in pd.read_csv(f, chunksize=chunk_size):
                    matches = chunk[chunk['session_pitch'].isin(session_pitch_ids)]
                    if not matches.empty:
                        relevant_data.append(matches)
        
        if relevant_data:
            return pd.concat(relevant_data)
        return pd.DataFrame()
            
    except Exception as e:
        print(f"Error reading joint angles: {e}")
        return pd.DataFrame()

def main():
    # 1. Select Pitches
    poi = load_poi()
    if poi is None:
        print("POI data not found.")
        return

    # Sort by pitch speed
    poi = poi.sort_values('pitch_speed_mph', ascending=False)
    
    fast_pitch = poi.iloc[0]
    median_pitch = poi.iloc[len(poi)//2]
    
    pitch_ids = [fast_pitch['session_pitch'], median_pitch['session_pitch']]
    pitch_labels = {
        fast_pitch['session_pitch']: f"Fast ({fast_pitch['pitch_speed_mph']} mph)",
        median_pitch['session_pitch']: f"Median ({median_pitch['pitch_speed_mph']} mph)"
    }
    
    print(f"Selected Pitches: {pitch_labels}")
    
    # 2. Load Data
    df_land = load_landmarks(pitch_ids)
    df_angles = load_joint_angles(pitch_ids)
    
    if df_land.empty or df_angles.empty:
        print("Data not found.")
        return
        
    # 3. Process and Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), sharex=True)
    
    for i, pid in enumerate(pitch_ids):
        ax1 = axes[i]
        label = pitch_labels[pid]
        
        # Get Data
        pitch_land = df_land[df_land['session_pitch'] == pid].copy()
        pitch_ang = df_angles[df_angles['session_pitch'] == pid].copy()
        
        # Align Time: 0 at BR (Ball Release)
        br_time = pitch_land['BR_time'].iloc[0]
        fp_time = pitch_land['fp_100_time'].iloc[0]
        rel_fp_time = fp_time - br_time
        
        pitch_land['rel_time'] = pitch_land['time'] - br_time
        pitch_ang['rel_time'] = pitch_ang['time'] - br_time
        
        # Define COG columns
        cog_cols = {'x': 'centerofmass_x', 'y': 'centerofmass_y', 'z': 'centerofmass_z'}
        
        # Define Torso columns
        pitch_land['torso_x'] = (pitch_land['thorax_prox_x'] + pitch_land['thorax_dist_x']) / 2
        pitch_land['torso_y'] = (pitch_land['thorax_prox_y'] + pitch_land['thorax_dist_y']) / 2
        pitch_land['torso_z'] = (pitch_land['thorax_prox_z'] + pitch_land['thorax_dist_z']) / 2
        
        torso_cols = {'x': 'torso_x', 'y': 'torso_y', 'z': 'torso_z'}
        prox_cols = {'x': 'thorax_prox_x', 'y': 'thorax_prox_y', 'z': 'thorax_prox_z'}
        
        # Calculate Velocities
        cog_velo = calculate_velocity(pitch_land, cog_cols)
        torso_velo = calculate_velocity(pitch_land, torso_cols)
        prox_velo = calculate_velocity(pitch_land, prox_cols)
        
        # Plot Velocities (Left Axis)
        color_cog = 'tab:blue'
        color_torso = 'tab:orange'
        color_prox = 'tab:red'
        
        ax1.plot(pitch_land['rel_time'], cog_velo['vx'], label='COG Velo', color=color_cog)
        ax1.plot(pitch_land['rel_time'], torso_velo['vx'], label='Trunk Center Velo', color=color_torso)
        ax1.plot(pitch_land['rel_time'], prox_velo['vx'], label='Trunk Prox Velo', color=color_prox, linestyle='--')
        
        ax1.set_ylabel('Forward Velocity (m/s)')
        ax1.set_title(f'{label}: Linear Velocity vs Trunk Flexion')
        ax1.grid(True)
        
        # Plot Angle (Right Axis)
        ax2 = ax1.twinx()
        color_angle = 'tab:green'
        
        # Need to merge or interpolate if times don't match exactly?
        # Usually they match if from same system. Let's assume they map by time or just plot on same x-axis.
        # Check sampling rate. Mocap usually same rate.
        
        ax2.plot(pitch_ang['rel_time'], pitch_ang['torso_angle_x'], label='Trunk Flexion', color=color_angle, linestyle='-.', linewidth=2)
        ax2.set_ylabel('Trunk Flexion (deg)', color=color_angle)
        ax2.tick_params(axis='y', labelcolor=color_angle)
        
        # Lines
        ax1.axvline(rel_fp_time, color='gray', linestyle=':', label='Foot Plant')
        ax1.axvline(0, color='black', linestyle='--', label='Ball Release')
        
        # Legend (Combine axes)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    axes[1].set_xlabel('Time (s) relative to Ball Release')
    axes[1].set_xlim(-1.0, 0.2)
    
    plt.tight_layout()
    plt.savefig('../../imgs/linear_velocity_timeseries_overlay.png')
    print("Plot saved to ../../imgs/linear_velocity_timeseries_overlay.png")

if __name__ == "__main__":
    main()
