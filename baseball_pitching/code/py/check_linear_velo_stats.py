
import pandas as pd
import numpy as np
import zipfile
import os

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
    df = df.sort_values(time_col)
    dt = df[time_col].diff()
    velos = {}
    for ax in ['x', 'y', 'z']:
        pos = df[pos_cols[ax]]
        v = pos.diff() / dt
        v = v.rolling(window=5, center=True).mean()
        velos[ax] = v
    mag = np.sqrt(velos['x']**2 + velos['y']**2 + velos['z']**2)
    return pd.DataFrame({'vx': velos['x'], 'time': df[time_col]})

def main():
    poi = load_poi()
    if poi is None: return

    poi = poi.sort_values('pitch_speed_mph', ascending=False)
    fast_pitch = poi.iloc[0]
    median_pitch = poi.iloc[len(poi)//2]
    
    pitch_ids = [fast_pitch['session_pitch'], median_pitch['session_pitch']]
    
    df_land = load_landmarks(pitch_ids)
    
    for pid in pitch_ids:
        pitch_data = df_land[df_land['session_pitch'] == pid].copy()
        speed = fast_pitch['pitch_speed_mph'] if pid == fast_pitch['session_pitch'] else median_pitch['pitch_speed_mph']
        
        # Calculate Velocities
        pitch_data['torso_x'] = (pitch_data['thorax_prox_x'] + pitch_data['thorax_dist_x']) / 2
        pitch_data['torso_y'] = (pitch_data['thorax_prox_y'] + pitch_data['thorax_dist_y']) / 2
        pitch_data['torso_z'] = (pitch_data['thorax_prox_z'] + pitch_data['thorax_dist_z']) / 2
        
        cog_velo = calculate_velocity(pitch_data, {'x': 'centerofmass_x', 'y': 'centerofmass_y', 'z': 'centerofmass_z'})
        torso_velo = calculate_velocity(pitch_data, {'x': 'torso_x', 'y': 'torso_y', 'z': 'torso_z'})
        
        # Stats
        max_cog_vx = cog_velo['vx'].max()
        max_torso_vx = torso_velo['vx'].max()
        
        print(f"Pitch {pid} ({speed} mph):")
        print(f"  Max COG Forward Velo: {max_cog_vx:.2f} m/s")
        print(f"  Max Trunk Forward Velo: {max_torso_vx:.2f} m/s")

if __name__ == "__main__":
    main()
