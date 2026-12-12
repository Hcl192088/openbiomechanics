import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import os

def analyze_short_pitcher_metrics():
    # 1. 載入數據
    metadata_path = 'baseball_pitching/data/metadata.csv'
    joint_angles_path = 'baseball_pitching/data/full_sig/joint_angles.csv'
    joint_velos_path = 'baseball_pitching/data/full_sig/joint_velos.csv'
    
    if not os.path.exists(metadata_path) or not os.path.exists(joint_angles_path) or not os.path.exists(joint_velos_path):
        print("Data files not found.")
        return

    metadata = pd.read_csv(metadata_path)
    joint_angles = pd.read_csv(joint_angles_path)
    joint_velos = pd.read_csv(joint_velos_path)
    
    # 2. 篩選身高低於 6ft (約 1.8288 公尺) 的投手
    height_threshold_m = 1.8288
    short_pitchers_metadata = metadata[metadata['session_height_m'] < height_threshold_m]
    
    if short_pitchers_metadata.empty:
        print("No pitchers found below 6ft.")
        return
        
    short_pitcher_sessions = short_pitchers_metadata['session_pitch'].unique()
    
    # 3. 計算指標
    results = []
    short_joint_angles = joint_angles[joint_angles['session_pitch'].isin(short_pitcher_sessions)]
    short_joint_velos = joint_velos[joint_velos['session_pitch'].isin(short_pitcher_sessions)]
    
    for session_pitch, group_angles in short_joint_angles.groupby('session_pitch'):
        group_velos = short_joint_velos[short_joint_velos['session_pitch'] == session_pitch]
        
        if group_velos.empty:
            continue
            
        # 骨盆角速度峰值 (pelvis_velo_z)
        max_pelvis_rot_velo = group_velos['pelvis_velo_z'].abs().max()
        
        # 後髖內轉角速度峰值 (rear_hip_velo_z)
        # 根據棒球生物力學，內轉速度通常在加速期達到峰值
        max_rear_hip_int_rot_velo = group_velos['rear_hip_velo_z'].abs().max()
        
        # 原有的 FP/BR 指標
        fp_time = group_angles['fp_100_time'].iloc[0]
        br_time = group_angles['BR_time'].iloc[0]
        
        sep_fp = np.nan
        trunk_flexion_br = np.nan
        
        if not pd.isna(fp_time):
            fp_idx = np.argmin(np.abs(group_angles['time'] - fp_time))
            sep_fp = abs(group_angles['torso_pelvis_angle_z'].iloc[fp_idx])
            
        if not pd.isna(br_time):
            br_idx = np.argmin(np.abs(group_angles['time'] - br_time))
            trunk_flexion_br = group_angles['torso_angle_x'].iloc[br_idx]
        
        results.append({
            'session_pitch': session_pitch,
            'sep_fp': sep_fp,
            'trunk_flexion_br': trunk_flexion_br,
            'max_pelvis_rot_velo': max_pelvis_rot_velo,
            'max_rear_hip_int_rot_velo': max_rear_hip_int_rot_velo
        })
        
    results_df = pd.DataFrame(results)
    
    # 4. 合併球速數據
    merged_data = pd.merge(results_df, short_pitchers_metadata[['session_pitch', 'pitch_speed_mph']], on='session_pitch')
    
    # 5. 繪圖函數
    def plot_scatter(data, x_col, y_col, title, xlabel, ylabel, filename):
        clean_data = data.dropna(subset=[x_col, y_col])
        if clean_data.empty:
            return
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=clean_data, x=x_col, y=y_col, alpha=0.7)
        slope, intercept = np.polyfit(clean_data[x_col], clean_data[y_col], 1)
        x_range = np.array([clean_data[x_col].min(), clean_data[x_col].max()])
        plt.plot(x_range, slope * x_range + intercept, color='red', 
                 label=f'Regression Line (y={slope:.2f}x+{intercept:.2f})')
        corr, p_val = pearsonr(clean_data[x_col], clean_data[y_col])
        plt.title(f'{title}\nCorrelation: {corr:.2f}, p-value: {p_val:.4f}')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(f'baseball_pitching/imgs/{filename}')
        plt.close()
        print(f"{filename} saved. Correlation: {corr:.2f}")

    # 執行繪圖
    plot_scatter(merged_data, 'sep_fp', 'pitch_speed_mph', 
                 'Shoulder-Hip Separation at FP vs Pitch Speed (Height < 6ft)',
                 'Shoulder-Hip Separation at FP (degrees)', 'Pitch Speed (mph)', 
                 'short_pitcher_sep_vs_speed.png')
                 
    plot_scatter(merged_data, 'trunk_flexion_br', 'pitch_speed_mph', 
                 'Trunk Flexion at BR vs Pitch Speed (Height < 6ft)',
                 'Trunk Flexion at BR (degrees)', 'Pitch Speed (mph)', 
                 'short_pitcher_trunk_flexion_br_vs_speed.png')
                 
    plot_scatter(merged_data, 'max_pelvis_rot_velo', 'pitch_speed_mph', 
                 'Max Pelvis Rotation Velocity vs Pitch Speed (Height < 6ft)',
                 'Max Pelvis Rotation Velocity (deg/s)', 'Pitch Speed (mph)', 
                 'short_pitcher_pelvis_velo_vs_speed.png')
                 
    plot_scatter(merged_data, 'max_rear_hip_int_rot_velo', 'pitch_speed_mph', 
                 'Max Rear Hip Int. Rotation Velocity vs Pitch Speed (Height < 6ft)',
                 'Max Rear Hip Int. Rotation Velocity (deg/s)', 'Pitch Speed (mph)', 
                 'short_pitcher_rear_hip_velo_vs_speed.png')

if __name__ == "__main__":
    analyze_short_pitcher_metrics()


if __name__ == "__main__":
    analyze_short_pitcher_metrics()

