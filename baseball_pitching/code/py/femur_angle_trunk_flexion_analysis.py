# -*- coding: utf-8 -*-
"""
femur_angle_trunk_flexion_analysis.py
------------------------------------
分析股骨在 FP 與 BR 時與垂直線的夾角，以及其與 BR 時軀幹前傾的關係。
股骨與垂直線的夾角計算方式：使用 hip_angle_x (髖部屈曲/伸展)。
在棒球生物力學中，髖部屈曲角度通常反映了股骨相對於骨盆的角度，
但我們需要的是股骨相對於垂直線的角度。
根據 GCS，Z 軸向上。股骨的角度可以從 hip_angle_x 推算。
"""

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 設定英文字體
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12})

def load_data():
    """載入資料"""
    print("Loading data...")
    
    # 讀取關節角度數據
    with zipfile.ZipFile('baseball_pitching/data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 讀取元數據
    metadata = pd.read_csv('baseball_pitching/data/metadata.csv')
    
    # 合併數據
    data = joint_angles.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                             on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    return data

def extract_metrics(data):
    """提取 FP 與 BR 時的指標"""
    print("Extracting metrics...")
    
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        if len(group) < 10:
            continue
            
        # 足著地時間點 (100% BW)
        fp_time = group['fp_100_time'].iloc[0]
        # 球釋放時間點
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
        
        # 找到 FP 時的數據
        fp_idx = np.argmin(np.abs(group['time'] - fp_time))
        # 後腳股骨在 FP 時的角度 (使用 rear_hip_angle_x)
        # Femur_Angle = Pelvis_Tilt - Hip_Angle_X (因為 Extension 為正，Flexion 為負)
        fp_pelvis_tilt = group['pelvis_angle_x'].iloc[fp_idx]
        fp_rear_hip_angle = group['rear_hip_angle_x'].iloc[fp_idx]
        fp_femur_angle = fp_pelvis_tilt - fp_rear_hip_angle
        
        # 找到 BR 時的數據
        br_idx = np.argmin(np.abs(group['time'] - br_time))
        br_pelvis_tilt = group['pelvis_angle_x'].iloc[br_idx]
        br_rear_hip_angle = group['rear_hip_angle_x'].iloc[br_idx]
        br_femur_angle = br_pelvis_tilt - br_rear_hip_angle
        
        # BR 時軀幹前傾
        br_trunk_flexion = group['torso_angle_x'].iloc[br_idx]
        
        results.append({
            'session_pitch': session_pitch,
            'fp_femur_angle': fp_femur_angle,
            'br_femur_angle': br_femur_angle,
            'br_trunk_flexion': br_trunk_flexion,
            'pitch_speed_mph': group['pitch_speed_mph'].iloc[0]
        })
    
    return pd.DataFrame(results)

def plot_relationship(df, x_col, y_col, x_label, y_label, title, filename):
    """繪製散布圖與回歸線"""
    plt.figure(figsize=(10, 8))
    
    x = df[x_col]
    y = df[y_col]
    
    # 散布圖
    plt.scatter(x, y, alpha=0.6, color='#3498db', edgecolors='white')
    
    # 回歸線
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    line = slope * x + intercept
    plt.plot(x, line, color='#e74c3c', linewidth=2, label=f'y={slope:.2f}x+{intercept:.2f}\nr={r_value:.3f}, p={p_value:.4f}')
    
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_path = f'baseball_pitching/imgs/{filename}'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to: {output_path}")
    plt.close()

def main():
    data = load_data()
    metrics_df = extract_metrics(data)
    
    if len(metrics_df) > 0:
        # 1. FP 後腳股骨角度 vs BR 軀幹前傾
        plot_relationship(
            metrics_df, 
            'fp_femur_angle', 'br_trunk_flexion',
            'Rear Femur Angle at FP (deg)', 'Trunk Flexion at BR (deg)',
            'Relationship: Rear Femur Angle at FP vs Trunk Flexion at BR',
            'rear_femur_fp_vs_trunk_br.png'
        )
        
        # 2. BR 後腳股骨角度 vs BR 軀幹前傾
        plot_relationship(
            metrics_df, 
            'br_femur_angle', 'br_trunk_flexion',
            'Rear Femur Angle at BR (deg)', 'Trunk Flexion at BR (deg)',
            'Relationship: Rear Femur Angle at BR vs Trunk Flexion at BR',
            'rear_femur_br_vs_trunk_br.png'
        )
        
        # 輸出結論到 ult_mechanics.md
        r_fp, p_fp = stats.pearsonr(metrics_df['fp_femur_angle'], metrics_df['br_trunk_flexion'])
        r_br, p_br = stats.pearsonr(metrics_df['br_femur_angle'], metrics_df['br_trunk_flexion'])
        
        print(f"\nSummary (Rear Leg):")
        print(f"Correlation (Rear FP Femur Angle vs BR Trunk Flexion): r = {r_fp:.3f}, p = {p_fp:.4f}")
        print(f"Correlation (Rear BR Femur Angle vs BR Trunk Flexion): r = {r_br:.3f}, p = {p_br:.4f}")

if __name__ == "__main__":
    main()
