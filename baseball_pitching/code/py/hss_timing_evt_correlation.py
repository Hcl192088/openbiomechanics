import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    print("載入數據...")
    # Load angles
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        angles_df = pd.read_csv(zf.open('joint_angles.csv'), usecols=['session_pitch', 'time', 'fp_100_time', 'torso_pelvis_angle_z'])
        
    # Load forces/moments
    with zipfile.ZipFile('../../data/full_sig/forces_moments.zip', 'r') as zf:
        forces_df = pd.read_csv(zf.open('forces_moments.csv'), usecols=['session_pitch', 'time', 'elbow_moment_x', 'elbow_moment_y', 'elbow_moment_z'])
        
    # Load metadata
    metadata_df = pd.read_csv('../../data/metadata.csv', usecols=['session_pitch', 'pitch_speed_mph'])
    
    # Merge datasets
    data = pd.merge(angles_df, forces_df, on=['session_pitch', 'time'], how='inner')
    data = pd.merge(data, metadata_df, on='session_pitch', how='left')
    
    data = data.dropna(subset=['pitch_speed_mph'])
    print(f"載入了 {data['session_pitch'].nunique()} 個投球的合併數據")
    return data

def extract_features(data):
    results = []
    print("開始特徵提取...")
    for sp, group in data.groupby('session_pitch'):
        fp_time = group['fp_100_time'].iloc[0]
        if pd.isna(fp_time):
            continue
            
        # Define window around FP (-0.2s to +0.3s) where peak HSS usually occurs
        window = group[(group['time'] >= fp_time - 0.2) & (group['time'] <= fp_time + 0.3)]
        if window.empty:
            continue
            
        # Peak HSS
        max_hss_idx = window['torso_pelvis_angle_z'].idxmax()
        peak_hss_time = window.loc[max_hss_idx, 'time']
        
        time_to_peak_hss_ms = (peak_hss_time - fp_time) * 1000
        
        # Max torque in early cocking to acceleration phase (FP to BR)
        # We'll just look within +0.3s of FP assuming BR happens shortly after
        torque_window = group[(group['time'] >= fp_time) & (group['time'] <= fp_time + 0.3)]
        if torque_window.empty:
            continue
            
        evt_x = torque_window['elbow_moment_x'].abs().max()
        evt_y = torque_window['elbow_moment_y'].abs().max()
        evt_z = torque_window['elbow_moment_z'].abs().max()
        
        speed = group['pitch_speed_mph'].iloc[0]
        
        results.append({
            'session_pitch': sp,
            'speed': speed,
            'hss_timing_ms': time_to_peak_hss_ms,
            'peak_evt_x': evt_x,
            'peak_evt_y': evt_y,
            'peak_evt_z': evt_z
        })
        
    df = pd.DataFrame(results).dropna()
    print(f"提取完成，包含 {len(df)} 筆特徵")
    
    # Remove outliers
    z1 = np.abs(stats.zscore(df['hss_timing_ms']))
    z2 = np.abs(stats.zscore(df['peak_evt_y']))
    
    df_clean = df[(z1 < 3) & (z2 < 3)]
    print(f"移除異常值後剩餘 {len(df_clean)} 筆資料")
    return df_clean

def analyze_and_plot(df):
    print("\n--- 相關性分析 ---")
    metrics = ['peak_evt_x', 'peak_evt_y', 'peak_evt_z']
    best_evt = metrics[0]
    best_r = 0
    for m in metrics:
        r, p = stats.pearsonr(df['hss_timing_ms'], df[m])
        print(f"HSS高峰時間 vs {m}: r = {r:.3f}, p = {p:.3f}")
        if abs(r) > abs(best_r):
            best_r = r
            best_evt = m
            
    r, p = stats.pearsonr(df['hss_timing_ms'], df[best_evt])
    print(f"選擇力矩指標為 {best_evt}")
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df['hss_timing_ms'], df[best_evt], alpha=0.5)
    
    # Add regression line
    m, b = np.polyfit(df['hss_timing_ms'], df[best_evt], 1)
    plt.plot(df['hss_timing_ms'], m*df['hss_timing_ms'] + b, color='red')
    
    plt.title(f'肩髖分離峰值發生時間 (相對於FP) vs 手肘外翻力矩 ({best_evt})\nr = {r:.3f}, p = {p:.3f}')
    plt.xlabel('HSS 峰值發生時間 (ms, 0=足地)')
    plt.ylabel(f'Peak Elbow Valgus Torque ({best_evt})')
    plt.grid(True, alpha=0.3)
    
    os.makedirs('../../imgs', exist_ok=True)
    out_path = '../../imgs/hss_timing_evt_correlation.png'
    plt.savefig(out_path, dpi=300)
    print(f"\n圖表已儲存至 {out_path}")
    
    print("\n=== 結論 ===")
    print(f"平均肩髖分離峰值發生在足地後 {df['hss_timing_ms'].mean():.1f} 毫秒")
    if p < 0.05:
        if r > 0:
            print("結論: 肩髖分離峰值(開始縮小)時間越【晚】(越遠離或晚於足地)，手肘外翻力矩顯著【越大】。這代表肩髖分離結束得越晚，手肘壓力越大。")
        else:
            print("結論: 肩髖分離峰值(開始縮小)時間越【晚】(越遠離或晚於足地)，手肘外翻力矩顯著【越小】。")
    else:
        print("結論: 肩髖分離峰值(開始縮小)時間與手肘外翻力矩【沒有統計學上的顯著關聯】。")

def main():
    data = load_data()
    features = extract_features(data)
    analyze_and_plot(features)
    
if __name__ == "__main__":
    main()
