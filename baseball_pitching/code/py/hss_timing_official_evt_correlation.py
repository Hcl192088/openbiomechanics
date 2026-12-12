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
    # Load angles for HSS calculation
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        angles_df = pd.read_csv(zf.open('joint_angles.csv'), usecols=['session_pitch', 'time', 'fp_100_time', 'torso_pelvis_angle_z'])
        
    # Load official POI metrics for elbow_varus_moment
    poi_df = pd.read_csv('../../data/poi/poi_metrics.csv', usecols=['session_pitch', 'elbow_varus_moment'])
    
    # Load metadata
    metadata_df = pd.read_csv('../../data/metadata.csv', usecols=['session_pitch', 'pitch_speed_mph'])
    
    # Extract HSS timing from angles_df
    results = []
    print("提取 HSS 峰值時間...")
    for sp, group in angles_df.groupby('session_pitch'):
        fp_time = group['fp_100_time'].iloc[0]
        if pd.isna(fp_time):
            continue
            
        # Window around FP (-0.2s to +0.3s)
        window = group[(group['time'] >= fp_time - 0.2) & (group['time'] <= fp_time + 0.3)]
        if window.empty:
            continue
            
        max_hss_idx = window['torso_pelvis_angle_z'].idxmax()
        peak_hss_time = window.loc[max_hss_idx, 'time']
        time_to_peak_hss_ms = (peak_hss_time - fp_time) * 1000
        
        results.append({
            'session_pitch': sp,
            'hss_timing_ms': time_to_peak_hss_ms
        })
        
    hss_df = pd.DataFrame(results)
    
    # Merge datasets
    data = pd.merge(hss_df, poi_df, on='session_pitch', how='inner')
    data = pd.merge(data, metadata_df, on='session_pitch', how='left')
    
    data = data.dropna(subset=['elbow_varus_moment', 'pitch_speed_mph'])
    print(f"最終分析包含 {len(data)} 個投球")
    return data

def analyze_and_plot(df):
    print("\n--- 相關性分析 (官方 elbow_varus_moment) ---")
    
    # Remove outliers
    z1 = np.abs(stats.zscore(df['hss_timing_ms']))
    z2 = np.abs(stats.zscore(df['elbow_varus_moment']))
    df_clean = df[(z1 < 3) & (z2 < 3)]
    
    r, p = stats.pearsonr(df_clean['hss_timing_ms'], df_clean['elbow_varus_moment'])
    print(f"HSS高峰時間 vs 官方 elbow_varus_moment: r = {r:.4f}, p = {p:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df_clean['hss_timing_ms'], df_clean['elbow_varus_moment'], alpha=0.5)
    
    # Add regression line
    m, b = np.polyfit(df_clean['hss_timing_ms'], df_clean['elbow_varus_moment'], 1)
    plt.plot(df_clean['hss_timing_ms'], m*df_clean['hss_timing_ms'] + b, color='red')
    
    plt.title(f'肩髖分離峰值時間 (相對於FP) vs 官方手肘內翻力矩\nr = {r:.3f}, p = {p:.3f}')
    plt.xlabel('HSS 峰值發生時間 (ms, 0=足地)')
    plt.ylabel('Official Elbow Varus Moment')
    plt.grid(True, alpha=0.3)
    
    os.makedirs('../../imgs', exist_ok=True)
    out_path = '../../imgs/hss_timing_official_evt_correlation.png'
    plt.savefig(out_path, dpi=300)
    print(f"\n圖表已儲存至 {out_path}")
    
    # Save statistics for reporting
    with open('official_result.txt', 'w') as f:
        f.write(f"Official r: {round(r, 4)}\n")
        f.write(f"Official p: {round(p, 4)}\n")
        f.write(f"Average peak HSS timing: {df_clean.hss_timing_ms.mean()}\n")

def main():
    data = load_data()
    analyze_and_plot(data)
    
if __name__ == "__main__":
    main()
