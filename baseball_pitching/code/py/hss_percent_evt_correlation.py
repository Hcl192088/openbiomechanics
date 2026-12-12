import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_all_data():
    print("載入原始數據及 POI 指標...")
    # Load angles
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        angles_df = pd.read_csv(zf.open('joint_angles.csv'), usecols=['session_pitch', 'time', 'fp_100_time', 'BR_time', 'torso_pelvis_angle_z'])
        
    # Load POI metrics
    poi_df = pd.read_csv('../../data/poi/poi_metrics.csv', usecols=['session_pitch', 'elbow_varus_moment'])
    
    # Load metadata
    metadata_df = pd.read_csv('../../data/metadata.csv', usecols=['session_pitch', 'pitch_speed_mph'])
    
    return angles_df, poi_df, metadata_df

def process_metrics(angles_df, poi_df, metadata_df):
    results = []
    print("計算百分比時間 (FP=0%, BR=100%)...")
    
    for sp, group in angles_df.groupby('session_pitch'):
        fp_time = group['fp_100_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time) or br_time <= fp_time:
            continue
            
        # Find peak HSS in a reasonable window around FP to MER
        # Usually it peaks near FP
        # We search from FP-0.1s to BR
        window = group[(group['time'] >= fp_time - 0.1) & (group['time'] <= br_time)]
        if window.empty:
            continue
            
        peak_idx = window['torso_pelvis_angle_z'].idxmax()
        peak_time = window.loc[peak_idx, 'time']
        
        # Calculate percentage: FP is 0, BR is 100
        # (peak_time - fp_time) / (br_time - fp_time) * 100
        hss_percent = (peak_time - fp_time) / (br_time - fp_time) * 100
        
        results.append({
            'session_pitch': sp,
            'hss_percent': hss_percent,
            'peak_hss_val': window.loc[peak_idx, 'torso_pelvis_angle_z']
        })
        
    hss_metrics = pd.DataFrame(results)
    data = pd.merge(hss_metrics, poi_df, on='session_pitch', how='inner')
    data = pd.merge(data, metadata_df, on='session_pitch', how='left')
    
    return data.dropna(subset=['elbow_varus_moment'])

def plot_sample_pitch(angles_df, sample_sp):
    print(f"繪製代表性投球時序圖 ({sample_sp})...")
    pitch_data = angles_df[angles_df['session_pitch'] == sample_sp].copy()
    
    fp_time = pitch_data['fp_100_time'].iloc[0]
    br_time = pitch_data['BR_time'].iloc[0]
    
    # Zoom in on FP-0.1 to BR+0.05
    plot_data = pitch_data[(pitch_data['time'] >= fp_time - 0.1) & (pitch_data['time'] <= br_time + 0.05)]
    
    # Normalize time for plotting: FP=0, BR=100
    plot_data['time_percent'] = (plot_data['time'] - fp_time) / (br_time - fp_time) * 100
    
    plt.figure(figsize=(10, 6))
    plt.plot(plot_data['time_percent'], plot_data['torso_pelvis_angle_z'], label='肩髖分離度 (HSS)', linewidth=2)
    
    # Find peak HSS in the window
    peak_idx = plot_data['torso_pelvis_angle_z'].idxmax()
    peak_x = plot_data.loc[peak_idx, 'time_percent']
    peak_y = plot_data.loc[peak_idx, 'torso_pelvis_angle_z']
    
    plt.scatter([peak_x], [peak_y], color='red', zorder=5)
    plt.annotate(f'峰值: {peak_x:.1f}%', (peak_x, peak_y), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color='red')
    
    plt.axvline(0, color='gray', linestyle='--', label='足地 (FP)')
    plt.axvline(100, color='green', linestyle='--', label='球釋放 (BR)')
    
    plt.title(f'選手肩髖分離時序圖 (Normalized Time)\nPitch: {sample_sp}')
    plt.xlabel('投球階段百分比 (FP=0%, BR=100%)')
    plt.ylabel('肩髖分離角度 (度)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs('../../imgs', exist_ok=True)
    plt.savefig('../../imgs/hss_sample_timeline.png', dpi=300)
    print("時序圖已儲存。")

def analyze_correlation(df):
    print("\n--- 相關性分析 (百分比時間) ---")
    
    # Outlier removal
    z1 = np.abs(stats.zscore(df['hss_percent']))
    z2 = np.abs(stats.zscore(df['elbow_varus_moment']))
    df_clean = df[(z1 < 3) & (z2 < 3)]
    
    r, p = stats.pearsonr(df_clean['hss_percent'], df_clean['elbow_varus_moment'])
    print(f"HSS高峰百分比 vs 官方 EVT: r = {r:.4f}, p = {p:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df_clean['hss_percent'], df_clean['elbow_varus_moment'], alpha=0.5)
    
    m, b = np.polyfit(df_clean['hss_percent'], df_clean['elbow_varus_moment'], 1)
    plt.plot(df_clean['hss_percent'], m*df_clean['hss_percent'] + b, color='red')
    
    plt.title(f'肩髖分離峰值百分比 (FP=0, BR=100) vs 官方手肘內翻力矩\nr = {r:.3f}, p = {p:.3f}')
    plt.xlabel('HSS 峰值時機 (Phase %)')
    plt.ylabel('Official Elbow Varus Moment')
    plt.grid(True, alpha=0.3)
    
    plt.savefig('../../imgs/hss_percent_evt_correlation.png', dpi=300)
    
    # Stats output
    with open('percent_result.txt', 'w') as f:
        f.write(f"r: {round(r, 4)}\n")
        f.write(f"p: {round(p, 4)}\n")
        f.write(f"Mean HSS %: {df_clean['hss_percent'].mean()}\n")

def main():
    angles_df, poi_df, metadata_df = load_all_data()
    data = process_metrics(angles_df, poi_df, metadata_df)
    
    if len(data) > 0:
        analyze_correlation(data)
        # Select one pitch from a high speed session if possible
        sample_pitch = data.sort_values('pitch_speed_mph', ascending=False)['session_pitch'].iloc[0]
        plot_sample_pitch(angles_df, sample_pitch)
    
if __name__ == "__main__":
    main()
