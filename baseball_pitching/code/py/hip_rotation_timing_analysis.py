import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """載入關節速度數據"""
    print("正在載入關節速度數據...")
    df_velos = pd.read_csv('../../data/full_sig/joint_velos.csv')
    return df_velos

def find_peak_timing(data, time_col, value_col, event_times):
    """找到foot plant前的峰值時間點"""
    # 從foot plant前0.3秒開始尋找峰值
    fp_time = event_times['fp_100_time']
    
    # 只在foot plant前尋找峰值
    mask = (data[time_col] >= fp_time - 0.3) & (data[time_col] <= fp_time)
    if not mask.any():
        return None
        
    time_window = data.loc[mask, time_col].values
    value_window = data.loc[mask, value_col].values
    
    # 濾波數據
    if len(value_window) > 5:
        smoothed = gaussian_filter1d(value_window, sigma=1)
    else:
        smoothed = value_window
    
    # 尋找峰值（絕對值最大）
    peaks, _ = find_peaks(np.abs(smoothed), height=np.percentile(np.abs(smoothed), 60))
    
    if len(peaks) == 0:
        # 如果沒找到峰值，使用絕對值最大值
        max_idx = np.argmax(np.abs(smoothed))
        return time_window[max_idx]
    else:
        # 使用絕對值最高的峰值
        peak_idx = peaks[np.argmax(np.abs(smoothed[peaks]))]
        return time_window[peak_idx]

def analyze_hip_rotation_timing(df):
    """分析髖部旋轉速度時序"""
    print("正在分析髖部旋轉速度時序...")
    
    results = []
    
    for session_pitch in df['session_pitch'].unique():
        pitch_data = df[df['session_pitch'] == session_pitch].copy()
        
        if len(pitch_data) < 10:  # 數據太少跳過
            continue
            
        # 獲取事件時間
        event_times = {
            'fp_100_time': pitch_data['fp_100_time'].iloc[0],
            'BR_time': pitch_data['BR_time'].iloc[0]
        }
        
        if pd.isna(event_times['fp_100_time']) or pd.isna(event_times['BR_time']):
            continue
            
        # 後腳內旋速度：乘以負號轉換為內旋正值
        pitch_data['rear_hip_internal_velo'] = -pitch_data['rear_hip_velo_z']
        
        # 找到後腳內旋速度峰值時間（foot plant前）
        rear_hip_peak_time = find_peak_timing(
            pitch_data, 
            'time', 
            'rear_hip_internal_velo', 
            event_times
        )
        
        # 找到前腳外旋速度峰值時間（foot plant前）
        lead_hip_peak_time = find_peak_timing(
            pitch_data, 
            'time', 
            'lead_hip_velo_z', 
            event_times
        )
        
        if rear_hip_peak_time is not None and lead_hip_peak_time is not None:
            # 確定哪個動作先達到峰值
            if rear_hip_peak_time < lead_hip_peak_time:
                group = 'Rear Hip Internal Peak First'
                time_diff = lead_hip_peak_time - rear_hip_peak_time
            else:
                group = 'Lead Hip External Peak First'
                time_diff = rear_hip_peak_time - lead_hip_peak_time
                
            results.append({
                'session_pitch': session_pitch,
                'group': group,
                'rear_hip_peak_time': rear_hip_peak_time,
                'lead_hip_peak_time': lead_hip_peak_time,
                'time_difference': time_diff,
                'fp_100_time': event_times['fp_100_time'],
                'BR_time': event_times['BR_time']
            })
    
    return pd.DataFrame(results)

def create_overlay_plots(df, timing_results):
    """創建髖部旋轉速度分組疊圖"""
    print("正在創建髖部旋轉速度分組疊圖...")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # 設置字體
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    groups = timing_results['group'].unique()
    
    # 定義顏色
    group_colors = {'Rear Hip Internal Peak First': 'red', 'Lead Hip External Peak First': 'blue'}
    
    # 創建時間軸（統一的時間點）
    time_points = np.linspace(-0.6, 0.6, 121)  # 0.01秒間隔
    
    for group in groups:
        group_pitches = timing_results[timing_results['group'] == group]['session_pitch'].values
        
        rear_hip_all_data = []
        lead_hip_all_data = []
        
        # 收集所有數據並插值到統一時間軸
        for session_pitch in group_pitches:
            pitch_data = df[df['session_pitch'] == session_pitch].copy()
            
            if len(pitch_data) < 10:
                continue
                
            # 獲取事件時間
            fp_time = pitch_data['fp_100_time'].iloc[0]
            if pd.isna(fp_time):
                continue
            
            # 以foot plant為基準的相對時間
            pitch_data['time_relative'] = pitch_data['time'] - fp_time
            
            # 後腳內旋速度：乘以負號轉換為內旋正值
            pitch_data['rear_hip_internal_velo'] = -pitch_data['rear_hip_velo_z']
            
            # 保留從foot plant前後的數據
            mask = (pitch_data['time_relative'] >= -0.6) & (pitch_data['time_relative'] <= 0.6)
            plot_data = pitch_data[mask].sort_values('time_relative')
            
            if len(plot_data) > 10:
                # 插值到統一時間軸
                rear_interp = np.interp(time_points, plot_data['time_relative'], plot_data['rear_hip_internal_velo'])
                lead_interp = np.interp(time_points, plot_data['time_relative'], plot_data['lead_hip_velo_z'])
                
                rear_hip_all_data.append(rear_interp)
                lead_hip_all_data.append(lead_interp)
        
        if len(rear_hip_all_data) > 5:  # 至少5個樣本才計算平均
            # 計算平均和標準誤
            rear_mean = np.mean(rear_hip_all_data, axis=0)
            rear_sem = np.std(rear_hip_all_data, axis=0) / np.sqrt(len(rear_hip_all_data))
            
            lead_mean = np.mean(lead_hip_all_data, axis=0)
            lead_sem = np.std(lead_hip_all_data, axis=0) / np.sqrt(len(lead_hip_all_data))
            
            color = group_colors[group]
            
            # 繪製後腳髖部內旋速度
            ax.plot(time_points, rear_mean, 
                   color=color, linewidth=3, 
                   label=f'Rear Hip Internal Rotation Velocity ({group}, n={len(rear_hip_all_data)})',
                   linestyle='-')
            
            ax.fill_between(time_points, 
                           rear_mean - rear_sem, 
                           rear_mean + rear_sem,
                           color=color, alpha=0.2)
            
            # 繪製前腳髖部外旋速度
            ax.plot(time_points, lead_mean, 
                   color=color, linewidth=3, 
                   label=f'Lead Hip External Rotation Velocity ({group}, n={len(lead_hip_all_data)})',
                   linestyle='--')
            
            ax.fill_between(time_points, 
                           lead_mean - lead_sem, 
                           lead_mean + lead_sem,
                           color=color, alpha=0.2)
    
    # 設置圖表
    ax.set_title('Hip Rotation Velocity Analysis\nTime Series Comparison', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time relative to Foot Plant (s)', fontsize=14)
    ax.set_ylabel('Angular Velocity (deg/s)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc='best')
    
    # 添加foot plant標記
    ax.axvline(x=0, color='black', linestyle=':', linewidth=2, alpha=0.8)
    ax.text(0.02, ax.get_ylim()[1]*0.9, 'Foot Plant', fontsize=12, 
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 設置坐標軸範圍
    ax.set_xlim(-0.6, 0.6)
    
    plt.tight_layout()
    plt.savefig('../../imgs/hip_rotation_velocity_overlay.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_summary_analysis(timing_results):
    """創建分析總結"""
    print("正在創建分析總結...")
    
    print("\n=== 髖部旋轉速度時序分析結果 ===")
    print(f"總投球數: {len(timing_results)}")
    
    for group in timing_results['group'].unique():
        group_data = timing_results[timing_results['group'] == group]
        print(f"\n{group} 組:")
        print(f"  投球數: {len(group_data)}")
        print(f"  平均時間差: {group_data['time_difference'].mean():.3f} ± {group_data['time_difference'].std():.3f} 秒")
    
    # 創建時間差分布圖
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    for group in timing_results['group'].unique():
        group_data = timing_results[timing_results['group'] == group]
        ax.hist(group_data['time_difference'], alpha=0.7, label=group, bins=15)
    
    ax.set_xlabel('Time Difference Between Peak Velocities (seconds)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Peak Timing Differences', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../../imgs/hip_rotation_timing_summary.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函數"""
    print("=== 髖部旋轉速度驅動因素分析 ===")
    
    # 載入數據
    df = load_data()
    
    # 分析時序
    timing_results = analyze_hip_rotation_timing(df)
    
    if len(timing_results) == 0:
        print("沒有找到有效的數據進行分析")
        return
    
    # 創建疊圖
    create_overlay_plots(df, timing_results)
    
    # 創建分析總結
    create_summary_analysis(timing_results)
    
    print("\n分析完成！圖表已保存至 ../../imgs/ 目錄")

if __name__ == "__main__":
    main() 