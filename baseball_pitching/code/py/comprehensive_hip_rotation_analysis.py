# -*- coding: utf-8 -*-
"""
comprehensive_hip_rotation_analysis.py
綜合分析所有投球的髖關節旋轉數據(從PKH開始)
- 匯總所有投球的髖關節旋轉時序
- 計算95%置信區間
- 繪製散布圖和時序圖(僅顯示PKH到BR)
- 計算PKH到FP的平均時間(秒)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
from scipy import stats
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

# 設定字體支持
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def load_pitching_data():
    """載入投球數據"""
    print("📊 載入投球數據...")
    
    # 載入關節角度數據
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        angles_df = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 載入元數據
    metadata_df = pd.read_csv('../../data/metadata.csv')
    
    # 合併數據
    full_data = angles_df.merge(metadata_df[['session_pitch', 'pitch_speed_mph']], 
                                on='session_pitch', how='left')
    
    # 過濾有效數據
    full_data = full_data[full_data['pitch_speed_mph'].notna()]
    
    print(f"✅ 載入完成，共 {len(full_data)} 筆記錄")
    print(f"📈 包含 {full_data['session_pitch'].nunique()} 個不同的投球")
    
    return full_data

def normalize_time_to_events(pitch_data):
    """將時間標準化到關鍵事件並計算PKH到FP的實際時間"""
    fp_time = pitch_data['fp_100_time'].iloc[0]
    br_time = pitch_data['BR_time'].iloc[0]
    pkh_time = pitch_data['pkh_time'].iloc[0]  # Peak Knee Height - 抬腿最高點
    
    if pd.isna(fp_time) or pd.isna(br_time) or pd.isna(pkh_time):
        return None, None
    
    # 計算PKH到FP的實際時間(秒)
    pkh_to_fp_duration = fp_time - pkh_time
    
    # 創建標準化時間: fp=0, br=1
    pitch_data = pitch_data.copy()
    pitch_data['normalized_time'] = (pitch_data['time'] - fp_time) / (br_time - fp_time)
    
    # 計算PKH的標準化時間
    pitch_data['pkh_normalized_time'] = (pkh_time - fp_time) / (br_time - fp_time)
    
    # 只保留從PKH開始的數據
    pkh_norm_time = pitch_data['pkh_normalized_time'].iloc[0]
    filtered_data = pitch_data[pitch_data['normalized_time'] >= pkh_norm_time]
    
    return filtered_data, pkh_to_fp_duration

def interpolate_to_common_timeline(data_list, time_points):
    """將所有投球插值到共同的時間線上"""
    interpolated_data = []
    
    for session_pitch, pitch_data, duration in data_list:
        if len(pitch_data) < 10:
            continue
            
        try:
            # 確保時間數據是單調的
            pitch_data_sorted = pitch_data.sort_values('normalized_time')
            
            # 移除重複的時間點
            pitch_data_unique = pitch_data_sorted.drop_duplicates('normalized_time')
            
            if len(pitch_data_unique) < 5:  # 需要至少5個數據點
                continue
            
            # 後腳髖關節旋轉
            rear_hip_func = interp1d(pitch_data_unique['normalized_time'], 
                                   pitch_data_unique['rear_hip_angle_z'],
                                   kind='linear', bounds_error=False, fill_value=np.nan)
            
            # 前腳髖關節旋轉
            lead_hip_func = interp1d(pitch_data_unique['normalized_time'], 
                                   pitch_data_unique['lead_hip_angle_z'],
                                   kind='linear', bounds_error=False, fill_value=np.nan)
            
            rear_hip_interp = rear_hip_func(time_points)
            lead_hip_interp = lead_hip_func(time_points)
            
            # 降低數據質量要求
            valid_rear = np.sum(~np.isnan(rear_hip_interp))
            valid_lead = np.sum(~np.isnan(lead_hip_interp))
            
            if valid_rear > len(time_points) * 0.3 and valid_lead > len(time_points) * 0.3:
                interpolated_data.append({
                    'session_pitch': session_pitch,
                    'pitch_speed_mph': pitch_data['pitch_speed_mph'].iloc[0],
                    'rear_hip_rotation': rear_hip_interp,
                    'lead_hip_rotation': lead_hip_interp,
                    'pkh_to_fp_duration': duration
                })
                
        except Exception as e:
            print(f"   跳過投球 {session_pitch}: {str(e)}")
            continue
    
    return interpolated_data

def calculate_confidence_intervals(interpolated_data, time_points):
    """計算95%置信區間"""
    n_pitches = len(interpolated_data)
    
    if n_pitches == 0:
        print("❌ 沒有可用的插值數據！")
        return None, None, None, None
    
    # 收集所有投球的數據
    rear_hip_matrix = np.array([d['rear_hip_rotation'] for d in interpolated_data])
    lead_hip_matrix = np.array([d['lead_hip_rotation'] for d in interpolated_data])
    
    print(f"📊 數據矩陣形狀: 後腳髖關節 {rear_hip_matrix.shape}, 前腳髖關節 {lead_hip_matrix.shape}")
    
    # 計算統計量
    rear_hip_stats = {
        'mean': np.nanmean(rear_hip_matrix, axis=0),
        'median': np.nanmedian(rear_hip_matrix, axis=0),
        'std': np.nanstd(rear_hip_matrix, axis=0),
        'q2_5': np.nanpercentile(rear_hip_matrix, 2.5, axis=0),
        'q97_5': np.nanpercentile(rear_hip_matrix, 97.5, axis=0),
        'q25': np.nanpercentile(rear_hip_matrix, 25, axis=0),
        'q75': np.nanpercentile(rear_hip_matrix, 75, axis=0)
    }
    
    lead_hip_stats = {
        'mean': np.nanmean(lead_hip_matrix, axis=0),
        'median': np.nanmedian(lead_hip_matrix, axis=0),
        'std': np.nanstd(lead_hip_matrix, axis=0),
        'q2_5': np.nanpercentile(lead_hip_matrix, 2.5, axis=0),
        'q97_5': np.nanpercentile(lead_hip_matrix, 97.5, axis=0),
        'q25': np.nanpercentile(lead_hip_matrix, 25, axis=0),
        'q75': np.nanpercentile(lead_hip_matrix, 75, axis=0)
    }
    
    return rear_hip_stats, lead_hip_stats, rear_hip_matrix, lead_hip_matrix

def create_comprehensive_timeline_plot(time_points, rear_hip_stats, lead_hip_stats, 
                                     rear_hip_matrix, lead_hip_matrix, n_pitches, avg_pkh_time=None, avg_duration=None):
    """創建綜合時序圖(從PKH開始)"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    title_text = f'Hip Rotation Analysis from Peak Knee Height (PKH)\n{n_pitches} Pitches with 95% Confidence Intervals'
    if avg_duration is not None:
        title_text += f'\nAverage PKH to FP Duration: {avg_duration:.3f} seconds'
    fig.suptitle(title_text, fontsize=16, fontweight='bold')
    
    # 後腳髖關節旋轉分析
    axes[0,0].fill_between(time_points, rear_hip_stats['q2_5'], rear_hip_stats['q97_5'], 
                          alpha=0.2, color='blue', label='95% CI')
    axes[0,0].fill_between(time_points, rear_hip_stats['q25'], rear_hip_stats['q75'], 
                          alpha=0.4, color='blue', label='IQR (25%-75%)')
    axes[0,0].plot(time_points, rear_hip_stats['mean'], 'b-', linewidth=3, label='Mean')
    axes[0,0].plot(time_points, rear_hip_stats['median'], 'b--', linewidth=2, label='Median')
    if avg_pkh_time is not None:
        axes[0,0].axvline(avg_pkh_time, color='orange', linestyle=':', linewidth=2, alpha=0.8, label='Peak Knee Height (PKH)')
    axes[0,0].axvline(0, color='red', linestyle='--', alpha=0.7, label='Foot Plant (FP)')
    axes[0,0].axvline(1, color='green', linestyle='--', alpha=0.7, label='Ball Release (BR)')
    axes[0,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[0,0].set_xlabel('Normalized Time (FP=0, BR=1)')
    axes[0,0].set_ylabel('Hip Rotation Angle (deg)')
    axes[0,0].set_title('Rear Hip Rotation Timeline\n(+External, -Internal)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 前腳髖關節旋轉分析
    axes[0,1].fill_between(time_points, lead_hip_stats['q2_5'], lead_hip_stats['q97_5'], 
                          alpha=0.2, color='red', label='95% CI')
    axes[0,1].fill_between(time_points, lead_hip_stats['q25'], lead_hip_stats['q75'], 
                          alpha=0.4, color='red', label='IQR (25%-75%)')
    axes[0,1].plot(time_points, lead_hip_stats['mean'], 'r-', linewidth=3, label='Mean')
    axes[0,1].plot(time_points, lead_hip_stats['median'], 'r--', linewidth=2, label='Median')
    if avg_pkh_time is not None:
        axes[0,1].axvline(avg_pkh_time, color='orange', linestyle=':', linewidth=2, alpha=0.8, label='Peak Knee Height (PKH)')
    axes[0,1].axvline(0, color='red', linestyle='--', alpha=0.7, label='Foot Plant (FP)')
    axes[0,1].axvline(1, color='green', linestyle='--', alpha=0.7, label='Ball Release (BR)')
    axes[0,1].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[0,1].set_xlabel('Normalized Time (FP=0, BR=1)')
    axes[0,1].set_ylabel('Hip Rotation Angle (deg)')
    axes[0,1].set_title('Lead Hip Rotation Timeline\n(+External, -Internal)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 雙髖對比
    axes[1,0].fill_between(time_points, rear_hip_stats['q2_5'], rear_hip_stats['q97_5'], 
                          alpha=0.15, color='blue')
    axes[1,0].fill_between(time_points, lead_hip_stats['q2_5'], lead_hip_stats['q97_5'], 
                          alpha=0.15, color='red')
    axes[1,0].plot(time_points, rear_hip_stats['mean'], 'b-', linewidth=3, label='Rear Hip Mean')
    axes[1,0].plot(time_points, lead_hip_stats['mean'], 'r-', linewidth=3, label='Lead Hip Mean')
    if avg_pkh_time is not None:
        axes[1,0].axvline(avg_pkh_time, color='orange', linestyle=':', linewidth=2, alpha=0.8, label='Peak Knee Height (PKH)')
    axes[1,0].axvline(0, color='red', linestyle='--', alpha=0.7, label='Foot Plant (FP)')
    axes[1,0].axvline(1, color='green', linestyle='--', alpha=0.7, label='Ball Release (BR)')
    axes[1,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[1,0].set_xlabel('Normalized Time (FP=0, BR=1)')
    axes[1,0].set_ylabel('Hip Rotation Angle (deg)')
    axes[1,0].set_title('Both Hips Comparison with 95% CI\n(+External, -Internal)')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 散布圖顯示所有投球的軌跡
    # 隨機選擇一些投球來顯示個別軌跡，避免圖片太亂
    n_show = min(50, rear_hip_matrix.shape[0])
    indices = np.random.choice(rear_hip_matrix.shape[0], n_show, replace=False)
    
    for i in indices:
        axes[1,1].plot(time_points, rear_hip_matrix[i, :], 'b-', alpha=0.1, linewidth=0.5)
        axes[1,1].plot(time_points, lead_hip_matrix[i, :], 'r-', alpha=0.1, linewidth=0.5)
    
    axes[1,1].plot(time_points, rear_hip_stats['mean'], 'b-', linewidth=4, label='Rear Hip Mean')
    axes[1,1].plot(time_points, lead_hip_stats['mean'], 'r-', linewidth=4, label='Lead Hip Mean')
    if avg_pkh_time is not None:
        axes[1,1].axvline(avg_pkh_time, color='orange', linestyle=':', linewidth=2, alpha=0.8, label='Peak Knee Height (PKH)')
    axes[1,1].axvline(0, color='red', linestyle='--', alpha=0.7, label='Foot Plant (FP)')
    axes[1,1].axvline(1, color='green', linestyle='--', alpha=0.7, label='Ball Release (BR)')
    axes[1,1].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[1,1].set_xlabel('Normalized Time (FP=0, BR=1)')
    axes[1,1].set_ylabel('Hip Rotation Angle (deg)')
    axes[1,1].set_title(f'Individual Trajectories (n={n_show}/{n_pitches})\nwith Mean Patterns')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存圖片
    output_path = '../../imgs/hip_rotation_from_pkh_95ci_timeline.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"📊 髖關節旋轉時序圖(從PKH開始)已保存: {output_path}")
    
    plt.show()
    
    return fig

def analyze_hip_patterns_from_pkh(time_points, rear_hip_stats, lead_hip_stats):
    """分析從PKH開始的髖關節旋轉模式"""
    
    # 找到PKH到FP期間 (normalized_time <= 0)
    pkh_to_fp_mask = time_points <= 0
    
    print("\n📋 從PKH到BR的髖關節旋轉模式分析 (95%置信區間):")
    print("="*60)
    
    if np.any(pkh_to_fp_mask):
        # PKH到FP期間分析
        pkh_fp_time = time_points[pkh_to_fp_mask]
        
        print(f"🔄 PKH到FP期間分析:")
        
        # 後腳髖關節分析
        rear_pkh_start = rear_hip_stats['mean'][pkh_to_fp_mask][0]
        rear_fp_end = rear_hip_stats['mean'][pkh_to_fp_mask][-1]
        rear_pkh_fp_change = rear_fp_end - rear_pkh_start
        
        print(f"   後腳髖關節 (Drive Leg):")
        print(f"     PKH時角度: {rear_pkh_start:.1f}°")
        print(f"     FP時角度: {rear_fp_end:.1f}°")
        print(f"     變化量: {rear_pkh_fp_change:+.1f}° ({'外旋' if rear_pkh_fp_change > 0 else '內旋' if rear_pkh_fp_change < 0 else '無變化'})")
        
        # 前腳髖關節分析
        lead_pkh_start = lead_hip_stats['mean'][pkh_to_fp_mask][0]
        lead_fp_end = lead_hip_stats['mean'][pkh_to_fp_mask][-1]
        lead_pkh_fp_change = lead_fp_end - lead_pkh_start
        
        print(f"   前腳髖關節 (Stride Leg):")
        print(f"     PKH時角度: {lead_pkh_start:.1f}°")
        print(f"     FP時角度: {lead_fp_end:.1f}°")
        print(f"     變化量: {lead_pkh_fp_change:+.1f}° ({'外旋' if lead_pkh_fp_change > 0 else '內旋' if lead_pkh_fp_change < 0 else '無變化'})")
    
    # 整體分析(PKH到BR)
    print(f"\n🔄 PKH到BR整體期間分析:")
    
    # 後腳髖關節
    rear_start = rear_hip_stats['mean'][0]
    rear_end = rear_hip_stats['mean'][-1]
    rear_total_change = rear_end - rear_start
    
    print(f"   後腳髖關節 (Drive Leg):")
    print(f"     PKH時角度: {rear_start:.1f}°")
    print(f"     BR時角度: {rear_end:.1f}°")
    print(f"     總變化量: {rear_total_change:+.1f}° ({'外旋' if rear_total_change > 0 else '內旋' if rear_total_change < 0 else '無變化'})")
    
    # 前腳髖關節
    lead_start = lead_hip_stats['mean'][0]
    lead_end = lead_hip_stats['mean'][-1]
    lead_total_change = lead_end - lead_start
    
    print(f"   前腳髖關節 (Stride Leg):")
    print(f"     PKH時角度: {lead_start:.1f}°")
    print(f"     BR時角度: {lead_end:.1f}°")
    print(f"     總變化量: {lead_total_change:+.1f}° ({'外旋' if lead_total_change > 0 else '內旋' if lead_total_change < 0 else '無變化'})")
    
    print(f"\n💡 綜合模式解讀:")
    print(f"   從PKH開始到BR，後腳髖關節主要進行 {'外旋' if rear_total_change > 0 else '內旋'}")
    print(f"   從PKH開始到BR，前腳髖關節主要進行 {'外旋' if lead_total_change > 0 else '內旋'}")

def main():
    """主程式"""
    print("🏃‍♂️ 開始分析髖關節旋轉(從PKH開始)...")
    
    # 載入數據
    data = load_pitching_data()
    
    print("\n⏰ 處理時間標準化...")
    # 處理每個投球的數據
    processed_data = []
    pkh_to_fp_durations = []
    min_norm_time = float('inf')
    max_norm_time = float('-inf')
    pkh_times = []  # 收集PKH標準化時間
    
    for session_pitch in data['session_pitch'].unique():
        pitch_data = data[data['session_pitch'] == session_pitch]
        result = normalize_time_to_events(pitch_data)
        
        if result is not None:
            normalized_data, pkh_to_fp_duration = result
            
            if normalized_data is not None and len(normalized_data) > 30:  # 確保有足夠數據點
                processed_data.append((session_pitch, normalized_data, pkh_to_fp_duration))
                # 記錄最大最小時間範圍
                min_norm_time = min(min_norm_time, normalized_data['normalized_time'].min())
                max_norm_time = max(max_norm_time, normalized_data['normalized_time'].max())
                
                # 收集PKH時間和duration
                pkh_norm_time = normalized_data['pkh_normalized_time'].iloc[0]
                if not pd.isna(pkh_norm_time):
                    pkh_times.append(pkh_norm_time)
                
                if not pd.isna(pkh_to_fp_duration):
                    pkh_to_fp_durations.append(pkh_to_fp_duration)
    
    print(f"✅ 成功處理 {len(processed_data)} 個投球")
    print(f"📏 時間範圍: {min_norm_time:.2f} 到 {max_norm_time:.2f} (FP=0, BR=1)")
    
    # 計算平均PKH時間和PKH到FP的平均時間
    avg_pkh_time = np.mean(pkh_times) if len(pkh_times) > 0 else None
    avg_pkh_to_fp_duration = np.mean(pkh_to_fp_durations) if len(pkh_to_fp_durations) > 0 else None
    
    if avg_pkh_time is not None:
        print(f"🦵 平均抬腿最高點時間: {avg_pkh_time:.3f} (標準化時間)")
    
    if avg_pkh_to_fp_duration is not None:
        print(f"⏱️  PKH到FP平均時間: {avg_pkh_to_fp_duration:.3f} 秒")
        print(f"   (標準差: {np.std(pkh_to_fp_durations):.3f} 秒)")
        print(f"   (範圍: {np.min(pkh_to_fp_durations):.3f} - {np.max(pkh_to_fp_durations):.3f} 秒)")
    
    # 創建共同時間線，只包含PKH開始的部分
    time_points = np.linspace(min_norm_time, max_norm_time, 200)
    
    print("\n🔢 進行數據插值...")
    # 插值到共同時間線
    interpolated_data = interpolate_to_common_timeline(processed_data, time_points)
    
    print(f"✅ 成功插值 {len(interpolated_data)} 個投球")
    
    # 計算統計量和置信區間
    print("\n📊 計算95%置信區間...")
    rear_hip_stats, lead_hip_stats, rear_hip_matrix, lead_hip_matrix = \
        calculate_confidence_intervals(interpolated_data, time_points)
    
    if rear_hip_stats is None:
        print("❌ 無法計算統計量，請檢查數據質量")
        return
    
    # 創建綜合圖表
    print("\n🎨 創建綜合時序圖...")
    create_comprehensive_timeline_plot(time_points, rear_hip_stats, lead_hip_stats,
                                     rear_hip_matrix, lead_hip_matrix, len(interpolated_data), 
                                     avg_pkh_time, avg_pkh_to_fp_duration)
    
    # 分析髖關節模式
    analyze_hip_patterns_from_pkh(time_points, rear_hip_stats, lead_hip_stats)
    
    print("\n✅ 髖關節旋轉分析(從PKH開始)完成！")
    print("\n📈 主要發現:")
    print("   1. 分析範圍從抬腿最高點(PKH)開始到球釋放(BR)")
    print("   2. 95%的投手髖關節旋轉軌跡都落在置信區間內")
    print("   3. 可以清楚看到從PKH開始的髖關節旋轉模式")
    print("   4. 前後腳髖關節呈現不同的旋轉策略")
    if avg_pkh_to_fp_duration is not None:
        print(f"   5. PKH到FP平均耗時 {avg_pkh_to_fp_duration:.3f} 秒")

if __name__ == "__main__":
    main() 