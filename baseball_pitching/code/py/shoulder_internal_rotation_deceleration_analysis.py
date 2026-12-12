#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
肩膀內旋減速與球速關聯分析

分析肩膀內旋角速度的峰值、減速率與投球速度的關係
包含散布圖和時序圖的視覺化分析
"""

import os
import sys
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入肩膀角速度和元數據"""
    print("載入數據...")
    
    # 載入關節角速度數據
    with zipfile.ZipFile('data/full_sig/joint_velos.zip', 'r') as zf:
        joint_velos = pd.read_csv(zf.open('joint_velos.csv'))
    
    # 載入關節角度數據 (用於確定內旋方向)
    with zipfile.ZipFile('data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 載入元數據
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_velos.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                            on='session_pitch', how='left')
    
    # 合併角度數據
    data = data.merge(joint_angles[['session_pitch', 'time', 'shoulder_angle_z', 'fp_100_time', 'BR_time']], 
                     on=['session_pitch', 'time'], how='left')
    
    # 過濾有效數據
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"總共載入 {len(data)} 筆數據點")
    print(f"包含 {data['session_pitch'].nunique()} 個投球")
    
    return data

def calculate_shoulder_internal_rotation_metrics(data):
    """計算每個投球的肩膀內旋減速指標"""
    results = []
    
    print("計算肩膀內旋減速指標...")
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        try:
            pitch_speed = group['pitch_speed_mph'].iloc[0]
            
            # 肩膀內旋角速度 (shoulder_velo_z)
            # 正值通常表示外旋，負值表示內旋
            shoulder_rot_velo = group['shoulder_velo_z'].dropna()
            time_values = group.loc[shoulder_rot_velo.index, 'time'].values
            
            if len(shoulder_rot_velo) > 20:
                
                # 獲取關鍵時間點
                fp_time = group['fp_100_time'].iloc[0]
                br_time = group['BR_time'].iloc[0]
                
                # === 肩膀內旋速度峰值分析 ===
                # 尋找最大內旋速度（最負值，表示快速內旋）
                internal_rotation_peak = np.min(shoulder_rot_velo)  # 最大內旋速度(負值)
                internal_rotation_peak_idx = np.argmin(shoulder_rot_velo)
                internal_rotation_peak_time = time_values[internal_rotation_peak_idx]
                
                # 絕對值峰值
                internal_rotation_peak_abs = abs(internal_rotation_peak)
                
                # === 內旋減速分析 ===
                # 從內旋速度峰值之後開始計算減速
                post_peak_velos = shoulder_rot_velo.iloc[internal_rotation_peak_idx:]
                post_peak_times = time_values[internal_rotation_peak_idx:]
                
                internal_rot_max_decel = 0
                internal_rot_total_decel = 0
                internal_rot_decel_time = 0
                
                if len(post_peak_velos) > 5:
                    # 計算最大減速率（內旋速度變小的速率）
                    window_size = 5
                    for i in range(len(post_peak_velos) - window_size):
                        start_idx = i
                        end_idx = i + window_size
                        
                        velo_change = post_peak_velos.iloc[end_idx] - post_peak_velos.iloc[start_idx]
                        time_change = post_peak_times[end_idx] - post_peak_times[start_idx]
                        
                        if time_change > 0 and velo_change > 0:  # 減速(變得不那麼負)
                            decel_rate = velo_change / time_change
                            internal_rot_max_decel = max(internal_rot_max_decel, decel_rate)
                    
                    # 總減速量（從峰值到最終值的變化）
                    final_internal_rot_velo = post_peak_velos.iloc[-1]
                    internal_rot_total_decel = final_internal_rot_velo - internal_rotation_peak  # 應該是正值
                    internal_rot_decel_time = post_peak_times[-1] - internal_rotation_peak_time
                    
                    # 平均減速率
                    internal_rot_avg_decel = internal_rot_total_decel / internal_rot_decel_time if internal_rot_decel_time > 0 else 0
                
                # === 關鍵時間點的角速度 ===
                # 落地時
                if not pd.isna(fp_time):
                    fp_idx = np.argmin(np.abs(time_values - fp_time))
                    shoulder_rot_velo_fp = shoulder_rot_velo.iloc[fp_idx] if fp_idx < len(shoulder_rot_velo) else np.nan
                else:
                    shoulder_rot_velo_fp = np.nan
                
                # 球釋放時
                if not pd.isna(br_time):
                    br_idx = np.argmin(np.abs(time_values - br_time))
                    shoulder_rot_velo_br = shoulder_rot_velo.iloc[br_idx] if br_idx < len(shoulder_rot_velo) else np.nan
                else:
                    shoulder_rot_velo_br = np.nan
                
                # 計算FP到BR的角速度變化
                fp_to_br_change = shoulder_rot_velo_fp - shoulder_rot_velo_br if not pd.isna(shoulder_rot_velo_fp) and not pd.isna(shoulder_rot_velo_br) else np.nan
                
                # 計算整體的外旋相關指標
                external_rotation_peak = np.max(shoulder_rot_velo)  # 整個動作中的最大外旋速度
                external_rotation_peak_abs = abs(external_rotation_peak)
                
                # 計算外旋到內旋的總變化
                external_to_internal_change = external_rotation_peak - internal_rotation_peak
                
                results.append({
                    'session_pitch': session_pitch,
                    'pitch_speed_mph': pitch_speed,
                    
                    # 內旋速度峰值
                    'shoulder_internal_rot_peak': internal_rotation_peak_abs,
                    'shoulder_internal_rot_peak_signed': internal_rotation_peak,
                    'shoulder_internal_rot_peak_time': internal_rotation_peak_time,
                    
                    # 內旋減速指標
                    'shoulder_internal_rot_max_decel_rate': internal_rot_max_decel,
                    'shoulder_internal_rot_total_decel': internal_rot_total_decel,
                    'shoulder_internal_rot_avg_decel_rate': internal_rot_avg_decel,
                    'shoulder_internal_rot_decel_time': internal_rot_decel_time,
                    
                    # 外旋峰值（用於比較）
                    'shoulder_external_rot_peak': external_rotation_peak_abs,
                    'shoulder_external_rot_peak_signed': external_rotation_peak,
                    
                    # 外旋到內旋的變化
                    'shoulder_external_to_internal_change': external_to_internal_change,
                    
                    # 關鍵時間點角速度
                    'shoulder_rot_velo_fp': shoulder_rot_velo_fp,
                    'shoulder_rot_velo_br': shoulder_rot_velo_br,
                    'shoulder_rot_velo_fp_to_br_change': fp_to_br_change,
                    
                    # 時間點
                    'fp_time': fp_time,
                    'br_time': br_time
                })
                    
        except Exception as e:
            print(f"處理投球 {session_pitch} 時發生錯誤: {e}")
            continue
    
    return pd.DataFrame(results)

def analyze_correlations(shoulder_data):
    """分析肩膀內旋減速指標與球速的相關性"""
    print("\n=== 肩膀內旋減速與球速相關性分析 ===")
    
    # 定義要分析的指標
    metrics = [
        # 內旋速度峰值
        ('shoulder_internal_rot_peak', '肩膀內旋速度峰值'),
        
        # 內旋減速指標
        ('shoulder_internal_rot_max_decel_rate', '肩膀內旋最大減速率'),
        ('shoulder_internal_rot_total_decel', '肩膀內旋總減速量'),
        ('shoulder_internal_rot_avg_decel_rate', '肩膀內旋平均減速率'),
        ('shoulder_internal_rot_decel_time', '肩膀內旋減速時間'),
        
        # 外旋峰值
        ('shoulder_external_rot_peak', '肩膀外旋速度峰值'),
        # 外旋到內旋的變化
        ('shoulder_external_to_internal_change', '外旋到內旋速度變化'),
        
        # 關鍵時間點角速度
        ('shoulder_rot_velo_fp', '落地時肩膀旋轉速度'),
        ('shoulder_rot_velo_br', '球釋放時肩膀旋轉速度'),
        ('shoulder_rot_velo_fp_to_br_change', 'FP到BR肩膀角速度變化')
    ]
    
    correlation_results = {}
    
    for metric, name in metrics:
        # 移除缺失值和異常值
        clean_data = shoulder_data[[metric, 'pitch_speed_mph']].dropna()
        
        # 移除極端異常值 (超過3個標準差)
        if len(clean_data) > 10:
            z_scores = np.abs(stats.zscore(clean_data[metric]))
            clean_data = clean_data[z_scores < 3]
        
        if len(clean_data) > 10:
            # Pearson相關係數
            r, p_value = stats.pearsonr(clean_data[metric], clean_data['pitch_speed_mph'])
            
            correlation_results[metric] = {
                'name': name,
                'correlation': r,
                'p_value': p_value,
                'sample_size': len(clean_data),
                'mean_value': clean_data[metric].mean(),
                'std_value': clean_data[metric].std()
            }
            
            # 判斷顯著性
            def get_significance(p_value):
                if p_value < 0.001:
                    return "極顯著"
                elif p_value < 0.01:
                    return "高度顯著"
                elif p_value < 0.05:
                    return "顯著"
                else:
                    return "不顯著"
            
            # 判斷相關強度
            def get_strength(r):
                if abs(r) < 0.1:
                    return "極弱"
                elif abs(r) < 0.3:
                    return "弱"
                elif abs(r) < 0.5:
                    return "中等"
                elif abs(r) < 0.7:
                    return "強"
                else:
                    return "極強"
            
            print(f"\n{name}與球速:")
            print(f"  相關係數: r = {r:.3f} ({get_strength(r)}相關)")
            print(f"  p值: {p_value:.6f} ({get_significance(p_value)})")
            print(f"  樣本數: {len(clean_data)}")
            print(f"  平均值: {clean_data[metric].mean():.2f} ± {clean_data[metric].std():.2f}")
    
    return correlation_results

def compare_speed_groups(shoulder_data):
    """比較高速組和低速組的肩膀內旋減速差異"""
    print("\n=== 高速組 vs 低速組肩膀內旋減速比較 ===")
    
    # 設定速度閾值
    speed_threshold = 85  # mph
    fast_group = shoulder_data[shoulder_data['pitch_speed_mph'] >= speed_threshold]
    slow_group = shoulder_data[shoulder_data['pitch_speed_mph'] < speed_threshold]
    
    print(f"高速組 (≥{speed_threshold} mph): {len(fast_group)} 投球")
    print(f"低速組 (<{speed_threshold} mph): {len(slow_group)} 投球")
    
    # 定義要比較的指標
    metrics = [
        ('shoulder_internal_rot_peak', '肩膀內旋速度峰值', 'deg/s'),
        ('shoulder_internal_rot_max_decel_rate', '肩膀內旋最大減速率', 'deg/s²'),
        ('shoulder_internal_rot_total_decel', '肩膀內旋總減速量', 'deg/s'),
        ('shoulder_internal_rot_avg_decel_rate', '肩膀內旋平均減速率', 'deg/s²'),
        ('shoulder_external_to_internal_change', '外旋到內旋速度變化', 'deg/s')
    ]
    
    comparison_results = {}
    
    for metric, name, unit in metrics:
        fast_values = fast_group[metric].dropna()
        slow_values = slow_group[metric].dropna()
        
        if len(fast_values) > 5 and len(slow_values) > 5:
            # 進行t檢定
            t_stat, p_value = stats.ttest_ind(fast_values, slow_values)
            
            fast_mean = fast_values.mean()
            slow_mean = slow_values.mean()
            difference = fast_mean - slow_mean
            percent_diff = (difference / slow_mean) * 100 if slow_mean != 0 else 0
            
            comparison_results[metric] = {
                'name': name,
                'fast_mean': fast_mean,
                'slow_mean': slow_mean,
                'difference': difference,
                'percent_difference': percent_diff,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
            
            print(f"\n{name}:")
            print(f"  高速組: {fast_mean:.2f} {unit}")
            print(f"  低速組: {slow_mean:.2f} {unit}")
            print(f"  差異: {difference:+.2f} {unit} ({percent_diff:+.1f}%)")
            print(f"  p值: {p_value:.6f} {'*' if p_value < 0.05 else ''}")
    
    return comparison_results

def create_visualizations(shoulder_data, correlation_results):
    """創建視覺化圖表"""
    print("\n生成視覺化圖表...")
    
    # 創建圖表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Shoulder Internal Rotation Deceleration vs Ball Speed Analysis', fontsize=16, fontweight='bold')
    
    # 主要指標的散布圖
    key_metrics = [
        ('shoulder_internal_rot_peak', 'Shoulder Int Rot Peak Velocity (deg/s)', axes[0, 0]),
        ('shoulder_internal_rot_max_decel_rate', 'Shoulder Int Rot Max Deceleration (deg/s²)', axes[0, 1]),
        ('shoulder_internal_rot_total_decel', 'Shoulder Int Rot Total Deceleration (deg/s)', axes[0, 2]),
        ('shoulder_internal_rot_avg_decel_rate', 'Shoulder Int Rot Avg Deceleration (deg/s²)', axes[1, 0]),
        ('shoulder_external_to_internal_change', 'External to Internal Velocity Change (deg/s)', axes[1, 1]),
        ('shoulder_rot_velo_br', 'Shoulder Rot Velocity at BR (deg/s)', axes[1, 2])
    ]
    
    for metric, label, ax in key_metrics:
        clean_data = shoulder_data[[metric, 'pitch_speed_mph']].dropna()
        
        # 移除極端異常值
        if len(clean_data) > 10:
            z_scores = np.abs(stats.zscore(clean_data[metric]))
            clean_data = clean_data[z_scores < 3]
        
        if len(clean_data) > 10:
            # 散布圖
            ax.scatter(clean_data[metric], clean_data['pitch_speed_mph'], 
                      alpha=0.6, s=30, color='steelblue')
            
            # 回歸線
            z = np.polyfit(clean_data[metric], clean_data['pitch_speed_mph'], 1)
            p = np.poly1d(z)
            ax.plot(clean_data[metric], p(clean_data[metric]), "r--", alpha=0.8, linewidth=2)
            
            # 相關係數
            if metric in correlation_results:
                r = correlation_results[metric]['correlation']
                p_val = correlation_results[metric]['p_value']
                ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p_val:.3f}', 
                       transform=ax.transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax.set_xlabel(label)
            ax.set_ylabel('Ball Speed (mph)')
            ax.grid(True, alpha=0.3)
            ax.set_title(label.split('(')[0].strip())
    
    plt.tight_layout()
    
    # 確保圖片目錄存在
    if not os.path.exists('imgs'):
        os.makedirs('imgs')
    
    # 保存圖表
    plt.savefig('imgs/shoulder_internal_rotation_deceleration_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 創建時序圖
    create_timeline_plots(shoulder_data)

def create_timeline_plots(shoulder_data):
    """創建肩膀內旋角速度時序圖"""
    print("生成肩膀內旋角速度時序圖...")
    
    # 載入完整的角速度數據用於時序分析
    with zipfile.ZipFile('data/full_sig/joint_velos.zip', 'r') as zf:
        velos_data = pd.read_csv(zf.open('joint_velos.csv'))
    
    # 載入角度數據獲取時間點
    with zipfile.ZipFile('data/full_sig/joint_angles.zip', 'r') as zf:
        angles_data = pd.read_csv(zf.open('joint_angles.csv'))
    
    metadata = pd.read_csv('data/metadata.csv')
    data = velos_data.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                           on='session_pitch', how='left')
    data = data.merge(angles_data[['session_pitch', 'time', 'fp_100_time', 'BR_time']], 
                     on=['session_pitch', 'time'], how='left')
    data = data[data['pitch_speed_mph'].notna()]
    
    # 選擇代表性的投球進行時序分析
    high_speed_pitches = shoulder_data[shoulder_data['pitch_speed_mph'] >= 88]['session_pitch'].head(3)
    low_speed_pitches = shoulder_data[shoulder_data['pitch_speed_mph'] < 82]['session_pitch'].head(3)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Shoulder Internal Rotation Velocity Timeline Comparison', fontsize=16, fontweight='bold')
    
    # 高速組時序圖
    ax1 = axes[0]
    for i, pitch in enumerate(high_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            fp_time = pitch_data['fp_100_time'].iloc[0]
            br_time = pitch_data['BR_time'].iloc[0]
            
            # 標準化時間（以FP為0點）
            if not pd.isna(fp_time):
                time_normalized = (pitch_data['time'] - fp_time) * 1000  # 轉換為毫秒
                ax1.plot(time_normalized, pitch_data['shoulder_velo_z'], 
                        label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
                
                # 標記BR時間點
                if not pd.isna(br_time):
                    br_time_norm = (br_time - fp_time) * 1000
                    ax1.axvline(x=br_time_norm, color=f'C{i}', linestyle='--', alpha=0.5)
    
    ax1.axvline(x=0, color='black', linestyle='-', alpha=0.8, label='Foot Plant')
    ax1.set_title('High Speed Group (≥88 mph) - Shoulder Internal Rotation Velocity')
    ax1.set_xlabel('Time from Foot Plant (ms)')
    ax1.set_ylabel('Shoulder Rotation Velocity (deg/s)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 低速組時序圖
    ax2 = axes[1]
    for i, pitch in enumerate(low_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            fp_time = pitch_data['fp_100_time'].iloc[0]
            br_time = pitch_data['BR_time'].iloc[0]
            
            # 標準化時間（以FP為0點）
            if not pd.isna(fp_time):
                time_normalized = (pitch_data['time'] - fp_time) * 1000
                ax2.plot(time_normalized, pitch_data['shoulder_velo_z'], 
                        label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
                
                # 標記BR時間點
                if not pd.isna(br_time):
                    br_time_norm = (br_time - fp_time) * 1000
                    ax2.axvline(x=br_time_norm, color=f'C{i}', linestyle='--', alpha=0.5)
    
    ax2.axvline(x=0, color='black', linestyle='-', alpha=0.8, label='Foot Plant')
    ax2.set_title('Low Speed Group (<82 mph) - Shoulder Internal Rotation Velocity')
    ax2.set_xlabel('Time from Foot Plant (ms)')
    ax2.set_ylabel('Shoulder Rotation Velocity (deg/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/shoulder_internal_rotation_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(shoulder_data, correlation_results, comparison_results):
    """生成分析報告"""
    print("\n=== 肩膀內旋減速與球速關聯分析報告 ===")
    
    print(f"\n數據概述:")
    print(f"- 總投球數: {len(shoulder_data)}")
    print(f"- 球速範圍: {shoulder_data['pitch_speed_mph'].min():.1f} - {shoulder_data['pitch_speed_mph'].max():.1f} mph")
    print(f"- 平均球速: {shoulder_data['pitch_speed_mph'].mean():.1f} ± {shoulder_data['pitch_speed_mph'].std():.1f} mph")
    
    print(f"\n主要發現:")
    
    # 內旋速度峰值
    if 'shoulder_internal_rot_peak' in correlation_results:
        result = correlation_results['shoulder_internal_rot_peak']
        print(f"1. 肩膀內旋速度峰值與球速相關係數: r = {result['correlation']:.3f}")
        
    # 內旋減速率
    if 'shoulder_internal_rot_max_decel_rate' in correlation_results:
        result = correlation_results['shoulder_internal_rot_max_decel_rate']
        print(f"2. 肩膀內旋最大減速率與球速相關係數: r = {result['correlation']:.3f}")
    
    # 外旋到內旋的變化
    if 'shoulder_external_to_internal_change' in correlation_results:
        result = correlation_results['shoulder_external_to_internal_change']
        print(f"3. 外旋到內旋速度變化與球速相關係數: r = {result['correlation']:.3f}")
    
    # 生物力學意義
    print(f"\n生物力學意義:")
    print("1. 肩膀內旋是投球動力鏈的關鍵環節，從MER到球釋放的內旋加速和減速控制影響球速")
    print("2. 適當的內旋減速有助於精確控制球的釋放時機和手部速度")
    print("3. 肩膀內旋減速與能量從近端傳遞到遠端環節密切相關")
    
    # 將結果寫入檔案
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 找出最強相關的指標
    if correlation_results:
        peak_corr = correlation_results.get('shoulder_internal_rot_peak', {}).get('correlation', 0)
        decel_corr = correlation_results.get('shoulder_internal_rot_max_decel_rate', {}).get('correlation', 0)
        
        summary_text = f"""
肩膀內旋減速分析: 肩膀內旋速度峰值與球速相關(r={peak_corr:.3f})，肩膀內旋最大減速率與球速相關(r={decel_corr:.3f})，顯示肩膀內旋的加速和減速控制對球速提升的重要性"""
        
        # 追加到ult_mechanics.md
        try:
            with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
                f.write(f"\n{summary_text}\n")
        except:
            pass
    
    print(f"\n分析完成時間: {current_time}")

def main():
    """主函數"""
    print("肩膀內旋減速與球速關聯分析")
    print("=" * 50)
    
    # 載入數據
    data = load_data()
    
    # 計算肩膀內旋減速指標
    shoulder_data = calculate_shoulder_internal_rotation_metrics(data)
    
    if len(shoulder_data) == 0:
        print("錯誤: 無法計算肩膀內旋減速指標")
        return
    
    print(f"\n成功計算 {len(shoulder_data)} 個投球的肩膀內旋減速指標")
    
    # 相關性分析
    correlation_results = analyze_correlations(shoulder_data)
    
    # 組別比較
    comparison_results = compare_speed_groups(shoulder_data)
    
    # 生成視覺化
    create_visualizations(shoulder_data, correlation_results)
    
    # 生成報告
    generate_summary_report(shoulder_data, correlation_results, comparison_results)
    
    print("\n所有分析完成！")
    print("圖表已保存至 imgs/shoulder_internal_rotation_deceleration_scatter.png")
    print("時序圖已保存至 imgs/shoulder_internal_rotation_timeline.png")

if __name__ == "__main__":
    main() 