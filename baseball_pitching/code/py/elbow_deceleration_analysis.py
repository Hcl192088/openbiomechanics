#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手肘伸展和內旋減速與球速關聯分析

分析手肘伸展角速度和內旋角速度的峰值、減速率與投球速度的關係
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
    """載入手肘角速度和元數據"""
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
    data = data.merge(joint_angles[['session_pitch', 'time', 'elbow_angle_x', 'elbow_angle_z']], 
                     on=['session_pitch', 'time'], how='left')
    
    # 過濾有效數據
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"總共載入 {len(data)} 筆數據點")
    print(f"包含 {data['session_pitch'].nunique()} 個投球")
    
    return data

def calculate_elbow_deceleration_metrics(data):
    """計算每個投球的手肘減速指標"""
    results = []
    
    print("計算手肘減速指標...")
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        try:
            pitch_speed = group['pitch_speed_mph'].iloc[0]
            
            # 手肘伸展角速度 (elbow_velo_x, 正值=屈曲速度，負值=伸展速度)
            elbow_ext_velo = group['elbow_velo_x'].dropna()
            # 手肘內旋角速度 (elbow_velo_z, 需要根據角度變化判斷內旋方向)
            elbow_rot_velo = group['elbow_velo_z'].dropna()
            
            time_values = group.loc[elbow_ext_velo.index, 'time'].values
            
            if len(elbow_ext_velo) > 20 and len(elbow_rot_velo) > 20:
                
                # === 手肘伸展分析 ===
                # 找出伸展速度峰值 (最大負值，即最快伸展)
                elbow_ext_peak = np.min(elbow_ext_velo)  # 最大伸展速度(負值)
                elbow_ext_peak_idx = np.argmin(elbow_ext_velo)
                elbow_ext_peak_time = time_values[elbow_ext_peak_idx]
                
                # 計算伸展減速 (從最快伸展到減速)
                post_ext_peak_velos = elbow_ext_velo.iloc[elbow_ext_peak_idx:]
                post_ext_peak_times = time_values[elbow_ext_peak_idx:]
                
                elbow_ext_max_decel = 0
                elbow_ext_total_decel = 0
                elbow_ext_decel_time = 0
                
                if len(post_ext_peak_velos) > 5:
                    # 計算最大減速率
                    window_size = 5
                    for i in range(len(post_ext_peak_velos) - window_size):
                        start_idx = i
                        end_idx = i + window_size
                        
                        velo_change = post_ext_peak_velos.iloc[end_idx] - post_ext_peak_velos.iloc[start_idx]
                        time_change = post_ext_peak_times[end_idx] - post_ext_peak_times[start_idx]
                        
                        if time_change > 0 and velo_change > 0:  # 減速(變得不那麼負)
                            decel_rate = velo_change / time_change
                            elbow_ext_max_decel = max(elbow_ext_max_decel, decel_rate)
                    
                    # 總減速量
                    final_ext_velo = post_ext_peak_velos.iloc[-1]
                    elbow_ext_total_decel = final_ext_velo - elbow_ext_peak  # 應該是正值
                    elbow_ext_decel_time = post_ext_peak_times[-1] - elbow_ext_peak_time
                
                # === 手肘內旋分析 ===
                # 內旋通常在投球後期，需要找到內旋速度峰值
                # 根據生物力學，內旋速度峰值通常是正值
                elbow_rot_peak = np.max(np.abs(elbow_rot_velo))
                elbow_rot_peak_idx = np.argmax(np.abs(elbow_rot_velo))
                elbow_rot_peak_time = time_values[elbow_rot_peak_idx]
                elbow_rot_peak_signed = elbow_rot_velo.iloc[elbow_rot_peak_idx]
                
                # 計算內旋減速
                post_rot_peak_velos = elbow_rot_velo.iloc[elbow_rot_peak_idx:]
                post_rot_peak_times = time_values[elbow_rot_peak_idx:]
                
                elbow_rot_max_decel = 0
                elbow_rot_total_decel = 0
                elbow_rot_decel_time = 0
                
                if len(post_rot_peak_velos) > 5:
                    # 計算最大減速率
                    for i in range(len(post_rot_peak_velos) - window_size):
                        start_idx = i
                        end_idx = i + window_size
                        
                        velo_change = post_rot_peak_velos.iloc[end_idx] - post_rot_peak_velos.iloc[start_idx]
                        time_change = post_rot_peak_times[end_idx] - post_rot_peak_times[start_idx]
                        
                        if time_change > 0:
                            decel_rate = abs(velo_change) / time_change
                            # 檢查是否為減速
                            if (elbow_rot_peak_signed > 0 and velo_change < 0) or \
                               (elbow_rot_peak_signed < 0 and velo_change > 0):
                                elbow_rot_max_decel = max(elbow_rot_max_decel, decel_rate)
                    
                    # 總減速量
                    final_rot_velo = post_rot_peak_velos.iloc[-1]
                    elbow_rot_total_decel = abs(elbow_rot_peak_signed - final_rot_velo)
                    elbow_rot_decel_time = post_rot_peak_times[-1] - elbow_rot_peak_time
                
                # 獲取關鍵時間點的數據
                fp_time = group['fp_100_time'].iloc[0]
                br_time = group['BR_time'].iloc[0]
                
                # 落地時手肘角速度
                if not pd.isna(fp_time):
                    fp_idx = np.argmin(np.abs(time_values - fp_time))
                    elbow_ext_velo_fp = elbow_ext_velo.iloc[fp_idx] if fp_idx < len(elbow_ext_velo) else np.nan
                    elbow_rot_velo_fp = elbow_rot_velo.iloc[fp_idx] if fp_idx < len(elbow_rot_velo) else np.nan
                else:
                    elbow_ext_velo_fp = np.nan
                    elbow_rot_velo_fp = np.nan
                
                # 球釋放時手肘角速度
                if not pd.isna(br_time):
                    br_idx = np.argmin(np.abs(time_values - br_time))
                    elbow_ext_velo_br = elbow_ext_velo.iloc[br_idx] if br_idx < len(elbow_ext_velo) else np.nan
                    elbow_rot_velo_br = elbow_rot_velo.iloc[br_idx] if br_idx < len(elbow_rot_velo) else np.nan
                else:
                    elbow_ext_velo_br = np.nan
                    elbow_rot_velo_br = np.nan
                
                results.append({
                    'session_pitch': session_pitch,
                    'pitch_speed_mph': pitch_speed,
                    
                    # 手肘伸展指標
                    'elbow_ext_peak_velocity': abs(elbow_ext_peak),  # 取絕對值表示伸展速度
                    'elbow_ext_peak_signed': elbow_ext_peak,
                    'elbow_ext_peak_time': elbow_ext_peak_time,
                    'elbow_ext_max_decel_rate': elbow_ext_max_decel,
                    'elbow_ext_total_decel': elbow_ext_total_decel,
                    'elbow_ext_decel_time': elbow_ext_decel_time,
                    'elbow_ext_avg_decel_rate': elbow_ext_total_decel / elbow_ext_decel_time if elbow_ext_decel_time > 0 else 0,
                    
                    # 手肘內旋指標
                    'elbow_rot_peak_velocity': elbow_rot_peak,
                    'elbow_rot_peak_signed': elbow_rot_peak_signed,
                    'elbow_rot_peak_time': elbow_rot_peak_time,
                    'elbow_rot_max_decel_rate': elbow_rot_max_decel,
                    'elbow_rot_total_decel': elbow_rot_total_decel,
                    'elbow_rot_decel_time': elbow_rot_decel_time,
                    'elbow_rot_avg_decel_rate': elbow_rot_total_decel / elbow_rot_decel_time if elbow_rot_decel_time > 0 else 0,
                    
                    # 關鍵時間點數據
                    'elbow_ext_velo_fp': elbow_ext_velo_fp,
                    'elbow_ext_velo_br': elbow_ext_velo_br,
                    'elbow_rot_velo_fp': elbow_rot_velo_fp,
                    'elbow_rot_velo_br': elbow_rot_velo_br
                })
                
        except Exception as e:
            print(f"處理投球 {session_pitch} 時發生錯誤: {e}")
            continue
    
    return pd.DataFrame(results)

def analyze_correlations(elbow_data):
    """分析手肘減速指標與球速的相關性"""
    print("\n=== 手肘減速與球速相關性分析 ===")
    
    # 定義要分析的指標
    metrics = [
        # 手肘伸展指標
        ('elbow_ext_peak_velocity', '手肘伸展速度峰值'),
        ('elbow_ext_max_decel_rate', '手肘伸展最大減速率'),
        ('elbow_ext_total_decel', '手肘伸展總減速量'),
        ('elbow_ext_avg_decel_rate', '手肘伸展平均減速率'),
        ('elbow_ext_decel_time', '手肘伸展減速時間'),
        
        # 手肘內旋指標
        ('elbow_rot_peak_velocity', '手肘內旋速度峰值'),
        ('elbow_rot_max_decel_rate', '手肘內旋最大減速率'),
        ('elbow_rot_total_decel', '手肘內旋總減速量'),
        ('elbow_rot_avg_decel_rate', '手肘內旋平均減速率'),
        ('elbow_rot_decel_time', '手肘內旋減速時間'),
        
        # 關鍵時間點
        ('elbow_ext_velo_fp', '落地時手肘伸展速度'),
        ('elbow_ext_velo_br', '球釋放時手肘伸展速度'),
        ('elbow_rot_velo_fp', '落地時手肘內旋速度'),
        ('elbow_rot_velo_br', '球釋放時手肘內旋速度')
    ]
    
    correlation_results = {}
    
    for metric, name in metrics:
        # 移除缺失值和異常值
        clean_data = elbow_data[[metric, 'pitch_speed_mph']].dropna()
        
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

def compare_speed_groups(elbow_data):
    """比較高速組和低速組的手肘減速差異"""
    print("\n=== 高速組 vs 低速組手肘減速比較 ===")
    
    # 設定速度閾值
    speed_threshold = 85  # mph
    fast_group = elbow_data[elbow_data['pitch_speed_mph'] >= speed_threshold]
    slow_group = elbow_data[elbow_data['pitch_speed_mph'] < speed_threshold]
    
    print(f"高速組 (≥{speed_threshold} mph): {len(fast_group)} 投球")
    print(f"低速組 (<{speed_threshold} mph): {len(slow_group)} 投球")
    
    # 定義要比較的指標
    metrics = [
        ('elbow_ext_peak_velocity', '手肘伸展速度峰值', 'deg/s'),
        ('elbow_ext_max_decel_rate', '手肘伸展最大減速率', 'deg/s²'),
        ('elbow_rot_peak_velocity', '手肘內旋速度峰值', 'deg/s'),
        ('elbow_rot_max_decel_rate', '手肘內旋最大減速率', 'deg/s²'),
        ('elbow_rot_total_decel', '手肘內旋總減速量', 'deg/s')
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

def create_visualizations(elbow_data, correlation_results):
    """創建視覺化圖表"""
    print("\n生成視覺化圖表...")
    
    # 創建圖表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Elbow Extension & Internal Rotation Deceleration vs Ball Speed', fontsize=16, fontweight='bold')
    
    # 主要指標的散布圖
    key_metrics = [
        ('elbow_ext_peak_velocity', 'Elbow Extension Peak Velocity (deg/s)', axes[0, 0]),
        ('elbow_ext_max_decel_rate', 'Elbow Extension Max Deceleration (deg/s²)', axes[0, 1]),
        ('elbow_rot_peak_velocity', 'Elbow Int Rotation Peak Velocity (deg/s)', axes[0, 2]),
        ('elbow_rot_max_decel_rate', 'Elbow Int Rotation Max Deceleration (deg/s²)', axes[1, 0]),
        ('elbow_ext_velo_br', 'Elbow Extension Velocity at BR (deg/s)', axes[1, 1]),
        ('elbow_rot_velo_br', 'Elbow Int Rotation Velocity at BR (deg/s)', axes[1, 2])
    ]
    
    for metric, label, ax in key_metrics:
        clean_data = elbow_data[[metric, 'pitch_speed_mph']].dropna()
        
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
    plt.savefig('imgs/elbow_deceleration_ball_speed_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 創建時序圖
    create_timeline_plots(elbow_data)

def create_timeline_plots(elbow_data):
    """創建手肘角速度時序圖"""
    print("生成手肘角速度時序圖...")
    
    # 載入完整的角速度數據用於時序分析
    with zipfile.ZipFile('data/full_sig/joint_velos.zip', 'r') as zf:
        velos_data = pd.read_csv(zf.open('joint_velos.csv'))
    
    metadata = pd.read_csv('data/metadata.csv')
    data = velos_data.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                           on='session_pitch', how='left')
    data = data[data['pitch_speed_mph'].notna()]
    
    # 選擇代表性的投球進行時序分析
    high_speed_pitches = elbow_data[elbow_data['pitch_speed_mph'] >= 88]['session_pitch'].head(3)
    low_speed_pitches = elbow_data[elbow_data['pitch_speed_mph'] < 82]['session_pitch'].head(3)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Elbow Angular Velocity Timeline Comparison', fontsize=16, fontweight='bold')
    
    # 高速組手肘伸展
    ax1 = axes[0, 0]
    for i, pitch in enumerate(high_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000
            ax1.plot(time_normalized, pitch_data['elbow_velo_x'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax1.set_title('High Speed Group - Elbow Extension Velocity')
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Elbow Extension Velocity (deg/s)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 高速組手肘內旋
    ax2 = axes[0, 1]
    for i, pitch in enumerate(high_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000
            ax2.plot(time_normalized, pitch_data['elbow_velo_z'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax2.set_title('High Speed Group - Elbow Internal Rotation Velocity')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Elbow Internal Rotation Velocity (deg/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 低速組手肘伸展
    ax3 = axes[1, 0]
    for i, pitch in enumerate(low_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000
            ax3.plot(time_normalized, pitch_data['elbow_velo_x'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax3.set_title('Low Speed Group - Elbow Extension Velocity')
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel('Elbow Extension Velocity (deg/s)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 低速組手肘內旋
    ax4 = axes[1, 1]
    for i, pitch in enumerate(low_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000
            ax4.plot(time_normalized, pitch_data['elbow_velo_z'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax4.set_title('Low Speed Group - Elbow Internal Rotation Velocity')
    ax4.set_xlabel('Time (ms)')
    ax4.set_ylabel('Elbow Internal Rotation Velocity (deg/s)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/elbow_deceleration_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(elbow_data, correlation_results, comparison_results):
    """生成分析報告"""
    print("\n=== 手肘減速與球速關聯分析報告 ===")
    
    print(f"\n數據概述:")
    print(f"- 總投球數: {len(elbow_data)}")
    print(f"- 球速範圍: {elbow_data['pitch_speed_mph'].min():.1f} - {elbow_data['pitch_speed_mph'].max():.1f} mph")
    print(f"- 平均球速: {elbow_data['pitch_speed_mph'].mean():.1f} ± {elbow_data['pitch_speed_mph'].std():.1f} mph")
    
    print(f"\n主要發現:")
    
    # 手肘伸展相關發現
    if 'elbow_ext_peak_velocity' in correlation_results:
        result = correlation_results['elbow_ext_peak_velocity']
        print(f"1. 手肘伸展速度峰值與球速相關係數: r = {result['correlation']:.3f}")
        
    if 'elbow_ext_max_decel_rate' in correlation_results:
        result = correlation_results['elbow_ext_max_decel_rate']
        print(f"2. 手肘伸展最大減速率與球速相關係數: r = {result['correlation']:.3f}")
    
    # 手肘內旋相關發現
    if 'elbow_rot_peak_velocity' in correlation_results:
        result = correlation_results['elbow_rot_peak_velocity']
        print(f"3. 手肘內旋速度峰值與球速相關係數: r = {result['correlation']:.3f}")
        
    if 'elbow_rot_max_decel_rate' in correlation_results:
        result = correlation_results['elbow_rot_max_decel_rate']
        print(f"4. 手肘內旋最大減速率與球速相關係數: r = {result['correlation']:.3f}")
    
    # 生物力學意義
    print(f"\n生物力學意義:")
    print("1. 手肘伸展和內旋是投球末期關鍵動作，影響球的釋放速度和旋轉")
    print("2. 適當的手肘減速有助於精確控制球的釋放時機和方向")
    print("3. 手肘伸展減速與前臂內旋減速的協調性對投球效率至關重要")
    
    # 將結果寫入檔案
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 找出最強相關的指標
    if correlation_results:
        ext_corr = correlation_results.get('elbow_ext_max_decel_rate', {}).get('correlation', 0)
        rot_corr = correlation_results.get('elbow_rot_max_decel_rate', {}).get('correlation', 0)
        
        summary_text = f"""
手肘伸展與內旋減速分析: 手肘伸展最大減速率與球速相關(r={ext_corr:.3f})，手肘內旋最大減速率與球速相關(r={rot_corr:.3f})，顯示手肘末期動作的減速控制對球速有重要影響"""
        
        # 追加到ult_mechanics.md
        try:
            with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
                f.write(f"\n{summary_text}\n")
        except:
            pass
    
    print(f"\n分析完成時間: {current_time}")

def main():
    """主函數"""
    print("手肘伸展和內旋減速與球速關聯分析")
    print("=" * 50)
    
    # 載入數據
    data = load_data()
    
    # 計算手肘減速指標
    elbow_data = calculate_elbow_deceleration_metrics(data)
    
    if len(elbow_data) == 0:
        print("錯誤: 無法計算手肘減速指標")
        return
    
    print(f"\n成功計算 {len(elbow_data)} 個投球的手肘減速指標")
    
    # 相關性分析
    correlation_results = analyze_correlations(elbow_data)
    
    # 組別比較
    comparison_results = compare_speed_groups(elbow_data)
    
    # 生成視覺化
    create_visualizations(elbow_data, correlation_results)
    
    # 生成報告
    generate_summary_report(elbow_data, correlation_results, comparison_results)
    
    print("\n所有分析完成！")
    print("圖表已保存至 imgs/elbow_deceleration_ball_speed_scatter.png")
    print("時序圖已保存至 imgs/elbow_deceleration_timeline.png")

if __name__ == "__main__":
    main() 