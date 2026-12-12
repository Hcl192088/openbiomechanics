#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
軀幹最大減速與球速關聯分析

分析軀幹旋轉角速度的峰值、減速率與投球速度的關係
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
    """載入軀幹角速度和元數據"""
    print("載入數據...")
    
    # 載入關節角速度數據
    with zipfile.ZipFile('data/full_sig/joint_velos.zip', 'r') as zf:
        joint_velos = pd.read_csv(zf.open('joint_velos.csv'))
    
    # 載入元數據
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_velos.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                            on='session_pitch', how='left')
    
    # 過濾有效數據
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"總共載入 {len(data)} 筆數據點")
    print(f"包含 {data['session_pitch'].nunique()} 個投球")
    
    return data

def calculate_trunk_deceleration_metrics(data):
    """計算每個投球的軀幹減速指標"""
    results = []
    
    print("計算軀幹減速指標...")
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        try:
            pitch_speed = group['pitch_speed_mph'].iloc[0]
            
            # 軀幹軸向旋轉角速度 (torso_velo_z)
            torso_velo_z = group['torso_velo_z'].dropna()
            time_values = group.loc[torso_velo_z.index, 'time'].values
            
            if len(torso_velo_z) > 20:  # 確保有足夠的數據點
                # 找出軀幹旋轉角速度的峰值
                peak_value = np.max(np.abs(torso_velo_z))
                peak_idx = np.argmax(np.abs(torso_velo_z))
                peak_time = time_values[peak_idx]
                peak_velocity = torso_velo_z.iloc[peak_idx]
                
                # 計算峰值後的減速
                post_peak_velos = torso_velo_z.iloc[peak_idx:]
                post_peak_times = time_values[peak_idx:]
                
                if len(post_peak_velos) > 5:
                    # 計算最大減速率 (角速度變化率)
                    # 使用滑動窗口計算減速率
                    window_size = 5
                    max_deceleration = 0
                    
                    for i in range(len(post_peak_velos) - window_size):
                        start_idx = i
                        end_idx = i + window_size
                        
                        velo_change = post_peak_velos.iloc[end_idx] - post_peak_velos.iloc[start_idx]
                        time_change = post_peak_times[end_idx] - post_peak_times[start_idx]
                        
                        if time_change > 0:
                            deceleration_rate = abs(velo_change) / time_change
                            if velo_change < 0:  # 確保是減速
                                max_deceleration = max(max_deceleration, deceleration_rate)
                    
                    # 計算峰值到最終值的總減速
                    final_velocity = post_peak_velos.iloc[-1]
                    total_deceleration = abs(peak_velocity - final_velocity)
                    
                    # 計算減速時間
                    deceleration_time = post_peak_times[-1] - peak_time
                    
                    # 計算平均減速率
                    avg_deceleration_rate = total_deceleration / deceleration_time if deceleration_time > 0 else 0
                    
                    # 獲取關鍵時間點的數據
                    fp_time = group['fp_100_time'].iloc[0]
                    br_time = group['BR_time'].iloc[0]
                    
                    # 落地時軀幹角速度
                    if not pd.isna(fp_time):
                        fp_idx = np.argmin(np.abs(time_values - fp_time))
                        trunk_velo_fp = torso_velo_z.iloc[fp_idx]
                    else:
                        trunk_velo_fp = np.nan
                    
                    # 球釋放時軀幹角速度
                    if not pd.isna(br_time):
                        br_idx = np.argmin(np.abs(time_values - br_time))
                        trunk_velo_br = torso_velo_z.iloc[br_idx]
                    else:
                        trunk_velo_br = np.nan
                    
                    results.append({
                        'session_pitch': session_pitch,
                        'pitch_speed_mph': pitch_speed,
                        'trunk_peak_angular_velocity': peak_value,
                        'trunk_peak_velocity_signed': peak_velocity,
                        'trunk_peak_time': peak_time,
                        'trunk_max_deceleration_rate': max_deceleration,
                        'trunk_total_deceleration': total_deceleration,
                        'trunk_avg_deceleration_rate': avg_deceleration_rate,
                        'trunk_deceleration_time': deceleration_time,
                        'trunk_velo_fp': trunk_velo_fp,
                        'trunk_velo_br': trunk_velo_br,
                        'trunk_velo_fp_to_br_change': trunk_velo_fp - trunk_velo_br if not pd.isna(trunk_velo_fp) and not pd.isna(trunk_velo_br) else np.nan
                    })
                    
        except Exception as e:
            print(f"處理投球 {session_pitch} 時發生錯誤: {e}")
            continue
    
    return pd.DataFrame(results)

def analyze_correlations(trunk_data):
    """分析軀幹減速指標與球速的相關性"""
    print("\n=== 軀幹減速與球速相關性分析 ===")
    
    # 定義要分析的指標
    metrics = [
        ('trunk_peak_angular_velocity', '軀幹旋轉角速度峰值'),
        ('trunk_max_deceleration_rate', '軀幹最大減速率'),
        ('trunk_total_deceleration', '軀幹總減速量'),
        ('trunk_avg_deceleration_rate', '軀幹平均減速率'),
        ('trunk_deceleration_time', '軀幹減速時間'),
        ('trunk_velo_fp', '落地時軀幹角速度'),
        ('trunk_velo_br', '球釋放時軀幹角速度'),
        ('trunk_velo_fp_to_br_change', '落地到球釋放軀幹角速度變化')
    ]
    
    correlation_results = {}
    
    for metric, name in metrics:
        # 移除缺失值
        clean_data = trunk_data[[metric, 'pitch_speed_mph']].dropna()
        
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

def compare_speed_groups(trunk_data):
    """比較高速組和低速組的軀幹減速差異"""
    print("\n=== 高速組 vs 低速組軀幹減速比較 ===")
    
    # 設定速度閾值
    speed_threshold = 85  # mph
    fast_group = trunk_data[trunk_data['pitch_speed_mph'] >= speed_threshold]
    slow_group = trunk_data[trunk_data['pitch_speed_mph'] < speed_threshold]
    
    print(f"高速組 (≥{speed_threshold} mph): {len(fast_group)} 投球")
    print(f"低速組 (<{speed_threshold} mph): {len(slow_group)} 投球")
    
    # 定義要比較的指標
    metrics = [
        ('trunk_peak_angular_velocity', '軀幹旋轉角速度峰值', 'deg/s'),
        ('trunk_max_deceleration_rate', '軀幹最大減速率', 'deg/s²'),
        ('trunk_total_deceleration', '軀幹總減速量', 'deg/s'),
        ('trunk_avg_deceleration_rate', '軀幹平均減速率', 'deg/s²'),
        ('trunk_deceleration_time', '軀幹減速時間', 's')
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

def create_visualizations(trunk_data, correlation_results):
    """創建視覺化圖表"""
    print("\n生成視覺化圖表...")
    
    # 創建圖表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Trunk Deceleration vs Ball Speed Analysis', fontsize=16, fontweight='bold')
    
    # 主要指標的散布圖
    key_metrics = [
        ('trunk_peak_angular_velocity', 'Peak Angular Velocity (deg/s)', axes[0, 0]),
        ('trunk_max_deceleration_rate', 'Max Deceleration Rate (deg/s²)', axes[0, 1]),
        ('trunk_total_deceleration', 'Total Deceleration (deg/s)', axes[0, 2]),
        ('trunk_avg_deceleration_rate', 'Avg Deceleration Rate (deg/s²)', axes[1, 0]),
        ('trunk_deceleration_time', 'Deceleration Time (s)', axes[1, 1]),
        ('trunk_velo_fp_to_br_change', 'FP to BR Velocity Change (deg/s)', axes[1, 2])
    ]
    
    for metric, label, ax in key_metrics:
        clean_data = trunk_data[[metric, 'pitch_speed_mph']].dropna()
        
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
    plt.savefig('imgs/trunk_deceleration_ball_speed_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 創建時序圖
    create_timeline_plots(trunk_data)

def create_timeline_plots(trunk_data):
    """創建軀幹角速度時序圖"""
    print("生成軀幹角速度時序圖...")
    
    # 載入完整的角速度數據用於時序分析
    with zipfile.ZipFile('data/full_sig/joint_velos.zip', 'r') as zf:
        velos_data = pd.read_csv(zf.open('joint_velos.csv'))
    
    metadata = pd.read_csv('data/metadata.csv')
    data = velos_data.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                           on='session_pitch', how='left')
    data = data[data['pitch_speed_mph'].notna()]
    
    # 選擇代表性的投球進行時序分析
    high_speed_pitches = trunk_data[trunk_data['pitch_speed_mph'] >= 88]['session_pitch'].head(3)
    low_speed_pitches = trunk_data[trunk_data['pitch_speed_mph'] < 82]['session_pitch'].head(3)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Trunk Angular Velocity Timeline Comparison', fontsize=16, fontweight='bold')
    
    # 高速組時序圖
    ax1 = axes[0]
    for i, pitch in enumerate(high_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000  # 轉換為毫秒
            ax1.plot(time_normalized, pitch_data['torso_velo_z'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax1.set_title('High Speed Group (≥88 mph) - Trunk Angular Velocity')
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Trunk Angular Velocity (deg/s)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 低速組時序圖
    ax2 = axes[1]
    for i, pitch in enumerate(low_speed_pitches):
        pitch_data = data[data['session_pitch'] == pitch].copy()
        if len(pitch_data) > 0:
            speed = pitch_data['pitch_speed_mph'].iloc[0]
            time_normalized = (pitch_data['time'] - pitch_data['time'].min()) * 1000  # 轉換為毫秒
            ax2.plot(time_normalized, pitch_data['torso_velo_z'], 
                    label=f'Pitch {i+1} ({speed:.1f} mph)', alpha=0.8, linewidth=2)
    
    ax2.set_title('Low Speed Group (<82 mph) - Trunk Angular Velocity')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Trunk Angular Velocity (deg/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_deceleration_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(trunk_data, correlation_results, comparison_results):
    """生成分析報告"""
    print("\n=== 軀幹減速與球速關聯分析報告 ===")
    
    print(f"\n數據概述:")
    print(f"- 總投球數: {len(trunk_data)}")
    print(f"- 球速範圍: {trunk_data['pitch_speed_mph'].min():.1f} - {trunk_data['pitch_speed_mph'].max():.1f} mph")
    print(f"- 平均球速: {trunk_data['pitch_speed_mph'].mean():.1f} ± {trunk_data['pitch_speed_mph'].std():.1f} mph")
    
    print(f"\n主要發現:")
    
    # 找出相關性最強的指標
    if correlation_results:
        strongest_corr = max(correlation_results.items(), 
                           key=lambda x: abs(x[1]['correlation']))
        metric, result = strongest_corr
        print(f"1. {result['name']}與球速相關性最強 (r = {result['correlation']:.3f})")
    
    # 減速相關發現
    if 'trunk_max_deceleration_rate' in correlation_results:
        result = correlation_results['trunk_max_deceleration_rate']
        print(f"2. 軀幹最大減速率與球速相關係數: r = {result['correlation']:.3f}")
        
    if 'trunk_peak_angular_velocity' in correlation_results:
        result = correlation_results['trunk_peak_angular_velocity']
        print(f"3. 軀幹旋轉角速度峰值與球速相關係數: r = {result['correlation']:.3f}")
    
    # 生物力學意義
    print(f"\n生物力學意義:")
    print("1. 軀幹減速是投球動力鏈的關鍵環節，影響能量從軀幹傳遞到手臂")
    print("2. 適當的軀幹減速可以增加肩髖分離，提升投球效率")
    print("3. 軀幹減速的時序和幅度對球速有重要影響")
    
    # 將結果寫入檔案
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    summary_text = f"""
軀幹最大減速與球速關聯性分析: 
高速投手軀幹旋轉角速度峰值{correlation_results.get('trunk_peak_angular_velocity', {}).get('correlation', 0):.3f}與球速相關，
最大減速率{correlation_results.get('trunk_max_deceleration_rate', {}).get('correlation', 0):.3f}與球速相關，
顯示適當的軀幹減速有助於能量傳遞和球速提升"""
    
    # 讀取現有的ult_mechanics.md並追加結果
    try:
        with open('ult_mechanics.md', 'r', encoding='utf-8') as f:
            content = f.read()
        
        with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
            f.write(f"\n{summary_text}\n")
    except:
        pass
    
    print(f"\n分析完成時間: {current_time}")

def main():
    """主函數"""
    print("軀幹最大減速與球速關聯分析")
    print("=" * 50)
    
    # 載入數據
    data = load_data()
    
    # 計算軀幹減速指標
    trunk_data = calculate_trunk_deceleration_metrics(data)
    
    if len(trunk_data) == 0:
        print("錯誤: 無法計算軀幹減速指標")
        return
    
    print(f"\n成功計算 {len(trunk_data)} 個投球的軀幹減速指標")
    
    # 相關性分析
    correlation_results = analyze_correlations(trunk_data)
    
    # 組別比較
    comparison_results = compare_speed_groups(trunk_data)
    
    # 生成視覺化
    create_visualizations(trunk_data, correlation_results)
    
    # 生成報告
    generate_summary_report(trunk_data, correlation_results, comparison_results)
    
    print("\n所有分析完成！")
    print("圖表已保存至 imgs/trunk_deceleration_ball_speed_scatter.png")
    print("時序圖已保存至 imgs/trunk_deceleration_timeline.png")

if __name__ == "__main__":
    main() 