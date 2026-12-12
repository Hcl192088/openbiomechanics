#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
球速分布統計分析

分析投球速度的統計分布，包含最大最小值、分位數、平均值等統計資訊
生成散布圖和時序圖的視覺化分析
"""

import os
import sys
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
    """載入元數據"""
    print("載入球速數據...")
    
    # 載入元數據
    metadata = pd.read_csv('data/metadata.csv')
    
    # 過濾有效球速數據
    valid_data = metadata[metadata['pitch_speed_mph'].notna()].copy()
    
    print(f"總共載入 {len(valid_data)} 筆有效投球數據")
    print(f"   包含 {valid_data['user'].nunique()} 位投手")
    print(f"   包含 {valid_data['session'].nunique()} 個訓練場次")
    
    return valid_data

def calculate_statistics(df):
    """計算球速統計資料"""
    print("\n計算統計資料...")
    
    pitch_speeds = df['pitch_speed_mph']
    
    stats_dict = {
        'count': len(pitch_speeds),
        'mean': pitch_speeds.mean(),
        'std': pitch_speeds.std(),
        'min': pitch_speeds.min(),
        'max': pitch_speeds.max(),
        'median': pitch_speeds.median(),
        'q25': pitch_speeds.quantile(0.25),
        'q75': pitch_speeds.quantile(0.75),
        'iqr': pitch_speeds.quantile(0.75) - pitch_speeds.quantile(0.25),
        'skewness': stats.skew(pitch_speeds),
        'kurtosis': stats.kurtosis(pitch_speeds)
    }
    
    # 按競技水平分組統計
    level_stats = df.groupby('playing_level')['pitch_speed_mph'].agg([
        'count', 'mean', 'std', 'min', 'max', 'median'
    ]).round(2)
    
    # 按投手分組統計
    pitcher_stats = df.groupby('user')['pitch_speed_mph'].agg([
        'count', 'mean', 'std', 'min', 'max'
    ]).round(2)
    
    return stats_dict, level_stats, pitcher_stats

def create_visualizations(df, stats_dict):
    """創建視覺化圖表"""
    print("\n生成視覺化圖表...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Pitch Speed Distribution Analysis', fontsize=16, fontweight='bold')
    
    pitch_speeds = df['pitch_speed_mph']
    
    # 1. 球速分佈直方圖
    axes[0,0].hist(pitch_speeds, bins=25, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0,0].axvline(stats_dict['mean'], color='red', linestyle='--', linewidth=2,
                     label=f'Mean: {stats_dict["mean"]:.1f} mph')
    axes[0,0].axvline(stats_dict['median'], color='orange', linestyle='--', linewidth=2,
                     label=f'Median: {stats_dict["median"]:.1f} mph')
    axes[0,0].set_xlabel('Pitch Speed (mph)')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].set_title('Pitch Speed Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 盒狀圖
    axes[0,1].boxplot(pitch_speeds, patch_artist=True, 
                     boxprops=dict(facecolor='lightgreen', alpha=0.7))
    axes[0,1].set_ylabel('Pitch Speed (mph)')
    axes[0,1].set_title('Pitch Speed Box Plot')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 按競技水平分組的盒狀圖
    playing_levels = df['playing_level'].unique()
    level_data = [df[df['playing_level'] == level]['pitch_speed_mph'].values 
                  for level in playing_levels]
    
    bp = axes[0,2].boxplot(level_data, labels=playing_levels, patch_artist=True)
    colors = ['lightcoral', 'lightblue', 'lightgreen', 'lightyellow', 'lightpink']
    for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
        patch.set_facecolor(color)
    axes[0,2].set_ylabel('Pitch Speed (mph)')
    axes[0,2].set_title('Pitch Speed by Playing Level')
    axes[0,2].tick_params(axis='x', rotation=45)
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. 球速 vs 體重散布圖
    axes[1,0].scatter(df['session_mass_kg'], pitch_speeds, alpha=0.6, color='purple')
    axes[1,0].set_xlabel('Body Weight (kg)')
    axes[1,0].set_ylabel('Pitch Speed (mph)')
    axes[1,0].set_title('Pitch Speed vs Body Weight')
    
    # 添加趨勢線
    z = np.polyfit(df['session_mass_kg'], pitch_speeds, 1)
    p = np.poly1d(z)
    axes[1,0].plot(df['session_mass_kg'], p(df['session_mass_kg']), "r--", alpha=0.8)
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. 球速 vs 身高散布圖
    axes[1,1].scatter(df['session_height_m'], pitch_speeds, alpha=0.6, color='green')
    axes[1,1].set_xlabel('Height (m)')
    axes[1,1].set_ylabel('Pitch Speed (mph)')
    axes[1,1].set_title('Pitch Speed vs Height')
    
    # 添加趨勢線
    z = np.polyfit(df['session_height_m'], pitch_speeds, 1)
    p = np.poly1d(z)
    axes[1,1].plot(df['session_height_m'], p(df['session_height_m']), "r--", alpha=0.8)
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. 球速 vs 年齡散布圖
    axes[1,2].scatter(df['age_yrs'], pitch_speeds, alpha=0.6, color='brown')
    axes[1,2].set_xlabel('Age (years)')
    axes[1,2].set_ylabel('Pitch Speed (mph)')
    axes[1,2].set_title('Pitch Speed vs Age')
    
    # 添加趨勢線
    z = np.polyfit(df['age_yrs'], pitch_speeds, 1)
    p = np.poly1d(z)
    axes[1,2].plot(df['age_yrs'], p(df['age_yrs']), "r--", alpha=0.8)
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存圖片
    output_path = 'imgs/pitch_speed_distribution_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"圖片已保存至: {output_path}")
    
    return fig

def create_timeseries_analysis(df):
    """創建時序分析圖表"""
    print("\n生成時序分析圖表...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Pitch Speed Time Series Analysis', fontsize=16, fontweight='bold')
    
    # 1. 按場次的球速變化
    session_stats = df.groupby('session').agg({
        'pitch_speed_mph': ['mean', 'std', 'count'],
        'user': 'first'
    }).round(2)
    session_stats.columns = ['mean_speed', 'std_speed', 'pitch_count', 'user']
    
    # 選取投球數較多的場次進行分析
    sessions_with_many_pitches = session_stats[session_stats['pitch_count'] >= 3].head(10)
    
    for idx, (session, row) in enumerate(sessions_with_many_pitches.iterrows()):
        if idx >= 10:  # 只顯示前10個場次
            break
        session_data = df[df['session'] == session]['pitch_speed_mph']
        axes[0,0].plot(range(len(session_data)), session_data, 
                      marker='o', label=f'Session {session}', alpha=0.7)
    
    axes[0,0].set_xlabel('Pitch Number in Session')
    axes[0,0].set_ylabel('Pitch Speed (mph)')
    axes[0,0].set_title('Pitch Speed Variation Within Sessions')
    axes[0,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 按投手的平均球速
    pitcher_avg = df.groupby('user')['pitch_speed_mph'].agg(['mean', 'count']).round(2)
    pitcher_avg = pitcher_avg[pitcher_avg['count'] >= 5]  # 至少5次投球
    
    axes[0,1].scatter(pitcher_avg['count'], pitcher_avg['mean'], alpha=0.6, color='red')
    axes[0,1].set_xlabel('Number of Pitches')
    axes[0,1].set_ylabel('Average Pitch Speed (mph)')
    axes[0,1].set_title('Average Speed vs Pitch Count per Pitcher')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 球速分位數隨時間變化（模擬）
    # 由於沒有實際時間戳記，我們按session順序來模擬
    session_order = df.groupby('session')['pitch_speed_mph'].mean().sort_index()
    
    axes[1,0].plot(session_order.index, session_order.values, marker='o', color='blue')
    axes[1,0].set_xlabel('Session Number')
    axes[1,0].set_ylabel('Average Pitch Speed (mph)')
    axes[1,0].set_title('Average Speed Trend Across Sessions')
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. 球速分佈的累積分佈函數
    sorted_speeds = np.sort(df['pitch_speed_mph'])
    cumulative_prob = np.arange(1, len(sorted_speeds) + 1) / len(sorted_speeds)
    
    axes[1,1].plot(sorted_speeds, cumulative_prob, linewidth=2, color='green')
    axes[1,1].axhline(0.5, color='red', linestyle='--', alpha=0.7, label='50th percentile')
    axes[1,1].axhline(0.25, color='orange', linestyle='--', alpha=0.7, label='25th percentile')
    axes[1,1].axhline(0.75, color='purple', linestyle='--', alpha=0.7, label='75th percentile')
    axes[1,1].set_xlabel('Pitch Speed (mph)')
    axes[1,1].set_ylabel('Cumulative Probability')
    axes[1,1].set_title('Cumulative Distribution Function')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存圖片
    output_path = 'imgs/pitch_speed_timeseries_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"時序分析圖片已保存至: {output_path}")
    
    return fig

def print_statistics(stats_dict, level_stats, pitcher_stats):
    """印出統計結果"""
    print("\n" + "="*60)
    print("球速分布統計結果")
    print("="*60)
    
    print(f"\n基本統計資料:")
    print(f"   總投球數: {stats_dict['count']}")
    print(f"   平均球速: {stats_dict['mean']:.2f} ± {stats_dict['std']:.2f} mph")
    print(f"   中位數: {stats_dict['median']:.2f} mph")
    print(f"   最小值: {stats_dict['min']:.2f} mph")
    print(f"   最大值: {stats_dict['max']:.2f} mph")
    print(f"   第一四分位數 (Q1): {stats_dict['q25']:.2f} mph")
    print(f"   第三四分位數 (Q3): {stats_dict['q75']:.2f} mph")
    print(f"   四分位距 (IQR): {stats_dict['iqr']:.2f} mph")
    print(f"   偏度: {stats_dict['skewness']:.3f}")
    print(f"   峰度: {stats_dict['kurtosis']:.3f}")
    
    print(f"\n按競技水平分組統計:")
    for level in level_stats.index:
        row = level_stats.loc[level]
        print(f"   {level}:")
        print(f"     投球數: {int(row['count'])}")
        print(f"     平均球速: {row['mean']:.2f} ± {row['std']:.2f} mph")
        print(f"     範圍: {row['min']:.1f} - {row['max']:.1f} mph")
        print(f"     中位數: {row['median']:.1f} mph")
    
    print(f"\n投手統計 (前10名，按平均球速排序):")
    top_pitchers = pitcher_stats.sort_values('mean', ascending=False).head(10)
    for user_id in top_pitchers.index:
        row = top_pitchers.loc[user_id]
        print(f"   投手 {user_id}:")
        print(f"     投球數: {int(row['count'])}")
        print(f"     平均球速: {row['mean']:.2f} ± {row['std']:.2f} mph")
        print(f"     範圍: {row['min']:.1f} - {row['max']:.1f} mph")

def main():
    """主程式"""
    print("開始球速分布分析...")
    print(f"分析時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 載入數據
    df = load_data()
    
    # 計算統計資料
    stats_dict, level_stats, pitcher_stats = calculate_statistics(df)
    
    # 印出統計結果
    print_statistics(stats_dict, level_stats, pitcher_stats)
    
    # 創建視覺化圖表
    create_visualizations(df, stats_dict)
    create_timeseries_analysis(df)
    
    print("\n球速分布分析完成！")
    print(f"主要發現:")
    print(f"   • 球速範圍: {stats_dict['min']:.1f} - {stats_dict['max']:.1f} mph")
    print(f"   • 平均球速: {stats_dict['mean']:.1f} mph")
    print(f"   • 標準差: {stats_dict['std']:.1f} mph")
    print(f"   • 四分位距: {stats_dict['iqr']:.1f} mph")

if __name__ == "__main__":
    main()
