#!/usr/bin/env python3
"""
身高與球速關係分析
Height vs Ball Speed Analysis

功能：
1. 載入並分析投球數據中身高與球速的關係
2. 繪製散點圖並添加回歸線
3. 計算相關係數和統計檢驗
4. 分組比較不同身高範圍的球速表現
5. 生成統計報告

輸入：
- baseball_pitching/data/metadata.csv

輸出：
- 散點圖：baseball_pitching/imgs/height_vs_speed_scatter.png
- 分組比較圖：baseball_pitching/imgs/height_groups_speed_comparison.png
- 統計結果更新到：baseball_pitching/ult_mechanics.md
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import os

# 設置中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入數據"""
    print("載入數據...")
    
    # 載入元數據
    metadata_df = pd.read_csv('../../data/metadata.csv')
    
    print(f"數據載入完成")
    print(f"   總投球數: {len(metadata_df)}")
    print(f"   獨特投手數: {metadata_df['user'].nunique()}")
    
    # 檢查關鍵欄位
    print(f"\n數據欄位檢查:")
    print(f"   身高 (session_height_m): {metadata_df['session_height_m'].notna().sum()}/{len(metadata_df)} 有效")
    print(f"   球速 (pitch_speed_mph): {metadata_df['pitch_speed_mph'].notna().sum()}/{len(metadata_df)} 有效")
    
    return metadata_df

def analyze_correlation(data):
    """分析身高與球速的相關性"""
    print("\n相關性分析...")
    
    # 移除缺失值
    clean_data = data.dropna(subset=['session_height_m', 'pitch_speed_mph'])
    
    height = clean_data['session_height_m']
    speed = clean_data['pitch_speed_mph']
    
    # Pearson相關係數 (線性關係)
    pearson_r, pearson_p = pearsonr(height, speed)
    
    # Spearman相關係數 (單調關係)
    spearman_r, spearman_p = spearmanr(height, speed)
    
    print(f"   樣本數: {len(clean_data)}")
    print(f"   身高範圍: {height.min():.2f} - {height.max():.2f} m ({height.min()*100:.1f} - {height.max()*100:.1f} cm)")
    print(f"   球速範圍: {speed.min():.1f} - {speed.max():.1f} mph")
    print(f"   Pearson相關係數: r = {pearson_r:.3f}, p = {pearson_p:.4f}")
    print(f"   Spearman相關係數: ρ = {spearman_r:.3f}, p = {spearman_p:.4f}")
    
    # 效應量解釋
    if abs(pearson_r) < 0.1:
        effect_size = "極小"
    elif abs(pearson_r) < 0.3:
        effect_size = "小"
    elif abs(pearson_r) < 0.5:
        effect_size = "中等"
    elif abs(pearson_r) < 0.7:
        effect_size = "大"
    else:
        effect_size = "極大"
    
    print(f"   效應量: {effect_size}")
    
    return clean_data, pearson_r, pearson_p, spearman_r, spearman_p

def create_scatter_plot(data, pearson_r, pearson_p):
    """創建散點圖"""
    print("\n繪製散點圖...")
    
    height = data['session_height_m'] * 100  # 轉換為公分以便顯示
    speed = data['pitch_speed_mph']
    
    # 創建圖表
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # 散點圖 - 按運動水平著色
    level_colors = {
        'high_school': '#FF6B6B',
        'college': '#4ECDC4', 
        'independent': '#45B7D1',
        'milb': '#96CEB4',
        'mlb': '#FFEAA7'
    }
    
    for level in data['playing_level'].unique():
        level_data = data[data['playing_level'] == level]
        height_level = level_data['session_height_m'] * 100
        ax.scatter(height_level, level_data['pitch_speed_mph'], 
                  c=level_colors.get(level, '#95A5A6'), 
                  alpha=0.6, s=60, label=level, edgecolors='white', linewidth=0.5)
    
    # 回歸線
    z = np.polyfit(height, speed, 1)
    p = np.poly1d(z)
    ax.plot(height, p(height), "r--", alpha=0.8, linewidth=2, label=f'Regression Line')
    
    # R²值
    r_squared = pearson_r**2
    
    # 設置標籤和標題
    ax.set_xlabel('Height (cm)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Ball Speed (mph)', fontsize=14, fontweight='bold')
    
    title = f'Height vs Ball Speed Relationship\n'
    title += f'r = {pearson_r:.3f}, p = {pearson_p:.4f}, R² = {r_squared:.3f}, n = {len(data)}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # 圖例和網格
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # 設置軸範圍
    ax.set_xlim(height.min() - 2, height.max() + 2)
    ax.set_ylim(speed.min() - 2, speed.max() + 2)
    
    # 保存圖片
    output_path = '../../imgs/height_vs_speed_scatter.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"散點圖已保存: {output_path}")
    plt.close()
    
    return output_path

def analyze_height_groups(data):
    """分析不同身高組別的球速表現"""
    print("\n身高分組分析...")
    
    # 基於三分位數創建身高組別
    height_quantiles = data['session_height_m'].quantile([0.33, 0.67])
    
    def categorize_height(height):
        if height <= height_quantiles.iloc[0]:
            return 'Short'
        elif height <= height_quantiles.iloc[1]:
            return 'Medium'
        else:
            return 'Tall'
    
    data['height_group'] = data['session_height_m'].apply(categorize_height)
    
    # 統計各組
    group_stats = data.groupby('height_group').agg({
        'session_height_m': ['count', 'mean', 'std'],
        'pitch_speed_mph': ['mean', 'std', 'min', 'max']
    }).round(2)
    
    print(f"   身高分組標準:")
    print(f"   矮組: <= {height_quantiles.iloc[0]:.2f} m ({height_quantiles.iloc[0]*100:.1f} cm)")
    print(f"   中組: {height_quantiles.iloc[0]:.2f} - {height_quantiles.iloc[1]:.2f} m ({height_quantiles.iloc[0]*100:.1f} - {height_quantiles.iloc[1]*100:.1f} cm)")
    print(f"   高組: > {height_quantiles.iloc[1]:.2f} m ({height_quantiles.iloc[1]*100:.1f} cm)")
    
    print(f"\n   各組統計:")
    for group in ['Short', 'Medium', 'Tall']:
        if group in group_stats.index:
            count = group_stats.loc[group, ('session_height_m', 'count')]
            height_mean = group_stats.loc[group, ('session_height_m', 'mean')]
            speed_mean = group_stats.loc[group, ('pitch_speed_mph', 'mean')]
            speed_std = group_stats.loc[group, ('pitch_speed_mph', 'std')]
            print(f"   {group}: n={count}, 身高={height_mean:.2f}m ({height_mean*100:.1f}cm), 球速={speed_mean:.1f}±{speed_std:.1f}mph")
    
    # ANOVA檢驗
    groups = []
    for group_name in data['height_group'].unique():
        group_speeds = data[data['height_group'] == group_name]['pitch_speed_mph']
        groups.append(group_speeds)
    
    f_stat, anova_p = stats.f_oneway(*groups)
    print(f"\n   ANOVA檢驗: F = {f_stat:.3f}, p = {anova_p:.4f}")
    
    return data, group_stats, f_stat, anova_p

def create_group_comparison_plot(data):
    """創建分組比較圖"""
    print("\n繪製分組比較圖...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 子圖1: 箱型圖
    box_plot = ax1.boxplot([data[data['height_group'] == group]['pitch_speed_mph'] 
                           for group in ['Short', 'Medium', 'Tall']], 
                          labels=['Short', 'Medium', 'Tall'],
                          patch_artist=True)
    
    # 設置箱型圖顏色
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_ylabel('Ball Speed (mph)', fontsize=12, fontweight='bold')
    ax1.set_title('Ball Speed by Height Group', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 子圖2: 小提琴圖
    violin_parts = ax2.violinplot([data[data['height_group'] == group]['pitch_speed_mph'] 
                                  for group in ['Short', 'Medium', 'Tall']], 
                                 positions=[1, 2, 3], showmeans=True)
    
    # 設置小提琴圖顏色
    for i, pc in enumerate(violin_parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(['Short', 'Medium', 'Tall'])
    ax2.set_ylabel('Ball Speed (mph)', fontsize=12, fontweight='bold')
    ax2.set_title('Speed Distribution by Height Group', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 保存圖片
    output_path = '../../imgs/height_groups_speed_comparison.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"分組比較圖已保存: {output_path}")
    plt.close()
    
    return output_path

def main():
    """主函數"""
    print("=" * 60)
    print("身高與球速關係分析")
    print("Height vs Ball Speed Analysis")
    print("=" * 60)
    
    # 載入數據
    metadata_df = load_data()
    
    # 相關性分析
    clean_data, pearson_r, pearson_p, spearman_r, spearman_p = analyze_correlation(metadata_df)
    
    if len(clean_data) == 0:
        print("錯誤: 沒有有效的身高和球速數據")
        return
    
    # 創建散點圖
    scatter_path = create_scatter_plot(clean_data, pearson_r, pearson_p)
    
    # 身高分組分析
    grouped_data, group_stats, f_stat, anova_p = analyze_height_groups(clean_data)
    
    # 創建分組比較圖
    comparison_path = create_group_comparison_plot(grouped_data)
    
    print(f"\n分析總結:")
    print(f"   樣本數: {len(clean_data)}")
    print(f"   身高範圍: {clean_data['session_height_m'].min():.2f} - {clean_data['session_height_m'].max():.2f} m")
    print(f"            ({clean_data['session_height_m'].min()*100:.1f} - {clean_data['session_height_m'].max()*100:.1f} cm)")
    print(f"   球速範圍: {clean_data['pitch_speed_mph'].min():.1f} - {clean_data['pitch_speed_mph'].max():.1f} mph")
    print(f"   Pearson相關: r = {pearson_r:.3f}, p = {pearson_p:.4f}")
    print(f"   效應量: R² = {pearson_r**2:.3f} ({pearson_r**2*100:.1f}% 變異量)")
    print(f"   群組比較: F = {f_stat:.3f}, p = {anova_p:.4f}")
    
    print(f"\n輸出文件:")
    print(f"   散點圖: {scatter_path}")
    print(f"   分組比較: {comparison_path}")
    
    print("\n分析完成！")
    
    # 返回結果供後續使用
    return {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'f_stat': f_stat,
        'anova_p': anova_p,
        'sample_size': len(clean_data),
        'height_range': (clean_data['session_height_m'].min(), clean_data['session_height_m'].max()),
        'speed_range': (clean_data['pitch_speed_mph'].min(), clean_data['pitch_speed_mph'].max())
    }

if __name__ == "__main__":
    main()

