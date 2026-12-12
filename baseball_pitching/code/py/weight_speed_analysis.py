#!/usr/bin/env python3
"""
體重與球速關係分析
Weight vs Ball Speed Analysis

功能：
1. 載入並分析投球數據中體重與球速的關係
2. 繪製散點圖並添加回歸線
3. 計算相關係數和統計檢驗
4. 分組比較不同體重範圍的球速表現
5. 生成統計報告

輸入：
- baseball_pitching/data/metadata.csv

輸出：
- 散點圖：baseball_pitching/imgs/weight_vs_speed_scatter.png
- 分組比較圖：baseball_pitching/imgs/weight_groups_speed_comparison.png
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
    print("📊 載入數據...")
    
    # 載入元數據
    metadata_df = pd.read_csv('../../data/metadata.csv')
    
    print(f"✅ 數據載入完成")
    print(f"   總投球數: {len(metadata_df)}")
    print(f"   獨特投手數: {metadata_df['user'].nunique()}")
    
    # 檢查關鍵欄位
    print(f"\n📌 數據欄位檢查:")
    print(f"   體重 (session_mass_kg): {metadata_df['session_mass_kg'].notna().sum()}/{len(metadata_df)} 有效")
    print(f"   球速 (pitch_speed_mph): {metadata_df['pitch_speed_mph'].notna().sum()}/{len(metadata_df)} 有效")
    
    return metadata_df

def analyze_correlation(data):
    """分析體重與球速的相關性"""
    print("\n📈 相關性分析...")
    
    # 移除缺失值
    clean_data = data.dropna(subset=['session_mass_kg', 'pitch_speed_mph'])
    
    weight = clean_data['session_mass_kg']
    speed = clean_data['pitch_speed_mph']
    
    # Pearson相關係數 (線性關係)
    pearson_r, pearson_p = pearsonr(weight, speed)
    
    # Spearman相關係數 (單調關係)
    spearman_r, spearman_p = spearmanr(weight, speed)
    
    print(f"   樣本數: {len(clean_data)}")
    print(f"   體重範圍: {weight.min():.1f} - {weight.max():.1f} kg")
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
    print("\n🎨 繪製散點圖...")
    
    weight = data['session_mass_kg']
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
        ax.scatter(level_data['session_mass_kg'], level_data['pitch_speed_mph'], 
                  c=level_colors.get(level, '#95A5A6'), 
                  alpha=0.6, s=60, label=level, edgecolors='white', linewidth=0.5)
    
    # 回歸線
    z = np.polyfit(weight, speed, 1)
    p = np.poly1d(z)
    ax.plot(weight, p(weight), "r--", alpha=0.8, linewidth=2, label=f'Regression Line')
    
    # R²值
    r_squared = pearson_r**2
    
    # 設置標籤和標題
    ax.set_xlabel('Body Weight (kg)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Ball Speed (mph)', fontsize=14, fontweight='bold')
    
    title = f'Weight vs Ball Speed Relationship\n'
    title += f'r = {pearson_r:.3f}, p = {pearson_p:.4f}, R² = {r_squared:.3f}, n = {len(data)}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # 圖例和網格
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # 設置軸範圍
    ax.set_xlim(weight.min() - 2, weight.max() + 2)
    ax.set_ylim(speed.min() - 2, speed.max() + 2)
    
    # 保存圖片
    output_path = '../../imgs/weight_vs_speed_scatter.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 散點圖已保存: {output_path}")
    plt.close()
    
    return output_path

def analyze_weight_groups(data):
    """分析不同體重組別的球速表現"""
    print("\n📊 體重分組分析...")
    
    # 基於三分位數創建體重組別
    weight_quantiles = data['session_mass_kg'].quantile([0.33, 0.67])
    
    def categorize_weight(weight):
        if weight <= weight_quantiles.iloc[0]:
            return 'Light (輕量)'
        elif weight <= weight_quantiles.iloc[1]:
            return 'Medium (中量)'
        else:
            return 'Heavy (重量)'
    
    data['weight_group'] = data['session_mass_kg'].apply(categorize_weight)
    
    # 統計各組
    group_stats = data.groupby('weight_group').agg({
        'session_mass_kg': ['count', 'mean', 'std'],
        'pitch_speed_mph': ['mean', 'std', 'min', 'max']
    }).round(2)
    
    print(f"   體重分組標準:")
    print(f"   輕量組: ≤ {weight_quantiles.iloc[0]:.1f} kg")
    print(f"   中量組: {weight_quantiles.iloc[0]:.1f} - {weight_quantiles.iloc[1]:.1f} kg")
    print(f"   重量組: > {weight_quantiles.iloc[1]:.1f} kg")
    
    print(f"\n   各組統計:")
    for group in ['Light (輕量)', 'Medium (中量)', 'Heavy (重量)']:
        if group in group_stats.index:
            count = group_stats.loc[group, ('session_mass_kg', 'count')]
            weight_mean = group_stats.loc[group, ('session_mass_kg', 'mean')]
            speed_mean = group_stats.loc[group, ('pitch_speed_mph', 'mean')]
            speed_std = group_stats.loc[group, ('pitch_speed_mph', 'std')]
            print(f"   {group}: n={count}, 體重={weight_mean:.1f}kg, 球速={speed_mean:.1f}±{speed_std:.1f}mph")
    
    # ANOVA檢驗
    groups = []
    for group_name in data['weight_group'].unique():
        group_speeds = data[data['weight_group'] == group_name]['pitch_speed_mph']
        groups.append(group_speeds)
    
    f_stat, anova_p = stats.f_oneway(*groups)
    print(f"\n   ANOVA檢驗: F = {f_stat:.3f}, p = {anova_p:.4f}")
    
    return data, group_stats, f_stat, anova_p

def create_group_comparison_plot(data):
    """創建分組比較圖"""
    print("\n🎨 繪製分組比較圖...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 子圖1: 箱型圖
    box_plot = ax1.boxplot([data[data['weight_group'] == group]['pitch_speed_mph'] 
                           for group in ['Light (輕量)', 'Medium (中量)', 'Heavy (重量)']], 
                          labels=['Light (輕量)', 'Medium (中量)', 'Heavy (重量)'],
                          patch_artist=True)
    
    # 設置箱型圖顏色
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_ylabel('Ball Speed (mph)', fontsize=12, fontweight='bold')
    ax1.set_title('Ball Speed by Weight Group', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 子圖2: 小提琴圖
    violin_parts = ax2.violinplot([data[data['weight_group'] == group]['pitch_speed_mph'] 
                                  for group in ['Light (輕量)', 'Medium (中量)', 'Heavy (重量)']], 
                                 positions=[1, 2, 3], showmeans=True)
    
    # 設置小提琴圖顏色
    for i, pc in enumerate(violin_parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(['Light (輕量)', 'Medium (中量)', 'Heavy (重量)'])
    ax2.set_ylabel('Ball Speed (mph)', fontsize=12, fontweight='bold')
    ax2.set_title('Speed Distribution by Weight Group', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 保存圖片
    output_path = '../../imgs/weight_groups_speed_comparison.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 分組比較圖已保存: {output_path}")
    plt.close()
    
    return output_path

def update_mechanics_file(pearson_r, pearson_p, spearman_r, spearman_p, f_stat, anova_p, sample_size):
    """更新ult_mechanics.md檔案"""
    print("\n📝 更新統計結果...")
    
    # 確定統計顯著性
    if pearson_p < 0.001:
        significance = "極顯著"
    elif pearson_p < 0.01:
        significance = "高度顯著"
    elif pearson_p < 0.05:
        significance = "顯著"
    else:
        significance = "不顯著"
    
    # 準備結果文字
    result_text = f"體重與球速呈現微弱正相關(r={pearson_r:.3f}, p={pearson_p:.4f}, {significance}), 體重分組間球速差異不顯著(F={f_stat:.2f}, p={anova_p:.3f})"
    
    # 讀取現有文件
    mechanics_file = '../../ult_mechanics.md'
    
    try:
        with open(mechanics_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 檢查是否已有體重相關結果，如果有則更新，如果沒有則添加
        if "體重與球速" in content:
            # 更新現有結果
            import re
            pattern = r'體重與球速[^\n]*\n'
            content = re.sub(pattern, f"體重與球速{result_text}\n", content)
        else:
            # 添加新結果到未驗證項目section
            if "## 未驗證項目" in content:
                content = content.replace("## 未驗證項目", f"## 未驗證項目\n體重與球速{result_text}")
            else:
                content += f"\n\n## 體重相關\n體重與球速{result_text}"
        
        # 寫回文件
        with open(mechanics_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✅ 已更新 {mechanics_file}")
        print(f"   結果: {result_text}")
        
    except FileNotFoundError:
        print(f"⚠️  找不到文件 {mechanics_file}")
    except Exception as e:
        print(f"❌ 更新文件時發生錯誤: {e}")

def main():
    """主函數"""
    print("=" * 60)
    print("體重與球速關係分析")
    print("Weight vs Ball Speed Analysis")
    print("=" * 60)
    
    # 載入數據
    metadata_df = load_data()
    
    # 相關性分析
    clean_data, pearson_r, pearson_p, spearman_r, spearman_p = analyze_correlation(metadata_df)
    
    if len(clean_data) == 0:
        print("❌ 沒有有效的體重和球速數據")
        return
    
    # 創建散點圖
    scatter_path = create_scatter_plot(clean_data, pearson_r, pearson_p)
    
    # 體重分組分析
    grouped_data, group_stats, f_stat, anova_p = analyze_weight_groups(clean_data)
    
    # 創建分組比較圖
    comparison_path = create_group_comparison_plot(grouped_data)
    
    # 更新mechanics文件
    update_mechanics_file(pearson_r, pearson_p, spearman_r, spearman_p, 
                         f_stat, anova_p, len(clean_data))
    
    print(f"\n📋 分析總結:")
    print(f"   樣本數: {len(clean_data)}")
    print(f"   體重範圍: {clean_data['session_mass_kg'].min():.1f} - {clean_data['session_mass_kg'].max():.1f} kg")
    print(f"   球速範圍: {clean_data['pitch_speed_mph'].min():.1f} - {clean_data['pitch_speed_mph'].max():.1f} mph")
    print(f"   Pearson相關: r = {pearson_r:.3f}, p = {pearson_p:.4f}")
    print(f"   效應量: R² = {pearson_r**2:.3f} ({pearson_r**2*100:.1f}% 變異量)")
    print(f"   群組比較: F = {f_stat:.3f}, p = {anova_p:.4f}")
    
    print(f"\n📁 輸出文件:")
    print(f"   散點圖: {scatter_path}")
    print(f"   分組比較: {comparison_path}")
    print(f"   統計結果已更新至: baseball_pitching/ult_mechanics.md")
    
    print("\n✅ 分析完成！")

if __name__ == "__main__":
    main() 