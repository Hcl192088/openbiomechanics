#!/usr/bin/env python3
"""
Analysis of kinetic energy vs ball speed relationship in baseball pitching
棒球投球動能與球速關係分析

This script analyzes the relationship between kinetic energy variables and pitch speed
using biomechanical data from baseball pitchers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
import os
warnings.filterwarnings('ignore')

# 設定中文字體和圖表樣式
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def load_and_analyze_data():
    """載入並分析數據"""
    print("載入POI投球數據...")
    
    # 修正檔案路徑
    poi_file = "data/poi/poi_metrics.csv"
    
    # 檢查檔案是否存在
    if not os.path.exists(poi_file):
        raise FileNotFoundError(f"找不到檔案: {poi_file}")
    
    df = pd.read_csv(poi_file)
    print(f"載入了 {len(df)} 筆投球數據")
    print(f"數據欄位: {len(df.columns)} 個變數")
    
    return df

def calculate_kinetic_energy(df):
    """計算動能相關變數"""
    # 假設平均投手體重為75kg（實際研究中應該使用真實體重數據）
    average_mass = 75  # kg
    
    # 計算質心動能 (KE = 0.5 * m * v^2)
    df['cog_kinetic_energy'] = 0.5 * average_mass * (df['max_cog_velo_x'] ** 2)
    
    # 轉換球速為 m/s (1 mph = 0.44704 m/s)
    df['pitch_speed_ms'] = df['pitch_speed_mph'] * 0.44704
    
    # 估算球的動能（棒球重量約145g = 0.145kg）
    ball_mass = 0.145  # kg
    df['ball_kinetic_energy'] = 0.5 * ball_mass * (df['pitch_speed_ms'] ** 2)
    
    return df

def correlation_analysis(df):
    """相關性分析"""
    print("\n=== 動能與球速相關性分析 ===")
    
    # 計算皮爾森相關係數
    corr_cog_ke, p_cog_ke = stats.pearsonr(df['cog_kinetic_energy'], df['pitch_speed_mph'])
    corr_cog_velo, p_cog_velo = stats.pearsonr(df['max_cog_velo_x'], df['pitch_speed_mph'])
    
    print(f"質心動能 vs 球速: r = {corr_cog_ke:.3f}, p = {p_cog_ke:.3e}")
    print(f"質心速度 vs 球速: r = {corr_cog_velo:.3f}, p = {p_cog_velo:.3e}")
    
    # 分析能量轉移變數
    energy_vars = [col for col in df.columns if 'transfer' in col or 'generation' in col or 'absorption' in col]
    print(f"\n找到 {len(energy_vars)} 個能量相關變數")
    
    energy_correlations = {}
    for var in energy_vars:
        if df[var].notna().sum() > 100:  # 至少有100個有效數據點
            corr, p_val = stats.pearsonr(df[var].dropna(), 
                                       df.loc[df[var].notna(), 'pitch_speed_mph'])
            energy_correlations[var] = {'correlation': corr, 'p_value': p_val}
    
    # 顯示最強相關的能量變數
    sorted_correlations = sorted(energy_correlations.items(), 
                                key=lambda x: abs(x[1]['correlation']), reverse=True)
    
    print("\n最強相關的能量變數 (前10個):")
    for var, stats_dict in sorted_correlations[:10]:
        print(f"{var}: r = {stats_dict['correlation']:.3f}, p = {stats_dict['p_value']:.3e}")
    
    return energy_correlations

def create_visualizations(df, energy_correlations):
    """創建視覺化圖表"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Kinetic Energy and Ball Speed Analysis', fontsize=16, fontweight='bold')
    
    # 1. 動能 vs 球速散布圖
    axes[0,0].scatter(df['cog_kinetic_energy'], df['pitch_speed_mph'], alpha=0.6, color='blue')
    axes[0,0].set_xlabel('Center of Gravity Kinetic Energy (J)')
    axes[0,0].set_ylabel('Pitch Speed (mph)')
    axes[0,0].set_title('COG Kinetic Energy vs Pitch Speed')
    
    # 添加趨勢線
    z = np.polyfit(df['cog_kinetic_energy'], df['pitch_speed_mph'], 1)
    p = np.poly1d(z)
    axes[0,0].plot(df['cog_kinetic_energy'], p(df['cog_kinetic_energy']), "r--", alpha=0.8)
    
    # 2. 質心速度 vs 球速散布圖
    axes[0,1].scatter(df['max_cog_velo_x'], df['pitch_speed_mph'], alpha=0.6, color='green')
    axes[0,1].set_xlabel('Max COG Velocity (m/s)')
    axes[0,1].set_ylabel('Pitch Speed (mph)')
    axes[0,1].set_title('COG Velocity vs Pitch Speed')
    
    z2 = np.polyfit(df['max_cog_velo_x'], df['pitch_speed_mph'], 1)
    p2 = np.poly1d(z2)
    axes[0,1].plot(df['max_cog_velo_x'], p2(df['max_cog_velo_x']), "r--", alpha=0.8)
    
    # 3. 球速分佈
    axes[0,2].hist(df['pitch_speed_mph'], bins=20, alpha=0.7, color='orange', edgecolor='black')
    axes[0,2].set_xlabel('Pitch Speed (mph)')
    axes[0,2].set_ylabel('Frequency')
    axes[0,2].set_title('Pitch Speed Distribution')
    axes[0,2].axvline(df['pitch_speed_mph'].mean(), color='red', linestyle='--', 
                     label=f'Mean: {df["pitch_speed_mph"].mean():.1f} mph')
    axes[0,2].legend()
    
    # 4. 動能分佈
    axes[1,0].hist(df['cog_kinetic_energy'], bins=20, alpha=0.7, color='purple', edgecolor='black')
    axes[1,0].set_xlabel('COG Kinetic Energy (J)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_title('COG Kinetic Energy Distribution')
    axes[1,0].axvline(df['cog_kinetic_energy'].mean(), color='red', linestyle='--',
                     label=f'Mean: {df["cog_kinetic_energy"].mean():.1f} J')
    axes[1,0].legend()
    
    # 5. 能量變數相關性熱圖
    if energy_correlations:
        # 選擇前10個最強相關的變數
        top_vars = list(dict(sorted(energy_correlations.items(), 
                                  key=lambda x: abs(x[1]['correlation']), reverse=True)[:10]).keys())
        
        if len(top_vars) > 0:
            corr_values = [energy_correlations[var]['correlation'] for var in top_vars]
            
            # 創建簡化的條形圖而不是熱圖
            y_pos = np.arange(len(top_vars))
            colors = ['red' if x < 0 else 'blue' for x in corr_values]
            
            bars = axes[1,1].barh(y_pos, corr_values, color=colors, alpha=0.7)
            axes[1,1].set_yticks(y_pos)
            axes[1,1].set_yticklabels([var.replace('_', ' ').title()[:20] + '...' if len(var) > 20 
                                     else var.replace('_', ' ').title() for var in top_vars], fontsize=8)
            axes[1,1].set_xlabel('Correlation with Pitch Speed')
            axes[1,1].set_title('Energy Variables Correlation')
            axes[1,1].axvline(0, color='black', linestyle='-', alpha=0.3)
            
            # 添加數值標籤
            for i, (bar, val) in enumerate(zip(bars, corr_values)):
                axes[1,1].text(val + (0.01 if val > 0 else -0.01), i, f'{val:.3f}', 
                              ha='left' if val > 0 else 'right', va='center', fontsize=8)
    
    # 6. 球速分組的動能比較
    # 創建球速分組
    df['speed_group'] = pd.cut(df['pitch_speed_mph'], 
                              bins=[0, 80, 85, 90, 100], 
                              labels=['<80 mph', '80-85 mph', '85-90 mph', '>90 mph'])
    
    speed_groups = [group for name, group in df.groupby('speed_group') if len(group) > 5]
    group_names = [name for name, group in df.groupby('speed_group') if len(group) > 5]
    
    box_data = [group['cog_kinetic_energy'].values for group in speed_groups]
    
    if len(box_data) > 0:
        axes[1,2].boxplot(box_data, labels=group_names)
        axes[1,2].set_xlabel('Speed Group')
        axes[1,2].set_ylabel('COG Kinetic Energy (J)')
        axes[1,2].set_title('Kinetic Energy by Speed Group')
        axes[1,2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('imgs/kinetic_energy_ball_speed_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("圖表已保存至 imgs/kinetic_energy_ball_speed_analysis.png")

def generate_summary_report(df, energy_correlations):
    """生成摘要報告"""
    
    # 計算統計摘要
    corr_cog_ke, _ = stats.pearsonr(df['cog_kinetic_energy'], df['pitch_speed_mph'])
    corr_cog_velo, _ = stats.pearsonr(df['max_cog_velo_x'], df['pitch_speed_mph'])
    
    report = f"""
# 動能與球速關係分析報告

## 數據概述
- 總投球數: {len(df)}
- 球速範圍: {df['pitch_speed_mph'].min():.1f} - {df['pitch_speed_mph'].max():.1f} mph
- 平均球速: {df['pitch_speed_mph'].mean():.1f} ± {df['pitch_speed_mph'].std():.1f} mph
- 質心最大速度範圍: {df['max_cog_velo_x'].min():.2f} - {df['max_cog_velo_x'].max():.2f} m/s
- 平均質心動能: {df['cog_kinetic_energy'].mean():.1f} ± {df['cog_kinetic_energy'].std():.1f} J

## 主要發現

### 1. 質心動能與球速關係
- 相關係數: r = {corr_cog_ke:.3f}
- 質心動能與球速呈現{'強' if abs(corr_cog_ke) > 0.7 else '中等' if abs(corr_cog_ke) > 0.4 else '弱'}相關

### 2. 質心速度與球速關係  
- 相關係數: r = {corr_cog_velo:.3f}
- 質心速度與球速呈現{'強' if abs(corr_cog_velo) > 0.7 else '中等' if abs(corr_cog_velo) > 0.4 else '弱'}相關

### 3. 能量轉移分析
分析了投球過程中各關節的能量產生、吸收和轉移，發現以下關鍵變數與球速相關性最強：
"""
    
    if energy_correlations:
        sorted_correlations = sorted(energy_correlations.items(), 
                                    key=lambda x: abs(x[1]['correlation']), reverse=True)
        
        for i, (var, stats_dict) in enumerate(sorted_correlations[:5]):
            report += f"\n{i+1}. {var.replace('_', ' ').title()}: r = {stats_dict['correlation']:.3f}"
    
    report += f"""

## 生物力學意義

1. **動能轉移效率**: 投手身體質心的動能反映了整體動作的協調性和力量產出能力
2. **動力鏈**: 能量從下肢透過軀幹傳遞到投球臂，質心速度是這個動力鏈效率的重要指標
3. **投球技術**: 較高的質心動能通常對應更好的身體穩定性和力量傳遞效率

## 建議

1. 訓練時應注重提升整體身體的協調性和爆發力
2. 重視下肢和核心肌群的力量訓練以提升質心動能
3. 優化投球技術以提高能量轉移效率

分析完成時間: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 保存報告
    with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
        f.write(report)
    
    print("分析報告已保存至 ult_mechanics.md")
    return report

def main():
    """主函數"""
    print("開始分析動能與球速的關係...")
    
    # 載入和分析數據
    df = load_and_analyze_data()
    
    # 計算動能
    df = calculate_kinetic_energy(df)
    
    # 相關性分析
    energy_correlations = correlation_analysis(df)
    
    # 創建視覺化
    create_visualizations(df, energy_correlations)
    
    # 生成報告
    report = generate_summary_report(df, energy_correlations)
    
    print("\n分析完成！")
    print("已生成以下輸出:")
    print("1. 圖表: imgs/kinetic_energy_ball_speed_analysis.png")
    print("2. 報告: 已附加至 ult_mechanics.md")

if __name__ == "__main__":
    main() 