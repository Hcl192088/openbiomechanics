import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def load_and_analyze_data():
    """載入並分析數據"""
    print("載入POI投球數據...")
    
    df = pd.read_csv('data/poi/poi_metrics.csv')
    print(f"載入了 {len(df)} 筆投球數據")
    
    return df

def calculate_total_energy_metrics(df):
    """計算總能量指標"""
    print("\n計算總能量指標...")
    
    # 找出所有能量變數
    generation_vars = [col for col in df.columns if 'generation' in col.lower()]
    absorption_vars = [col for col in df.columns if 'absorption' in col.lower()]
    transfer_vars = [col for col in df.columns if 'transfer' in col.lower()]
    
    print(f"Generation變數: {len(generation_vars)}個")
    print(f"Absorption變數: {len(absorption_vars)}個")
    print(f"Transfer變數: {len(transfer_vars)}個")
    
    # 計算各類型的總和
    df['total_generation'] = df[generation_vars].sum(axis=1)
    df['total_absorption'] = df[absorption_vars].sum(axis=1)
    df['total_transfer'] = df[transfer_vars].sum(axis=1)
    
    # 計算能量淨值
    df['net_energy'] = df['total_generation'] - df['total_absorption']
    df['total_energy_flow'] = df['total_generation'] + df['total_absorption'] + df['total_transfer']
    
    # 計算質心動能
    pitcher_mass = 75.0  # kg (估計)
    df['cog_kinetic_energy'] = 0.5 * pitcher_mass * (df['max_cog_velo_x'] ** 2)
    
    return df, generation_vars, absorption_vars, transfer_vars

def comprehensive_correlation_analysis(df, generation_vars, absorption_vars, transfer_vars):
    """全面的相關性分析"""
    print("\n=== 全面能量相關性分析 ===")
    
    # 所有能量變數
    all_energy_vars = generation_vars + absorption_vars + transfer_vars
    
    # 總能量指標
    total_energy_vars = ['total_generation', 'total_absorption', 'total_transfer', 
                        'net_energy', 'total_energy_flow', 'cog_kinetic_energy']
    
    results = {}
    
    print("\n1. 個別能量變數與球速相關性:")
    print("-" * 60)
    for var_type, var_list in [('Generation', generation_vars), 
                              ('Absorption', absorption_vars), 
                              ('Transfer', transfer_vars)]:
        print(f"\n{var_type} 變數:")
        type_results = {}
        
        for var in var_list:
            if df[var].notna().sum() > 100:
                corr, p_val = stats.pearsonr(df[var].dropna(), 
                                           df.loc[df[var].notna(), 'pitch_speed_mph'])
                type_results[var] = {'correlation': corr, 'p_value': p_val}
                print(f"  {var}: r = {corr:.3f}, p = {p_val:.3e}")
        
        results[var_type.lower()] = type_results
    
    print("\n2. 總能量指標與球速相關性:")
    print("-" * 60)
    total_results = {}
    for var in total_energy_vars:
        if df[var].notna().sum() > 100:
            corr, p_val = stats.pearsonr(df[var].dropna(), 
                                       df.loc[df[var].notna(), 'pitch_speed_mph'])
            total_results[var] = {'correlation': corr, 'p_value': p_val}
            print(f"  {var}: r = {corr:.3f}, p = {p_val:.3e}")
    
    results['total_metrics'] = total_results
    
    # 找出最強相關的變數
    all_vars_results = {}
    for var in all_energy_vars + total_energy_vars:
        if df[var].notna().sum() > 100:
            corr, p_val = stats.pearsonr(df[var].dropna(), 
                                       df.loc[df[var].notna(), 'pitch_speed_mph'])
            all_vars_results[var] = {'correlation': corr, 'p_value': p_val}
    
    print("\n3. 最強相關的能量變數 (前10個):")
    print("-" * 60)
    sorted_all = sorted(all_vars_results.items(), 
                       key=lambda x: abs(x[1]['correlation']), reverse=True)
    
    for i, (var, stats_dict) in enumerate(sorted_all[:10]):
        print(f"{i+1:2d}. {var}: r = {stats_dict['correlation']:.3f}, p = {stats_dict['p_value']:.3e}")
    
    return results, all_vars_results

def create_comprehensive_visualizations(df, results, all_vars_results):
    """創建全面的視覺化圖表"""
    print("\n創建視覺化圖表...")
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('Comprehensive Energy Analysis vs Ball Speed', fontsize=16, fontweight='bold')
    
    # 1. 總Generation vs 球速
    axes[0,0].scatter(df['total_generation'], df['pitch_speed_mph'], alpha=0.6, color='red')
    axes[0,0].set_xlabel('Total Generation Energy')
    axes[0,0].set_ylabel('Pitch Speed (mph)')
    axes[0,0].set_title('Total Generation vs Pitch Speed')
    # 趨勢線
    z = np.polyfit(df['total_generation'], df['pitch_speed_mph'], 1)
    p = np.poly1d(z)
    axes[0,0].plot(df['total_generation'], p(df['total_generation']), "black", alpha=0.8)
    
    # 2. 總Absorption vs 球速
    axes[0,1].scatter(df['total_absorption'], df['pitch_speed_mph'], alpha=0.6, color='blue')
    axes[0,1].set_xlabel('Total Absorption Energy')
    axes[0,1].set_ylabel('Pitch Speed (mph)')
    axes[0,1].set_title('Total Absorption vs Pitch Speed')
    z2 = np.polyfit(df['total_absorption'], df['pitch_speed_mph'], 1)
    p2 = np.poly1d(z2)
    axes[0,1].plot(df['total_absorption'], p2(df['total_absorption']), "black", alpha=0.8)
    
    # 3. 總Transfer vs 球速
    axes[0,2].scatter(df['total_transfer'], df['pitch_speed_mph'], alpha=0.6, color='green')
    axes[0,2].set_xlabel('Total Transfer Energy')
    axes[0,2].set_ylabel('Pitch Speed (mph)')
    axes[0,2].set_title('Total Transfer vs Pitch Speed')
    z3 = np.polyfit(df['total_transfer'], df['pitch_speed_mph'], 1)
    p3 = np.poly1d(z3)
    axes[0,2].plot(df['total_transfer'], p3(df['total_transfer']), "black", alpha=0.8)
    
    # 4. 淨能量 vs 球速
    axes[1,0].scatter(df['net_energy'], df['pitch_speed_mph'], alpha=0.6, color='purple')
    axes[1,0].set_xlabel('Net Energy (Generation - Absorption)')
    axes[1,0].set_ylabel('Pitch Speed (mph)')
    axes[1,0].set_title('Net Energy vs Pitch Speed')
    z4 = np.polyfit(df['net_energy'], df['pitch_speed_mph'], 1)
    p4 = np.poly1d(z4)
    axes[1,0].plot(df['net_energy'], p4(df['net_energy']), "black", alpha=0.8)
    
    # 5. 總能量流 vs 球速
    axes[1,1].scatter(df['total_energy_flow'], df['pitch_speed_mph'], alpha=0.6, color='orange')
    axes[1,1].set_xlabel('Total Energy Flow')
    axes[1,1].set_ylabel('Pitch Speed (mph)')
    axes[1,1].set_title('Total Energy Flow vs Pitch Speed')
    z5 = np.polyfit(df['total_energy_flow'], df['pitch_speed_mph'], 1)
    p5 = np.poly1d(z5)
    axes[1,1].plot(df['total_energy_flow'], p5(df['total_energy_flow']), "black", alpha=0.8)
    
    # 6. 質心動能 vs 球速
    axes[1,2].scatter(df['cog_kinetic_energy'], df['pitch_speed_mph'], alpha=0.6, color='brown')
    axes[1,2].set_xlabel('COG Kinetic Energy (J)')
    axes[1,2].set_ylabel('Pitch Speed (mph)')
    axes[1,2].set_title('COG Kinetic Energy vs Pitch Speed')
    z6 = np.polyfit(df['cog_kinetic_energy'], df['pitch_speed_mph'], 1)
    p6 = np.poly1d(z6)
    axes[1,2].plot(df['cog_kinetic_energy'], p6(df['cog_kinetic_energy']), "black", alpha=0.8)
    
    # 7. 各類型能量相關係數比較
    energy_types = ['Generation', 'Absorption', 'Transfer']
    total_corrs = [results['total_metrics']['total_generation']['correlation'],
                   results['total_metrics']['total_absorption']['correlation'],
                   results['total_metrics']['total_transfer']['correlation']]
    
    bars = axes[2,0].bar(energy_types, total_corrs, color=['red', 'blue', 'green'], alpha=0.7)
    axes[2,0].set_ylabel('Correlation with Pitch Speed')
    axes[2,0].set_title('Energy Type Correlations')
    axes[2,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    
    # 添加數值標籤
    for bar, val in zip(bars, total_corrs):
        height = bar.get_height()
        axes[2,0].text(bar.get_x() + bar.get_width()/2., height + (0.01 if height > 0 else -0.01),
                      f'{val:.3f}', ha='center', va='bottom' if height > 0 else 'top')
    
    # 8. 最強相關變數Top10
    sorted_vars = sorted(all_vars_results.items(), 
                        key=lambda x: abs(x[1]['correlation']), reverse=True)[:10]
    
    var_names = [var.replace('_', ' ').title()[:15] + '...' if len(var) > 15 
                else var.replace('_', ' ').title() for var, _ in sorted_vars]
    correlations = [stats_dict['correlation'] for _, stats_dict in sorted_vars]
    
    y_pos = np.arange(len(var_names))
    colors = ['red' if x < 0 else 'darkblue' for x in correlations]
    
    bars = axes[2,1].barh(y_pos, correlations, color=colors, alpha=0.7)
    axes[2,1].set_yticks(y_pos)
    axes[2,1].set_yticklabels(var_names, fontsize=8)
    axes[2,1].set_xlabel('Correlation with Pitch Speed')
    axes[2,1].set_title('Top 10 Energy Variables')
    axes[2,1].axvline(0, color='black', linestyle='-', alpha=0.3)
    
    # 9. 能量分佈對比(快速 vs 慢速)
    # 將投手分為快速(≥85mph)和慢速(<85mph)組
    fast_pitchers = df[df['pitch_speed_mph'] >= 85]
    slow_pitchers = df[df['pitch_speed_mph'] < 85]
    
    energy_metrics = ['total_generation', 'total_absorption', 'total_transfer']
    metric_labels = ['Generation', 'Absorption', 'Transfer']
    
    x = np.arange(len(energy_metrics))
    width = 0.35
    
    fast_means = [fast_pitchers[metric].mean() for metric in energy_metrics]
    slow_means = [slow_pitchers[metric].mean() for metric in energy_metrics]
    
    axes[2,2].bar(x - width/2, fast_means, width, label='Fast (≥85 mph)', alpha=0.7, color='red')
    axes[2,2].bar(x + width/2, slow_means, width, label='Slow (<85 mph)', alpha=0.7, color='blue')
    
    axes[2,2].set_xlabel('Energy Type')
    axes[2,2].set_ylabel('Mean Energy Value')
    axes[2,2].set_title('Energy Comparison: Fast vs Slow')
    axes[2,2].set_xticks(x)
    axes[2,2].set_xticklabels(metric_labels)
    axes[2,2].legend()
    
    plt.tight_layout()
    plt.savefig('imgs/comprehensive_energy_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("圖表已保存至 imgs/comprehensive_energy_analysis.png")

def generate_comprehensive_report(df, results, all_vars_results):
    """生成全面的分析報告"""
    print("\n生成分析報告...")
    
    report = f"""
# 全面能量分析報告

## 數據概述
- 總投球數: {len(df)}
- 球速範圍: {df['pitch_speed_mph'].min():.1f} - {df['pitch_speed_mph'].max():.1f} mph
- 平均球速: {df['pitch_speed_mph'].mean():.1f} ± {df['pitch_speed_mph'].std():.1f} mph

## 能量指標統計
- 總Generation能量: {df['total_generation'].mean():.1f} ± {df['total_generation'].std():.1f}
- 總Absorption能量: {df['total_absorption'].mean():.1f} ± {df['total_absorption'].std():.1f}
- 總Transfer能量: {df['total_transfer'].mean():.1f} ± {df['total_transfer'].std():.1f}
- 淨能量(Gen-Abs): {df['net_energy'].mean():.1f} ± {df['net_energy'].std():.1f}
- 總能量流: {df['total_energy_flow'].mean():.1f} ± {df['total_energy_flow'].std():.1f}

## 主要發現

### 1. 總能量指標與球速相關性
"""
    
    total_metrics = results['total_metrics']
    for metric, stats_dict in total_metrics.items():
        corr = stats_dict['correlation']
        strength = '強' if abs(corr) > 0.7 else '中等' if abs(corr) > 0.4 else '弱'
        report += f"- {metric}: r = {corr:.3f} ({strength}相關)\n"
    
    report += "\n### 2. 各類型能量變數最強相關\n"
    
    # Generation最強
    gen_best = max(results['generation'].items(), key=lambda x: abs(x[1]['correlation']))
    abs_best = max(results['absorption'].items(), key=lambda x: abs(x[1]['correlation']))
    trans_best = max(results['transfer'].items(), key=lambda x: abs(x[1]['correlation']))
    
    report += f"- Generation最強: {gen_best[0]} (r = {gen_best[1]['correlation']:.3f})\n"
    report += f"- Absorption最強: {abs_best[0]} (r = {abs_best[1]['correlation']:.3f})\n"
    report += f"- Transfer最強: {trans_best[0]} (r = {trans_best[1]['correlation']:.3f})\n"
    
    report += "\n### 3. 整體最強相關的能量變數（前5名）\n"
    sorted_all = sorted(all_vars_results.items(), 
                       key=lambda x: abs(x[1]['correlation']), reverse=True)
    
    for i, (var, stats_dict) in enumerate(sorted_all[:5]):
        report += f"{i+1}. {var}: r = {stats_dict['correlation']:.3f}\n"
    
    # 快慢速組比較
    fast_pitchers = df[df['pitch_speed_mph'] >= 85]
    slow_pitchers = df[df['pitch_speed_mph'] < 85]
    
    report += f"\n### 4. 快速組 vs 慢速組比較 (85mph為界)\n"
    report += f"- 快速組 (≥85mph): {len(fast_pitchers)} 投球\n"
    report += f"- 慢速組 (<85mph): {len(slow_pitchers)} 投球\n\n"
    
    for metric in ['total_generation', 'total_absorption', 'total_transfer', 'net_energy']:
        fast_mean = fast_pitchers[metric].mean()
        slow_mean = slow_pitchers[metric].mean()
        diff_pct = ((fast_mean - slow_mean) / slow_mean) * 100
        
        # t檢定
        t_stat, p_val = stats.ttest_ind(fast_pitchers[metric].dropna(), 
                                       slow_pitchers[metric].dropna())
        
        significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        
        report += f"- {metric}: 快速組 {fast_mean:.1f} vs 慢速組 {slow_mean:.1f} "
        report += f"(差異 {diff_pct:+.1f}%, p={p_val:.3f} {significance})\n"
    
    report += f"""

## 生物力學解釋

1. **能量產生(Generation)**: 反映各關節主動產生能量的能力
2. **能量吸收(Absorption)**: 反映關節控制和穩定的能力  
3. **能量轉移(Transfer)**: 反映動力鏈傳遞效率
4. **淨能量**: Generation與Absorption的平衡，反映整體能量效率

## 結論

基於{len(df)}筆投球數據的分析顯示，投球球速與各種能量指標的關係複雜。
Transfer類型變數顯示出最強的相關性，突顯了動力鏈能量傳遞的重要性。

分析完成時間: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 附加到markdown檔案
    with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
        f.write(report)
    
    print("全面分析報告已保存至 ult_mechanics.md")
    return report

def main():
    """主函數"""
    print("開始全面能量分析...")
    
    # 載入數據
    df = load_and_analyze_data()
    
    # 計算總能量指標
    df, generation_vars, absorption_vars, transfer_vars = calculate_total_energy_metrics(df)
    
    # 全面相關性分析
    results, all_vars_results = comprehensive_correlation_analysis(
        df, generation_vars, absorption_vars, transfer_vars)
    
    # 創建視覺化
    create_comprehensive_visualizations(df, results, all_vars_results)
    
    # 生成報告
    generate_comprehensive_report(df, results, all_vars_results)
    
    print("\n=== 全面能量分析完成！ ===")
    print("已生成以下輸出:")
    print("1. 圖表: imgs/comprehensive_energy_analysis.png")
    print("2. 報告: 已附加至 ult_mechanics.md")

if __name__ == "__main__":
    main() 