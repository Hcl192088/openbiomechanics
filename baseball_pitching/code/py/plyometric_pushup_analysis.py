#!/usr/bin/env python3
"""
Plyometric Push-up 與投球球速關係分析

此程式分析上半身爆發力測試（Plyometric Push-up）與投球球速之間的關聯性。
測試指標包括：
- Peak Takeoff Force: 離板前達到的峰值力量
- Peak Eccentric Force: 離心階段達到的峰值力量  
- Asymmetry: 左右手力量產生的差異
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# 設置中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入高性能數據"""
    # print("📊 載入高性能數據...")
    
    # 載入高性能數據集
    hp_data = pd.read_csv('high_performance/data/hp_obp.csv')
    
    # print(f"✅ 數據載入完成")
    # print(f"   總記錄數: {len(hp_data)}")
    
    return hp_data

def analyze_plyometric_pushup_data(hp_data):
    """分析 Plyometric Push-up 數據完整性"""
    # print("\n📈 分析 Plyometric Push-up 數據完整性...")
    
    # Plyometric Push-up 相關欄位
    pp_columns = [
        'peak_takeoff_force_[n]_mean_pp',
        'peak_eccentric_force_[n]_mean_pp', 
        'peak_takeoff_force_asymmetry_[%_l,r]_mean_pp',
        'peak_eccentric_force_asymmetry_[%_l,r]_mean_pp'
    ]
    
    # print(f"\n📌 Plyometric Push-up 測試欄位:")
    for col in pp_columns:
        if col in hp_data.columns:
            non_null_count = hp_data[col].notna().sum()
            # print(f"   {col}: {non_null_count}/{len(hp_data)} ({non_null_count/len(hp_data)*100:.1f}%)")
        else:
            pass
            # print(f"   {col}: 欄位不存在")
    
    # 檢查球速數據
    if 'pitch_speed_mph' in hp_data.columns:
        pitch_speed_count = hp_data['pitch_speed_mph'].notna().sum()
        # print(f"\n⚾ 投球球速數據: {pitch_speed_count}/{len(hp_data)} ({pitch_speed_count/len(hp_data)*100:.1f}%)")
    else:
        pass
        # print(f"\n⚾ 投球球速數據: 欄位不存在")
    
    return pp_columns

def correlation_analysis(hp_data, pp_columns):
    """進行相關性分析"""
    # print("\n🔍 進行相關性分析...")
    
    # 篩選同時有 PP 數據和球速數據的記錄
    valid_data = hp_data[hp_data['pitch_speed_mph'].notna()].copy()
    
    results = []
    
    for col in pp_columns:
        if col in valid_data.columns:
            # 篩選該欄位有效數據
            col_data = valid_data[valid_data[col].notna()]
            
            if len(col_data) > 10:  # 至少需要10個數據點
                # 計算相關係數
                corr, p_value = pearsonr(col_data[col], col_data['pitch_speed_mph'])
                
                metric_name = col.replace('_[n]_mean_pp', '').replace('_[%_l,r]_mean_pp', '_asymmetry')
                metric_name = metric_name.replace('_[w]_mean_pp', '').replace('_[w/kg]_mean_pp', '/bm')
                
                results.append({
                    'metric': metric_name,
                    'correlation': corr,
                    'p_value': p_value,
                    'n_samples': len(col_data),
                    'significance': 'significant' if p_value < 0.05 else 'not significant'
                })
                
                # print(f"   {col}:")
                # print(f"     相關係數: r = {corr:.3f}")
                # print(f"     p值: {p_value:.3f} ({results[-1]['significance']})")
                # print(f"     樣本數: {len(col_data)}")
            else:
                pass
                # print(f"   {col}: 數據不足 (僅{len(col_data)}個樣本)")
    
    return results, valid_data

def create_visualizations(valid_data, pp_columns, results):
    """創建視覺化圖表"""
    # print("\n🎨 創建視覺化圖表...")
    
    # 計算子圖數量
    available_metrics = [col for col in pp_columns if col in valid_data.columns and valid_data[col].notna().sum() > 10]
    n_metrics = len(available_metrics)
    
    if n_metrics == 0:
        # print("❌ 沒有足夠的數據進行視覺化")
        return None
    
    # 創建子圖
    if n_metrics == 1:
        fig, axes = plt.subplots(1, 1, figsize=(10, 8))
        axes = [axes]
    elif n_metrics == 2:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    elif n_metrics <= 4:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
    
    for i, col in enumerate(available_metrics[:6]):  # 最多顯示6個指標
        if i < len(axes):
            ax = axes[i]
            
            # 篩選該欄位的有效數據
            plot_data = valid_data[valid_data[col].notna()]
            
            if len(plot_data) > 0:
                # 散佈圖
                ax.scatter(plot_data[col], plot_data['pitch_speed_mph'], alpha=0.6, s=50)
                
                # 添加趨勢線
                z = np.polyfit(plot_data[col], plot_data['pitch_speed_mph'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data[col].min(), plot_data[col].max(), 100)
                ax.plot(x_range, p(x_range), "r--", alpha=0.8, linewidth=2)
                
                # 找到對應的相關係數
                metric_result = next((r for r in results if r['metric'] in col), None)
                if metric_result:
                    corr = metric_result['correlation']
                    p_val = metric_result['p_value']
                    
                    # 設置標題和標籤
                    title = col.replace('_[n]_mean_pp', '').replace('_[%_l,r]_mean_pp', ' Asymmetry')
                    title = title.replace('_[w]_mean_pp', ' Peak Power').replace('_[w/kg]_mean_pp', ' Peak Power/BM')
                    title = title.replace('peak_takeoff_force', 'Peak Takeoff Force')
                    title = title.replace('peak_eccentric_force', 'Peak Eccentric Force')
                    title = title.replace('peak_power', 'Peak Power')
                    
                    ax.set_title(f'{title}\nr = {corr:.3f}, p = {p_val:.3f}', fontsize=12, fontweight='bold')
                    ax.set_xlabel(f'{title} ({"N" if "[n]" in col else "W" if "[w]" in col else "%"})', fontsize=11)
                    ax.set_ylabel('Pitch Speed (mph)', fontsize=11)
                
                ax.grid(True, alpha=0.3)
    
    # 隱藏多餘的子圖
    for j in range(len(available_metrics), len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    
    # 保存圖表
    output_path = 'baseball_pitching/imgs/plyometric_pushup_pitch_speed_correlation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    # print(f"✅ 圖表已保存至: {output_path}")
    plt.close()
    
    return output_path

def generate_summary(results, valid_data):
    """生成統計摘要"""
    # print("\n📋 統計摘要:")
    
    if not results:
        # print("❌ 無法進行分析 - 數據不足")
        return
    
    # print(f"   分析樣本數: {len(valid_data)}")
    # print(f"   球速範圍: {valid_data['pitch_speed_mph'].min():.1f} - {valid_data['pitch_speed_mph'].max():.1f} mph")
    # print(f"   平均球速: {valid_data['pitch_speed_mph'].mean():.1f} ± {valid_data['pitch_speed_mph'].std():.1f} mph")
    
    # print(f"\n📊 相關性分析結果:")
    significant_results = [r for r in results if r['p_value'] < 0.05]
    
    if significant_results:
        pass
        # print(f"   顯著相關指標:")
        # for result in sorted(significant_results, key=lambda x: abs(x['correlation']), reverse=True):
        #     direction = "正相關" if result['correlation'] > 0 else "負相關"
        #     strength = "強" if abs(result['correlation']) > 0.5 else "中等" if abs(result['correlation']) > 0.3 else "弱"
        #     print(f"     {result['metric']}: r = {result['correlation']:.3f} ({strength}{direction})")
    else:
        pass
        # print(f"   未發現顯著相關性 (p < 0.05)")
    
    # 寫入結論到 ult_mechanics.md
    write_conclusion_to_file(results, valid_data)

def write_conclusion_to_file(results, valid_data):
    """將簡短結論寫入 ult_mechanics.md"""
    
    significant_results = [r for r in results if r['p_value'] < 0.05]
    
    if significant_results:
        best_result = max(significant_results, key=lambda x: abs(x['correlation']))
        direction = "正相關" if best_result['correlation'] > 0 else "負相關" 
        
        # 找到 Peak Takeoff Force 的結果（最重要的指標）
        takeoff_result = next((r for r in results if 'peak_takeoff_force' in r['metric'] and 'asymmetry' not in r['metric']), None)
        if takeoff_result:
            conclusion = f"Plyo pushup peak takeoff force與球速{direction}(r={takeoff_result['correlation']:.3f}, p={takeoff_result['p_value']:.3f}, n={takeoff_result['n_samples']})"
        else:
            conclusion = f"Plyometric push-up與球速{direction}(r={best_result['correlation']:.3f}, n={len(valid_data)})"
    else:
        conclusion = f"Plyometric push-up與球速無顯著相關性(n={len(valid_data)})"
    
    # 讀取現有文件
    try:
        with open('baseball_pitching/ult_mechanics.md', 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        content = "# 與球速相關的投球機制\n\n## 已驗證項目\n\n## 未驗證項目\n"
    
    # 添加結論（如果還沒有的話）
    if "Plyo pushup" not in content:
        if "### 體能指標" in content:
            # 在體能指標部分添加
            content = content.replace("### 體能指標", f"### 體能指標\n{conclusion}")
        else:
            # 在已驗證項目末尾添加
            content = content.replace("## 未驗證項目", f"### 體能指標\n{conclusion}\n## 未驗證項目")
    else:
        # 如果已經存在，則更新該行
        import re
        content = re.sub(r"Plyo pushup.*與球速.*", conclusion, content)
        content = re.sub(r"Plyometric push-up與球速[^(]*\([^)]*\)", conclusion, content)
    
    # 寫回文件
    with open('baseball_pitching/ult_mechanics.md', 'w', encoding='utf-8') as f:
        f.write(content)
    
    # print(f"✅ 結論已更新至 ult_mechanics.md: {conclusion}")

def main():
    """主函數"""
    # print("=" * 80)
    # print("Plyometric Push-up 與投球球速關係分析")
    # print("=" * 80)
    
    # 載入數據
    hp_data = load_data()
    
    # 分析數據完整性
    pp_columns = analyze_plyometric_pushup_data(hp_data)
    
    # 進行相關性分析
    results, valid_data = correlation_analysis(hp_data, pp_columns)
    
    if results and len(valid_data) > 0:
        # 創建視覺化
        create_visualizations(valid_data, pp_columns, results)
        
        # 生成統計摘要
        generate_summary(results, valid_data)
    else:
        pass
        # print("\n❌ 數據不足，無法進行完整分析")
        # print("   可能原因:")
        # print("   1. Plyometric push-up 數據缺失")
        # print("   2. 投球球速數據缺失")
        # print("   3. 同時有兩種數據的樣本過少")

if __name__ == "__main__":
    main() 