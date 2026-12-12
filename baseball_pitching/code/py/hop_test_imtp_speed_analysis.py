import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def analyze_hop_imtp_correlation():
    """分析hop test和IMTP與投球速度的關聯性"""
    
    # 讀取高效能數據
    df = pd.read_csv('high_performance/data/hp_obp.csv')
    
    # 選擇相關欄位
    hop_imtp_cols = [
        # Hop Test指標
        'best_active_stiffness_[n/m]_mean_ht',
        'best_jump_height_(flight_time)_[cm]_mean_ht', 
        'best_rsi_(flight/contact_time)_mean_ht',
        'best_rsi_(jump_height/contact_time)_[m/s]_mean_ht',
        
        # IMTP指標 (絕對值)
        'peak_vertical_force_[n]_max_imtp',
        'net_peak_vertical_force_[n]_max_imtp', 
        'force_at_100ms_[n]_max_imtp',
        'force_at_150ms_[n]_max_imtp',
        'force_at_200ms_[n]_max_imtp',
        
        # CMJ和SJ指標（絕對值和相對值）
        'peak_power_[w]_mean_cmj',
        'peak_power_/_bm_[w/kg]_mean_cmj',
        'peak_power_[w]_mean_sj',
        'peak_power_/_bm_[w/kg]_mean_sj',
        
        # 投球速度和其他相關變數
        'pitch_speed_mph',
        'body_weight_[lbs]',
        'playing_level',
        'relative_strength'
    ]
    
    # 篩選有投球數據的記錄
    analysis_df = df[df['pitch_speed_mph'].notna()][hop_imtp_cols].copy()
    
    # 計算IMTP相對強度指標 (力量/體重)
    # 將磅轉換為公斤 (1 lbs = 0.453592 kg)
    analysis_df['body_weight_kg'] = analysis_df['body_weight_[lbs]'] * 0.453592
    
    # 計算相對強度指標
    analysis_df['peak_vertical_force_relative'] = analysis_df['peak_vertical_force_[n]_max_imtp'] / analysis_df['body_weight_kg']
    analysis_df['net_peak_vertical_force_relative'] = analysis_df['net_peak_vertical_force_[n]_max_imtp'] / analysis_df['body_weight_kg']
    analysis_df['force_at_100ms_relative'] = analysis_df['force_at_100ms_[n]_max_imtp'] / analysis_df['body_weight_kg']
    analysis_df['force_at_150ms_relative'] = analysis_df['force_at_150ms_[n]_max_imtp'] / analysis_df['body_weight_kg']
    analysis_df['force_at_200ms_relative'] = analysis_df['force_at_200ms_[n]_max_imtp'] / analysis_df['body_weight_kg']
    
    print(f"總共有 {len(analysis_df)} 筆有投球速度數據的記錄")
    print(f"各測試項目的數據完整性：")
    
    # 檢查各項目數據完整性
    for col in hop_imtp_cols:
        if col != 'pitch_speed_mph':
            valid_count = analysis_df[col].notna().sum()
            print(f"  {col}: {valid_count} 筆數據")
    
    # 檢查計算出的相對強度指標
    relative_cols = ['peak_vertical_force_relative', 'net_peak_vertical_force_relative', 
                    'force_at_100ms_relative', 'force_at_150ms_relative', 'force_at_200ms_relative']
    print(f"\n計算出的相對強度指標：")
    for col in relative_cols:
        valid_count = analysis_df[col].notna().sum()
        print(f"  {col}: {valid_count} 筆數據")
    
    return analysis_df

def correlation_analysis(df):
    """相關性分析"""
    print("\n=== 相關性分析 ===")
    
    # Hop Test指標
    hop_cols = [col for col in df.columns if '_ht' in col]
    # IMTP指標 (絕對值)
    imtp_abs_cols = [col for col in df.columns if '_imtp' in col and 'relative' not in col and col != 'body_weight_kg']
    # IMTP相對強度指標
    imtp_rel_cols = [col for col in df.columns if 'relative' in col]
    # CMJ/SJ絕對功率指標
    power_abs_cols = [col for col in df.columns if 'peak_power_[w]_mean' in col and '_bm_' not in col]
    # CMJ/SJ體重調整功率指標
    power_rel_cols = [col for col in df.columns if '_bm_' in col]
    
    correlations = {}
    
    print("\n1. Hop Test與投球速度的相關性：")
    for col in hop_cols:
        if df[col].notna().sum() > 10:  # 至少要有10筆數據
            corr, p_val = stats.pearsonr(df[col].dropna(), 
                                       df.loc[df[col].notna(), 'pitch_speed_mph'])
            correlations[col] = {'corr': corr, 'p_val': p_val, 'n': df[col].notna().sum()}
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {col}: r = {corr:.3f}, p = {p_val:.3f}{significance}, n = {df[col].notna().sum()}")
    
    print("\n2. IMTP絕對值與投球速度的相關性：")
    for col in imtp_abs_cols:
        if df[col].notna().sum() > 10:
            corr, p_val = stats.pearsonr(df[col].dropna(), 
                                       df.loc[df[col].notna(), 'pitch_speed_mph'])
            correlations[col] = {'corr': corr, 'p_val': p_val, 'n': df[col].notna().sum()}
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {col}: r = {corr:.3f}, p = {p_val:.3f}{significance}, n = {df[col].notna().sum()}")
    
    print("\n3. IMTP相對強度(體重調整)與投球速度的相關性：")
    for col in imtp_rel_cols:
        if df[col].notna().sum() > 10:
            corr, p_val = stats.pearsonr(df[col].dropna(), 
                                       df.loc[df[col].notna(), 'pitch_speed_mph'])
            correlations[col] = {'corr': corr, 'p_val': p_val, 'n': df[col].notna().sum()}
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {col}: r = {corr:.3f}, p = {p_val:.3f}{significance}, n = {df[col].notna().sum()}")
    
    print("\n4. CMJ/SJ絕對功率與投球速度的相關性：")
    for col in power_abs_cols:
        if df[col].notna().sum() > 10:
            corr, p_val = stats.pearsonr(df[col].dropna(), 
                                       df.loc[df[col].notna(), 'pitch_speed_mph'])
            correlations[col] = {'corr': corr, 'p_val': p_val, 'n': df[col].notna().sum()}
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {col}: r = {corr:.3f}, p = {p_val:.3f}{significance}, n = {df[col].notna().sum()}")

    print("\n5. CMJ/SJ體重調整功率與投球速度的相關性：")
    for col in power_rel_cols:
        if df[col].notna().sum() > 10:
            corr, p_val = stats.pearsonr(df[col].dropna(), 
                                       df.loc[df[col].notna(), 'pitch_speed_mph'])
            correlations[col] = {'corr': corr, 'p_val': p_val, 'n': df[col].notna().sum()}
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {col}: r = {corr:.3f}, p = {p_val:.3f}{significance}, n = {df[col].notna().sum()}")
    
    # 比較絕對值vs相對值的效果
    print("\n6. 絕對值 vs 相對值比較：")
    print("  IMTP力量測試：")
    imtp_comparison_pairs = [
        ('peak_vertical_force_[n]_max_imtp', 'peak_vertical_force_relative'),
        ('net_peak_vertical_force_[n]_max_imtp', 'net_peak_vertical_force_relative'),
        ('force_at_100ms_[n]_max_imtp', 'force_at_100ms_relative'),
        ('force_at_150ms_[n]_max_imtp', 'force_at_150ms_relative'),
        ('force_at_200ms_[n]_max_imtp', 'force_at_200ms_relative')
    ]
    
    for abs_col, rel_col in imtp_comparison_pairs:
        if abs_col in correlations and rel_col in correlations:
            abs_corr = correlations[abs_col]['corr']
            rel_corr = correlations[rel_col]['corr']
            diff = rel_corr - abs_corr
            print(f"    {abs_col.split('_')[0]}_{abs_col.split('_')[1]}: 絕對值 r={abs_corr:.3f} vs 相對值 r={rel_corr:.3f} (差異: {diff:+.3f})")
    
    print("  CMJ/SJ功率測試：")
    power_comparison_pairs = [
        ('peak_power_[w]_mean_cmj', 'peak_power_/_bm_[w/kg]_mean_cmj'),
        ('peak_power_[w]_mean_sj', 'peak_power_/_bm_[w/kg]_mean_sj')
    ]
    
    for abs_col, rel_col in power_comparison_pairs:
        if abs_col in correlations and rel_col in correlations:
            abs_corr = correlations[abs_col]['corr']
            rel_corr = correlations[rel_col]['corr']
            diff = rel_corr - abs_corr
            test_name = "CMJ" if "cmj" in abs_col else "SJ"
            print(f"    {test_name}: 絕對值 r={abs_corr:.3f} vs 相對值 r={rel_corr:.3f} (差異: {diff:+.3f})")
    
    return correlations

def create_correlation_plot(df, correlations):
    """建立相關性視覺化圖表"""
    print("\n=== 建立相關性圖表 ===")
    
    # 篩選顯著相關的指標
    significant_correlations = {k: v for k, v in correlations.items() 
                              if v['p_val'] < 0.05 and v['n'] > 10}
    
    if not significant_correlations:
        print("沒有發現顯著的相關性")
        return
    
    # 建立散點圖
    n_plots = len(significant_correlations)
    if n_plots == 0:
        return
        
    cols = min(3, n_plots)
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    if n_plots == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    for i, (metric, stats_data) in enumerate(significant_correlations.items()):
        ax = axes[i]
        
        # 取得有效數據
        valid_data = df[[metric, 'pitch_speed_mph']].dropna()
        
        # 散點圖
        ax.scatter(valid_data[metric], valid_data['pitch_speed_mph'], alpha=0.6)
        
        # 趨勢線
        z = np.polyfit(valid_data[metric], valid_data['pitch_speed_mph'], 1)
        p = np.poly1d(z)
        ax.plot(valid_data[metric], p(valid_data[metric]), "r--", alpha=0.8)
        
        # 設定標題和標籤
        title = metric.replace('_[n/m]_mean_ht', '').replace('_[cm]_mean_ht', '').replace('_[m/s]_mean_ht', '').replace('_[n]_max_imtp', '')
        title = title.replace('best_', '').replace('_', ' ').title()
        
        ax.set_title(f'{title}\nr = {stats_data["corr"]:.3f}, p = {stats_data["p_val"]:.3f}, n = {stats_data["n"]}')
        ax.set_xlabel(metric.split('_')[0] + ' (' + metric.split('[')[1].split(']')[0] + ')' if '[' in metric else metric)
        ax.set_ylabel('Pitch Speed (mph)')
        ax.grid(True, alpha=0.3)
    
    # 隱藏多餘的subplot
    for i in range(len(significant_correlations), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('../../imgs/hop_imtp_pitch_speed_correlation.png', dpi=300, bbox_inches='tight')
    plt.show()

def predictive_analysis(df):
    """預測性分析"""
    print("\n=== 預測性分析 ===")
    
    # 準備數據
    feature_cols = []
    
    # 選擇有足夠數據的特徵
    hop_cols = [col for col in df.columns if '_ht' in col]
    imtp_cols = [col for col in df.columns if '_imtp' in col]
    
    for col in hop_cols + imtp_cols:
        if df[col].notna().sum() > 50:  # 至少50筆數據
            feature_cols.append(col)
    
    if not feature_cols:
        print("沒有足夠的特徵數據進行預測分析")
        return
    
    # 建立完整數據集
    complete_data = df[feature_cols + ['pitch_speed_mph']].dropna()
    
    if len(complete_data) < 30:
        print(f"完整數據只有 {len(complete_data)} 筆，不足以進行可靠的預測分析")
        return
    
    print(f"使用 {len(complete_data)} 筆完整數據進行預測分析")
    print(f"特徵變數：{feature_cols}")
    
    # 準備特徵和目標變數
    X = complete_data[feature_cols]
    y = complete_data['pitch_speed_mph']
    
    # 標準化特徵
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 分割訓練和測試數據
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    
    # 訓練線性回歸模型
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 預測
    y_pred = model.predict(X_test)
    
    # 評估模型
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"\n模型表現：")
    print(f"  R² Score: {r2:.3f}")
    print(f"  RMSE: {rmse:.3f} mph")
    
    # 特徵重要性
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    
    print(f"\n特徵重要性 (標準化係數)：")
    for _, row in feature_importance.iterrows():
        print(f"  {row['feature']}: {row['coefficient']:.3f}")
    
    return model, scaler, feature_importance

def main():
    """主要分析函數"""
    print("=== Hop Test 和 IMTP 與投球速度關聯性分析 ===")
    
    # 載入和準備數據
    df = analyze_hop_imtp_correlation()
    
    # 相關性分析
    correlations = correlation_analysis(df)
    
    # 建立視覺化圖表
    create_correlation_plot(df, correlations)
    
    # 預測性分析
    model_results = predictive_analysis(df)
    
    # 總結報告
    print("\n=== 總結報告 ===")
    significant_hop = [k for k, v in correlations.items() if '_ht' in k and v['p_val'] < 0.05]
    significant_imtp = [k for k, v in correlations.items() if '_imtp' in k and v['p_val'] < 0.05]
    significant_power_abs = [k for k, v in correlations.items() if 'peak_power_[w]_mean' in k and '_bm_' not in k and v['p_val'] < 0.05]
    significant_power_rel = [k for k, v in correlations.items() if '_bm_' in k and v['p_val'] < 0.05]
    significant_relative = [k for k, v in correlations.items() if 'relative' in k and v['p_val'] < 0.05]
    
    if significant_hop:
        print(f"\nHop Test 中有顯著相關的指標 ({len(significant_hop)} 個)：")
        for metric in significant_hop:
            stats_data = correlations[metric]
            print(f"  {metric}: r = {stats_data['corr']:.3f}")
    else:
        print("\nHop Test 指標與投球速度無顯著相關")
    
    if significant_imtp:
        print(f"\nIMTP 中有顯著相關的指標 ({len(significant_imtp)} 個)：")
        for metric in significant_imtp:
            stats_data = correlations[metric]
            print(f"  {metric}: r = {stats_data['corr']:.3f}")
    else:
        print("\nIMTP 指標與投球速度無顯著相關")
    
    if significant_power_abs:
        print(f"\nCMJ/SJ絕對功率 中有顯著相關的指標 ({len(significant_power_abs)} 個)：")
        for metric in significant_power_abs:
            stats_data = correlations[metric]
            print(f"  {metric}: r = {stats_data['corr']:.3f}")
    else:
        print("\nCMJ/SJ絕對功率指標與投球速度無顯著相關")
        
    if significant_power_rel:
        print(f"\nCMJ/SJ體重調整功率 中有顯著相關的指標 ({len(significant_power_rel)} 個)：")
        for metric in significant_power_rel:
            stats_data = correlations[metric]
            print(f"  {metric}: r = {stats_data['corr']:.3f}")
    else:
        print("\nCMJ/SJ體重調整功率指標與投球速度無顯著相關")
    
    if significant_relative:
        print(f"\n相對強度指標 中有顯著相關的指標 ({len(significant_relative)} 個)：")
        for metric in significant_relative:
            stats_data = correlations[metric]
            print(f"  {metric}: r = {stats_data['corr']:.3f}")
    else:
        print("\n相對強度指標與投球速度無顯著相關")

def analyze_cmj_power_by_level(df):
    """分析不同比賽層級下CMJ絕對功率與投球速度的R平方值"""
    print("\n=== CMJ絕對功率分層級R平方分析 ===")
    
    # CMJ絕對功率欄位
    cmj_power_col = 'peak_power_[w]_mean_cmj'
    
    # 檢查數據完整性
    valid_data = df[[cmj_power_col, 'pitch_speed_mph', 'playing_level']].dropna()
    
    if len(valid_data) == 0:
        print("沒有足夠的CMJ功率和投球速度數據")
        return
    
    print(f"總共有 {len(valid_data)} 筆完整數據")
    
    # 檢查各層級的樣本數
    level_counts = valid_data['playing_level'].value_counts()
    print(f"\n各層級樣本數：")
    for level, count in level_counts.items():
        print(f"  {level}: {count} 筆")
    
    # 計算各層級的R平方值
    results = {}
    
    # 1. 綜合分析 (所有層級)
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    
    X_all = valid_data[[cmj_power_col]]
    y_all = valid_data['pitch_speed_mph']
    
    model_all = LinearRegression()
    model_all.fit(X_all, y_all)
    y_pred_all = model_all.predict(X_all)
    r2_all = r2_score(y_all, y_pred_all)
    corr_all = valid_data[cmj_power_col].corr(valid_data['pitch_speed_mph'])
    
    results['綜合'] = {
        'r2': r2_all,
        'corr': corr_all,
        'n': len(valid_data),
        'slope': model_all.coef_[0],
        'intercept': model_all.intercept_
    }
    
    # 2. 各層級分析
    levels = ['High School', 'College', 'Pro']
    level_names = {'High School': '高中', 'College': '大學', 'Pro': '職業'}
    
    for level in levels:
        level_data = valid_data[valid_data['playing_level'] == level]
        
        if len(level_data) < 5:  # 至少需要5筆數據
            print(f"\n{level_names.get(level, level)}: 數據不足 (只有 {len(level_data)} 筆)")
            continue
        
        X_level = level_data[[cmj_power_col]]
        y_level = level_data['pitch_speed_mph']
        
        model_level = LinearRegression()
        model_level.fit(X_level, y_level)
        y_pred_level = model_level.predict(X_level)
        r2_level = r2_score(y_level, y_pred_level)
        corr_level = level_data[cmj_power_col].corr(level_data['pitch_speed_mph'])
        
        results[level_names.get(level, level)] = {
            'r2': r2_level,
            'corr': corr_level,
            'n': len(level_data),
            'slope': model_level.coef_[0],
            'intercept': model_level.intercept_
        }
    
    # 顯示結果
    print(f"\n=== CMJ絕對功率 vs 投球速度 R平方分析結果 ===")
    print(f"{'層級':<8} {'樣本數':<8} {'R²':<8} {'相關係數':<10} {'斜率':<12} {'截距':<8}")
    print("-" * 60)
    
    for level, stats in results.items():
        print(f"{level:<8} {stats['n']:<8} {stats['r2']:.3f}    {stats['corr']:.3f}      {stats['slope']:.4f}     {stats['intercept']:.1f}")
    
    # 建立視覺化圖表
    create_cmj_power_level_plots(valid_data, results)
    
    return results

def create_cmj_power_level_plots(df, results):
    """建立CMJ功率分層級的散點圖和時序圖"""
    print("\n=== 建立CMJ功率分層級圖表 ===")
    
    cmj_power_col = 'peak_power_[w]_mean_cmj'
    
    # 設定顏色
    colors = {'High School': '#FF6B6B', 'College': '#4ECDC4', 'Pro': '#45B7D1', 'All': '#96CEB4'}
    level_names = {'High School': '高中', 'College': '大學', 'Pro': '職業'}
    
    # 1. 建立散點圖
    plt.figure(figsize=(15, 10))
    
    # 2x2 子圖布局
    plt.subplot(2, 2, 1)
    # 綜合散點圖
    plt.scatter(df[cmj_power_col], df['pitch_speed_mph'], alpha=0.6, color=colors['All'], s=50)
    z = np.polyfit(df[cmj_power_col], df['pitch_speed_mph'], 1)
    p = np.poly1d(z)
    plt.plot(df[cmj_power_col], p(df[cmj_power_col]), "r--", alpha=0.8, linewidth=2)
    plt.title(f'綜合 (All Levels)\nR² = {results["綜合"]["r2"]:.3f}, r = {results["綜合"]["corr"]:.3f}, n = {results["綜合"]["n"]}')
    plt.xlabel('CMJ Peak Power (W)')
    plt.ylabel('Pitch Speed (mph)')
    plt.grid(True, alpha=0.3)
    
    # 各層級散點圖
    subplot_idx = 2
    for level in ['High School', 'College', 'Pro']:
        level_data = df[df['playing_level'] == level]
        level_name = level_names[level]
        
        if len(level_data) < 5:
            continue
            
        plt.subplot(2, 2, subplot_idx)
        plt.scatter(level_data[cmj_power_col], level_data['pitch_speed_mph'], 
                   alpha=0.6, color=colors[level], s=50)
        
        # 趨勢線
        z = np.polyfit(level_data[cmj_power_col], level_data['pitch_speed_mph'], 1)
        p = np.poly1d(z)
        plt.plot(level_data[cmj_power_col], p(level_data[cmj_power_col]), 
                "r--", alpha=0.8, linewidth=2)
        
        if level_name in results:
            plt.title(f'{level_name}\nR² = {results[level_name]["r2"]:.3f}, r = {results[level_name]["corr"]:.3f}, n = {results[level_name]["n"]}')
        else:
            plt.title(f'{level_name}\n數據不足')
        plt.xlabel('CMJ Peak Power (W)')
        plt.ylabel('Pitch Speed (mph)')
        plt.grid(True, alpha=0.3)
        
        subplot_idx += 1
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/cmj_power_by_level_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. 建立層級比較圖
    plt.figure(figsize=(12, 8))
    
    for level in ['High School', 'College', 'Pro']:
        level_data = df[df['playing_level'] == level]
        level_name = level_names[level]
        
        if len(level_data) >= 5:
            plt.scatter(level_data[cmj_power_col], level_data['pitch_speed_mph'], 
                       alpha=0.6, color=colors[level], s=60, label=f'{level_name} (n={len(level_data)})')
            
            # 趨勢線
            z = np.polyfit(level_data[cmj_power_col], level_data['pitch_speed_mph'], 1)
            p = np.poly1d(z)
            plt.plot(level_data[cmj_power_col], p(level_data[cmj_power_col]), 
                    color=colors[level], linestyle='--', alpha=0.8, linewidth=2)
    
    plt.title('CMJ Peak Power vs Pitch Speed by Competition Level', fontsize=14, fontweight='bold')
    plt.xlabel('CMJ Peak Power (W)', fontsize=12)
    plt.ylabel('Pitch Speed (mph)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/cmj_power_level_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # 原有的main函數內容
    main()
    
    # 新增CMJ功率分層級分析
    print("\n" + "="*60)
    df = analyze_hop_imtp_correlation()
    cmj_results = analyze_cmj_power_by_level(df)
    
    # 寫入總結到檔案
    summary_text = f"""
CMJ絕對功率與投球速度關聯性分析 (分層級):
"""
    
    if cmj_results:
        for level, stats in cmj_results.items():
            summary_text += f"- {level}: R² = {stats['r2']:.3f}, r = {stats['corr']:.3f} (n={stats['n']})\n"
    
    # 讀取現有內容並附加
    try:
        with open('baseball_pitching/ult_mechanics.md', 'r', encoding='utf-8') as f:
            existing_content = f.read()
        
        if "CMJ絕對功率與投球速度關聯性分析" not in existing_content:
            with open('baseball_pitching/ult_mechanics.md', 'a', encoding='utf-8') as f:
                f.write(summary_text)
    except FileNotFoundError:
        with open('baseball_pitching/ult_mechanics.md', 'w', encoding='utf-8') as f:
            f.write(summary_text) 