#!/usr/bin/env python3
"""
手套手拉動角度(Glove Arm Abduction)與球速關聯分析

分析內容：
1. 手套手肩關節外展角度分析（落地時、最大值）
2. 手套手肩關節外展角速度分析（最大值）
3. 與球速的相關性分析
4. 散布圖和時序圖視覺化

生物力學意義：
- 手套手(非投球手)拉動可能影響軀幹旋轉時序
- 手套手延伸可能延遲軀幹旋轉，增加肩髖分離
- 手套手動作是否能影響整體動力鏈效率
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import zipfile
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 設置中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入數據"""
    print("📊 載入投球數據...")
    
    # 載入metadata
    metadata_path = Path("data/metadata.csv")
    metadata = pd.read_csv(metadata_path)
    
    # 載入關節角度數據
    angles_zip_path = Path("data/full_sig/joint_angles.zip")
    with zipfile.ZipFile(angles_zip_path, 'r') as zip_ref:
        with zip_ref.open('joint_angles.csv') as f:
            joint_angles = pd.read_csv(f)
    
    # 載入關節角速度數據  
    velos_zip_path = Path("data/full_sig/joint_velos.zip")
    with zipfile.ZipFile(velos_zip_path, 'r') as zip_ref:
        with zip_ref.open('joint_velos.csv') as f:
            joint_velos = pd.read_csv(f)
    
    # 合併元數據
    joint_angles = pd.merge(joint_angles, metadata[['session_pitch', 'pitch_speed_mph']], 
                           on='session_pitch', how='inner')
    joint_velos = pd.merge(joint_velos, metadata[['session_pitch', 'pitch_speed_mph']], 
                          on='session_pitch', how='inner')
    
    print(f"✅ 載入完成：")
    print(f"   角度數據：{len(joint_angles):,} 筆記錄")
    print(f"   角速度數據：{len(joint_velos):,} 筆記錄")
    print(f"   投球數量：{joint_angles['session_pitch'].nunique()} 球")
    
    return metadata, joint_angles, joint_velos

def calculate_glove_arm_metrics(angles_data, velos_data):
    """計算手套手外展角度和角速度指標"""
    print("🔍 計算手套手外展指標...")
    
    results = []
    
    # 按投球分組處理
    for session_pitch, group in angles_data.groupby('session_pitch'):
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        
        # 獲取對應的角速度數據
        velo_group = velos_data[velos_data['session_pitch'] == session_pitch]
        if len(velo_group) == 0:
            continue
        
        # 取得關鍵時間點
        fp_time = group['fp_100_time'].iloc[0]  # 落地時間
        br_time = group['BR_time'].iloc[0]      # 球釋放時間
        
        if pd.isna(fp_time):
            continue
        
        # 使用數據中明確定義的手套手肩膀外展角度
        # glove_shoulder_angle_y: 手套手肩膀外展/內收角度 (正值=外展)
        glove_shoulder_abduction = group['glove_shoulder_angle_y'].dropna()
        glove_shoulder_velo = velo_group['glove_shoulder_velo_y'].dropna()
        
        if len(glove_shoulder_abduction) < 10 or len(glove_shoulder_velo) < 10:
            continue
        
        # 計算最大外展角度（只考慮正值，負值是內收）
        positive_abduction = glove_shoulder_abduction[glove_shoulder_abduction > 0]
        if len(positive_abduction) > 0:
            max_abduction = np.max(positive_abduction)
        else:
            max_abduction = 0  # 如果沒有外展，設為0
        
        # 計算最大外展角速度（絕對值）
        max_abduction_velo = np.max(np.abs(glove_shoulder_velo))
        
        # 落地時刻的外展角度
        time_diff = np.abs(group['time'] - fp_time)
        fp_idx = np.argmin(time_diff)
        fp_abduction_raw = group['glove_shoulder_angle_y'].iloc[fp_idx]
        fp_abduction = max(0, fp_abduction_raw)  # 只考慮外展，內收設為0
        
        # 球釋放時刻的外展角度
        if not pd.isna(br_time):
            time_diff_br = np.abs(group['time'] - br_time)
            br_idx = np.argmin(time_diff_br)
            br_abduction_raw = group['glove_shoulder_angle_y'].iloc[br_idx]
            br_abduction = max(0, br_abduction_raw)  # 只考慮外展，內收設為0
        else:
            br_abduction = np.nan
        
        results.append({
            'session_pitch': session_pitch,
            'pitch_speed_mph': pitch_speed,
            'max_glove_abduction': max_abduction,
            'max_glove_abduction_velo': max_abduction_velo,
            'fp_glove_abduction': fp_abduction,
            'br_glove_abduction': br_abduction
        })
    
    results_df = pd.DataFrame(results)
    print(f"✅ 計算完成，包含 {len(results_df)} 個投球的手套手指標")
    
    return results_df

def perform_correlation_analysis(metrics_df):
    """執行相關性分析"""
    print("📈 執行相關性分析...")
    
    # 移除異常值
    clean_df = metrics_df.copy()
    
    # 使用IQR方法移除極端異常值
    for col in ['max_glove_abduction', 'max_glove_abduction_velo', 'fp_glove_abduction']:
        if col in clean_df.columns:
            Q1 = clean_df[col].quantile(0.25)
            Q3 = clean_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            clean_df = clean_df[(clean_df[col] >= lower_bound) & (clean_df[col] <= upper_bound)]
    
    print(f"   移除異常值後剩餘: {len(clean_df)} 個投球")
    
    # 相關性分析
    correlations = {}
    
    # 最大外展角度與球速
    if 'max_glove_abduction' in clean_df.columns:
        valid_data = clean_df[['max_glove_abduction', 'pitch_speed_mph']].dropna()
        if len(valid_data) > 10:
            corr_max_angle, p_max_angle = stats.pearsonr(valid_data['max_glove_abduction'], 
                                                         valid_data['pitch_speed_mph'])
            correlations['max_abduction_angle'] = (corr_max_angle, p_max_angle)
    
    # 最大外展角速度與球速
    if 'max_glove_abduction_velo' in clean_df.columns:
        valid_data = clean_df[['max_glove_abduction_velo', 'pitch_speed_mph']].dropna()
        if len(valid_data) > 10:
            corr_max_velo, p_max_velo = stats.pearsonr(valid_data['max_glove_abduction_velo'], 
                                                       valid_data['pitch_speed_mph'])
            correlations['max_abduction_velocity'] = (corr_max_velo, p_max_velo)
    
    # 落地時外展角度與球速
    if 'fp_glove_abduction' in clean_df.columns:
        valid_data = clean_df[['fp_glove_abduction', 'pitch_speed_mph']].dropna()
        if len(valid_data) > 10:
            corr_fp, p_fp = stats.pearsonr(valid_data['fp_glove_abduction'], 
                                          valid_data['pitch_speed_mph'])
            correlations['fp_abduction_angle'] = (corr_fp, p_fp)
    
    # 高低速組比較 (90 mph為界)
    fast_group = clean_df[clean_df['pitch_speed_mph'] >= 90]
    slow_group = clean_df[clean_df['pitch_speed_mph'] < 90]
    
    group_comparisons = {}
    
    if len(fast_group) > 10 and len(slow_group) > 10:
        for metric in ['max_glove_abduction', 'max_glove_abduction_velo', 'fp_glove_abduction']:
            if metric in clean_df.columns:
                fast_values = fast_group[metric].dropna()
                slow_values = slow_group[metric].dropna()
                
                if len(fast_values) > 0 and len(slow_values) > 0:
                    t_stat, p_value = stats.ttest_ind(fast_values, slow_values)
                    group_comparisons[metric] = {
                        'fast_mean': fast_values.mean(),
                        'fast_std': fast_values.std(),
                        'slow_mean': slow_values.mean(),
                        'slow_std': slow_values.std(),
                        't_stat': t_stat,
                        'p_value': p_value,
                        'fast_n': len(fast_values),
                        'slow_n': len(slow_values)
                    }
    
    return clean_df, correlations, group_comparisons

def create_scatter_plots(data, correlations, save_path="baseball_pitching/imgs/"):
    """創建散布圖"""
    print("📊 創建散布圖...")
    
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Glove Arm Abduction vs Pitch Speed Analysis', fontsize=16, fontweight='bold')
    
    # 最大外展角度 vs 球速
    if 'max_abduction_angle' in correlations:
        ax = axes[0, 0]
        valid_data = data[['max_glove_abduction', 'pitch_speed_mph']].dropna()
        
        if len(valid_data) > 0:
            x = valid_data['max_glove_abduction']
            y = valid_data['pitch_speed_mph']
            
            ax.scatter(x, y, alpha=0.6, s=30)
            
            # 添加趨勢線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_trend = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_trend, p(x_trend), "r--", alpha=0.8)
            
            corr, p_val = correlations['max_abduction_angle']
            ax.set_xlabel('Maximum Glove Abduction Angle (degrees)')
            ax.set_ylabel('Pitch Speed (mph)')
            ax.set_title(f'Max Abduction Angle\nr = {corr:.3f}, p = {p_val:.3f}')
            ax.grid(True, alpha=0.3)
    
    # 最大外展角速度 vs 球速
    if 'max_abduction_velocity' in correlations:
        ax = axes[0, 1]
        valid_data = data[['max_glove_abduction_velo', 'pitch_speed_mph']].dropna()
        
        if len(valid_data) > 0:
            x = valid_data['max_glove_abduction_velo']
            y = valid_data['pitch_speed_mph']
            
            ax.scatter(x, y, alpha=0.6, s=30, color='orange')
            
            # 添加趨勢線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_trend = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_trend, p(x_trend), "r--", alpha=0.8)
            
            corr, p_val = correlations['max_abduction_velocity']
            ax.set_xlabel('Maximum Glove Abduction Velocity (deg/s)')
            ax.set_ylabel('Pitch Speed (mph)')
            ax.set_title(f'Max Abduction Velocity\nr = {corr:.3f}, p = {p_val:.3f}')
            ax.grid(True, alpha=0.3)
    
    # 落地時外展角度 vs 球速
    if 'fp_abduction_angle' in correlations:
        ax = axes[1, 0]
        valid_data = data[['fp_glove_abduction', 'pitch_speed_mph']].dropna()
        
        if len(valid_data) > 0:
            x = valid_data['fp_glove_abduction']
            y = valid_data['pitch_speed_mph']
            
            ax.scatter(x, y, alpha=0.6, s=30, color='green')
            
            # 添加趨勢線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_trend = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_trend, p(x_trend), "r--", alpha=0.8)
            
            corr, p_val = correlations['fp_abduction_angle']
            ax.set_xlabel('Foot Plant Glove Abduction Angle (degrees)')
            ax.set_ylabel('Pitch Speed (mph)')
            ax.set_title(f'Foot Plant Abduction Angle\nr = {corr:.3f}, p = {p_val:.3f}')
            ax.grid(True, alpha=0.3)
    
    # 球釋放時外展角度 vs 球速
    ax = axes[1, 1]
    if 'br_glove_abduction' in data.columns:
        valid_data = data[['br_glove_abduction', 'pitch_speed_mph']].dropna()
        
        if len(valid_data) > 0:
            x = valid_data['br_glove_abduction']
            y = valid_data['pitch_speed_mph']
            
            ax.scatter(x, y, alpha=0.6, s=30, color='purple')
            
            # 添加趨勢線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_trend = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_trend, p(x_trend), "r--", alpha=0.8)
            
            # 計算相關係數
            corr, p_val = stats.pearsonr(x, y)
            ax.set_xlabel('Ball Release Glove Abduction Angle (degrees)')
            ax.set_ylabel('Pitch Speed (mph)')
            ax.set_title(f'Ball Release Abduction Angle\nr = {corr:.3f}, p = {p_val:.3f}')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Ball Release Abduction Angle')
    else:
        ax.text(0.5, 0.5, 'Data not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Ball Release Abduction Angle')
    
    plt.tight_layout()
    plt.savefig(save_path / 'glove_arm_abduction_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_time_series_plots(angles_data, velos_data, save_path="baseball_pitching/imgs/"):
    """創建時序圖"""
    print("📈 創建時序圖...")
    
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # 選擇幾個代表性投球創建時序圖
    high_speed_pitches = angles_data[angles_data['pitch_speed_mph'] >= 90]['session_pitch'].unique()[:3]
    low_speed_pitches = angles_data[angles_data['pitch_speed_mph'] < 85]['session_pitch'].unique()[:3]
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 角度時序圖
    ax = axes[0]
    for i, session_pitch in enumerate(high_speed_pitches):
        pitch_data = angles_data[angles_data['session_pitch'] == session_pitch]
        speed = pitch_data['pitch_speed_mph'].iloc[0]
        
        # 正規化時間（以落地時間為0）
        fp_time = pitch_data['fp_100_time'].iloc[0]
        if not pd.isna(fp_time):
            normalized_time = pitch_data['time'] - fp_time
            ax.plot(normalized_time, pitch_data['glove_shoulder_angle_y'], 
                   label=f'High Speed {i+1} ({speed:.1f} mph)', linewidth=2)
    
    for i, session_pitch in enumerate(low_speed_pitches):
        pitch_data = angles_data[angles_data['session_pitch'] == session_pitch]
        speed = pitch_data['pitch_speed_mph'].iloc[0]
        
        # 正規化時間（以落地時間為0）
        fp_time = pitch_data['fp_100_time'].iloc[0]
        if not pd.isna(fp_time):
            normalized_time = pitch_data['time'] - fp_time
            ax.plot(normalized_time, pitch_data['glove_shoulder_angle_y'], 
                   label=f'Low Speed {i+1} ({speed:.1f} mph)', linewidth=2, linestyle='--')
    
    ax.axvline(x=0, color='red', linestyle='-', alpha=0.7, label='Foot Plant')
    ax.set_xlabel('Time Relative to Foot Plant (s)')
    ax.set_ylabel('Glove Shoulder Abduction Angle (degrees)')
    ax.set_title('Glove Arm Abduction Angle Timeline')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # 角速度時序圖
    ax = axes[1]
    for i, session_pitch in enumerate(high_speed_pitches):
        pitch_velo_data = velos_data[velos_data['session_pitch'] == session_pitch]
        pitch_angle_data = angles_data[angles_data['session_pitch'] == session_pitch]
        speed = pitch_angle_data['pitch_speed_mph'].iloc[0]
        
        # 正規化時間（以落地時間為0）
        fp_time = pitch_angle_data['fp_100_time'].iloc[0]
        if not pd.isna(fp_time) and len(pitch_velo_data) > 0:
            # 需要對應時間點
            merged_time = pitch_velo_data['time'].iloc[:len(pitch_angle_data)]
            normalized_time = merged_time - fp_time
            velo_data = pitch_velo_data['glove_shoulder_velo_y'].iloc[:len(pitch_angle_data)]
            ax.plot(normalized_time, velo_data, 
                   label=f'High Speed {i+1} ({speed:.1f} mph)', linewidth=2)
    
    for i, session_pitch in enumerate(low_speed_pitches):
        pitch_velo_data = velos_data[velos_data['session_pitch'] == session_pitch]
        pitch_angle_data = angles_data[angles_data['session_pitch'] == session_pitch]
        speed = pitch_angle_data['pitch_speed_mph'].iloc[0]
        
        # 正規化時間（以落地時間為0）
        fp_time = pitch_angle_data['fp_100_time'].iloc[0]
        if not pd.isna(fp_time) and len(pitch_velo_data) > 0:
            # 需要對應時間點
            merged_time = pitch_velo_data['time'].iloc[:len(pitch_angle_data)]
            normalized_time = merged_time - fp_time
            velo_data = pitch_velo_data['glove_shoulder_velo_y'].iloc[:len(pitch_angle_data)]
            ax.plot(normalized_time, velo_data, 
                   label=f'Low Speed {i+1} ({speed:.1f} mph)', linewidth=2, linestyle='--')
    
    ax.axvline(x=0, color='red', linestyle='-', alpha=0.7, label='Foot Plant')
    ax.set_xlabel('Time Relative to Foot Plant (s)')
    ax.set_ylabel('Glove Shoulder Abduction Velocity (deg/s)')
    ax.set_title('Glove Arm Abduction Velocity Timeline')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path / 'glove_arm_abduction_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def print_summary(correlations, group_comparisons):
    """打印分析結果摘要"""
    print("\n" + "="*60)
    print("📋 手套手拉動角度與球速關聯分析結果摘要")
    print("="*60)
    
    # 相關性結果
    if correlations:
        print("\n📈 相關性分析結果:")
        for metric, (corr, p_val) in correlations.items():
            significance = ""
            if p_val < 0.001:
                significance = "***"
            elif p_val < 0.01:
                significance = "**"
            elif p_val < 0.05:
                significance = "*"
            
            metric_name = metric.replace('_', ' ').title()
            print(f"   {metric_name}: r = {corr:.3f}, p = {p_val:.3f} {significance}")
    
    # 組間比較結果
    if group_comparisons:
        print(f"\n⚡ 高低速組比較 (90 mph為界):")
        for metric, stats_dict in group_comparisons.items():
            metric_name = metric.replace('_', ' ').title()
            print(f"\n   {metric_name}:")
            print(f"     高速組 (≥90 mph): {stats_dict['fast_mean']:.1f} ± {stats_dict['fast_std']:.1f} (n={stats_dict['fast_n']})")
            print(f"     低速組 (<90 mph): {stats_dict['slow_mean']:.1f} ± {stats_dict['slow_std']:.1f} (n={stats_dict['slow_n']})")
            print(f"     差異: {stats_dict['fast_mean'] - stats_dict['slow_mean']:.1f}")
            print(f"     p-value: {stats_dict['p_value']:.3f}")

def update_mechanics_summary(correlations, group_comparisons):
    """更新機制摘要文件"""
    print("📝 更新機制摘要...")
    
    summary_text = "\n## 手套手拉動角度(Glove Arm Abduction)分析\n"
    
    # 添加相關性結果
    if 'max_abduction_angle' in correlations:
        corr, p_val = correlations['max_abduction_angle']
        summary_text += f"手套手最大外展角度與球速相關(r={corr:.3f}, p={p_val:.3f})\n"
    
    if 'max_abduction_velocity' in correlations:
        corr, p_val = correlations['max_abduction_velocity']
        summary_text += f"手套手最大外展角速度與球速相關(r={corr:.3f}, p={p_val:.3f})\n"
    
    if 'fp_abduction_angle' in correlations:
        corr, p_val = correlations['fp_abduction_angle']
        summary_text += f"落地時手套手外展角度與球速相關(r={corr:.3f}, p={p_val:.3f})\n"
    
    # 添加組間比較結果
    if 'max_glove_abduction' in group_comparisons:
        stats = group_comparisons['max_glove_abduction']
        summary_text += f"高速組手套手最大外展角度: {stats['fast_mean']:.1f}° vs 低速組: {stats['slow_mean']:.1f}° (p={stats['p_value']:.3f})\n"
    
    # 追加到文件
    with open("baseball_pitching/ult_mechanics.md", "a", encoding="utf-8") as f:
        f.write(summary_text)
    
    print("✅ 機制摘要已更新")

def main():
    """主分析函數"""
    print("🔥 開始手套手拉動角度與球速關聯分析")
    print("="*60)
    
    # 載入數據
    metadata, joint_angles, joint_velos = load_data()
    
    # 計算手套手指標
    metrics_df = calculate_glove_arm_metrics(joint_angles, joint_velos)
    
    # 執行相關性分析
    clean_data, correlations, group_comparisons = perform_correlation_analysis(metrics_df)
    
    # 創建視覺化
    create_scatter_plots(clean_data, correlations)
    create_time_series_plots(joint_angles, joint_velos)
    
    # 打印結果摘要
    print_summary(correlations, group_comparisons)
    
    # 更新機制摘要
    update_mechanics_summary(correlations, group_comparisons)
    
    print("\n🎉 手套手拉動角度分析完成！")

if __name__ == "__main__":
    main() 