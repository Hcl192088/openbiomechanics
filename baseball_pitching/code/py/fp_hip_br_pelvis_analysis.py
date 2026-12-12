# -*- coding: utf-8 -*-
"""
fp_hip_br_pelvis_analysis.py
-----------------------------
分析足著地(FP)時後髖關節伸展與球釋放(BR)時骨盆前傾的關係

輸入檔案：
- baseball_pitching/data/metadata.csv
- baseball_pitching/data/full_sig/joint_angles.zip (內含 joint_angles.csv)

輸出圖檔：
- baseball_pitching/imgs/fp_hip_br_pelvis_correlation.png
- baseball_pitching/imgs/fp_hip_br_pelvis_speed_groups.png
"""

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 設定英文字體
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12})

def load_and_process_data():
    """載入並處理資料"""
    print("📊 載入資料...")
    
    # 讀取關節角度數據
    with zipfile.ZipFile('data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 讀取元數據
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_angles.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                             on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    # 識別目標欄位
    pelvis_col = 'pelvis_angle_x'  # 骨盆前傾
    hip_col = 'rear_hip_angle_x'   # 後髖關節伸展
    
    print(f"✅ 載入完成，共 {len(data)} 筆記錄")
    print(f"📈 包含 {data['session_pitch'].nunique()} 個不同的投球")
    
    return data, pelvis_col, hip_col

def extract_cross_time_data(data, pelvis_col, hip_col):
    """提取跨時間點的資料：FP時的後髖關節伸展 vs BR時的骨盆前傾"""
    print("⏰ 提取跨時間點資料...")
    
    cross_time_data = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        if len(group) < 10:
            continue
            
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        speed_group = 'Fast (≥90 mph)' if pitch_speed >= 90 else 'Slow (<90 mph)'
        
        # 足著地時間點
        fp_time = group['fp_100_time'].iloc[0]
        # 球釋放時間點
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
        
        # 找到足著地時的後髖關節伸展角度
        fp_time_diff = np.abs(group['time'] - fp_time)
        fp_idx = np.argmin(fp_time_diff)
        fp_hip_extension = group[hip_col].iloc[fp_idx]
        
        # 找到球釋放時的骨盆前傾角度
        br_time_diff = np.abs(group['time'] - br_time)
        br_idx = np.argmin(br_time_diff)
        br_pelvis_tilt = group[pelvis_col].iloc[br_idx]
        
        # 檢查數據有效性
        if not (pd.isna(fp_hip_extension) or pd.isna(br_pelvis_tilt)):
            cross_time_data.append({
                'session_pitch': session_pitch,
                'fp_hip_extension': fp_hip_extension,
                'br_pelvis_tilt': br_pelvis_tilt,
                'pitch_speed_mph': pitch_speed,
                'speed_group': speed_group,
                'time_diff': br_time - fp_time  # 從足著地到球釋放的時間差
            })
    
    cross_df = pd.DataFrame(cross_time_data)
    print(f"✅ 提取完成，包含 {len(cross_df)} 個投球的跨時間點資料")
    
    return cross_df

def create_overall_correlation_plot(cross_df):
    """創建整體相關性散點圖"""
    print("🎨 創建整體相關性散點圖...")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # 顏色設定
    colors = {'Fast (≥90 mph)': '#e74c3c', 'Slow (<90 mph)': '#3498db'}
    
    # 繪製各速度組的散點
    for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
        group_data = cross_df[cross_df['speed_group'] == speed_group]
        
        if len(group_data) > 0:
            ax.scatter(group_data['fp_hip_extension'], group_data['br_pelvis_tilt'],
                      color=colors[speed_group], s=80, alpha=0.7,
                      edgecolors='white', linewidth=1.5,
                      label=f'{speed_group} (n={len(group_data)})')
    
    # 計算整體相關性並添加回歸線
    clean_data = cross_df[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
    if len(clean_data) > 10:
        x = clean_data['fp_hip_extension']
        y = clean_data['br_pelvis_tilt']
        
        # 添加回歸線
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), "red", linestyle='--', alpha=0.8, linewidth=3,
               label='Overall Regression Line')
        
        # 計算相關係數
        r, p_val = stats.pearsonr(x, y)
        
        # 計算R²
        r_squared = r**2
        
        # 添加統計資訊
        stats_text = (f'Overall Correlation:\n'
                     f'r = {r:.3f}\n'
                     f'R² = {r_squared:.3f}\n'
                     f'p = {p_val:.4f}\n'
                     f'n = {len(clean_data)}')
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=13, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.5", facecolor="white", 
                        alpha=0.9, edgecolor='black', linewidth=1.5))
    
    # 圖表設定
    ax.set_xlabel('Rear Hip Extension at Foot Plant (degrees)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Pelvis Anterior Tilt at Ball Release (degrees)', fontsize=14, fontweight='bold')
    ax.set_title('Cross-Time Analysis:\nFP Hip Extension vs BR Pelvis Tilt', 
                fontsize=16, fontweight='bold', pad=20)
    
    # 圖例設定
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)
    
    # 網格和美化
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/fp_hip_br_pelvis_correlation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 整體相關性圖已儲存至: {output_path}")
    
    plt.show()

def create_speed_group_comparison(cross_df):
    """創建速度組別比較圖"""
    print("🎨 創建速度組別比較圖...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # 顏色設定
    colors = {'Fast (≥90 mph)': '#e74c3c', 'Slow (<90 mph)': '#3498db'}
    
    for i, speed_group in enumerate(['Fast (≥90 mph)', 'Slow (<90 mph)']):
        ax = ax1 if i == 0 else ax2
        group_data = cross_df[cross_df['speed_group'] == speed_group]
        
        if len(group_data) == 0:
            continue
        
        # 繪製散點
        ax.scatter(group_data['fp_hip_extension'], group_data['br_pelvis_tilt'],
                  color=colors[speed_group], s=100, alpha=0.7,
                  edgecolors='white', linewidth=2)
        
        # 計算相關性並添加回歸線
        clean_data = group_data[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
        if len(clean_data) > 5:
            x = clean_data['fp_hip_extension']
            y = clean_data['br_pelvis_tilt']
            
            # 添加回歸線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), color=colors[speed_group], 
                   linestyle='--', alpha=0.8, linewidth=3)
            
            # 計算統計指標
            r, p_val = stats.pearsonr(x, y)
            r_squared = r**2
            
            # 計算時間差的平均值
            avg_time_diff = group_data['time_diff'].mean()
            
            # 添加統計資訊
            stats_text = (f'r = {r:.3f}\n'
                         f'R² = {r_squared:.3f}\n'
                         f'p = {p_val:.4f}\n'
                         f'n = {len(clean_data)}\n'
                         f'Avg Time: {avg_time_diff:.3f}s')
            
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
                   fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.4", facecolor="white", 
                            alpha=0.9, edgecolor=colors[speed_group], linewidth=2))
        
        # 圖表設定
        ax.set_xlabel('Rear Hip Extension at Foot Plant (degrees)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Pelvis Anterior Tilt at Ball Release (degrees)', fontsize=12, fontweight='bold')
        ax.set_title(f'{speed_group}', fontsize=14, fontweight='bold', pad=15)
        
        # 網格和美化
        ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
    
    # 整體標題
    fig.suptitle('Cross-Time Analysis by Speed Groups:\nFP Hip Extension vs BR Pelvis Tilt', 
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/fp_hip_br_pelvis_speed_groups.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 速度組別比較圖已儲存至: {output_path}")
    
    plt.show()

def analyze_correlations(cross_df):
    """分析跨時間點相關性"""
    print("\n📈 分析跨時間點相關性...")
    
    # 整體相關性
    overall_clean = cross_df[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
    if len(overall_clean) > 10:
        r_overall, p_overall = stats.pearsonr(overall_clean['fp_hip_extension'], 
                                             overall_clean['br_pelvis_tilt'])
        
        print(f"🌐 整體相關性:")
        print(f"   r = {r_overall:.3f}, p = {p_overall:.4f}")
        print(f"   樣本數: {len(overall_clean)}")
        
        # 判斷相關強度和方向
        strength = "weak" if abs(r_overall) < 0.3 else ("moderate" if abs(r_overall) < 0.5 else "strong")
        direction = "positive" if r_overall > 0 else "negative"
        significance = "significant" if p_overall < 0.05 else "not significant"
        
        print(f"   解釋: {strength} {direction} correlation, {significance}")
    
    # 按速度組別分析
    for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
        group_data = cross_df[cross_df['speed_group'] == speed_group]
        clean_data = group_data[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
        
        if len(clean_data) > 5:
            r_group, p_group = stats.pearsonr(clean_data['fp_hip_extension'], 
                                             clean_data['br_pelvis_tilt'])
            
            avg_time_diff = group_data['time_diff'].mean()
            avg_speed = group_data['pitch_speed_mph'].mean()
            
            print(f"\n🏃 {speed_group}:")
            print(f"   相關性: r = {r_group:.3f}, p = {p_group:.4f}")
            print(f"   樣本數: {len(clean_data)}")
            print(f"   平均球速: {avg_speed:.1f} mph")
            print(f"   平均時間差(FP→BR): {avg_time_diff:.3f} 秒")
            
            # 判斷相關強度
            strength = "weak" if abs(r_group) < 0.3 else ("moderate" if abs(r_group) < 0.5 else "strong")
            direction = "positive" if r_group > 0 else "negative"
            significance = "significant" if p_group < 0.05 else "not significant"
            
            print(f"   解釋: {strength} {direction} correlation, {significance}")

def analyze_time_dependency(cross_df):
    """分析時間依賴性"""
    print("\n⏰ 分析時間依賴性...")
    
    # 按時間差分組分析
    cross_df['time_diff_group'] = pd.cut(cross_df['time_diff'], 
                                        bins=3, 
                                        labels=['Short (<0.13s)', 'Medium (0.13-0.15s)', 'Long (>0.15s)'])
    
    for time_group in cross_df['time_diff_group'].cat.categories:
        time_data = cross_df[cross_df['time_diff_group'] == time_group]
        clean_time = time_data[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
        
        if len(clean_time) > 10:
            r_time, p_time = stats.pearsonr(clean_time['fp_hip_extension'], 
                                           clean_time['br_pelvis_tilt'])
            
            avg_time = time_data['time_diff'].mean()
            
            print(f"📊 {time_group} (平均: {avg_time:.3f}s):")
            print(f"   相關性: r = {r_time:.3f}, p = {p_time:.4f} (n={len(clean_time)})")

def write_summary(cross_df):
    """寫入分析摘要"""
    print("\n📝 寫入分析摘要...")
    
    # 計算整體相關性
    overall_clean = cross_df[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
    if len(overall_clean) > 10:
        r_overall, p_overall = stats.pearsonr(overall_clean['fp_hip_extension'], 
                                             overall_clean['br_pelvis_tilt'])
        
        # 計算各組相關性
        summary_lines = ["\n## Cross-Time Analysis: FP Hip Extension vs BR Pelvis Tilt"]
        
        if p_overall < 0.05:
            if abs(r_overall) > 0.3:
                strength = "moderate" if abs(r_overall) < 0.5 else "strong"
                direction = "positive" if r_overall > 0 else "negative"
                summary_lines.append(f"Overall: {strength} {direction} correlation (r={r_overall:.3f}, p<0.05, n={len(overall_clean)})")
            else:
                summary_lines.append(f"Overall: weak correlation (r={r_overall:.3f}, n={len(overall_clean)})")
        else:
            summary_lines.append(f"Overall: no significant correlation (r={r_overall:.3f}, p={p_overall:.3f})")
        
        # 各速度組
        for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
            group_data = cross_df[cross_df['speed_group'] == speed_group]
            clean_data = group_data[['fp_hip_extension', 'br_pelvis_tilt']].dropna()
            
            if len(clean_data) > 5:
                r_group, p_group = stats.pearsonr(clean_data['fp_hip_extension'], 
                                                 clean_data['br_pelvis_tilt'])
                
                if p_group < 0.05:
                    if abs(r_group) > 0.3:
                        strength = "moderate" if abs(r_group) < 0.5 else "strong"
                        direction = "positive" if r_group > 0 else "negative"
                        summary_lines.append(f"{speed_group}: {strength} {direction} correlation (r={r_group:.3f}, p<0.05, n={len(clean_data)})")
                    else:
                        summary_lines.append(f"{speed_group}: weak correlation (r={r_group:.3f}, n={len(clean_data)})")
                else:
                    summary_lines.append(f"{speed_group}: no significant correlation (r={r_group:.3f}, p={p_group:.3f})")
        
        try:
            with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
                f.write('\n'.join(summary_lines) + '\n')
            print("✅ 摘要已寫入 ult_mechanics.md")
        except Exception as e:
            print(f"⚠️ 無法寫入摘要: {e}")

def main():
    """主函數"""
    print("🏃‍♂️ 開始跨時間點分析：FP後髖關節伸展 vs BR骨盆前傾...")
    
    try:
        # 載入並處理資料
        data, pelvis_col, hip_col = load_and_process_data()
        
        # 提取跨時間點資料
        cross_df = extract_cross_time_data(data, pelvis_col, hip_col)
        
        if len(cross_df) == 0:
            print("❌ 無可用的跨時間點資料")
            return
        
        # 創建整體相關性圖
        create_overall_correlation_plot(cross_df)
        
        # 創建速度組別比較圖
        create_speed_group_comparison(cross_df)
        
        # 分析相關性
        analyze_correlations(cross_df)
        
        # 分析時間依賴性
        analyze_time_dependency(cross_df)
        
        # 寫入摘要
        write_summary(cross_df)
        
        print("✅ 跨時間點分析完成！")
        
    except Exception as e:
        print(f"❌ 分析過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()