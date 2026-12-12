# -*- coding: utf-8 -*-
"""
pelvis_hip_group_scatter.py
---------------------------
為快速組和慢速組分別創建骨盆前傾vs後髖關節伸展的散點圖

輸入檔案：
- baseball_pitching/data/metadata.csv
- baseball_pitching/data/full_sig/joint_angles.zip (內含 joint_angles.csv)

輸出圖檔：
- baseball_pitching/imgs/pelvis_hip_fast_group_scatter.png
- baseball_pitching/imgs/pelvis_hip_slow_group_scatter.png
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

def extract_event_data(data, pelvis_col, hip_col):
    """提取足著地和球釋放時間點的資料"""
    print("⏰ 提取關鍵時間點資料...")
    
    event_data = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        if len(group) < 10:
            continue
            
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        speed_group = 'Fast (≥90 mph)' if pitch_speed >= 90 else 'Slow (<90 mph)'
        
        # 足著地時間點
        fp_time = group['fp_100_time'].iloc[0]
        if not pd.isna(fp_time):
            time_diff = np.abs(group['time'] - fp_time)
            fp_idx = np.argmin(time_diff)
            
            event_data.append({
                'session_pitch': session_pitch,
                'event': 'Foot Plant',
                'pelvis_anterior_tilt': group[pelvis_col].iloc[fp_idx],
                'rear_hip_extension': group[hip_col].iloc[fp_idx],
                'pitch_speed_mph': pitch_speed,
                'speed_group': speed_group
            })
        
        # 球釋放時間點
        br_time = group['BR_time'].iloc[0]
        if not pd.isna(br_time):
            time_diff = np.abs(group['time'] - br_time)
            br_idx = np.argmin(time_diff)
            
            event_data.append({
                'session_pitch': session_pitch,
                'event': 'Ball Release',
                'pelvis_anterior_tilt': group[pelvis_col].iloc[br_idx],
                'rear_hip_extension': group[hip_col].iloc[br_idx],
                'pitch_speed_mph': pitch_speed,
                'speed_group': speed_group
            })
    
    event_df = pd.DataFrame(event_data)
    print(f"✅ 提取完成，包含 {len(event_df)} 個事件資料點")
    
    return event_df

def create_group_scatter_plots(event_df):
    """為每個速度組創建獨立的散點圖"""
    print("🎨 創建分組散點圖...")
    
    # 顏色和標記設定
    colors = {'Foot Plant': '#e74c3c', 'Ball Release': '#3498db'}
    markers = {'Foot Plant': 'o', 'Ball Release': '^'}
    
    for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
        group_data = event_df[event_df['speed_group'] == speed_group]
        
        if len(group_data) == 0:
            continue
        
        # 創建圖表
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # 繪製不同事件的散點
        for event in ['Foot Plant', 'Ball Release']:
            event_data = group_data[group_data['event'] == event]
            
            if len(event_data) > 0:
                ax.scatter(event_data['pelvis_anterior_tilt'], 
                          event_data['rear_hip_extension'],
                          color=colors[event], s=100, alpha=0.7,
                          marker=markers[event], edgecolors='white', linewidth=2,
                          label=f'{event} (n={len(event_data)})')
        
        # 計算整體相關性（包含所有事件）
        if len(group_data) > 10:
            clean_data = group_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
            if len(clean_data) > 5:
                x = clean_data['pelvis_anterior_tilt']
                y = clean_data['rear_hip_extension']
                
                # 添加回歸線
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                x_line = np.linspace(x.min(), x.max(), 100)
                ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, 
                       label='Regression Line')
                
                # 計算相關係數
                r, p_val = stats.pearsonr(x, y)
                
                # 添加統計資訊
                stats_text = f'r = {r:.3f}\np = {p_val:.4f}\nn = {len(clean_data)}'
                ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
                       fontsize=14, fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="white", 
                                alpha=0.9, edgecolor='black'))
        
        # 圖表設定
        ax.set_xlabel('Pelvis Anterior Tilt (degrees)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Rear Hip Extension (degrees)', fontsize=14, fontweight='bold')
        ax.set_title(f'Pelvis Anterior Tilt vs Rear Hip Extension\n{speed_group}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # 圖例設定
        ax.legend(loc='lower right', fontsize=12, framealpha=0.9)
        
        # 網格
        ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
        
        # 美化座標軸
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        
        plt.tight_layout()
        
        # 儲存圖表
        filename = speed_group.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('≥', 'ge').replace('<', 'lt')
        output_path = f'imgs/pelvis_hip_{filename}_scatter.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"💾 {speed_group}散點圖已儲存至: {output_path}")
        
        plt.show()

def analyze_group_correlations(event_df):
    """分析各組的相關性"""
    print("\n📈 分析各組相關性...")
    
    for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
        group_data = event_df[event_df['speed_group'] == speed_group]
        
        print(f"\n🏃 {speed_group}:")
        print(f"   總樣本數: {len(group_data)}")
        
        # 整體相關性
        clean_data = group_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
        if len(clean_data) > 5:
            r, p_val = stats.pearsonr(clean_data['pelvis_anterior_tilt'], 
                                     clean_data['rear_hip_extension'])
            
            strength = "weak" if abs(r) < 0.3 else ("moderate" if abs(r) < 0.5 else "strong")
            direction = "positive" if r > 0 else "negative"
            significance = "significant" if p_val < 0.05 else "not significant"
            
            print(f"   整體相關性: r = {r:.3f}, p = {p_val:.4f} ({strength} {direction}, {significance})")
        
        # 按事件分析
        for event in ['Foot Plant', 'Ball Release']:
            event_data = group_data[group_data['event'] == event]
            if len(event_data) > 5:
                clean_event = event_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
                if len(clean_event) > 3:
                    r_event, p_event = stats.pearsonr(clean_event['pelvis_anterior_tilt'], 
                                                     clean_event['rear_hip_extension'])
                    print(f"   {event}: r = {r_event:.3f}, p = {p_event:.4f} (n={len(clean_event)})")

def write_group_summary(event_df):
    """寫入分組分析摘要"""
    print("\n📝 寫入分組分析摘要...")
    
    summary_lines = ["\n## Speed Group Analysis - Pelvis vs Hip Extension"]
    
    for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
        group_data = event_df[event_df['speed_group'] == speed_group]
        clean_data = group_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
        
        if len(clean_data) > 5:
            r, p_val = stats.pearsonr(clean_data['pelvis_anterior_tilt'], 
                                     clean_data['rear_hip_extension'])
            
            if p_val < 0.05:
                if abs(r) > 0.3:
                    strength = "moderate" if abs(r) < 0.5 else "strong"
                    direction = "positive" if r > 0 else "negative"
                    summary_lines.append(f"{speed_group}: {strength} {direction} correlation (r={r:.3f}, p<0.05, n={len(clean_data)})")
                else:
                    summary_lines.append(f"{speed_group}: weak correlation (r={r:.3f}, n={len(clean_data)})")
            else:
                summary_lines.append(f"{speed_group}: no significant correlation (r={r:.3f}, p={p_val:.3f})")
    
    try:
        with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
            f.write('\n'.join(summary_lines) + '\n')
        print("✅ 摘要已寫入 ult_mechanics.md")
    except Exception as e:
        print(f"⚠️ 無法寫入摘要: {e}")

def main():
    """主函數"""
    print("🏃‍♂️ 開始速度分組散點圖分析...")
    
    try:
        # 載入並處理資料
        data, pelvis_col, hip_col = load_and_process_data()
        
        # 提取事件資料
        event_df = extract_event_data(data, pelvis_col, hip_col)
        
        # 創建分組散點圖
        create_group_scatter_plots(event_df)
        
        # 分析相關性
        analyze_group_correlations(event_df)
        
        # 寫入摘要
        write_group_summary(event_df)
        
        print("✅ 分組散點圖分析完成！")
        
    except Exception as e:
        print(f"❌ 分析過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()