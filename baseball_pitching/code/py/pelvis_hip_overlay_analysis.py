# -*- coding: utf-8 -*-
"""
pelvis_hip_overlay_analysis.py
-------------------------------
創建骨盆前傾角度與後髖關節伸展角度的重疊時序圖，包含fp(足著地)和br(球釋放)散點圖

輸入檔案：
- baseball_pitching/data/metadata.csv
- baseball_pitching/data/full_sig/joint_angles.zip (內含 joint_angles.csv)

輸出圖檔：
- baseball_pitching/imgs/pelvis_hip_overlay_timeseries.png
"""

import os
import sys
import zipfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12})

def load_data():
    """載入關節角度數據和元數據"""
    print("📊 正在載入資料...")
    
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
    
    print(f"✅ 載入完成，共 {len(data)} 筆記錄")
    print(f"📈 包含 {data['session_pitch'].nunique()} 個不同的投球")
    
    # 檢查可用的欄位
    print(f"📋 總欄位數: {len(data.columns)}")
    pelvis_cols = [c for c in data.columns if 'pelvis' in c.lower()]
    hip_cols = [c for c in data.columns if 'hip' in c.lower()]
    print(f"🔍 骨盆相關欄位: {pelvis_cols[:5]}...")
    print(f"🔍 髖關節相關欄位: {hip_cols[:5]}...")
    
    return data

def identify_target_columns(data):
    """識別目標欄位：骨盆前傾和後髖關節伸展"""
    print("\n🎯 識別目標欄位...")
    
    # 骨盆前傾角度 (pelvis_angle_x: 正值為前傾)
    pelvis_anterior_tilt_col = None
    for col in data.columns:
        if 'pelvis' in col.lower() and 'angle' in col.lower() and 'x' in col.lower():
            pelvis_anterior_tilt_col = col
            break
    
    # 後髖關節伸展角度 (rear_hip_angle_x: 正值為伸展)
    rear_hip_extension_col = None
    for col in data.columns:
        if 'rear' in col.lower() and 'hip' in col.lower() and 'angle' in col.lower() and 'x' in col.lower():
            rear_hip_extension_col = col
            break
    
    # 如果找不到後髖關節，嘗試其他變體
    if rear_hip_extension_col is None:
        for col in data.columns:
            if ('trail' in col.lower() or 'back' in col.lower() or 'drive' in col.lower()) and 'hip' in col.lower() and 'angle' in col.lower() and 'x' in col.lower():
                rear_hip_extension_col = col
                break
    
    print(f"🦴 骨盆前傾欄位: {pelvis_anterior_tilt_col}")
    print(f"🦵 後髖關節伸展欄位: {rear_hip_extension_col}")
    
    if pelvis_anterior_tilt_col is None or rear_hip_extension_col is None:
        print("❌ 無法找到必要的欄位")
        # 列出所有可能的欄位供參考
        print("🔍 所有可能的骨盆欄位:")
        for col in [c for c in data.columns if 'pelvis' in c.lower()]:
            print(f"   - {col}")
        print("🔍 所有可能的髖關節欄位:")
        for col in [c for c in data.columns if 'hip' in c.lower()][:10]:
            print(f"   - {col}")
        return None, None
    
    return pelvis_anterior_tilt_col, rear_hip_extension_col

def normalize_timeseries_by_footplant(data, pelvis_col, hip_col):
    """以足著地時間為原點標準化時序資料"""
    print("\n⏰ 標準化時序資料...")
    
    normalized_data = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        if len(group) < 10:  # 跳過資料太少的投球
            continue
            
        # 獲取足著地時間點
        fp_time = group['fp_100_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
        
        # 標準化時間（以足著地為原點）
        group = group.copy()
        group['normalized_time'] = group['time'] - fp_time
        
        # 篩選時間範圍（足著地前後各0.5秒）
        time_mask = (group['normalized_time'] >= -0.5) & (group['normalized_time'] <= 0.5)
        group_filtered = group.loc[time_mask]
        
        if len(group_filtered) < 5:
            continue
        
        # 記錄球速分組
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        speed_group = 'fast' if pitch_speed >= 90 else 'slow'
        
        # 計算關鍵時間點的角度值
        fp_normalized_time = 0  # 足著地在標準化時間的0點
        br_normalized_time = br_time - fp_time  # 球釋放的標準化時間
        
        # 在足著地和球釋放時間點找最接近的資料點
        fp_idx = np.argmin(np.abs(group_filtered['normalized_time'] - fp_normalized_time))
        
        # 球釋放時間點可能超出範圍，需要檢查
        if br_normalized_time >= -0.5 and br_normalized_time <= 0.5:
            br_idx = np.argmin(np.abs(group_filtered['normalized_time'] - br_normalized_time))
            br_in_range = True
        else:
            br_idx = None
            br_in_range = False
        
        # 添加到標準化資料中
        for _, row in group_filtered.iterrows():
            normalized_data.append({
                'session_pitch': session_pitch,
                'normalized_time': row['normalized_time'],
                'pelvis_anterior_tilt': row[pelvis_col],
                'rear_hip_extension': row[hip_col],
                'pitch_speed_mph': pitch_speed,
                'speed_group': speed_group,
                'is_fp': np.abs(row['normalized_time'] - fp_normalized_time) < 0.005,  # 5ms容差
                'is_br': br_in_range and br_idx is not None and np.abs(row['normalized_time'] - br_normalized_time) < 0.005,
                'fp_time_normalized': fp_normalized_time,
                'br_time_normalized': br_normalized_time if br_in_range else np.nan
            })
    
    normalized_df = pd.DataFrame(normalized_data)
    print(f"✅ 標準化完成，包含 {normalized_df['session_pitch'].nunique()} 個投球")
    
    return normalized_df

def calculate_group_statistics(normalized_df):
    """計算各組的統計數據"""
    print("\n📊 計算組別統計...")
    
    # 定義時間網格（每5ms一個點）
    time_grid = np.arange(-0.5, 0.51, 0.005)
    
    group_stats = {}
    
    for speed_group in ['fast', 'slow']:
        group_data = normalized_df[normalized_df['speed_group'] == speed_group]
        
        if len(group_data) == 0:
            continue
        
        # 為每個時間點計算平均值和標準誤
        pelvis_means = []
        pelvis_sems = []
        hip_means = []
        hip_sems = []
        
        for t in time_grid:
            # 找到時間點附近的資料（±5ms）
            time_window = group_data[np.abs(group_data['normalized_time'] - t) <= 0.005]
            
            if len(time_window) > 0:
                # 骨盆前傾角度
                pelvis_values = time_window['pelvis_anterior_tilt'].dropna()
                if len(pelvis_values) > 0:
                    pelvis_means.append(pelvis_values.mean())
                    pelvis_sems.append(pelvis_values.std() / np.sqrt(len(pelvis_values)))
                else:
                    pelvis_means.append(np.nan)
                    pelvis_sems.append(np.nan)
                
                # 後髖關節伸展角度
                hip_values = time_window['rear_hip_extension'].dropna()
                if len(hip_values) > 0:
                    hip_means.append(hip_values.mean())
                    hip_sems.append(hip_values.std() / np.sqrt(len(hip_values)))
                else:
                    hip_means.append(np.nan)
                    hip_sems.append(np.nan)
            else:
                pelvis_means.append(np.nan)
                pelvis_sems.append(np.nan)
                hip_means.append(np.nan)
                hip_sems.append(np.nan)
        
        group_stats[speed_group] = {
            'time': time_grid,
            'pelvis_mean': np.array(pelvis_means),
            'pelvis_sem': np.array(pelvis_sems),
            'hip_mean': np.array(hip_means),
            'hip_sem': np.array(hip_sems),
            'n_pitches': group_data['session_pitch'].nunique()
        }
        
        print(f"📈 {speed_group}組: {group_stats[speed_group]['n_pitches']} 個投球")
    
    return group_stats

def create_timeseries_plot(group_stats):
    """創建骨盆前傾與後髖關節伸展的時序圖（不含散點）"""
    print("\n🎨 創建時序圖...")
    
    # 設定圖表
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # 顏色設定
    colors = {
        'fast': {'pelvis': '#e74c3c', 'hip': '#3498db'},  # 快速組：紅色骨盆，藍色髖關節
        'slow': {'pelvis': '#f39c12', 'hip': '#2ecc71'}   # 慢速組：橙色骨盆，綠色髖關節
    }
    
    # 繪製時序線
    for speed_group in ['fast', 'slow']:
        if speed_group not in group_stats:
            continue
        
        stats = group_stats[speed_group]
        time = stats['time']
        
        # 移除NaN值
        valid_mask_pelvis = ~np.isnan(stats['pelvis_mean'])
        valid_mask_hip = ~np.isnan(stats['hip_mean'])
        
        # 骨盆前傾線
        if valid_mask_pelvis.any():
            label_pelvis = f'Pelvis Anterior Tilt ({speed_group}, n={stats["n_pitches"]})'
            ax.plot(time[valid_mask_pelvis], stats['pelvis_mean'][valid_mask_pelvis], 
                   color=colors[speed_group]['pelvis'], linewidth=3, 
                   label=label_pelvis, alpha=0.8)
            
            # 添加標準誤區間
            ax.fill_between(time[valid_mask_pelvis], 
                           stats['pelvis_mean'][valid_mask_pelvis] - stats['pelvis_sem'][valid_mask_pelvis],
                           stats['pelvis_mean'][valid_mask_pelvis] + stats['pelvis_sem'][valid_mask_pelvis],
                           color=colors[speed_group]['pelvis'], alpha=0.2)
        
        # 後髖關節伸展線
        if valid_mask_hip.any():
            label_hip = f'Rear Hip Extension ({speed_group}, n={stats["n_pitches"]})'
            ax.plot(time[valid_mask_hip], stats['hip_mean'][valid_mask_hip], 
                   color=colors[speed_group]['hip'], linewidth=3, 
                   label=label_hip, alpha=0.8, linestyle='--')
            
            # 添加標準誤區間
            ax.fill_between(time[valid_mask_hip], 
                           stats['hip_mean'][valid_mask_hip] - stats['hip_sem'][valid_mask_hip],
                           stats['hip_mean'][valid_mask_hip] + stats['hip_sem'][valid_mask_hip],
                           color=colors[speed_group]['hip'], alpha=0.2)
    
    # 添加垂直參考線
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.6, linewidth=2)
    ax.text(0.02, ax.get_ylim()[1] * 0.95, 'Foot Plant', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 圖表設定
    ax.set_xlabel('Time relative to Foot Plant (s)', fontsize=14)
    ax.set_ylabel('Joint Angle (degrees)', fontsize=14)
    ax.set_title('Pelvis Anterior Tilt vs Rear Hip Extension\nTime Series Analysis', 
                fontsize=16, fontweight='bold', pad=20)
    
    # 圖例設定
    ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
    
    # 網格
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    
    # 設定座標軸範圍
    ax.set_xlim(-0.5, 0.5)
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/pelvis_hip_timeseries.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 時序圖已儲存至: {output_path}")
    
    plt.show()

def create_scatter_plot(normalized_df):
    """創建足著地(FP)和球釋放(BR)時間點的散點圖"""
    print("\n🎨 創建散點圖...")
    
    # 設定圖表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 顏色設定
    colors = {
        'fast': {'pelvis': '#e74c3c', 'hip': '#3498db'},
        'slow': {'pelvis': '#f39c12', 'hip': '#2ecc71'}
    }
    
    # 足著地點散點圖
    fp_data = normalized_df[normalized_df['is_fp'] == True]
    
    for speed_group in ['fast', 'slow']:
        group_fp = fp_data[fp_data['speed_group'] == speed_group]
        
        if len(group_fp) > 0:
            # 骨盆前傾散點
            ax1.scatter(group_fp['pelvis_anterior_tilt'], group_fp['rear_hip_extension'],
                       color=colors[speed_group]['pelvis'], s=80, alpha=0.7, 
                       edgecolors='white', linewidth=1.5,
                       label=f'Pelvis ({speed_group}, n={len(group_fp)})')
    
    # 設定足著地散點圖
    ax1.set_xlabel('Pelvis Anterior Tilt at Foot Plant (degrees)', fontsize=12)
    ax1.set_ylabel('Rear Hip Extension at Foot Plant (degrees)', fontsize=12)
    ax1.set_title('Joint Angles at Foot Plant (FP)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 添加相關性趨勢線
    if len(fp_data) > 10:
        fp_clean = fp_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
        if len(fp_clean) > 10:
            x = fp_clean['pelvis_anterior_tilt']
            y = fp_clean['rear_hip_extension']
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            ax1.plot(x, p(x), "r--", alpha=0.8, linewidth=2)
            
            # 計算相關係數
            r, p_val = stats.pearsonr(x, y)
            ax1.text(0.05, 0.95, f'r = {r:.3f}, p = {p_val:.4f}', 
                    transform=ax1.transAxes, fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 球釋放點散點圖
    br_data = normalized_df[normalized_df['is_br'] == True]
    
    for speed_group in ['fast', 'slow']:
        group_br = br_data[br_data['speed_group'] == speed_group]
        
        if len(group_br) > 0:
            # 骨盆前傾散點
            ax2.scatter(group_br['pelvis_anterior_tilt'], group_br['rear_hip_extension'],
                       color=colors[speed_group]['hip'], s=80, alpha=0.7, 
                       marker='^', edgecolors='white', linewidth=1.5,
                       label=f'Hip ({speed_group}, n={len(group_br)})')
    
    # 設定球釋放散點圖
    ax2.set_xlabel('Pelvis Anterior Tilt at Ball Release (degrees)', fontsize=12)
    ax2.set_ylabel('Rear Hip Extension at Ball Release (degrees)', fontsize=12)
    ax2.set_title('Joint Angles at Ball Release (BR)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # 添加相關性趨勢線
    if len(br_data) > 10:
        br_clean = br_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
        if len(br_clean) > 10:
            x = br_clean['pelvis_anterior_tilt']
            y = br_clean['rear_hip_extension']
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            ax2.plot(x, p(x), "b--", alpha=0.8, linewidth=2)
            
            # 計算相關係數
            r, p_val = stats.pearsonr(x, y)
            ax2.text(0.05, 0.95, f'r = {r:.3f}, p = {p_val:.4f}', 
                    transform=ax2.transAxes, fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/pelvis_hip_scatter_events.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 散點圖已儲存至: {output_path}")
    
    plt.show()



def analyze_correlation(normalized_df):
    """分析骨盆前傾與後髖關節伸展的相關性"""
    print("\n📈 分析相關性...")
    
    # 在足著地時間點的相關性
    fp_data = normalized_df[normalized_df['is_fp'] == True]
    
    if len(fp_data) > 10:
        r_fp, p_fp = stats.pearsonr(fp_data['pelvis_anterior_tilt'].dropna(), 
                                   fp_data['rear_hip_extension'].dropna())
        print(f"🎯 足著地時相關性: r = {r_fp:.3f}, p = {p_fp:.4f}")
    
    # 整體時序相關性
    overall_data = normalized_df[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
    
    if len(overall_data) > 100:
        r_overall, p_overall = stats.pearsonr(overall_data['pelvis_anterior_tilt'], 
                                             overall_data['rear_hip_extension'])
        print(f"📊 整體相關性: r = {r_overall:.3f}, p = {p_overall:.4f}")
    
    # 按速度組別分析
    for speed_group in ['fast', 'slow']:
        group_data = normalized_df[normalized_df['speed_group'] == speed_group]
        group_clean = group_data[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
        
        if len(group_clean) > 50:
            r_group, p_group = stats.pearsonr(group_clean['pelvis_anterior_tilt'], 
                                             group_clean['rear_hip_extension'])
            print(f"🏃 {speed_group}組相關性: r = {r_group:.3f}, p = {p_group:.4f}")

def summarize_results_for_manual_entry(group_stats, normalized_df):
    """計算摘要，僅在終端輸出供人工寫入，不直接寫檔。"""
    overall_data = normalized_df[['pelvis_anterior_tilt', 'rear_hip_extension']].dropna()
    if len(overall_data) <= 100:
        print("ℹ️ 樣本不足以計算可靠的整體相關性 (n<=100)")
        return

    r_overall, p_overall = stats.pearsonr(overall_data['pelvis_anterior_tilt'], overall_data['rear_hip_extension'])
    fast_n = group_stats.get('fast', {}).get('n_pitches', 0)
    slow_n = group_stats.get('slow', {}).get('n_pitches', 0)

    if p_overall < 0.05:
        if abs(r_overall) > 0.3:
            strength = "中等" if abs(r_overall) < 0.5 else "強"
            direction = "正" if r_overall > 0 else "負"
            line = f"骨盆前傾與後腿伸展呈{strength}{direction}相關 (r={r_overall:.3f}, p<0.05, n={fast_n+slow_n})"
        else:
            line = f"骨盆前傾與後腿伸展相關性較弱 (r={r_overall:.3f}, p<0.05, n={fast_n+slow_n})"
    else:
        line = f"骨盆前傾與後腿伸展無顯著相關 (r={r_overall:.3f}, p={p_overall:.3f}, n={fast_n+slow_n})"

    print("\n======= 建議手動寫入的一行結論 =======")
    print(line)
    print("===================================\n")

def main():
    """主函數"""
    print("🏃‍♂️ 開始骨盆前傾與後髖關節伸展重疊時序分析...")
    
    try:
        # 載入資料
        data = load_data()
        
        # 識別目標欄位
        pelvis_col, hip_col = identify_target_columns(data)
        
        if pelvis_col is None or hip_col is None:
            print("❌ 分析失敗：無法找到必要欄位")
            return
        
        # 標準化時序資料
        normalized_df = normalize_timeseries_by_footplant(data, pelvis_col, hip_col)
        
        if len(normalized_df) == 0:
            print("❌ 分析失敗：無標準化資料")
            return
        
        # 計算組別統計
        group_stats = calculate_group_statistics(normalized_df)
        
        # 創建時序圖
        create_timeseries_plot(group_stats)
        
        # 創建散點圖
        create_scatter_plot(normalized_df)
        
        # 分析相關性
        analyze_correlation(normalized_df)
        
        # 僅在終端輸出摘要，供人工寫入
        summarize_results_for_manual_entry(group_stats, normalized_df)
        
        print("✅ 分析完成！")
        
    except Exception as e:
        print(f"❌ 分析過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()