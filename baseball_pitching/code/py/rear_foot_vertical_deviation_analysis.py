# -*- coding: utf-8 -*-
"""
rear_foot_vertical_deviation_analysis.py
----------------------------------------
使用 landmarks 3D 位置資料分析後腳偏離垂直地面程度與骨盆前傾的關係

研究假設：後腳留的越後面（偏離垂直），骨盆越前傾

計算方法：
1. 使用後髖、後膝、後踝的3D位置計算後腿向量
2. 計算後腿向量與垂直軸的夾角（偏離垂直程度）
3. 分析與骨盆前傾角度的關係

輸入檔案：
- baseball_pitching/data/metadata.csv
- baseball_pitching/data/full_sig/landmarks.zip (關節中心3D位置)
- baseball_pitching/data/full_sig/joint_angles.zip (骨盆角度)

輸出圖檔：
- baseball_pitching/imgs/rear_foot_vertical_deviation_scatter.png
- baseball_pitching/imgs/rear_foot_vertical_deviation_timeseries.png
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

def load_data():
    """載入landmarks 3D位置資料和關節角度資料"""
    print("📊 載入資料...")
    
    # 讀取landmarks資料（關節中心3D位置）
    with zipfile.ZipFile('data/full_sig/landmarks.zip', 'r') as zf:
        landmarks = pd.read_csv(zf.open('landmarks.csv'))
    
    # 讀取關節角度資料（骨盆角度）
    with zipfile.ZipFile('data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 讀取元數據
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併資料
    data = landmarks.merge(joint_angles[['session_pitch', 'time', 'pelvis_angle_x']], 
                          on=['session_pitch', 'time'], how='left')
    data = data.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                     on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"✅ 載入完成，共 {len(data)} 筆記錄")
    print(f"📈 包含 {data['session_pitch'].nunique()} 個不同的投球")
    
    # 檢查必要的欄位
    required_cols = ['rear_hip_x', 'rear_hip_y', 'rear_hip_z',
                    'rear_knee_jc_x', 'rear_knee_jc_y', 'rear_knee_jc_z',
                    'rear_ankle_jc_x', 'rear_ankle_jc_y', 'rear_ankle_jc_z',
                    'pelvis_angle_x']
    
    available_cols = [col for col in required_cols if col in data.columns]
    missing_cols = [col for col in required_cols if col not in data.columns]
    
    print(f"🔍 可用欄位: {available_cols}")
    if missing_cols:
        print(f"⚠️ 缺少欄位: {missing_cols}")
    
    return data

def calculate_rear_leg_deviation(data):
    """計算後腿偏離垂直地面的程度"""
    print("📐 計算後腿偏離垂直程度...")
    
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        if len(group) < 10:
            continue
            
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        speed_group = 'Fast (≥90 mph)' if pitch_speed >= 90 else 'Slow (<90 mph)'
        
        # 獲取時間點
        fp_time = group['fp_100_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
        
        # 計算每個時間點的後腿偏離程度
        for idx, row in group.iterrows():
            # 後髖關節中心位置
            hip_pos = np.array([row['rear_hip_x'], row['rear_hip_y'], row['rear_hip_z']])
            # 後膝關節中心位置  
            knee_pos = np.array([row['rear_knee_jc_x'], row['rear_knee_jc_y'], row['rear_knee_jc_z']])
            # 後踝關節中心位置
            ankle_pos = np.array([row['rear_ankle_jc_x'], row['rear_ankle_jc_y'], row['rear_ankle_jc_z']])
            
            # 檢查數據完整性
            if np.any(pd.isna(hip_pos)) or np.any(pd.isna(knee_pos)) or np.any(pd.isna(ankle_pos)):
                continue
            
            # 計算後腿向量（從髖到踝）
            rear_leg_vector = ankle_pos - hip_pos
            
            # 計算後腿長度
            rear_leg_length = np.linalg.norm(rear_leg_vector)
            
            if rear_leg_length == 0:
                continue
            
            # 正規化後腿向量
            rear_leg_unit = rear_leg_vector / rear_leg_length
            
            # 垂直向量（向下為負Z方向）
            vertical_vector = np.array([0, 0, -1])
            
            # 計算與垂直軸的夾角（度）
            dot_product = np.dot(rear_leg_unit, vertical_vector)
            # 確保dot_product在[-1, 1]範圍內，避免數值誤差
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle_from_vertical = np.arccos(dot_product) * 180 / np.pi
            
            # 計算後腿在水平面的投影長度（X-Y平面）
            horizontal_projection = np.sqrt(rear_leg_vector[0]**2 + rear_leg_vector[1]**2)
            
            # 計算後腿偏離垂直的程度（可以用角度或水平投影比例）
            vertical_deviation_angle = angle_from_vertical
            horizontal_deviation_ratio = horizontal_projection / rear_leg_length if rear_leg_length > 0 else 0
            
            # 計算後腿向後的程度（X軸方向，假設X軸指向打擊方向）
            backward_deviation = rear_leg_vector[0]  # 正值表示向後
            
            # 獲取骨盆前傾角度
            pelvis_tilt = row['pelvis_angle_x']
            
            # 判斷是否為特定時間點
            time_diff_fp = abs(row['time'] - fp_time)
            time_diff_br = abs(row['time'] - br_time)
            
            is_fp = time_diff_fp < 0.01  # 10ms內算作足著地
            is_br = time_diff_br < 0.01  # 10ms內算作球釋放
            
            results.append({
                'session_pitch': session_pitch,
                'time': row['time'],
                'normalized_time': row['time'] - fp_time,
                'pitch_speed_mph': pitch_speed,
                'speed_group': speed_group,
                
                # 後腿偏離指標
                'vertical_deviation_angle': vertical_deviation_angle,
                'horizontal_deviation_ratio': horizontal_deviation_ratio,
                'backward_deviation': backward_deviation,
                'rear_leg_length': rear_leg_length,
                
                # 骨盆角度
                'pelvis_anterior_tilt': pelvis_tilt,
                
                # 時間點標記
                'is_fp': is_fp,
                'is_br': is_br,
                
                # 原始位置資料（用於驗證）
                'hip_x': hip_pos[0], 'hip_y': hip_pos[1], 'hip_z': hip_pos[2],
                'knee_x': knee_pos[0], 'knee_y': knee_pos[1], 'knee_z': knee_pos[2],
                'ankle_x': ankle_pos[0], 'ankle_y': ankle_pos[1], 'ankle_z': ankle_pos[2]
            })
    
    results_df = pd.DataFrame(results)
    print(f"✅ 計算完成，包含 {len(results_df)} 個時間點的資料")
    
    return results_df

def create_scatter_analysis(results_df):
    """創建散點圖分析"""
    print("🎨 創建散點圖分析...")
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('Rear Leg Vertical Deviation vs Pelvis Anterior Tilt Analysis', 
                 fontsize=16, fontweight='bold')
    
    # 顏色設定
    colors = {'Fast (≥90 mph)': '#e74c3c', 'Slow (<90 mph)': '#3498db'}
    
    # 分析的指標對
    analysis_pairs = [
        # 第一行：足著地時的關係
        ('vertical_deviation_angle', 'pelvis_anterior_tilt', 'FP', 'Vertical Deviation Angle (deg)', 'Pelvis Anterior Tilt (deg)'),
        ('horizontal_deviation_ratio', 'pelvis_anterior_tilt', 'FP', 'Horizontal Deviation Ratio', 'Pelvis Anterior Tilt (deg)'),
        ('backward_deviation', 'pelvis_anterior_tilt', 'FP', 'Backward Deviation (m)', 'Pelvis Anterior Tilt (deg)'),
        
        # 第二行：球釋放時的關係
        ('vertical_deviation_angle', 'pelvis_anterior_tilt', 'BR', 'Vertical Deviation Angle (deg)', 'Pelvis Anterior Tilt (deg)'),
        ('horizontal_deviation_ratio', 'pelvis_anterior_tilt', 'BR', 'Horizontal Deviation Ratio', 'Pelvis Anterior Tilt (deg)'),
        ('backward_deviation', 'pelvis_anterior_tilt', 'BR', 'Backward Deviation (m)', 'Pelvis Anterior Tilt (deg)')
    ]
    
    for i, (x_var, y_var, time_point, x_label, y_label) in enumerate(analysis_pairs):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        # 篩選特定時間點的資料
        if time_point == 'FP':
            plot_data = results_df[results_df['is_fp'] == True]
            title_suffix = 'at Foot Plant'
        else:
            plot_data = results_df[results_df['is_br'] == True]
            title_suffix = 'at Ball Release'
        
        # 為每個速度組繪製散點
        for speed_group in ['Fast (≥90 mph)', 'Slow (<90 mph)']:
            group_data = plot_data[plot_data['speed_group'] == speed_group]
            
            if len(group_data) > 0:
                ax.scatter(group_data[x_var], group_data[y_var],
                          color=colors[speed_group], s=60, alpha=0.7,
                          edgecolors='white', linewidth=1,
                          label=f'{speed_group} (n={len(group_data)})')
        
        # 計算整體相關性並添加回歸線
        clean_data = plot_data[[x_var, y_var]].dropna()
        if len(clean_data) > 10:
            x = clean_data[x_var]
            y = clean_data[y_var]
            
            # 添加回歸線
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), "red", linestyle='--', alpha=0.8, linewidth=2)
            
            # 計算相關係數
            r, p_val = stats.pearsonr(x, y)
            
            # 添加統計資訊
            stats_text = f'r = {r:.3f}\np = {p_val:.4f}\nn = {len(clean_data)}'
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3", 
                   facecolor="white", alpha=0.8))
        
        # 設定軸標籤和標題
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'{x_label} vs {y_label} {title_suffix}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 只在第一個子圖顯示圖例
        if i == 0:
            ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/rear_foot_vertical_deviation_scatter.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 散點圖已儲存至: {output_path}")
    
    plt.show()

def create_timeseries_analysis(results_df):
    """創建時序分析圖"""
    print("📈 創建時序分析圖...")
    
    # 選擇幾個代表性的投球
    fp_data = results_df[results_df['is_fp'] == True]
    high_deviation_pitches = fp_data.nlargest(3, 'vertical_deviation_angle')['session_pitch'].tolist()
    low_deviation_pitches = fp_data.nsmallest(3, 'vertical_deviation_angle')['session_pitch'].tolist()
    sample_pitches = high_deviation_pitches + low_deviation_pitches
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Time Series Analysis: Rear Leg Deviation vs Pelvis Tilt', 
                 fontsize=16, fontweight='bold')
    
    # 顏色設定
    colors = {'Fast (≥90 mph)': '#e74c3c', 'Slow (<90 mph)': '#3498db'}
    
    # 標準化時間軸並收集資料
    normalized_data = []
    
    for session_pitch in sample_pitches[:6]:  # 限制為6個投球
        pitch_data = results_df[results_df['session_pitch'] == session_pitch].copy()
        
        if len(pitch_data) < 5:
            continue
        
        # 篩選時間範圍（足著地前後）
        time_mask = (pitch_data['normalized_time'] >= -0.3) & (pitch_data['normalized_time'] <= 0.4)
        pitch_filtered = pitch_data.loc[time_mask]
        
        if len(pitch_filtered) < 5:
            continue
        
        speed_group = pitch_filtered['speed_group'].iloc[0]
        pitch_speed = pitch_filtered['pitch_speed_mph'].iloc[0]
        
        normalized_data.append({
            'session_pitch': session_pitch,
            'data': pitch_filtered,
            'speed_group': speed_group,
            'pitch_speed': pitch_speed
        })
    
    # 子圖1: 垂直偏離角度時序
    ax1 = axes[0, 0]
    for item in normalized_data:
        color = colors[item['speed_group']]
        ax1.plot(item['data']['normalized_time'], item['data']['vertical_deviation_angle'],
                color=color, alpha=0.7, linewidth=2,
                label=f"{item['speed_group']} ({item['pitch_speed']:.1f} mph)")
    
    ax1.axvline(0, color='green', linestyle='--', alpha=0.8, label='Foot Plant')
    ax1.set_xlabel('Time from Foot Plant (s)', fontsize=12)
    ax1.set_ylabel('Vertical Deviation Angle (deg)', fontsize=12)
    ax1.set_title('Rear Leg Vertical Deviation Timeline', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # 子圖2: 骨盆前傾時序
    ax2 = axes[0, 1]
    for item in normalized_data:
        color = colors[item['speed_group']]
        ax2.plot(item['data']['normalized_time'], item['data']['pelvis_anterior_tilt'],
                color=color, alpha=0.7, linewidth=2)
    
    ax2.axvline(0, color='green', linestyle='--', alpha=0.8, label='Foot Plant')
    ax2.set_xlabel('Time from Foot Plant (s)', fontsize=12)
    ax2.set_ylabel('Pelvis Anterior Tilt (deg)', fontsize=12)
    ax2.set_title('Pelvis Anterior Tilt Timeline', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(['Foot Plant'], fontsize=9)
    
    # 子圖3: 後向偏離時序
    ax3 = axes[1, 0]
    for item in normalized_data:
        color = colors[item['speed_group']]
        ax3.plot(item['data']['normalized_time'], item['data']['backward_deviation'],
                color=color, alpha=0.7, linewidth=2)
    
    ax3.axvline(0, color='green', linestyle='--', alpha=0.8, label='Foot Plant')
    ax3.set_xlabel('Time from Foot Plant (s)', fontsize=12)
    ax3.set_ylabel('Backward Deviation (m)', fontsize=12)
    ax3.set_title('Rear Leg Backward Deviation Timeline', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(['Foot Plant'], fontsize=9)
    
    # 子圖4: 平均時序比較
    ax4 = axes[1, 1]
    
    # 計算平均時序
    time_points = np.linspace(-0.3, 0.4, 100)
    avg_deviation = []
    avg_pelvis_tilt = []
    
    for t in time_points:
        deviation_values = []
        pelvis_values = []
        
        for item in normalized_data:
            # 找到最接近的時間點
            idx = np.argmin(np.abs(item['data']['normalized_time'] - t))
            if idx < len(item['data']):
                deviation_values.append(item['data']['vertical_deviation_angle'].iloc[idx])
                pelvis_values.append(item['data']['pelvis_anterior_tilt'].iloc[idx])
        
        if len(deviation_values) > 0:
            avg_deviation.append(np.mean(deviation_values))
            avg_pelvis_tilt.append(np.mean(pelvis_values))
        else:
            avg_deviation.append(np.nan)
            avg_pelvis_tilt.append(np.nan)
    
    # 繪製平均時序
    ax4.plot(time_points, avg_deviation, 'r-', linewidth=3, alpha=0.8, label='Avg Vertical Deviation')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(time_points, avg_pelvis_tilt, 'b-', linewidth=3, alpha=0.8, label='Avg Pelvis Tilt')
    
    ax4.axvline(0, color='green', linestyle='--', alpha=0.8)
    ax4.set_xlabel('Time from Foot Plant (s)', fontsize=12)
    ax4.set_ylabel('Vertical Deviation (deg)', color='red', fontsize=12)
    ax4_twin.set_ylabel('Pelvis Anterior Tilt (deg)', color='blue', fontsize=12)
    ax4.set_title('Average Timeline Comparison', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 圖例
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)
    
    plt.tight_layout()
    
    # 儲存圖表
    output_path = 'imgs/rear_foot_vertical_deviation_timeseries.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"💾 時序圖已儲存至: {output_path}")
    
    plt.show()

def analyze_correlations(results_df):
    """分析相關性"""
    print("\n📊 分析相關性...")
    
    # 定義要分析的相關性對
    correlation_pairs = [
        ('vertical_deviation_angle', 'pelvis_anterior_tilt', 'FP', '足著地時：垂直偏離角度 vs 骨盆前傾'),
        ('vertical_deviation_angle', 'pelvis_anterior_tilt', 'BR', '球釋放時：垂直偏離角度 vs 骨盆前傾'),
        ('horizontal_deviation_ratio', 'pelvis_anterior_tilt', 'FP', '足著地時：水平偏離比例 vs 骨盆前傾'),
        ('backward_deviation', 'pelvis_anterior_tilt', 'FP', '足著地時：後向偏離 vs 骨盆前傾'),
    ]
    
    print("\n🔍 整體相關性分析:")
    
    for var1, var2, time_point, description in correlation_pairs:
        # 篩選特定時間點的資料
        if time_point == 'FP':
            data_subset = results_df[results_df['is_fp'] == True]
        else:
            data_subset = results_df[results_df['is_br'] == True]
        
        clean_data = data_subset[[var1, var2]].dropna()
        
        if len(clean_data) > 10:
            r, p_value = stats.pearsonr(clean_data[var1], clean_data[var2])
            
            # 判斷相關強度
            if abs(r) < 0.1:
                strength = "極弱"
            elif abs(r) < 0.3:
                strength = "弱"
            elif abs(r) < 0.5:
                strength = "中等"
            elif abs(r) < 0.7:
                strength = "強"
            else:
                strength = "極強"
            
            direction = "正相關" if r > 0 else "負相關"
            significance = "顯著" if p_value < 0.05 else "不顯著"
            
            print(f"  {description}:")
            print(f"    r = {r:.3f}, p = {p_value:.4f} ({strength}{direction}, {significance})")
            print(f"    樣本數: {len(clean_data)}")

def write_summary(results_df):
    """寫入分析摘要到 ult_mechanics.md"""
    print("\n📝 寫入分析摘要...")
    
    # 計算主要相關性
    main_correlations = [
        ('vertical_deviation_angle', 'pelvis_anterior_tilt', 'FP', 'FP時後腿垂直偏離vs骨盆前傾'),
        ('backward_deviation', 'pelvis_anterior_tilt', 'FP', 'FP時後腿後向偏離vs骨盆前傾'),
        ('horizontal_deviation_ratio', 'pelvis_anterior_tilt', 'FP', 'FP時後腿水平偏離vs骨盆前傾'),
    ]
    
    summary_lines = ["\n## 後腳偏離垂直地面與骨盆前傾關係分析（基於3D位置計算）"]
    
    for var1, var2, time_point, description in main_correlations:
        if time_point == 'FP':
            data_subset = results_df[results_df['is_fp'] == True]
        else:
            data_subset = results_df[results_df['is_br'] == True]
        
        clean_data = data_subset[[var1, var2]].dropna()
        
        if len(clean_data) > 10:
            r, p_value = stats.pearsonr(clean_data[var1], clean_data[var2])
            
            if p_value < 0.05 and abs(r) > 0.2:
                strength = "中等" if abs(r) < 0.5 else "強"
                direction = "正相關" if r > 0 else "負相關"
                summary_lines.append(f"{description}: {strength}{direction}(r={r:.3f}, p<0.05, n={len(clean_data)})")
            elif p_value < 0.05:
                summary_lines.append(f"{description}: 弱相關(r={r:.3f}, p<0.05, n={len(clean_data)})")
            else:
                summary_lines.append(f"{description}: 無顯著相關(r={r:.3f}, p={p_value:.3f}, n={len(clean_data)})")
    
    try:
        with open('ult_mechanics.md', 'a', encoding='utf-8') as f:
            f.write('\n'.join(summary_lines) + '\n')
        print("✅ 摘要已寫入 ult_mechanics.md")
    except Exception as e:
        print(f"⚠️ 無法寫入摘要: {e}")

def main():
    """主函數"""
    print("🦶 開始後腳偏離垂直地面與骨盆前傾關係分析（基於3D位置計算）...")
    
    try:
        # 載入資料
        data = load_data()
        
        # 計算後腿偏離程度
        results_df = calculate_rear_leg_deviation(data)
        
        if len(results_df) == 0:
            print("❌ 無可用的分析資料")
            return
        
        # 創建散點圖
        create_scatter_analysis(results_df)
        
        # 創建時序圖
        create_timeseries_analysis(results_df)
        
        # 分析相關性
        analyze_correlations(results_df)
        
        # 寫入摘要
        write_summary(results_df)
        
        print("✅ 後腳偏離垂直地面與骨盆前傾關係分析完成！")
        
    except Exception as e:
        print(f"❌ 分析過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 