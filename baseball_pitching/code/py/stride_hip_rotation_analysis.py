# -*- coding: utf-8 -*-
"""
stride_hip_rotation_analysis.py
分析投手跨步過程中髖關節的旋轉情況
- 檢視髖關節在跨步過程中是外旋還是內旋
- 繪製單一投手的髖關節旋轉時序圖
- 分析前腳(lead)和後腳(rear)髖關節的旋轉模式
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體支持
plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_pitching_data():
    """載入投球數據"""
    print("📊 載入投球數據...")
    
    # 載入關節角度數據
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        angles_df = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 載入元數據
    metadata_df = pd.read_csv('../../data/metadata.csv')
    
    # 合併數據（不包含p_throws，因為該欄位不存在）
    full_data = angles_df.merge(metadata_df[['session_pitch', 'pitch_speed_mph']], 
                                on='session_pitch', how='left')
    
    # 過濾有效數據
    full_data = full_data[full_data['pitch_speed_mph'].notna()]
    
    print(f"✅ 載入完成，共 {len(full_data)} 筆記錄")
    print(f"📈 包含 {full_data['session_pitch'].nunique()} 個不同的投球")
    
    return full_data

def analyze_single_pitcher_hip_rotation(data, session_pitch=None):
    """分析單一投手的髖關節旋轉時序"""
    
    if session_pitch is None:
        # 隨機選擇一個投球
        available_pitches = data['session_pitch'].unique()
        session_pitch = np.random.choice(available_pitches)
    
    # 篩選單一投球數據
    pitch_data = data[data['session_pitch'] == session_pitch].copy()
    
    if len(pitch_data) < 50:
        print(f"⚠️ 投球 {session_pitch} 數據量不足，重新選擇...")
        return analyze_single_pitcher_hip_rotation(data, None)
    
    # 獲取投球基本資訊
    pitch_speed = pitch_data['pitch_speed_mph'].iloc[0]
    handedness = 'Unknown'  # 因為數據中沒有投手慣用手資訊
    
    # 獲取關鍵時間點
    fp_time = pitch_data['fp_100_time'].iloc[0]  # 前腳著地時間
    br_time = pitch_data['BR_time'].iloc[0]      # 球釋放時間
    
    print(f"🎯 分析投球: {session_pitch}")
    print(f"⚾ 球速: {pitch_speed:.1f} mph")
    print(f"👤 投手慣用手: {handedness}")
    print(f"🦶 前腳著地時間: {fp_time:.3f}s")
    print(f"🤾 球釋放時間: {br_time:.3f}s")
    
    return pitch_data, session_pitch, pitch_speed, handedness, fp_time, br_time

def create_hip_rotation_timeline_plot(pitch_data, session_pitch, pitch_speed, handedness, fp_time, br_time):
    """創建髖關節旋轉時序圖"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Hip Rotation Timeline Analysis\nPitch {session_pitch} | Speed: {pitch_speed:.1f} mph | Handedness: {handedness}', 
                 fontsize=16, fontweight='bold')
    
    # 時間軸
    time = pitch_data['time'].values
    
    # 後腳髖關節旋轉 (External=正值, Internal=負值)
    rear_hip_rotation = pitch_data['rear_hip_angle_z'].values
    # 前腳髖關節旋轉
    lead_hip_rotation = pitch_data['lead_hip_angle_z'].values
    
    # 繪製後腳髖關節旋轉角度
    axes[0,0].plot(time, rear_hip_rotation, 'b-', linewidth=2.5, label='Rear Hip Rotation (Z)')
    axes[0,0].axvline(fp_time, color='red', linestyle='--', alpha=0.7, label='Foot Plant')
    axes[0,0].axvline(br_time, color='green', linestyle='--', alpha=0.7, label='Ball Release')
    axes[0,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[0,0].set_xlabel('Time (s)')
    axes[0,0].set_ylabel('Hip Rotation Angle (deg)')
    axes[0,0].set_title('Rear Hip Rotation Angle\n(+External, -Internal)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 繪製前腳髖關節旋轉角度
    axes[0,1].plot(time, lead_hip_rotation, 'r-', linewidth=2.5, label='Lead Hip Rotation (Z)')
    axes[0,1].axvline(fp_time, color='red', linestyle='--', alpha=0.7, label='Foot Plant')
    axes[0,1].axvline(br_time, color='green', linestyle='--', alpha=0.7, label='Ball Release')
    axes[0,1].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[0,1].set_xlabel('Time (s)')
    axes[0,1].set_ylabel('Hip Rotation Angle (deg)')
    axes[0,1].set_title('Lead Hip Rotation Angle\n(+External, -Internal)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 繪製雙髖對比
    axes[1,0].plot(time, rear_hip_rotation, 'b-', linewidth=2, label='Rear Hip (Drive Leg)')
    axes[1,0].plot(time, lead_hip_rotation, 'r-', linewidth=2, label='Lead Hip (Stride Leg)')
    axes[1,0].axvline(fp_time, color='red', linestyle='--', alpha=0.7, label='Foot Plant')
    axes[1,0].axvline(br_time, color='green', linestyle='--', alpha=0.7, label='Ball Release')
    axes[1,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[1,0].set_xlabel('Time (s)')
    axes[1,0].set_ylabel('Hip Rotation Angle (deg)')
    axes[1,0].set_title('Both Hips Rotation Comparison\n(+External, -Internal)')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 分析跨步期間的髖關節旋轉變化
    # 定義跨步期間：從抬腿到前腳著地
    stride_mask = (time <= fp_time)
    stride_time = time[stride_mask]
    stride_rear_hip = rear_hip_rotation[stride_mask]
    stride_lead_hip = lead_hip_rotation[stride_mask]
    
    axes[1,1].plot(stride_time, stride_rear_hip, 'b-', linewidth=3, label='Rear Hip (Stride Phase)')
    axes[1,1].plot(stride_time, stride_lead_hip, 'r-', linewidth=3, label='Lead Hip (Stride Phase)')
    axes[1,1].axvline(fp_time, color='red', linestyle='--', alpha=0.7, label='Foot Plant')
    axes[1,1].axhline(0, color='black', linestyle='-', alpha=0.3)
    axes[1,1].set_xlabel('Time (s)')
    axes[1,1].set_ylabel('Hip Rotation Angle (deg)')
    axes[1,1].set_title('Hip Rotation During Stride Phase\n(Focus on External vs Internal Rotation)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # 添加註解說明
    fig.text(0.02, 0.02, 
             'External Rotation: Hip rotates outward (+)\nInternal Rotation: Hip rotates inward (-)\n' +
             'Stride Phase: From leg lift to foot plant',
             fontsize=10, style='italic', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    
    plt.tight_layout()
    
    # 保存圖片
    output_path = f'../../imgs/hip_rotation_timeline_pitch_{session_pitch}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"📊 時序圖已保存: {output_path}")
    
    plt.show()
    
    return fig

def analyze_stride_hip_rotation_pattern(pitch_data, fp_time):
    """分析跨步期間髖關節旋轉模式"""
    
    print("\n📋 跨步期間髖關節旋轉分析:")
    
    # 篩選跨步期間的數據
    stride_data = pitch_data[pitch_data['time'] <= fp_time].copy()
    
    if len(stride_data) < 10:
        print("⚠️ 跨步期間數據不足")
        return
    
    # 後腳髖關節旋轉
    rear_hip_start = stride_data['rear_hip_angle_z'].iloc[0]
    rear_hip_end = stride_data['rear_hip_angle_z'].iloc[-1]
    rear_hip_change = rear_hip_end - rear_hip_start
    
    # 前腳髖關節旋轉
    lead_hip_start = stride_data['lead_hip_angle_z'].iloc[0]
    lead_hip_end = stride_data['lead_hip_angle_z'].iloc[-1]
    lead_hip_change = lead_hip_end - lead_hip_start
    
    print(f"🔄 後腳髖關節 (Drive Leg):")
    print(f"   起始角度: {rear_hip_start:.1f}°")
    print(f"   結束角度: {rear_hip_end:.1f}°")
    print(f"   變化量: {rear_hip_change:+.1f}° ({'外旋' if rear_hip_change > 0 else '內旋' if rear_hip_change < 0 else '無變化'})")
    
    print(f"\n🔄 前腳髖關節 (Stride Leg):")
    print(f"   起始角度: {lead_hip_start:.1f}°")
    print(f"   結束角度: {lead_hip_end:.1f}°")
    print(f"   變化量: {lead_hip_change:+.1f}° ({'外旋' if lead_hip_change > 0 else '內旋' if lead_hip_change < 0 else '無變化'})")
    
    # 判斷主要旋轉方向
    print(f"\n💡 跨步期間髖關節旋轉模式解讀:")
    if abs(rear_hip_change) > 5:  # 顯著變化
        rear_direction = "外旋" if rear_hip_change > 0 else "內旋"
        print(f"   後腳髖關節主要進行 {rear_direction} ({rear_hip_change:+.1f}°)")
    else:
        print(f"   後腳髖關節變化較小 ({rear_hip_change:+.1f}°)")
    
    if abs(lead_hip_change) > 5:  # 顯著變化
        lead_direction = "外旋" if lead_hip_change > 0 else "內旋"
        print(f"   前腳髖關節主要進行 {lead_direction} ({lead_hip_change:+.1f}°)")
    else:
        print(f"   前腳髖關節變化較小 ({lead_hip_change:+.1f}°)")
    
    return {
        'rear_hip_change': rear_hip_change,
        'lead_hip_change': lead_hip_change,
        'rear_hip_start': rear_hip_start,
        'rear_hip_end': rear_hip_end,
        'lead_hip_start': lead_hip_start,
        'lead_hip_end': lead_hip_end
    }

def main():
    """主程式"""
    print("🏃‍♂️ 開始分析投手跨步時髖關節旋轉...")
    
    # 載入數據
    data = load_pitching_data()
    
    # 分析單一投手
    pitch_data, session_pitch, pitch_speed, handedness, fp_time, br_time = analyze_single_pitcher_hip_rotation(data)
    
    # 創建時序圖
    create_hip_rotation_timeline_plot(pitch_data, session_pitch, pitch_speed, handedness, fp_time, br_time)
    
    # 分析跨步期間旋轉模式
    rotation_analysis = analyze_stride_hip_rotation_pattern(pitch_data, fp_time)
    
    print("\n✅ 分析完成！")
    print("\n💭 思考要點:")
    print("   1. 觀察跨步期間髖關節是外旋(正值)還是內旋(負值)")
    print("   2. 比較前後腳髖關節的旋轉模式差異")
    print("   3. 考慮髖關節旋轉對投球力學鏈的影響")
    print("   4. 分析髖關節旋轉與投手慣用手的關係")

if __name__ == "__main__":
    main() 