import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入關節角度數據和球速數據"""
    # 讀取關節角度數據
    joint_angles = pd.read_csv('data/full_sig/joint_angles.csv')
    
    # 讀取元數據（包含球速）
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_angles.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                             on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"載入數據完成，共 {len(data)} 筆記錄")
    print(f"包含 {data['session_pitch'].nunique()} 個不同的投球")
    
    return data

def create_trunk_flexion_timeline(data):
    """創建軀幹屈曲時間軸圖"""
    plt.figure(figsize=(12, 10))
    
    # 選擇幾個代表性的投球來展示
    sample_pitches = data['session_pitch'].unique()[:5]  # 取前5個投球作為範例
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, session_pitch in enumerate(sample_pitches):
        pitch_data = data[data['session_pitch'] == session_pitch].copy()
        
        # 獲取時間和軀幹屈曲角度
        time_points = pitch_data['time'].values
        trunk_flexion = pitch_data['torso_angle_x'].values
        
        # 移除NaN值
        valid_mask = ~np.isnan(trunk_flexion)
        time_clean = time_points[valid_mask]
        trunk_clean = trunk_flexion[valid_mask]
        
        if len(time_clean) > 10:
            # 獲取重要時間點
            br_time = pitch_data['BR_time'].iloc[0]
            fp_time = pitch_data['fp_100_time'].iloc[0]
            pitch_speed = pitch_data['pitch_speed_mph'].iloc[0]
            
            # 將時間以球釋放為0點進行標準化
            if not pd.isna(br_time):
                time_normalized = time_clean - br_time
                
                # 繪製軀幹屈曲曲線
                plt.plot(trunk_clean, time_normalized, 
                        color=colors[i], linewidth=2, alpha=0.7,
                        label=f'Pitch {i+1} ({pitch_speed:.1f} mph)')
                
                # 標記球釋放點
                br_idx = np.argmin(np.abs(time_clean - br_time))
                if br_idx < len(trunk_clean):
                    plt.scatter(trunk_clean[br_idx], 0, 
                              color=colors[i], s=80, marker='o', 
                              edgecolor='black', linewidth=1, zorder=5)
                
                # 標記落地點
                if not pd.isna(fp_time):
                    fp_time_norm = fp_time - br_time
                    fp_idx = np.argmin(np.abs(time_clean - fp_time))
                    if fp_idx < len(trunk_clean):
                        plt.scatter(trunk_clean[fp_idx], fp_time_norm, 
                                  color=colors[i], s=80, marker='s', 
                                  edgecolor='black', linewidth=1, zorder=5)
    
    # 添加球釋放參考線
    plt.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Ball Release')
    
    # 設定圖表屬性
    plt.xlabel('Trunk Flexion Angle (degrees)', fontsize=12)
    plt.ylabel('Time relative to Ball Release (seconds)', fontsize=12)
    plt.title('Trunk Flexion Timeline During Pitching Motion', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    
    # 翻轉y軸，讓時間從上到下
    plt.gca().invert_yaxis()
    
    # 添加說明文字
    plt.text(0.02, 0.98, 'Circle: Ball Release\nSquare: Foot Plant', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_flexion_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_average_timeline(data):
    """分析平均軀幹屈曲時間軸"""
    plt.figure(figsize=(12, 8))
    
    # 準備數據容器
    all_normalized_data = []
    
    # 處理每個投球
    for session_pitch in data['session_pitch'].unique():
        pitch_data = data[data['session_pitch'] == session_pitch].copy()
        
        # 獲取時間和軀幹屈曲角度
        time_points = pitch_data['time'].values
        trunk_flexion = pitch_data['torso_angle_x'].values
        
        # 移除NaN值
        valid_mask = ~np.isnan(trunk_flexion)
        time_clean = time_points[valid_mask]
        trunk_clean = trunk_flexion[valid_mask]
        
        if len(time_clean) > 10:
            # 獲取球釋放時間
            br_time = pitch_data['BR_time'].iloc[0]
            pitch_speed = pitch_data['pitch_speed_mph'].iloc[0]
            
            if not pd.isna(br_time):
                # 標準化時間（以球釋放為0）
                time_normalized = time_clean - br_time
                
                # 只保留球釋放前後合理範圍的數據
                valid_time_mask = (time_normalized >= -0.5) & (time_normalized <= 0.5)
                if np.sum(valid_time_mask) > 5:
                    time_norm_filtered = time_normalized[valid_time_mask]
                    trunk_filtered = trunk_clean[valid_time_mask]
                    
                    # 保存數據
                    for t, angle in zip(time_norm_filtered, trunk_filtered):
                        all_normalized_data.append({
                            'time_norm': t,
                            'trunk_angle': angle,
                            'pitch_speed': pitch_speed,
                            'session_pitch': session_pitch
                        })
    
    # 轉換為DataFrame
    df = pd.DataFrame(all_normalized_data)
    
    if len(df) > 0:
        # 創建時間區間並計算平均值
        time_bins = np.linspace(-0.4, 0.4, 81)  # 10ms間隔
        bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
        
        mean_angles = []
        std_angles = []
        
        for i in range(len(time_bins)-1):
            mask = (df['time_norm'] >= time_bins[i]) & (df['time_norm'] < time_bins[i+1])
            if np.sum(mask) > 5:  # 至少5個數據點
                mean_angles.append(df[mask]['trunk_angle'].mean())
                std_angles.append(df[mask]['trunk_angle'].std())
            else:
                mean_angles.append(np.nan)
                std_angles.append(np.nan)
        
        mean_angles = np.array(mean_angles)
        std_angles = np.array(std_angles)
        
        # 移除NaN值
        valid_mask = ~np.isnan(mean_angles)
        bin_centers_clean = bin_centers[valid_mask]
        mean_angles_clean = mean_angles[valid_mask]
        std_angles_clean = std_angles[valid_mask]
        
        # 繪製平均曲線和標準差
        plt.plot(mean_angles_clean, bin_centers_clean, 
                'b-', linewidth=3, label='Average Trunk Flexion')
        plt.fill_betweenx(bin_centers_clean, 
                         mean_angles_clean - std_angles_clean,
                         mean_angles_clean + std_angles_clean,
                         alpha=0.3, color='blue', label='±1 SD')
        
        # 標記球釋放
        plt.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Ball Release')
        
        # 找到最大屈曲點
        max_flexion_idx = np.argmax(mean_angles_clean)
        max_flexion_time = bin_centers_clean[max_flexion_idx]
        max_flexion_angle = mean_angles_clean[max_flexion_idx]
        
        plt.scatter(max_flexion_angle, max_flexion_time, 
                   color='red', s=100, marker='*', 
                   edgecolor='black', linewidth=2, zorder=5,
                   label=f'Max Flexion: {max_flexion_angle:.1f}° at {max_flexion_time:.3f}s')
        
        # 設定圖表屬性
        plt.xlabel('Trunk Flexion Angle (degrees)', fontsize=12)
        plt.ylabel('Time relative to Ball Release (seconds)', fontsize=12)
        plt.title('Average Trunk Flexion Timeline (n={} pitches)'.format(df['session_pitch'].nunique()), 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        
        # 翻轉y軸
        plt.gca().invert_yaxis()
        
        print(f"\n=== 平均軀幹屈曲時間軸分析 ===")
        print(f"分析投球數: {df['session_pitch'].nunique()}")
        print(f"最大屈曲角度: {max_flexion_angle:.1f}°")
        print(f"最大屈曲發生時間: {max_flexion_time:.3f}秒 (相對於球釋放)")
        print(f"球釋放時平均屈曲: {np.interp(0, bin_centers_clean, mean_angles_clean):.1f}°")
        
    plt.tight_layout()
    plt.savefig('imgs/average_trunk_flexion_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函數"""
    print("開始分析軀幹屈曲時間軸...")
    
    # 載入數據
    data = load_data()
    
    # 創建個別投球的時間軸圖
    print("\n創建個別投球時間軸圖...")
    create_trunk_flexion_timeline(data)
    
    # 創建平均時間軸圖
    print("\n創建平均時間軸圖...")
    analyze_average_timeline(data)
    
    print("\n分析完成！")

if __name__ == "__main__":
    main() 