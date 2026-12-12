import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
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

def analyze_trunk_flexion_timing(data):
    """分析軀幹屈曲的時序關係"""
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        
        # 獲取重要時間點
        br_time = group['BR_time'].iloc[0]  # 球釋放時間
        fp_time = group['fp_100_time'].iloc[0]  # 落地時間
        
        # 軀幹屈曲角度數據
        torso_flexion = group['torso_angle_x'].dropna()
        time_points = group['time'].iloc[:len(torso_flexion)]
        
        if len(torso_flexion) > 10 and not pd.isna(br_time):
            # 找到最大軀幹屈曲角度和對應時間
            max_flexion_idx = np.argmax(torso_flexion)
            max_flexion_angle = torso_flexion.iloc[max_flexion_idx]
            max_flexion_time = time_points.iloc[max_flexion_idx]
            
            # 計算最大屈曲時間與球釋放時間的差異
            time_diff_br = max_flexion_time - br_time
            
            # 如果有落地時間，也計算與落地時間的差異
            if not pd.isna(fp_time):
                time_diff_fp = max_flexion_time - fp_time
            else:
                time_diff_fp = np.nan
            
            # 獲取球釋放時的軀幹屈曲角度
            time_diff_to_br = np.abs(time_points - br_time)
            br_idx = np.argmin(time_diff_to_br)
            torso_flexion_at_br = torso_flexion.iloc[br_idx]
            
            # 獲取落地時的軀幹屈曲角度
            if not pd.isna(fp_time):
                time_diff_to_fp = np.abs(time_points - fp_time)
                fp_idx = np.argmin(time_diff_to_fp)
                torso_flexion_at_fp = torso_flexion.iloc[fp_idx]
            else:
                torso_flexion_at_fp = np.nan
            
            results.append({
                'session_pitch': session_pitch,
                'pitch_speed_mph': pitch_speed,
                'max_flexion_angle': max_flexion_angle,
                'max_flexion_time': max_flexion_time,
                'br_time': br_time,
                'fp_time': fp_time,
                'time_diff_br': time_diff_br,  # 最大屈曲時間 - 球釋放時間
                'time_diff_fp': time_diff_fp,  # 最大屈曲時間 - 落地時間
                'torso_flexion_at_br': torso_flexion_at_br,
                'torso_flexion_at_fp': torso_flexion_at_fp,
                'max_vs_br_ratio': max_flexion_angle / torso_flexion_at_br if torso_flexion_at_br != 0 else np.nan
            })
    
    return pd.DataFrame(results)

def create_timing_visualization(timing_data):
    """創建軀幹屈曲時序關係視覺化"""
    # 設定圖表樣式
    plt.style.use('default')
    
    # 創建2x2子圖
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Trunk Flexion Timing Analysis', fontsize=16, fontweight='bold')
    
    # 移除缺失值
    clean_data = timing_data.dropna(subset=['time_diff_br', 'max_flexion_angle', 'pitch_speed_mph'])
    
    # 1. 最大屈曲時間與球釋放時間的差異分布
    ax1 = axes[0, 0]
    ax1.hist(clean_data['time_diff_br'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Ball Release')
    ax1.set_xlabel('Time Difference: Max Flexion - Ball Release (s)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Max Flexion Timing relative to Ball Release')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加統計信息
    mean_diff = clean_data['time_diff_br'].mean()
    std_diff = clean_data['time_diff_br'].std()
    ax1.text(0.02, 0.98, f'Mean: {mean_diff:.3f}s\nStd: {std_diff:.3f}s', 
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. 最大屈曲角度與球釋放時間差異的關係
    ax2 = axes[0, 1]
    scatter = ax2.scatter(clean_data['time_diff_br'], clean_data['max_flexion_angle'], 
                         c=clean_data['pitch_speed_mph'], cmap='viridis', alpha=0.6, s=50)
    
    # 添加趨勢線
    z = np.polyfit(clean_data['time_diff_br'], clean_data['max_flexion_angle'], 1)
    p = np.poly1d(z)
    ax2.plot(clean_data['time_diff_br'], p(clean_data['time_diff_br']), "r--", alpha=0.8, linewidth=2)
    
    # 計算相關係數
    r, p_val = stats.pearsonr(clean_data['time_diff_br'], clean_data['max_flexion_angle'])
    ax2.text(0.05, 0.95, f'r = {r:.3f}\np = {p_val:.4f}', 
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax2.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Ball Release')
    ax2.set_xlabel('Time Difference: Max Flexion - Ball Release (s)')
    ax2.set_ylabel('Max Trunk Flexion Angle (deg)')
    ax2.set_title('Max Flexion Angle vs Timing relative to Ball Release')
    ax2.grid(True, alpha=0.3)
    
    # 添加顏色條
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Pitch Speed (mph)')
    
    # 3. 最大屈曲與球釋放時屈曲的比較
    ax3 = axes[1, 0]
    clean_data_ratio = clean_data.dropna(subset=['max_flexion_angle', 'torso_flexion_at_br'])
    
    ax3.scatter(clean_data_ratio['torso_flexion_at_br'], clean_data_ratio['max_flexion_angle'], 
               c=clean_data_ratio['pitch_speed_mph'], cmap='viridis', alpha=0.6, s=50)
    
    # 添加1:1線
    min_val = min(clean_data_ratio['torso_flexion_at_br'].min(), clean_data_ratio['max_flexion_angle'].min())
    max_val = max(clean_data_ratio['torso_flexion_at_br'].max(), clean_data_ratio['max_flexion_angle'].max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='1:1 Line')
    
    # 計算相關係數
    r_comp, p_comp = stats.pearsonr(clean_data_ratio['torso_flexion_at_br'], clean_data_ratio['max_flexion_angle'])
    ax3.text(0.05, 0.95, f'r = {r_comp:.3f}\np = {p_comp:.4f}', 
             transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax3.set_xlabel('Trunk Flexion at Ball Release (deg)')
    ax3.set_ylabel('Max Trunk Flexion Angle (deg)')
    ax3.set_title('Max Flexion vs Flexion at Ball Release')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 時序差異與球速的關係
    ax4 = axes[1, 1]
    ax4.scatter(clean_data['time_diff_br'], clean_data['pitch_speed_mph'], 
               alpha=0.6, s=50, color='steelblue')
    
    # 添加趨勢線
    z_speed = np.polyfit(clean_data['time_diff_br'], clean_data['pitch_speed_mph'], 1)
    p_speed = np.poly1d(z_speed)
    ax4.plot(clean_data['time_diff_br'], p_speed(clean_data['time_diff_br']), "r--", alpha=0.8, linewidth=2)
    
    # 計算相關係數
    r_speed, p_speed_val = stats.pearsonr(clean_data['time_diff_br'], clean_data['pitch_speed_mph'])
    ax4.text(0.05, 0.95, f'r = {r_speed:.3f}\np = {p_speed_val:.4f}', 
             transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Ball Release')
    ax4.set_xlabel('Time Difference: Max Flexion - Ball Release (s)')
    ax4.set_ylabel('Pitch Speed (mph)')
    ax4.set_title('Timing Difference vs Pitch Speed')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_flexion_timing_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_timing_statistics(timing_data):
    """分析時序統計"""
    print("\n=== 軀幹屈曲時序分析 ===")
    
    clean_data = timing_data.dropna(subset=['time_diff_br', 'max_flexion_angle'])
    
    print(f"\n樣本數: {len(clean_data)}")
    print(f"最大屈曲時間與球釋放時間差異:")
    print(f"  平均: {clean_data['time_diff_br'].mean():.3f} 秒")
    print(f"  標準差: {clean_data['time_diff_br'].std():.3f} 秒")
    print(f"  範圍: {clean_data['time_diff_br'].min():.3f} 到 {clean_data['time_diff_br'].max():.3f} 秒")
    
    # 計算在球釋放前後發生最大屈曲的比例
    before_br = (clean_data['time_diff_br'] < 0).sum()
    after_br = (clean_data['time_diff_br'] > 0).sum()
    at_br = (np.abs(clean_data['time_diff_br']) < 0.01).sum()  # 10ms內算作同時
    
    print(f"\n最大屈曲發生時機:")
    print(f"  球釋放前: {before_br} ({before_br/len(clean_data)*100:.1f}%)")
    print(f"  球釋放時: {at_br} ({at_br/len(clean_data)*100:.1f}%)")
    print(f"  球釋放後: {after_br} ({after_br/len(clean_data)*100:.1f}%)")
    
    # 分析最大屈曲與球釋放時屈曲的關係
    clean_comp = timing_data.dropna(subset=['max_flexion_angle', 'torso_flexion_at_br'])
    
    print(f"\n最大屈曲 vs 球釋放時屈曲:")
    print(f"  最大屈曲角度平均: {clean_comp['max_flexion_angle'].mean():.1f} ± {clean_comp['max_flexion_angle'].std():.1f} deg")
    print(f"  球釋放時屈曲平均: {clean_comp['torso_flexion_at_br'].mean():.1f} ± {clean_comp['torso_flexion_at_br'].std():.1f} deg")
    
    # 計算比例
    ratio = clean_comp['max_flexion_angle'] / clean_comp['torso_flexion_at_br']
    ratio_clean = ratio[np.isfinite(ratio)]
    print(f"  最大/球釋放比例: {ratio_clean.mean():.2f} ± {ratio_clean.std():.2f}")
    
    # 相關性分析
    r_timing, p_timing = stats.pearsonr(clean_data['time_diff_br'], clean_data['pitch_speed_mph'])
    print(f"\n時序與球速相關性:")
    print(f"  相關係數: r = {r_timing:.3f}")
    print(f"  顯著性: p = {p_timing:.4f}")
    
    return clean_data

def main():
    """主函數"""
    print("開始分析軀幹屈曲時序關係...")
    
    # 載入數據
    data = load_data()
    
    # 分析軀幹屈曲時序
    timing_data = analyze_trunk_flexion_timing(data)
    
    # 創建視覺化
    create_timing_visualization(timing_data)
    
    # 分析統計
    stats_data = analyze_timing_statistics(timing_data)
    
    print("\n分析完成！")
    return timing_data, stats_data

if __name__ == "__main__":
    timing_data, stats_data = main() 