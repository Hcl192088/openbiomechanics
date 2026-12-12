import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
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

def calculate_trunk_pelvis_metrics(data):
    """計算每個投球的軀幹屈曲與骨盆前傾相關指標"""
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        
        # 軀幹前傾角度 (torso_angle_x, 正值為屈曲/前傾)
        torso_flexion = group['torso_angle_x'].dropna()
        
        # 骨盆前傾角度 (pelvis_angle_x, 正值為前傾)
        pelvis_anterior_tilt = group['pelvis_angle_x'].dropna()
        
        # 如果數據足夠，計算各種指標
        if len(torso_flexion) > 10 and len(pelvis_anterior_tilt) > 10:
            # 最大軀幹屈曲角度
            max_torso_flexion = np.max(torso_flexion)
            
            # 最大骨盆前傾角度
            max_pelvis_anterior_tilt = np.max(pelvis_anterior_tilt)
            
            # 平均軀幹屈曲角度
            mean_torso_flexion = np.mean(torso_flexion)
            
            # 平均骨盆前傾角度
            mean_pelvis_anterior_tilt = np.mean(pelvis_anterior_tilt)
            
            # 找到特定時間點的數據
            # 落地時間點 (fp_100_time)
            fp_time = group['fp_100_time'].iloc[0]
            
            # 獲取落地時的軀幹屈曲和骨盆前傾角度
            if not pd.isna(fp_time):
                time_diff = np.abs(group['time'] - fp_time)
                fp_idx = np.argmin(time_diff)
                
                torso_flexion_fp = group['torso_angle_x'].iloc[fp_idx]
                pelvis_anterior_tilt_fp = group['pelvis_angle_x'].iloc[fp_idx]
            else:
                torso_flexion_fp = np.nan
                pelvis_anterior_tilt_fp = np.nan
            
            # 球釋放時間點 (BR_time)
            br_time = group['BR_time'].iloc[0]
            
            # 獲取球釋放時的軀幹屈曲和骨盆前傾角度
            if not pd.isna(br_time):
                time_diff = np.abs(group['time'] - br_time)
                br_idx = np.argmin(time_diff)
                
                torso_flexion_br = group['torso_angle_x'].iloc[br_idx]
                pelvis_anterior_tilt_br = group['pelvis_angle_x'].iloc[br_idx]
            else:
                torso_flexion_br = np.nan
                pelvis_anterior_tilt_br = np.nan
            
            # 計算軀幹與骨盆之間的角度差異（相對屈曲）
            if len(torso_flexion) == len(pelvis_anterior_tilt):
                trunk_pelvis_relative_flexion = torso_flexion - pelvis_anterior_tilt
                max_relative_flexion = np.max(trunk_pelvis_relative_flexion)
                mean_relative_flexion = np.mean(trunk_pelvis_relative_flexion)
            else:
                max_relative_flexion = np.nan
                mean_relative_flexion = np.nan
            
            results.append({
                'session_pitch': session_pitch,
                'pitch_speed_mph': pitch_speed,
                'max_torso_flexion': max_torso_flexion,
                'max_pelvis_anterior_tilt': max_pelvis_anterior_tilt,
                'mean_torso_flexion': mean_torso_flexion,
                'mean_pelvis_anterior_tilt': mean_pelvis_anterior_tilt,
                'torso_flexion_fp': torso_flexion_fp,
                'pelvis_anterior_tilt_fp': pelvis_anterior_tilt_fp,
                'torso_flexion_br': torso_flexion_br,
                'pelvis_anterior_tilt_br': pelvis_anterior_tilt_br,
                'max_relative_flexion': max_relative_flexion,
                'mean_relative_flexion': mean_relative_flexion
            })
    
    return pd.DataFrame(results)

def analyze_trunk_pelvis_correlation(metrics_data):
    """分析軀幹屈曲與骨盆前傾的相關性"""
    print("\n=== 軀幹屈曲與骨盆前傾關聯性分析 ===")
    
    # 定義要分析的指標對
    correlation_pairs = [
        ('max_torso_flexion', 'max_pelvis_anterior_tilt', '最大軀幹屈曲 vs 最大骨盆前傾'),
        ('mean_torso_flexion', 'mean_pelvis_anterior_tilt', '平均軀幹屈曲 vs 平均骨盆前傾'),
        ('torso_flexion_fp', 'pelvis_anterior_tilt_fp', '落地時軀幹屈曲 vs 落地時骨盆前傾'),
        ('torso_flexion_br', 'pelvis_anterior_tilt_br', '球釋放時軀幹屈曲 vs 球釋放時骨盆前傾')
    ]
    
    correlation_results = {}
    
    for var1, var2, description in correlation_pairs:
        # 移除缺失值
        clean_data = metrics_data[[var1, var2, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:  # 確保有足夠數據
            # 計算軀幹屈曲與骨盆前傾的相關性
            r_trunk_pelvis, p_trunk_pelvis = stats.pearsonr(clean_data[var1], clean_data[var2])
            
            # 計算與球速的相關性
            r_trunk_speed, p_trunk_speed = stats.pearsonr(clean_data[var1], clean_data['pitch_speed_mph'])
            r_pelvis_speed, p_pelvis_speed = stats.pearsonr(clean_data[var2], clean_data['pitch_speed_mph'])
            
            correlation_results[f"{var1}_{var2}"] = {
                'description': description,
                'trunk_pelvis_correlation': r_trunk_pelvis,
                'trunk_pelvis_p_value': p_trunk_pelvis,
                'trunk_speed_correlation': r_trunk_speed,
                'trunk_speed_p_value': p_trunk_speed,
                'pelvis_speed_correlation': r_pelvis_speed,
                'pelvis_speed_p_value': p_pelvis_speed,
                'sample_size': len(clean_data),
                'trunk_mean': clean_data[var1].mean(),
                'trunk_std': clean_data[var1].std(),
                'pelvis_mean': clean_data[var2].mean(),
                'pelvis_std': clean_data[var2].std()
            }
            
            # 判斷顯著性
            def get_significance(p_value):
                if p_value < 0.001:
                    return "極顯著"
                elif p_value < 0.01:
                    return "高度顯著"
                elif p_value < 0.05:
                    return "顯著"
                else:
                    return "不顯著"
            
            # 判斷相關強度
            def get_strength(r):
                if abs(r) < 0.1:
                    return "極弱"
                elif abs(r) < 0.3:
                    return "弱"
                elif abs(r) < 0.5:
                    return "中等"
                elif abs(r) < 0.7:
                    return "強"
                else:
                    return "極強"
            
            print(f"\n{description}:")
            print(f"  軀幹-骨盆相關性: r = {r_trunk_pelvis:.3f} ({get_strength(r_trunk_pelvis)}相關)")
            print(f"  顯著性: p = {p_trunk_pelvis:.4f} ({get_significance(p_trunk_pelvis)})")
            print(f"  軀幹與球速相關性: r = {r_trunk_speed:.3f} ({get_significance(p_trunk_speed)})")
            print(f"  骨盆與球速相關性: r = {r_pelvis_speed:.3f} ({get_significance(p_pelvis_speed)})")
            print(f"  樣本數: {len(clean_data)}")
            print(f"  軀幹屈曲平均: {clean_data[var1].mean():.1f} ± {clean_data[var1].std():.1f} deg")
            print(f"  骨盆前傾平均: {clean_data[var2].mean():.1f} ± {clean_data[var2].std():.1f} deg")
    
    return correlation_results

def create_trunk_pelvis_visualizations(metrics_data, correlation_results, combined_data):
    """創建軀幹屈曲與骨盆前傾關聯性視覺化圖表"""
    # 設定圖表樣式
    plt.style.use('default')
    
    # 創建多子圖
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Trunk Flexion vs Pelvis Anterior Tilt Correlation Analysis', 
                 fontsize=16, fontweight='bold')
    
    # 定義要視覺化的指標對
    plot_pairs = [
        ('max_torso_flexion', 'max_pelvis_anterior_tilt', 'Maximum Values'),
        ('rear_hip_extension_br', 'pelvis_anterior_tilt_br', 'Rear Hip Extension vs Pelvis Tilt (BR)'),
        ('torso_flexion_fp', 'pelvis_anterior_tilt_fp', 'At Foot Plant'),
        ('torso_flexion_br', 'pelvis_anterior_tilt_br', 'At Ball Release')
    ]
    
    for i, (var1, var2, title) in enumerate(plot_pairs):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        
        # 選擇適當的數據集
        if i == 1:  # 後腿伸展圖使用combined_data
            data_to_use = combined_data
        else:
            data_to_use = metrics_data
        
        # 移除缺失值
        clean_data = data_to_use[[var1, var2, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:
            # 創建散點圖，顏色代表球速
            scatter = ax.scatter(clean_data[var1], clean_data[var2], 
                               c=clean_data['pitch_speed_mph'], 
                               cmap='viridis', alpha=0.6, s=50)
            
            # 添加趨勢線
            z = np.polyfit(clean_data[var1], clean_data[var2], 1)
            p = np.poly1d(z)
            ax.plot(clean_data[var1], p(clean_data[var1]), 
                   "r--", alpha=0.8, linewidth=2)
            
            # 計算相關係數
            r, p_val = stats.pearsonr(clean_data[var1], clean_data[var2])
            
            # 添加相關性文字
            ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p_val:.4f}', 
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # 設定軸標籤
            if i == 1:  # 後腿伸展圖
                ax.set_xlabel('Rear Hip Extension (deg)')
                ax.set_ylabel('Pelvis Anterior Tilt (deg)')
            else:
                ax.set_xlabel('Trunk Flexion (deg)')
                ax.set_ylabel('Pelvis Anterior Tilt (deg)')
            
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            
            # 添加顏色條
            if i == 1:  # 只在右上角添加一個顏色條
                cbar = plt.colorbar(scatter, ax=ax)
                cbar.set_label('Pitch Speed (mph)')
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_pelvis_flexion_correlation.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def analyze_rear_leg_extension_relationship(data, metrics_data):
    """分析後腿伸展與軀幹屈曲、骨盆前傾的關係"""
    print("\n=== 後腿伸展與軀幹屈曲、骨盆前傾關係分析 ===")
    
    # 計算後腿伸展指標
    rear_leg_results = []
    
    for session_pitch, group in data.groupby('session_pitch'):
        # 後腿髖關節伸展 (rear_hip_angle_x)
        rear_hip_extension = group['rear_hip_angle_x'].dropna()
        
        # 後腿膝關節伸展 (rear_knee_angle_x) 
        rear_knee_extension = group['rear_knee_angle_x'].dropna()
        
        if len(rear_hip_extension) > 10 and len(rear_knee_extension) > 10:
            # 落地時和球釋放時的後腿角度
            fp_time = group['fp_100_time'].iloc[0]
            br_time = group['BR_time'].iloc[0]
            
            # 落地時後腿伸展
            if not pd.isna(fp_time):
                time_diff = np.abs(group['time'] - fp_time)
                fp_idx = np.argmin(time_diff)
                rear_hip_extension_fp = group['rear_hip_angle_x'].iloc[fp_idx]
                rear_knee_extension_fp = group['rear_knee_angle_x'].iloc[fp_idx]
            else:
                rear_hip_extension_fp = np.nan
                rear_knee_extension_fp = np.nan
            
            # 球釋放時後腿伸展  
            if not pd.isna(br_time):
                time_diff = np.abs(group['time'] - br_time)
                br_idx = np.argmin(time_diff)
                rear_hip_extension_br = group['rear_hip_angle_x'].iloc[br_idx]
                rear_knee_extension_br = group['rear_knee_angle_x'].iloc[br_idx]
            else:
                rear_hip_extension_br = np.nan
                rear_knee_extension_br = np.nan
            
            rear_leg_results.append({
                'session_pitch': session_pitch,
                'rear_hip_extension_fp': rear_hip_extension_fp,
                'rear_knee_extension_fp': rear_knee_extension_fp,
                'rear_hip_extension_br': rear_hip_extension_br,
                'rear_knee_extension_br': rear_knee_extension_br
            })
    
    rear_leg_df = pd.DataFrame(rear_leg_results)
    
    # 合併數據
    combined_data = metrics_data.merge(rear_leg_df, on='session_pitch', how='inner')
    
    # 分析後腿伸展與軀幹屈曲的關係
    rear_leg_metrics = [
        ('rear_hip_extension_fp', '落地時後髖伸展'),
        ('rear_knee_extension_fp', '落地時後膝伸展'),
        ('rear_hip_extension_br', '球釋放時後髖伸展'),
        ('rear_knee_extension_br', '球釋放時後膝伸展')
    ]
    
    trunk_pelvis_metrics = [
        ('torso_flexion_fp', '落地時軀幹屈曲'),
        ('pelvis_anterior_tilt_fp', '落地時骨盆前傾'),
        ('torso_flexion_br', '球釋放時軀幹屈曲'),
        ('pelvis_anterior_tilt_br', '球釋放時骨盆前傾')
    ]
    
    print("\n後腿伸展與軀幹/骨盆角度相關性:")
    for rear_metric, rear_name in rear_leg_metrics:
        for trunk_metric, trunk_name in trunk_pelvis_metrics:
            clean_data = combined_data[[rear_metric, trunk_metric]].dropna()
            
            if len(clean_data) > 10:
                r, p_value = stats.pearsonr(clean_data[rear_metric], clean_data[trunk_metric])
                
                if abs(r) > 0.2 and p_value < 0.05:  # 只顯示有意義的相關性
                    print(f"  {rear_name} vs {trunk_name}: r = {r:.3f}, p = {p_value:.4f}")
    
    return combined_data

def analyze_trunk_flexion_speed_correlation(metrics_data):
    """分析軀幹屈曲與球速的相關性"""
    print("\n=== 軀幹屈曲與球速相關性分析 ===")
    
    # 定義軟幹屈曲指標
    trunk_metrics = [
        ('max_torso_flexion', '最大軀幹屈曲'),
        ('mean_torso_flexion', '平均軀幹屈曲'),
        ('torso_flexion_fp', '落地時軀幹屈曲'),
        ('torso_flexion_br', '球釋放時軀幹屈曲')
    ]
    
    trunk_speed_results = {}
    
    for metric, name in trunk_metrics:
        # 移除缺失值
        clean_data = metrics_data[[metric, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:
            # Pearson相關係數
            r, p_value = stats.pearsonr(clean_data[metric], clean_data['pitch_speed_mph'])
            
            trunk_speed_results[metric] = {
                'name': name,
                'correlation': r,
                'p_value': p_value,
                'sample_size': len(clean_data),
                'mean_angle': clean_data[metric].mean(),
                'std_angle': clean_data[metric].std()
            }
            
            # 判斷顯著性
            def get_significance(p_value):
                if p_value < 0.001:
                    return "極顯著"
                elif p_value < 0.01:
                    return "高度顯著"
                elif p_value < 0.05:
                    return "顯著"
                else:
                    return "不顯著"
            
            # 判斷相關強度
            def get_strength(r):
                if abs(r) < 0.1:
                    return "極弱"
                elif abs(r) < 0.3:
                    return "弱"
                elif abs(r) < 0.5:
                    return "中等"
                elif abs(r) < 0.7:
                    return "強"
                else:
                    return "極強"
            
            print(f"\n{name}與球速:")
            print(f"  相關係數: r = {r:.3f} ({get_strength(r)}相關)")
            print(f"  顯著性: p = {p_value:.4f} ({get_significance(p_value)})")
            print(f"  樣本數: {len(clean_data)}")
            print(f"  角度平均: {clean_data[metric].mean():.1f} ± {clean_data[metric].std():.1f} deg")
    
    return trunk_speed_results

def main():
    """主函數"""
    print("開始分析軀幹屈曲與骨盆前傾的關聯性...")
    
    # 載入數據
    data = load_data()
    
    # 計算軀幹屈曲與骨盆前傾指標
    metrics_data = calculate_trunk_pelvis_metrics(data)
    
    # 分析軀幹屈曲與骨盆前傾的相關性
    correlation_results = analyze_trunk_pelvis_correlation(metrics_data)
    
    # 分析後腿伸展關係（根據你的猜測）
    combined_data = analyze_rear_leg_extension_relationship(data, metrics_data)
    
    # 創建視覺化圖表
    create_trunk_pelvis_visualizations(metrics_data, correlation_results, combined_data)
    
    # 分析軀幹屈曲與球速的相關性
    trunk_speed_results = analyze_trunk_flexion_speed_correlation(metrics_data)
    
    print("\n分析完成！")
    return metrics_data, correlation_results, combined_data, trunk_speed_results

if __name__ == "__main__":
    metrics_data, correlation_results, combined_data, trunk_speed_results = main() 