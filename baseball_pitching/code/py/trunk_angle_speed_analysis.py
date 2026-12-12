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
plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']  # 使用系統支援的字體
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

def calculate_trunk_angle_metrics(data):
    """計算每個投球的軋幹角度指標"""
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        
        # 軋幹旋轉角度 (torso_angle_z 為軸向旋轉，正值為向右旋轉)
        torso_rotation_angles = group['torso_angle_z'].dropna()
        
        # 軋幹屈曲角度 (torso_angle_x 為前後屈曲，正值為前屈)
        torso_flexion_angles = group['torso_angle_x'].dropna()
        
        # 軋幹側屈角度 (torso_angle_y 為左右側屈)
        torso_lateral_flex_angles = group['torso_angle_y'].dropna()
        
        # 髖旋轉角度 (pelvis_angle_z)
        pelvis_rotation_angles = group['pelvis_angle_z'].dropna()
        
        # 肩髖分離角度 (直接使用torso_pelvis_angle_z)
        shoulder_hip_separation_angles = group['torso_pelvis_angle_z'].dropna()
        
        # 肩膀旋轉角度 (用於比較) - 修正：使用正確的計算方法
        if len(torso_rotation_angles) > 10:
            # 落地時間點 (fp_100_time)
            fp_time = group['fp_100_time'].iloc[0]
            # 球釋放時間點 (BR_time)
            br_time = group['BR_time'].iloc[0]
            
            # 計算最大值和最小值
            max_torso_rotation = np.max(torso_rotation_angles)
            min_torso_rotation = np.min(torso_rotation_angles)
            torso_rotation_range = max_torso_rotation - min_torso_rotation
            
            # 獲取特定時間點的角度
            # 落地時軋幹角度
            if not pd.isna(fp_time):
                time_diff = np.abs(group['time'] - fp_time)
                fp_idx = np.argmin(time_diff)
                torso_rotation_fp = group['torso_angle_z'].iloc[fp_idx]
                torso_flexion_fp = group['torso_angle_x'].iloc[fp_idx]
                pelvis_rotation_fp = group['pelvis_angle_z'].iloc[fp_idx]
            else:
                torso_rotation_fp = np.nan
                torso_flexion_fp = np.nan
                pelvis_rotation_fp = np.nan
            
            # 球釋放時軋幹角度
            if not pd.isna(br_time):
                time_diff = np.abs(group['time'] - br_time)
                br_idx = np.argmin(time_diff)
                torso_rotation_br = group['torso_angle_z'].iloc[br_idx]
                torso_flexion_br = group['torso_angle_x'].iloc[br_idx]
                pelvis_rotation_br = group['pelvis_angle_z'].iloc[br_idx]
            else:
                torso_rotation_br = np.nan
                torso_flexion_br = np.nan
                pelvis_rotation_br = np.nan
            
            # 計算肩髖分離 (直接使用torso_pelvis_angle_z)
            if not pd.isna(fp_time):
                shoulder_hip_separation_fp = group['torso_pelvis_angle_z'].iloc[fp_idx]
            else:
                shoulder_hip_separation_fp = np.nan
                
            if not pd.isna(br_time):
                shoulder_hip_separation_br = group['torso_pelvis_angle_z'].iloc[br_idx]
            else:
                shoulder_hip_separation_br = np.nan
            
            # 最大肩髖分離 (直接使用torso_pelvis_angle_z的最大絕對值)
            if len(shoulder_hip_separation_angles) > 0:
                max_shoulder_hip_separation = np.max(np.abs(shoulder_hip_separation_angles))
            else:
                max_shoulder_hip_separation = np.nan
            
            # 自計算的肩髖分離用於比較 - 修正：使用 pelvis - torso
            if not pd.isna(fp_time):
                pelvis_fp = group['pelvis_angle_z'].iloc[fp_idx]
                torso_fp = group['torso_angle_z'].iloc[fp_idx]
                self_calculated_separation_fp = pelvis_fp - torso_fp
            else:
                self_calculated_separation_fp = np.nan
                
            if not pd.isna(br_time):
                pelvis_br = group['pelvis_angle_z'].iloc[br_idx]
                torso_br = group['torso_angle_z'].iloc[br_idx]
                self_calculated_separation_br = pelvis_br - torso_br
            else:
                self_calculated_separation_br = np.nan
                
            # 最大值計算 - 修正：使用 pelvis - torso
            pelvis_all = group['pelvis_angle_z'].dropna()
            torso_all = group['torso_angle_z'].dropna()
            if len(pelvis_all) == len(torso_all) and len(pelvis_all) > 0:
                max_self_calculated = np.max(pelvis_all - torso_all)
            else:
                max_self_calculated = np.nan

            results.append({
                'session_pitch': session_pitch,
                'pitch_speed_mph': pitch_speed,
                'max_torso_rotation': max_torso_rotation,
                'min_torso_rotation': min_torso_rotation,
                'torso_rotation_range': torso_rotation_range,
                'torso_rotation_fp': torso_rotation_fp,
                'torso_rotation_br': torso_rotation_br,
                'torso_flexion_fp': torso_flexion_fp,
                'torso_flexion_br': torso_flexion_br,
                'pelvis_rotation_fp': pelvis_rotation_fp,
                'pelvis_rotation_br': pelvis_rotation_br,
                'shoulder_hip_separation_fp': shoulder_hip_separation_fp,
                'shoulder_hip_separation_br': shoulder_hip_separation_br,
                'max_shoulder_hip_separation': max_shoulder_hip_separation,
                'self_calculated_separation_fp': self_calculated_separation_fp,
                'self_calculated_separation_br': self_calculated_separation_br,
                'max_self_calculated': max_self_calculated
            })
    
    return pd.DataFrame(results)

def analyze_trunk_closure(angle_data):
    """分析軋幹是否更緊閉 - 重點關注軋幹旋轉角度"""
    print("\n=== 軋幹緊閉程度與球速關係分析 ===")
    
    # 定義軋幹角度指標
    trunk_metrics = [
        ('torso_rotation_fp', '落地時軋幹旋轉'),
        ('torso_rotation_br', '球釋放時軋幹旋轉'),
        ('torso_rotation_range', '軋幹旋轉範圍'),
        ('max_torso_rotation', '最大軋幹旋轉'),
        ('min_torso_rotation', '最小軋幹旋轉'),
        ('pelvis_rotation_fp', '落地時髖旋轉'),
        ('pelvis_rotation_br', '球釋放時髖旋轉'),
        ('shoulder_hip_separation_fp', '落地時肩髖分離'),
        ('shoulder_hip_separation_br', '球釋放時肩髖分離'),
        ('max_shoulder_hip_separation', '最大肩髖分離')
    ]
    
    correlation_results = {}
    
    for metric, name in trunk_metrics:
        # 移除缺失值
        clean_data = angle_data[[metric, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:
            # Pearson相關係數
            r, p_value = stats.pearsonr(clean_data[metric], clean_data['pitch_speed_mph'])
            
            correlation_results[metric] = {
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
    
    return correlation_results

def speed_group_comparison(angle_data):
    """比較高低球速組的軋幹角度差異"""
    print("\n=== 高低球速組軋幹角度比較 ===")
    
    # 以90mph為界線分組
    high_speed = angle_data[angle_data['pitch_speed_mph'] >= 90]
    low_speed = angle_data[angle_data['pitch_speed_mph'] < 90]
    
    print(f"高速組 (≥90mph): {len(high_speed)} 筆數據")
    print(f"低速組 (<90mph): {len(low_speed)} 筆數據")
    
    trunk_metrics = [
        ('torso_rotation_fp', '落地時軋幹旋轉'),
        ('torso_rotation_br', '球釋放時軋幹旋轉'),
        ('torso_rotation_range', '軋幹旋轉範圍'),
        ('max_torso_rotation', '最大軋幹旋轉'),
        ('min_torso_rotation', '最小軋幹旋轉'),
        ('pelvis_rotation_fp', '落地時髖旋轉'),
        ('pelvis_rotation_br', '球釋放時髖旋轉'),
        ('shoulder_hip_separation_fp', '落地時肩髖分離'),
        ('shoulder_hip_separation_br', '球釋放時肩髖分離'),
        ('max_shoulder_hip_separation', '最大肩髖分離')
    ]
    
    comparison_results = {}
    
    for metric, name in trunk_metrics:
        if len(high_speed) > 5 and len(low_speed) > 5:
            high_values = high_speed[metric].dropna()
            low_values = low_speed[metric].dropna()
            
            if len(high_values) > 5 and len(low_values) > 5:
                # t檢定
                t_stat, p_value = stats.ttest_ind(high_values, low_values)
                
                comparison_results[metric] = {
                    'name': name,
                    'high_mean': high_values.mean(),
                    'high_std': high_values.std(),
                    'low_mean': low_values.mean(),
                    'low_std': low_values.std(),
                    'difference': high_values.mean() - low_values.mean(),
                    't_stat': t_stat,
                    'p_value': p_value
                }
                
                print(f"\n{name}:")
                print(f"  高速組: {high_values.mean():.1f} ± {high_values.std():.1f} deg")
                print(f"  低速組: {low_values.mean():.1f} ± {low_values.std():.1f} deg")
                print(f"  差異: {high_values.mean() - low_values.mean():.1f} deg")
                print(f"  t檢定: t = {t_stat:.3f}, p = {p_value:.4f}")
                
                if p_value < 0.05:
                    if high_values.mean() > low_values.mean():
                        print(f"  結論: 高速組顯著更大")
                    else:
                        print(f"  結論: 高速組顯著更小")
                else:
                    print(f"  結論: 高低速組間無顯著差異")
    
    return comparison_results

def create_trunk_angle_visualizations(angle_data, correlation_results, comparison_results):
    """創建軋幹角度視覺化圖表"""
    
    # 創建散點圖
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Trunk Angle vs Pitch Speed Analysis', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('torso_rotation_fp', 'Foot Plant Trunk Rotation'),
        ('torso_rotation_br', 'Ball Release Trunk Rotation'),
        ('pelvis_rotation_fp', 'Foot Plant Hip Rotation'),
        ('pelvis_rotation_br', 'Ball Release Hip Rotation'),
        ('shoulder_hip_separation_fp', 'Foot Plant Shoulder-Hip Sep'),
        ('max_shoulder_hip_separation', 'Maximum Shoulder-Hip Sep')
    ]
    
    for i, (metric, title) in enumerate(metrics_to_plot):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        # 移除缺失值
        clean_data = angle_data[[metric, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:
            # 散點圖
            ax.scatter(clean_data[metric], clean_data['pitch_speed_mph'], 
                      alpha=0.6, s=50, color='steelblue')
            
            # 添加趨勢線
            z = np.polyfit(clean_data[metric], clean_data['pitch_speed_mph'], 1)
            p = np.poly1d(z)
            ax.plot(clean_data[metric], p(clean_data[metric]), 
                   "r--", alpha=0.8, linewidth=2)
            
            # 獲取相關性結果
            if metric in correlation_results:
                r = correlation_results[metric]['correlation']
                p_val = correlation_results[metric]['p_value']
                
                ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p_val:.4f}', 
                       transform=ax.transAxes, fontsize=10,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_xlabel(f'{title} (degrees)')
            ax.set_ylabel('Pitch Speed (mph)')
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_angle_speed_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 創建比較柱狀圖
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 選擇重要的指標進行比較
    important_metrics = [
        ('torso_rotation_fp', 'FP Trunk Rotation'),
        ('torso_rotation_br', 'BR Trunk Rotation'),
        ('shoulder_hip_separation_fp', 'FP Shoulder-Hip Sep'),
        ('shoulder_hip_separation_br', 'BR Shoulder-Hip Sep'),
        ('pelvis_rotation_fp', 'FP Hip Rotation'),
        ('pelvis_rotation_br', 'BR Hip Rotation')
    ]
    
    x_pos = np.arange(len(important_metrics))
    high_means = []
    low_means = []
    differences = []
    
    for metric, _ in important_metrics:
        if metric in comparison_results:
            high_means.append(comparison_results[metric]['high_mean'])
            low_means.append(comparison_results[metric]['low_mean'])
            differences.append(comparison_results[metric]['difference'])
        else:
            high_means.append(0)
            low_means.append(0)
            differences.append(0)
    
    width = 0.35
    ax.bar(x_pos - width/2, high_means, width, label='High Speed (≥90mph)', color='red', alpha=0.7)
    ax.bar(x_pos + width/2, low_means, width, label='Low Speed (<90mph)', color='blue', alpha=0.7)
    
    ax.set_xlabel('Trunk Angle Metrics')
    ax.set_ylabel('Angle (degrees)')
    ax.set_title('High vs Low Speed Group Trunk Angle Comparison')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([title for _, title in important_metrics], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/trunk_angle_group_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def compare_calculation_methods(angle_data):
    """比較自計算與直接數據的差異"""
    print("\n=== 比較兩種肩髖分離計算方法 ===")
    
    # 打印前5筆數據
    print("\n前5筆數據比較:")
    print("session_pitch | 直接數據(FP) | 自計算(FP) | 直接數據(BR) | 自計算(BR) | 直接數據(Max) | 自計算(Max)")
    print("-" * 90)
    
    for i in range(min(5, len(angle_data))):
        row = angle_data.iloc[i]
        print(f"{row['session_pitch']:<12} | {row['shoulder_hip_separation_fp']:8.1f} | {row['self_calculated_separation_fp']:8.1f} | "
              f"{row['shoulder_hip_separation_br']:8.1f} | {row['self_calculated_separation_br']:8.1f} | "
              f"{row['max_shoulder_hip_separation']:8.1f} | {row['max_self_calculated']:8.1f}")
    
    # 計算相關性
    clean_data_fp = angle_data[['shoulder_hip_separation_fp', 'self_calculated_separation_fp']].dropna()
    clean_data_br = angle_data[['shoulder_hip_separation_br', 'self_calculated_separation_br']].dropna()
    clean_data_max = angle_data[['max_shoulder_hip_separation', 'max_self_calculated']].dropna()
    
    if len(clean_data_fp) > 0:
        r_fp, p_fp = stats.pearsonr(clean_data_fp['shoulder_hip_separation_fp'], 
                                   clean_data_fp['self_calculated_separation_fp'])
        print(f"\n落地時相關性: r = {r_fp:.3f}, p = {p_fp:.4f}")
        
    if len(clean_data_br) > 0:
        r_br, p_br = stats.pearsonr(clean_data_br['shoulder_hip_separation_br'], 
                                   clean_data_br['self_calculated_separation_br'])
        print(f"球釋放時相關性: r = {r_br:.3f}, p = {p_br:.4f}")
        
    if len(clean_data_max) > 0:
        r_max, p_max = stats.pearsonr(clean_data_max['max_shoulder_hip_separation'], 
                                     clean_data_max['max_self_calculated'])
        print(f"最大值相關性: r = {r_max:.3f}, p = {p_max:.4f}")
    
    # 創建比較圖
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Comparison: Direct vs Self-Calculated Shoulder-Hip Separation', fontsize=16, fontweight='bold')
    
    # 落地時比較
    if len(clean_data_fp) > 0:
        axes[0].scatter(clean_data_fp['shoulder_hip_separation_fp'], 
                       clean_data_fp['self_calculated_separation_fp'], alpha=0.6)
        axes[0].plot([clean_data_fp['shoulder_hip_separation_fp'].min(), clean_data_fp['shoulder_hip_separation_fp'].max()],
                     [clean_data_fp['shoulder_hip_separation_fp'].min(), clean_data_fp['shoulder_hip_separation_fp'].max()],
                     'r--', alpha=0.8)
        axes[0].set_xlabel('Direct Data (degrees)')
        axes[0].set_ylabel('Self-Calculated (degrees)')
        axes[0].set_title('Foot Plant')
        axes[0].text(0.05, 0.95, f'r = {r_fp:.3f}', transform=axes[0].transAxes, 
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        axes[0].grid(True, alpha=0.3)
    
    # 球釋放時比較
    if len(clean_data_br) > 0:
        axes[1].scatter(clean_data_br['shoulder_hip_separation_br'], 
                       clean_data_br['self_calculated_separation_br'], alpha=0.6)
        axes[1].plot([clean_data_br['shoulder_hip_separation_br'].min(), clean_data_br['shoulder_hip_separation_br'].max()],
                     [clean_data_br['shoulder_hip_separation_br'].min(), clean_data_br['shoulder_hip_separation_br'].max()],
                     'r--', alpha=0.8)
        axes[1].set_xlabel('Direct Data (degrees)')
        axes[1].set_ylabel('Self-Calculated (degrees)')
        axes[1].set_title('Ball Release')
        axes[1].text(0.05, 0.95, f'r = {r_br:.3f}', transform=axes[1].transAxes, 
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        axes[1].grid(True, alpha=0.3)
    
    # 最大值比較
    if len(clean_data_max) > 0:
        axes[2].scatter(clean_data_max['max_shoulder_hip_separation'], 
                       clean_data_max['max_self_calculated'], alpha=0.6)
        axes[2].plot([clean_data_max['max_shoulder_hip_separation'].min(), clean_data_max['max_shoulder_hip_separation'].max()],
                     [clean_data_max['max_shoulder_hip_separation'].min(), clean_data_max['max_shoulder_hip_separation'].max()],
                     'r--', alpha=0.8)
        axes[2].set_xlabel('Direct Data (degrees)')
        axes[2].set_ylabel('Self-Calculated (degrees)')
        axes[2].set_title('Maximum')
        axes[2].text(0.05, 0.95, f'r = {r_max:.3f}', transform=axes[2].transAxes, 
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('imgs/calculation_method_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函數"""
    print("開始分析軋幹角度與球速的關係...")
    
    # 載入數據
    data = load_data()
    
    # 計算軋幹角度指標
    angle_data = calculate_trunk_angle_metrics(data)
    
    # 分析軋幹緊閉程度
    correlation_results = analyze_trunk_closure(angle_data)
    
    # 速度組比較
    comparison_results = speed_group_comparison(angle_data)
    
    # 創建視覺化
    create_trunk_angle_visualizations(angle_data, correlation_results, comparison_results)
    
    # 保存結果
    angle_data.to_csv('data/trunk_angle_analysis.csv', index=False)
    print("\n分析完成！結果已保存到 trunk_angle_analysis.csv")
    
    # 比較兩種計算方法
    compare_calculation_methods(angle_data)
    
    return angle_data, correlation_results, comparison_results

if __name__ == "__main__":
    angle_data, correlation_results, comparison_results = main() 