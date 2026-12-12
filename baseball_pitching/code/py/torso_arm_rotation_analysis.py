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
    """載入關節角度速度數據和球速數據"""
    # 讀取關節角度速度數據
    joint_velos = pd.read_csv('data/full_sig/joint_velos.csv')
    
    # 讀取元數據（包含球速）
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_velos.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                            on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"載入數據完成，共 {len(data)} 筆記錄")
    print(f"包含 {data['session_pitch'].nunique()} 個不同的投球")
    
    return data

def calculate_rotation_peaks(data):
    """計算每個投球的軀幹和手臂旋轉峰值"""
    results = []
    
    # 按投球分組處理
    for session_pitch, group in data.groupby('session_pitch'):
        pitch_speed = group['pitch_speed_mph'].iloc[0]
        
        # 軀幹旋轉速度峰值 (torso_velo_z 為軸向旋轉)
        torso_rotation_peak = np.max(np.abs(group['torso_velo_z'].dropna()))
        
        # 手臂(肩膀)旋轉速度峰值 (shoulder_velo_z 為軸向旋轉)
        shoulder_rotation_peak = np.max(np.abs(group['shoulder_velo_z'].dropna()))
        
        # 手肘旋轉速度峰值 (elbow_velo_z 為前臂旋轉)
        elbow_rotation_peak = np.max(np.abs(group['elbow_velo_z'].dropna()))
        
        # 手腕旋轉速度峰值
        wrist_rotation_peak = np.max(np.abs(group['wrist_velo_z'].dropna()))
        
        # 骨盆旋轉速度峰值（用於比較）
        pelvis_rotation_peak = np.max(np.abs(group['pelvis_velo_z'].dropna()))
        
        results.append({
            'session_pitch': session_pitch,
            'pitch_speed_mph': pitch_speed,
            'torso_rotation_peak': torso_rotation_peak,
            'shoulder_rotation_peak': shoulder_rotation_peak,
            'elbow_rotation_peak': elbow_rotation_peak,
            'wrist_rotation_peak': wrist_rotation_peak,
            'pelvis_rotation_peak': pelvis_rotation_peak
        })
    
    return pd.DataFrame(results)

def analyze_correlations(peak_data):
    """分析各旋轉峰值與球速的相關性"""
    print("\n=== 軀幹與手臂旋轉峰值與球速相關性分析 ===")
    
    rotation_metrics = [
        ('torso_rotation_peak', '軀幹旋轉峰值'),
        ('shoulder_rotation_peak', '肩膀旋轉峰值'),
        ('elbow_rotation_peak', '手肘旋轉峰值'),
        ('wrist_rotation_peak', '手腕旋轉峰值'),
        ('pelvis_rotation_peak', '骨盆旋轉峰值')
    ]
    
    correlation_results = {}
    
    for metric, name in rotation_metrics:
        # 移除缺失值
        clean_data = peak_data[[metric, 'pitch_speed_mph']].dropna()
        
        if len(clean_data) > 10:  # 確保有足夠數據
            # Pearson相關係數
            r, p_value = stats.pearsonr(clean_data[metric], clean_data['pitch_speed_mph'])
            
            # 線性回歸
            X = clean_data[metric].values.reshape(-1, 1)
            y = clean_data['pitch_speed_mph'].values
            reg = LinearRegression().fit(X, y)
            r2 = r2_score(y, reg.predict(X))
            
            correlation_results[metric] = {
                'name': name,
                'correlation': r,
                'p_value': p_value,
                'r_squared': r2,
                'sample_size': len(clean_data),
                'mean_rotation': clean_data[metric].mean(),
                'std_rotation': clean_data[metric].std()
            }
            
            # 判斷顯著性
            if p_value < 0.001:
                significance = "極顯著"
            elif p_value < 0.01:
                significance = "高度顯著"
            elif p_value < 0.05:
                significance = "顯著"
            else:
                significance = "不顯著"
            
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
            
            print(f"\n{name}:")
            print(f"  相關係數: r = {r:.3f} ({strength}相關)")
            print(f"  顯著性: p = {p_value:.4f} ({significance})")
            print(f"  R² = {r2:.3f}")
            print(f"  樣本數: {len(clean_data)}")
            print(f"  平均旋轉速度: {clean_data[metric].mean():.1f} ± {clean_data[metric].std():.1f} deg/s")
    
    return correlation_results

def create_visualizations(peak_data, correlation_results):
    """創建視覺化圖表"""
    # 設定圖表樣式
    plt.style.use('default')
    
    # 創建多子圖
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Torso and Arm Rotation Peak vs Pitch Speed Analysis', fontsize=16, fontweight='bold')
    
    rotation_metrics = [
        ('torso_rotation_peak', 'Torso Rotation Peak'),
        ('shoulder_rotation_peak', 'Shoulder Rotation Peak'),
        ('elbow_rotation_peak', 'Elbow Rotation Peak'),
        ('wrist_rotation_peak', 'Wrist Rotation Peak'),
        ('pelvis_rotation_peak', 'Pelvis Rotation Peak')
    ]
    
    for i, (metric, title) in enumerate(rotation_metrics):
        if i < 5:  # 只畫前5個圖
            row = i // 3
            col = i % 3
            ax = axes[row, col]
            
            # 移除缺失值
            clean_data = peak_data[[metric, 'pitch_speed_mph']].dropna()
            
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
                    
                    # 添加相關性文字
                    ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p_val:.4f}', 
                           transform=ax.transAxes, fontsize=10,
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
                
                ax.set_xlabel(f'{title} (deg/s)')
                ax.set_ylabel('Pitch Speed (mph)')
                ax.set_title(title)
                ax.grid(True, alpha=0.3)
    
    # 移除空白子圖
    axes[1, 2].remove()
    
    plt.tight_layout()
    plt.savefig('imgs/torso_arm_rotation_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def speed_group_comparison(peak_data):
    """比較不同球速組的旋轉峰值差異"""
    print("\n=== 高低球速組旋轉峰值比較 ===")
    
    # 以90mph為界線分組
    high_speed = peak_data[peak_data['pitch_speed_mph'] >= 90]
    low_speed = peak_data[peak_data['pitch_speed_mph'] < 90]
    
    print(f"高速組 (≥90mph): {len(high_speed)} 筆數據")
    print(f"低速組 (<90mph): {len(low_speed)} 筆數據")
    
    rotation_metrics = [
        ('torso_rotation_peak', '軀幹旋轉峰值'),
        ('shoulder_rotation_peak', '肩膀旋轉峰值'),
        ('elbow_rotation_peak', '手肘旋轉峰值'),
        ('wrist_rotation_peak', '手腕旋轉峰值'),
        ('pelvis_rotation_peak', '骨盆旋轉峰值')
    ]
    
    for metric, name in rotation_metrics:
        if len(high_speed) > 5 and len(low_speed) > 5:
            high_values = high_speed[metric].dropna()
            low_values = low_speed[metric].dropna()
            
            if len(high_values) > 5 and len(low_values) > 5:
                # t檢定
                t_stat, p_value = stats.ttest_ind(high_values, low_values)
                
                print(f"\n{name}:")
                print(f"  高速組: {high_values.mean():.1f} ± {high_values.std():.1f} deg/s")
                print(f"  低速組: {low_values.mean():.1f} ± {low_values.std():.1f} deg/s")
                print(f"  差異: {high_values.mean() - low_values.mean():.1f} deg/s")
                print(f"  t檢定: t = {t_stat:.3f}, p = {p_value:.4f}")
                
                if p_value < 0.05:
                    print(f"  結論: 高低速組間存在顯著差異")
                else:
                    print(f"  結論: 高低速組間無顯著差異")

def main():
    """主函數"""
    print("開始分析軀幹與手臂旋轉峰值與球速的關係...")
    
    # 載入數據
    data = load_data()
    
    # 計算旋轉峰值
    peak_data = calculate_rotation_peaks(data)
    
    # 分析相關性
    correlation_results = analyze_correlations(peak_data)
    
    # 創建視覺化
    create_visualizations(peak_data, correlation_results)
    
    # 速度組比較
    speed_group_comparison(peak_data)
    
    # 保存結果
    peak_data.to_csv('baseball_pitching/data/torso_arm_rotation_peaks.csv', index=False)
    print("\n分析完成！結果已保存到 torso_arm_rotation_peaks.csv")
    
    return peak_data, correlation_results

if __name__ == "__main__":
    peak_data, correlation_results = main() 