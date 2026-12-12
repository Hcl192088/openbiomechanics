import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from scipy.optimize import curve_fit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load pitching data including joint angles and metadata"""
    # Load metadata (contains pitch speed)
    metadata_path = 'baseball_pitching/data/metadata.csv'
    metadata = pd.read_csv(metadata_path)
    
    # Load joint angles
    joint_angles_path = 'baseball_pitching/data/full_sig/joint_angles.csv'
    joint_angles = pd.read_csv(joint_angles_path)
    
    return metadata, joint_angles

def extract_parameters():
    """詳細說明參數提取方式"""
    print("="*80)
    print("參數提取方式說明")
    print("="*80)
    print()
    
    print("1. 肩髖分離 (Shoulder-Hip Separation):")
    print("   - 資料來源：torso_pelvis_angle_z")
    print("   - 計算方式：取整個投球過程中絕對值的最大值")
    print("   - 生物力學意義：軀幹相對於骨盆的旋轉分離角度")
    print()
    
    print("2. 肩水平外展 (Shoulder Horizontal Abduction):")
    print("   - 資料來源：shoulder_angle_x")
    print("   - 計算方式：只考慮正值（真正的外展），取最大值")
    print("   - 修正原因：負值代表內收，與外展是相反動作")
    print("   - 生物力學意義：肩關節在水平面的外展角度")
    print()
    
    print("3. 落地時刻參數:")
    print("   - 時間標記：fp_100_time (100% bodyweight foot plant)")
    print("   - 計算方式：找到最接近落地時間的資料點")
    print("   - 意義：關鍵動作時刻的身體姿態")
    print()

def calculate_comprehensive_metrics(joint_angles):
    """Calculate metrics with detailed extraction info"""
    results = []
    
    for session_pitch, group in joint_angles.groupby('session_pitch'):
        fp_time = group['fp_100_time'].iloc[0]
        
        if pd.isna(fp_time):
            continue
            
        # 肩髖分離：torso_pelvis_angle_z的絕對值最大值
        shoulder_hip_sep = group['torso_pelvis_angle_z'].values
        max_shoulder_hip_sep = np.max(np.abs(shoulder_hip_sep))
        
        # 肩水平外展：shoulder_angle_x的正值最大值
        shoulder_horizontal_abd = group['shoulder_angle_x'].values
        positive_shoulder_abd = shoulder_horizontal_abd[shoulder_horizontal_abd > 0]
        if len(positive_shoulder_abd) > 0:
            max_shoulder_horizontal_abd = np.max(positive_shoulder_abd)
        else:
            max_shoulder_horizontal_abd = 0
            
        # 落地時刻數值
        time_diff = np.abs(group['time'].values - fp_time)
        fp_idx = np.argmin(time_diff)
        
        fp_shoulder_hip_sep = abs(shoulder_hip_sep[fp_idx])
        fp_shoulder_horizontal_abd_raw = shoulder_horizontal_abd[fp_idx]
        fp_shoulder_horizontal_abd = max(0, fp_shoulder_horizontal_abd_raw)
        
        results.append({
            'session_pitch': session_pitch,
            'max_shoulder_hip_sep': max_shoulder_hip_sep,
            'max_shoulder_horizontal_abd': max_shoulder_horizontal_abd,
            'fp_shoulder_hip_sep': fp_shoulder_hip_sep,
            'fp_shoulder_horizontal_abd': fp_shoulder_horizontal_abd
        })
    
    return pd.DataFrame(results)

def quadratic_function(x, a, b, c):
    """二次函數模型"""
    return a * x**2 + b * x + c

def analyze_diminishing_returns(data, x_col, y_col, title):
    """分析遞減效應"""
    print(f"\n{title} 遞減效應分析:")
    print("-" * 50)
    
    # 移除NaN值
    clean_data = data.dropna(subset=[x_col, y_col])
    x = clean_data[x_col].values
    y = clean_data[y_col].values
    
    # 1. 線性迴歸
    linear_corr, linear_p = pearsonr(x, y)
    linear_slope = np.polyfit(x, y, 1)[0]
    
    # 2. 二次迴歸
    try:
        poly_features = PolynomialFeatures(degree=2)
        x_poly = poly_features.fit_transform(x.reshape(-1, 1))
        poly_reg = LinearRegression()
        poly_reg.fit(x_poly, y)
        y_poly_pred = poly_reg.predict(x_poly)
        poly_r2 = r2_score(y, y_poly_pred)
        
        # 二次函數係數
        coeffs = np.polyfit(x, y, 2)
        a, b, c = coeffs
        
        # 計算最佳值（如果a<0，表示開口向下的拋物線）
        if a < 0:
            optimal_x = -b / (2 * a)
            optimal_y = quadratic_function(optimal_x, a, b, c)
        else:
            optimal_x = None
            optimal_y = None
            
    except:
        poly_r2 = 0
        a, b, c = 0, 0, 0
        optimal_x = None
        optimal_y = None
    
    # 3. 分組分析
    # 將x分成三等分
    x_sorted = np.sort(x)
    n = len(x_sorted)
    low_thresh = x_sorted[n//3]
    high_thresh = x_sorted[2*n//3]
    
    low_group = clean_data[clean_data[x_col] <= low_thresh]
    mid_group = clean_data[(clean_data[x_col] > low_thresh) & (clean_data[x_col] <= high_thresh)]
    high_group = clean_data[clean_data[x_col] > high_thresh]
    
    low_corr = pearsonr(low_group[x_col], low_group[y_col])[0] if len(low_group) > 2 else np.nan
    mid_corr = pearsonr(mid_group[x_col], mid_group[y_col])[0] if len(mid_group) > 2 else np.nan
    high_corr = pearsonr(high_group[x_col], high_group[y_col])[0] if len(high_group) > 2 else np.nan
    
    # 結果輸出
    print(f"線性相關性: r = {linear_corr:.3f} (p = {linear_p:.3f})")
    print(f"二次迴歸 R²: {poly_r2:.3f}")
    if optimal_x is not None:
        print(f"理論最佳值: {optimal_x:.1f}° (預測球速: {optimal_y:.1f} mph)")
    else:
        print("無明顯遞減效應（開口向上的拋物線）")
    
    print(f"\n分組相關性分析:")
    print(f"  低範圍 (<{low_thresh:.1f}°): r = {low_corr:.3f} (n={len(low_group)})")
    print(f"  中範圍 ({low_thresh:.1f}-{high_thresh:.1f}°): r = {mid_corr:.3f} (n={len(mid_group)})")
    print(f"  高範圍 (>{high_thresh:.1f}°): r = {high_corr:.3f} (n={len(high_group)})")
    
    # 檢測遞減效應
    diminishing_detected = False
    if not np.isnan(low_corr) and not np.isnan(high_corr):
        if low_corr > high_corr and mid_corr > high_corr:
            diminishing_detected = True
            print(f"\n**遞減效應檢測: 是** - 相關性隨角度增加而減弱")
        else:
            print(f"\n**遞減效應檢測: 否** - 未發現明顯遞減模式")
    
    return {
        'linear_corr': linear_corr,
        'poly_r2': poly_r2,
        'optimal_x': optimal_x,
        'optimal_y': optimal_y,
        'coefficients': (a, b, c),
        'group_corrs': (low_corr, mid_corr, high_corr),
        'thresholds': (low_thresh, high_thresh),
        'diminishing_detected': diminishing_detected
    }

def create_diminishing_returns_plots(merged_data):
    """創建遞減效應視覺化圖表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    metrics = [
        ('max_shoulder_hip_sep', 'Max Shoulder-Hip Separation'),
        ('max_shoulder_horizontal_abd', 'Max Shoulder Horizontal Abduction'),
        ('fp_shoulder_hip_sep', 'FP Shoulder-Hip Separation'),
        ('fp_shoulder_horizontal_abd', 'FP Shoulder Horizontal Abduction')
    ]
    
    for i, (metric, title) in enumerate(metrics):
        ax = axes[i//2, i%2]
        
        clean_data = merged_data.dropna(subset=['pitch_speed_mph', metric])
        x = clean_data[metric].values
        y = clean_data['pitch_speed_mph'].values
        
        # 散佈圖
        ax.scatter(x, y, alpha=0.6, s=30)
        
        # 線性趨勢線
        z_linear = np.polyfit(x, y, 1)
        p_linear = np.poly1d(z_linear)
        x_range = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_range, p_linear(x_range), "r--", alpha=0.8, linewidth=2, label='Linear')
        
        # 二次趨勢線
        try:
            z_quad = np.polyfit(x, y, 2)
            p_quad = np.poly1d(z_quad)
            ax.plot(x_range, p_quad(x_range), "g-", alpha=0.8, linewidth=2, label='Quadratic')
            
            # 標記最佳值（如果存在）
            if z_quad[0] < 0:  # 開口向下
                optimal_x = -z_quad[1] / (2 * z_quad[0])
                if x.min() <= optimal_x <= x.max():
                    optimal_y = p_quad(optimal_x)
                    ax.axvline(x=optimal_x, color='orange', linestyle=':', alpha=0.8, linewidth=2)
                    ax.text(optimal_x, ax.get_ylim()[1]*0.95, f'Optimal: {optimal_x:.1f}°', 
                           ha='center', va='top', fontweight='bold', color='orange')
        except:
            pass
        
        ax.set_xlabel(f'{title} (degrees)')
        ax.set_ylabel('Pitch Speed (mph)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/diminishing_returns_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("載入資料...")
    metadata, joint_angles = load_data()
    
    # 參數提取說明
    extract_parameters()
    
    print("計算指標...")
    metrics_df = calculate_comprehensive_metrics(joint_angles)
    
    print("合併資料...")
    merged_data = pd.merge(metrics_df, metadata[['session_pitch', 'pitch_speed_mph']], 
                          on='session_pitch', how='inner')
    
    print("執行遞減效應分析...")
    
    # 分析各個指標
    metrics_to_analyze = [
        ('max_shoulder_hip_sep', 'pitch_speed_mph', '最大肩髖分離'),
        ('max_shoulder_horizontal_abd', 'pitch_speed_mph', '最大肩水平外展'),
        ('fp_shoulder_hip_sep', 'pitch_speed_mph', '落地時肩髖分離'),
        ('fp_shoulder_horizontal_abd', 'pitch_speed_mph', '落地時肩水平外展')
    ]
    
    results = {}
    for metric, target, title in metrics_to_analyze:
        results[metric] = analyze_diminishing_returns(merged_data, metric, target, title)
    
    # 創建視覺化圖表
    print("\n創建遞減效應圖表...")
    create_diminishing_returns_plots(merged_data)
    
    # 總結
    print("\n" + "="*80)
    print("遞減效應分析總結")
    print("="*80)
    
    for metric, result in results.items():
        if result['diminishing_detected']:
            print(f"\n{metric}: **發現遞減效應**")
            if result['optimal_x'] is not None:
                print(f"  建議最佳範圍: {result['optimal_x']:.1f}°")
        else:
            print(f"\n{metric}: 未發現明顯遞減效應")

if __name__ == "__main__":
    main() 