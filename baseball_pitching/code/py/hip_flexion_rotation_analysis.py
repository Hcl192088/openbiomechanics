import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 設置中文字體和圖表風格
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data():
    """載入關節角度數據和元數據"""
    print("載入數據中...")
    
    # 載入關節角度數據
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 載入元數據
    metadata = pd.read_csv('../../data/metadata.csv')
    
    # 合併數據
    data = joint_angles.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                             on='session_pitch', how='left')
    
    # 過濾有效數據
    data = data[data['pitch_speed_mph'].notna()]
    
    print(f"總共載入 {len(data['session_pitch'].unique())} 個投球")
    print(f"數據時間點總數: {len(data)}")
    
    return data

def calculate_hip_metrics(data):
    """計算hip flexion和fp時髖旋轉相關指標"""
    print("計算髖關節指標中...")
    
    results = []
    
    for session_pitch in data['session_pitch'].unique():
        group = data[data['session_pitch'] == session_pitch].copy()
        
        if len(group) == 0:
            continue
            
        try:
            # 獲取基本信息
            pitch_speed = group['pitch_speed_mph'].iloc[0]
            
            # 獲取fp時間點
            fp_time = group['fp_100_time'].iloc[0]
            if pd.isna(fp_time):
                continue
                
            # 找到最接近fp時間的索引
            fp_idx = np.argmin(np.abs(group['time'] - fp_time))
            
            # 計算最大hip flexion (後髖屈曲角度的最小值，因為正值是伸展)
            # 根據數據結構，rear_hip_angle_x 正值=伸展，負值=屈曲
            # 所以最大hip flexion是最小的rear_hip_angle_x值
            rear_hip_flexion_series = -group['rear_hip_angle_x'].dropna()  # 轉換為正值表示屈曲
            if len(rear_hip_flexion_series) == 0:
                continue
            max_hip_flexion = np.max(rear_hip_flexion_series)
            
            # 獲取fp時的後髖旋轉角度 (rear_hip_angle_z)
            fp_rear_hip_rotation = group['rear_hip_angle_z'].iloc[fp_idx]
            
            # 獲取fp時的前髖旋轉角度 (lead_hip_angle_z)
            fp_lead_hip_rotation = group['lead_hip_angle_z'].iloc[fp_idx]
            
            # 獲取fp時的骨盆旋轉角度
            fp_pelvis_rotation = group['pelvis_angle_z'].iloc[fp_idx]
            
            # 檢查數據有效性
            if pd.isna(max_hip_flexion) or pd.isna(fp_rear_hip_rotation):
                continue
                
            results.append({
                'session_pitch': session_pitch,
                'pitch_speed_mph': pitch_speed,
                'max_hip_flexion': max_hip_flexion,
                'fp_rear_hip_rotation': fp_rear_hip_rotation,
                'fp_lead_hip_rotation': fp_lead_hip_rotation,
                'fp_pelvis_rotation': fp_pelvis_rotation
            })
            
        except Exception as e:
            print(f"處理投球 {session_pitch} 時出錯: {e}")
            continue
    
    df_results = pd.DataFrame(results)
    print(f"成功處理 {len(df_results)} 個投球")
    
    return df_results

def analyze_correlations(df):
    """分析hip flexion與fp時髖旋轉的相關性"""
    print("進行相關性分析...")
    
    # 移除異常值 (使用IQR方法)
    def remove_outliers(data, column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
    
    # 移除極端異常值
    df_clean = remove_outliers(df, 'max_hip_flexion')
    df_clean = remove_outliers(df_clean, 'fp_rear_hip_rotation')
    
    print(f"移除異常值後剩餘 {len(df_clean)} 個投球")
    
    # 計算相關係數
    correlations = {}
    
    # 最大hip flexion vs fp時後髖旋轉
    corr_rear, p_rear = stats.pearsonr(df_clean['max_hip_flexion'], df_clean['fp_rear_hip_rotation'])
    correlations['rear_hip'] = {'correlation': corr_rear, 'p_value': p_rear}
    
    # 最大hip flexion vs fp時前髖旋轉
    if df_clean['fp_lead_hip_rotation'].notna().sum() > 10:
        corr_lead, p_lead = stats.pearsonr(df_clean['max_hip_flexion'].dropna(), 
                                          df_clean['fp_lead_hip_rotation'].dropna())
        correlations['lead_hip'] = {'correlation': corr_lead, 'p_value': p_lead}
    
    # 最大hip flexion vs fp時骨盆旋轉
    if df_clean['fp_pelvis_rotation'].notna().sum() > 10:
        corr_pelvis, p_pelvis = stats.pearsonr(df_clean['max_hip_flexion'].dropna(), 
                                              df_clean['fp_pelvis_rotation'].dropna())
        correlations['pelvis'] = {'correlation': corr_pelvis, 'p_value': p_pelvis}
    
    # 輸出結果
    print("\n=== 相關性分析結果 ===")
    for key, value in correlations.items():
        print(f"{key}: r = {value['correlation']:.3f}, p = {value['p_value']:.3f}")
    
    return df_clean, correlations

def create_visualizations(df, correlations):
    """創建可視化圖表"""
    print("創建可視化圖表...")
    
    # 創建圖表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Hip Flexion and Hip Rotation Analysis at Foot Plant', fontsize=16, fontweight='bold')
    
    # 1. 散布圖：最大hip flexion vs fp時後髖旋轉
    ax1 = axes[0, 0]
    scatter = ax1.scatter(df['max_hip_flexion'], df['fp_rear_hip_rotation'], 
                         c=df['pitch_speed_mph'], cmap='viridis', alpha=0.6, s=60)
    ax1.set_xlabel('Max Hip Flexion (degrees)', fontweight='bold')
    ax1.set_ylabel('Rear Hip Rotation at FP (degrees)', fontweight='bold')
    ax1.set_title(f'Max Hip Flexion vs Rear Hip Rotation at FP\nr = {correlations["rear_hip"]["correlation"]:.3f}, p = {correlations["rear_hip"]["p_value"]:.3f}')
    
    # 添加趨勢線
    z = np.polyfit(df['max_hip_flexion'], df['fp_rear_hip_rotation'], 1)
    p = np.poly1d(z)
    ax1.plot(df['max_hip_flexion'], p(df['max_hip_flexion']), "r--", alpha=0.8, linewidth=2)
    
    # 添加colorbar
    plt.colorbar(scatter, ax=ax1, label='Pitch Speed (mph)')
    
    # 2. 時序圖：髖關節角度變化
    ax2 = axes[0, 1]
    # 選擇幾個代表性投球進行時序分析
    sample_pitches = df['session_pitch'].head(5)
    
    # 重新載入數據進行時序分析
    with zipfile.ZipFile('../../data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    for i, pitch in enumerate(sample_pitches):
        pitch_data = joint_angles[joint_angles['session_pitch'] == pitch]
        if len(pitch_data) > 0:
            # 正規化時間（以fp為0）
            fp_time = pitch_data['fp_100_time'].iloc[0]
            if not pd.isna(fp_time):
                time_norm = pitch_data['time'] - fp_time
                # 只顯示fp前後0.5秒的數據
                mask = (time_norm >= -0.3) & (time_norm <= 0.2)
                if mask.sum() > 0:
                    ax2.plot(time_norm[mask], -pitch_data['rear_hip_angle_x'][mask], 
                            alpha=0.7, linewidth=2, label=f'Pitch {i+1}')
    
    ax2.axvline(x=0, color='red', linestyle='--', alpha=0.8, linewidth=2, label='Foot Plant')
    ax2.set_xlabel('Time relative to FP (s)', fontweight='bold')
    ax2.set_ylabel('Hip Flexion (degrees)', fontweight='bold')
    ax2.set_title('Hip Flexion Timeline (Sample Pitches)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 分布圖：最大hip flexion分布
    ax3 = axes[1, 0]
    ax3.hist(df['max_hip_flexion'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.axvline(df['max_hip_flexion'].mean(), color='red', linestyle='--', linewidth=2, 
               label=f'Mean = {df["max_hip_flexion"].mean():.1f}°')
    ax3.set_xlabel('Max Hip Flexion (degrees)', fontweight='bold')
    ax3.set_ylabel('Frequency', fontweight='bold')
    ax3.set_title('Distribution of Maximum Hip Flexion')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 分布圖：fp時髖旋轉分布
    ax4 = axes[1, 1]
    ax4.hist(df['fp_rear_hip_rotation'], bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
    ax4.axvline(df['fp_rear_hip_rotation'].mean(), color='blue', linestyle='--', linewidth=2,
               label=f'Mean = {df["fp_rear_hip_rotation"].mean():.1f}°')
    ax4.set_xlabel('Rear Hip Rotation at FP (degrees)', fontweight='bold')
    ax4.set_ylabel('Frequency', fontweight='bold')
    ax4.set_title('Distribution of Hip Rotation at Foot Plant')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../../imgs/hip_flexion_rotation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("分析完成！")

def main():
    """主函數"""
    print("開始髖關節機制分析...")
    
    # 載入數據
    data = load_data()
    
    # 計算指標
    df_results = calculate_hip_metrics(data)
    
    if len(df_results) == 0:
        print("沒有足夠的有效數據進行分析")
        return
    
    # 相關性分析
    df_clean, correlations = analyze_correlations(df_results)
    
    # 創建可視化
    create_visualizations(df_clean, correlations)
    
    # 輸出統計摘要
    print("\n=== 統計摘要 ===")
    print(f"最大髖屈曲角度: {df_clean['max_hip_flexion'].mean():.1f} ± {df_clean['max_hip_flexion'].std():.1f}°")
    print(f"落地時後髖旋轉: {df_clean['fp_rear_hip_rotation'].mean():.1f} ± {df_clean['fp_rear_hip_rotation'].std():.1f}°")
    print(f"相關係數: r = {correlations['rear_hip']['correlation']:.3f}")
    
    if correlations['rear_hip']['p_value'] < 0.05:
        print("相關性具有統計學意義 (p < 0.05)")
        if correlations['rear_hip']['correlation'] > 0:
            print("結論: 較大的最大hip flexion與較大的fp時髖旋轉正相關")
        else:
            print("結論: 較大的最大hip flexion與較小的fp時髖旋轉負相關")
    else:
        print("相關性不具統計學意義 (p >= 0.05)")
    
    return df_clean, correlations

if __name__ == "__main__":
    df_results, correlations = main()
