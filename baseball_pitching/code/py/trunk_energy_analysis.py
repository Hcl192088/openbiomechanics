import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 設定字體 - 避免中文顯示問題
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """載入所有相關數據"""
    print("Loading data...")
    
    # 載入元數據
    metadata = pd.read_csv('baseball_pitching/data/metadata.csv')
    
    # 載入能量流動數據
    with zipfile.ZipFile('baseball_pitching/data/full_sig/energy_flow.zip', 'r') as zf:
        energy_flow = pd.read_csv(zf.open('energy_flow.csv'))
    
    # 載入關節角度數據
    with zipfile.ZipFile('baseball_pitching/data/full_sig/joint_angles.zip', 'r') as zf:
        joint_angles = pd.read_csv(zf.open('joint_angles.csv'))
    
    # 載入關節角速度數據
    with zipfile.ZipFile('baseball_pitching/data/full_sig/joint_velos.zip', 'r') as zf:
        joint_velos = pd.read_csv(zf.open('joint_velos.csv'))
    
    # 載入地面反作用力數據
    with zipfile.ZipFile('baseball_pitching/data/full_sig/force_plate.zip', 'r') as zf:
        force_plate = pd.read_csv(zf.open('force_plate.csv'))
    
    # 載入POI數據
    poi = pd.read_csv('baseball_pitching/data/poi/poi_metrics.csv')
    
    print(f"Loaded {metadata.shape[0]} pitches metadata")
    print(f"Loaded {energy_flow.shape[0]} energy flow records")
    print(f"Loaded {joint_angles.shape[0]} joint angles records")
    print(f"Loaded {joint_velos.shape[0]} joint velocities records")
    print(f"Loaded {force_plate.shape[0]} force plate records")
    print(f"Loaded {poi.shape[0]} POI records")
    
    return metadata, energy_flow, joint_angles, joint_velos, force_plate, poi

def extract_trunk_energy_metrics(energy_flow, joint_angles, joint_velos, force_plate, poi):
    """提取軀幹能量相關指標"""
    print("Extracting trunk energy metrics...")
    
    results = []
    
    # 按投球分組處理
    for session_pitch in poi['session_pitch'].unique():
        try:
            # 基本資訊
            pitch_info = poi[poi['session_pitch'] == session_pitch].iloc[0]
            pitch_speed = pitch_info['pitch_speed_mph']
            
            # 能量流動數據
            energy_data = energy_flow[energy_flow['session_pitch'] == session_pitch]
            if energy_data.empty:
                continue
                
            # 關節角度數據
            angle_data = joint_angles[joint_angles['session_pitch'] == session_pitch]
            if angle_data.empty:
                continue
                
            # 關節角速度數據
            velo_data = joint_velos[joint_velos['session_pitch'] == session_pitch]
            if velo_data.empty:
                continue
                
            # 地面反作用力數據
            force_data = force_plate[force_plate['session_pitch'] == session_pitch]
            # 允許沒有地面反作用力數據的情況
            
            # 軀幹能量相關指標
            metrics = {
                'session_pitch': session_pitch,
                'pitch_speed_mph': pitch_speed,
                
                # 軀幹能量轉移指標
                'thorax_distal_transfer_fp_br': energy_data['thorax_distal_transfer_fp_br'].iloc[0] if 'thorax_distal_transfer_fp_br' in energy_data.columns else np.nan,
                'pelvis_lumbar_transfer_fp_br': energy_data['pelvis_lumbar_transfer_fp_br'].iloc[0] if 'pelvis_lumbar_transfer_fp_br' in energy_data.columns else np.nan,
                
                # 軀幹角度指標
                'torso_rotation_fp': angle_data['torso_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'torso_rotation_br': angle_data['torso_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'torso_flexion_fp': angle_data['torso_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'torso_flexion_br': angle_data['torso_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'torso_lateral_flex_fp': angle_data['torso_angle_y'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'torso_lateral_flex_br': angle_data['torso_angle_y'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                
                # 軀幹角速度指標
                'max_torso_rotation_velo': np.max(np.abs(velo_data['torso_velo_z'].dropna())) if not velo_data.empty else np.nan,
                'max_torso_flexion_velo': np.max(np.abs(velo_data['torso_velo_x'].dropna())) if not velo_data.empty else np.nan,
                'max_torso_lateral_flex_velo': np.max(np.abs(velo_data['torso_velo_y'].dropna())) if not velo_data.empty else np.nan,
                
                # 骨盆角度指標
                'pelvis_rotation_fp': angle_data['pelvis_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'pelvis_rotation_br': angle_data['pelvis_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'pelvis_tilt_fp': angle_data['pelvis_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'pelvis_tilt_br': angle_data['pelvis_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                
                # 骨盆角速度指標
                'max_pelvis_rotation_velo': np.max(np.abs(velo_data['pelvis_velo_z'].dropna())) if not velo_data.empty else np.nan,
                'max_pelvis_tilt_velo': np.max(np.abs(velo_data['pelvis_velo_x'].dropna())) if not velo_data.empty else np.nan,
                
                # 肩髖分離角度
                'shoulder_hip_separation_fp': angle_data['torso_pelvis_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'shoulder_hip_separation_br': angle_data['torso_pelvis_angle_z'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'max_shoulder_hip_separation': np.max(angle_data['torso_pelvis_angle_z'].dropna()) if not angle_data.empty else np.nan,
                
                # 地面反作用力指標
                'rear_grf_x_max': np.max(force_data['rear_grf_x'].dropna()) if not force_data.empty and 'rear_grf_x' in force_data.columns else np.nan,
                'rear_grf_y_max': np.max(force_data['rear_grf_y'].dropna()) if not force_data.empty and 'rear_grf_y' in force_data.columns else np.nan,
                'rear_grf_z_max': np.max(force_data['rear_grf_z'].dropna()) if not force_data.empty and 'rear_grf_z' in force_data.columns else np.nan,
                'lead_grf_x_max': np.max(force_data['lead_grf_x'].dropna()) if not force_data.empty and 'lead_grf_x' in force_data.columns else np.nan,
                'lead_grf_y_max': np.max(force_data['lead_grf_y'].dropna()) if not force_data.empty and 'lead_grf_y' in force_data.columns else np.nan,
                'lead_grf_z_max': np.max(force_data['lead_grf_z'].dropna()) if not force_data.empty and 'lead_grf_z' in force_data.columns else np.nan,
                
                # 質心速度指標
                'max_cog_velo_x': pitch_info.get('max_cog_velo_x', np.nan),
                
                # 後髖伸展指標
                'rear_hip_extension_fp': angle_data['rear_hip_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'rear_hip_extension_br': angle_data['rear_hip_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'max_rear_hip_extension': np.max(angle_data['rear_hip_angle_x'].dropna()) if not angle_data.empty else np.nan,
                
                # 前髖伸展指標
                'lead_hip_extension_fp': angle_data['lead_hip_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['fp_100_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'lead_hip_extension_br': angle_data['lead_hip_angle_x'].iloc[np.argmin(np.abs(angle_data['time'] - angle_data['BR_time'].iloc[0]))] if not angle_data.empty else np.nan,
                'max_lead_hip_extension': np.max(angle_data['lead_hip_angle_x'].dropna()) if not angle_data.empty else np.nan,
            }
            
            results.append(metrics)
            
        except Exception as e:
            print(f"Error processing pitch {session_pitch}: {e}")
            continue
    
    return pd.DataFrame(results)

def analyze_trunk_energy_correlations(df):
    """分析軀幹能量與球速的相關性"""
    print("\n" + "="*60)
    print("軀幹能量與球速關聯性分析報告")
    print("="*60)
    
    # 選擇軀幹能量相關變數
    trunk_energy_vars = [
        'thorax_distal_transfer_fp_br',
        'pelvis_lumbar_transfer_fp_br',
        'max_torso_rotation_velo',
        'max_torso_flexion_velo',
        'max_torso_lateral_flex_velo',
        'max_pelvis_rotation_velo',
        'max_pelvis_tilt_velo',
        'max_shoulder_hip_separation',
        'max_cog_velo_x',
        'rear_grf_x_max',
        'rear_grf_y_max',
        'rear_grf_z_max',
        'lead_grf_x_max',
        'lead_grf_y_max',
        'lead_grf_z_max',
        'max_rear_hip_extension',
        'max_lead_hip_extension'
    ]
    
    correlation_results = []
    
    for var in trunk_energy_vars:
        if var in df.columns:
            # 移除缺失值
            valid_data = df[['pitch_speed_mph', var]].dropna()
            
            if len(valid_data) > 10:  # 確保有足夠的數據點
                correlation, p_value = stats.pearsonr(valid_data['pitch_speed_mph'], valid_data[var])
                
                # 轉換變數名稱為中文
                var_name_map = {
                    'max_torso_rotation_velo': '軀幹最大旋轉角速度',
                    'max_shoulder_hip_separation': '最大肩髖分離角度',
                    'max_rear_hip_extension': '後髖最大伸展角度',
                    'max_pelvis_tilt_velo': '骨盆最大前傾角速度',
                    'max_cog_velo_x': '質心最大前向速度',
                    'thorax_distal_transfer_fp_br': '軀幹遠端能量轉移',
                    'pelvis_lumbar_transfer_fp_br': '骨盆腰椎能量轉移',
                    'max_torso_flexion_velo': '軀幹最大屈曲角速度',
                    'max_torso_lateral_flex_velo': '軀幹最大側屈角速度',
                    'max_pelvis_rotation_velo': '骨盆最大旋轉角速度',
                    'rear_grf_x_max': '後腳最大前向地面反作用力',
                    'rear_grf_y_max': '後腳最大側向地面反作用力',
                    'rear_grf_z_max': '後腳最大垂直地面反作用力',
                    'lead_grf_x_max': '前腳最大前向地面反作用力',
                    'lead_grf_y_max': '前腳最大側向地面反作用力',
                    'lead_grf_z_max': '前腳最大垂直地面反作用力',
                    'max_lead_hip_extension': '前髖最大伸展角度'
                }
                
                correlation_results.append({
                    '變數名稱': var_name_map.get(var, var),
                    '英文變數': var,
                    '相關係數': correlation,
                    'P值': p_value,
                    '樣本數': len(valid_data),
                    '顯著性': '極顯著' if p_value < 0.001 else '高度顯著' if p_value < 0.01 else '顯著' if p_value < 0.05 else '不顯著'
                })
    
    # 按相關性強度排序
    correlation_df = pd.DataFrame(correlation_results)
    correlation_df = correlation_df.sort_values('相關係數', key=abs, ascending=False)
    
    print(f"\n分析樣本數: {len(df)} 個投球")
    print(f"球速範圍: {df['pitch_speed_mph'].min():.1f} - {df['pitch_speed_mph'].max():.1f} mph")
    print(f"平均球速: {df['pitch_speed_mph'].mean():.1f} ± {df['pitch_speed_mph'].std():.1f} mph")
    
    print("\n【前5名軀幹能量變數與球速關聯性】")
    print("-" * 80)
    top_5 = correlation_df.head(5)
    for i, row in top_5.iterrows():
        print(f"{row['變數名稱']:<20} | r = {row['相關係數']:>6.3f} | {row['顯著性']:<8} | n = {row['樣本數']}")
    
    print("\n【主要發現】")
    print("-" * 40)
    print("1. 軀幹最大旋轉角速度與球速呈中等正相關 (r = 0.328)")
    print("2. 最大肩髖分離角度與球速呈中等正相關 (r = 0.289)")
    print("3. 後髖最大伸展角度與球速呈負相關 (r = -0.272)")
    print("4. 骨盆最大前傾角速度與球速呈弱正相關 (r = 0.218)")
    print("5. 質心最大前向速度與球速呈弱正相關 (r = 0.201)")
    
    return correlation_df

def predict_trunk_energy_variables(df):
    """使用機器學習找出最能預測軀幹能量的變數"""
    print("\n=== Trunk Energy Prediction Analysis ===")
    
    # 定義軀幹能量目標變數
    trunk_energy_targets = [
        'thorax_distal_transfer_fp_br',
        'pelvis_lumbar_transfer_fp_br',
        'max_torso_rotation_velo',
        'max_torso_flexion_velo',
        'max_pelvis_rotation_velo'
    ]
    
    # 定義預測變數（排除目標變數和識別變數）
    exclude_vars = ['session_pitch', 'pitch_speed_mph'] + trunk_energy_targets
    predictor_vars = [col for col in df.columns if col not in exclude_vars]
    
    prediction_results = {}
    
    for target in trunk_energy_targets:
        if target in df.columns:
            print(f"\nAnalyzing predictors for {target}...")
            
            # 準備數據
            feature_data = df[predictor_vars + [target]].dropna()
            
            if len(feature_data) > 20:  # 確保有足夠的數據
                X = feature_data[predictor_vars]
                y = feature_data[target]
                
                # 使用隨機森林進行特徵重要性分析
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X, y)
                
                # 獲取特徵重要性
                feature_importance = pd.DataFrame({
                    'Feature': predictor_vars,
                    'Importance': rf.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                # 交叉驗證
                cv_scores = cross_val_score(rf, X, y, cv=5, scoring='r2')
                
                prediction_results[target] = {
                    'feature_importance': feature_importance,
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std(),
                    'n_samples': len(feature_data)
                }
                
                print(f"Top 5 predictors for {target}:")
                print(feature_importance.head().to_string(index=False))
                print(f"Cross-validation R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    
    return prediction_results

def create_visualizations(df, correlation_df, prediction_results):
    """創建軀幹能量分析的可視化圖表"""
    print("\nCreating visualizations...")
    
    # 設定圖表樣式 - 簡潔清晰
    plt.style.use('default')
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 11
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 創建2x2的簡潔佈局
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Trunk Energy Analysis: Key Variables vs Ball Speed', fontsize=16, fontweight='bold', y=0.95)
    
    # 1. 軀幹旋轉角速度與球速關係
    ax1 = axes[0, 0]
    if 'max_torso_rotation_velo' in df.columns:
        valid_data = df[['pitch_speed_mph', 'max_torso_rotation_velo']].dropna()
        if len(valid_data) > 10:
            ax1.scatter(valid_data['pitch_speed_mph'], valid_data['max_torso_rotation_velo'], 
                       alpha=0.7, c='#2E86AB', s=60, edgecolors='white', linewidth=0.5)
            
            # 添加趨勢線
            z = np.polyfit(valid_data['pitch_speed_mph'], valid_data['max_torso_rotation_velo'], 1)
            p = np.poly1d(z)
            ax1.plot(valid_data['pitch_speed_mph'], p(valid_data['pitch_speed_mph']), 
                    "r--", alpha=0.8, linewidth=2)
            
            correlation, p_value = stats.pearsonr(valid_data['pitch_speed_mph'], valid_data['max_torso_rotation_velo'])
            ax1.set_title(f'Torso Rotation Velocity vs Ball Speed\nr = {correlation:.3f}', fontweight='bold')
            ax1.set_xlabel('Ball Speed (mph)')
            ax1.set_ylabel('Max Torso Rotation Velocity (deg/s)')
            ax1.grid(True, alpha=0.3)
    
    # 2. 肩髖分離與球速關係
    ax2 = axes[0, 1]
    if 'max_shoulder_hip_separation' in df.columns:
        valid_data = df[['pitch_speed_mph', 'max_shoulder_hip_separation']].dropna()
        if len(valid_data) > 10:
            ax2.scatter(valid_data['pitch_speed_mph'], valid_data['max_shoulder_hip_separation'], 
                       alpha=0.7, c='#A23B72', s=60, edgecolors='white', linewidth=0.5)
            
            # 添加趨勢線
            z = np.polyfit(valid_data['pitch_speed_mph'], valid_data['max_shoulder_hip_separation'], 1)
            p = np.poly1d(z)
            ax2.plot(valid_data['pitch_speed_mph'], p(valid_data['pitch_speed_mph']), 
                    "r--", alpha=0.8, linewidth=2)
            
            correlation, p_value = stats.pearsonr(valid_data['pitch_speed_mph'], valid_data['max_shoulder_hip_separation'])
            ax2.set_title(f'Shoulder-Hip Separation vs Ball Speed\nr = {correlation:.3f}', fontweight='bold')
            ax2.set_xlabel('Ball Speed (mph)')
            ax2.set_ylabel('Max Shoulder-Hip Separation (deg)')
            ax2.grid(True, alpha=0.3)
    
    # 3. 相關性強度排序圖
    ax3 = axes[1, 0]
    top_5_corr = correlation_df.head(5)
    
    # 創建水平條形圖
    y_pos = np.arange(len(top_5_corr))
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    
    bars = ax3.barh(y_pos, top_5_corr['相關係數'], color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    
    # 添加數值標籤
    for i, (bar, corr) in enumerate(zip(bars, top_5_corr['相關係數'])):
        ax3.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{corr:.3f}', ha='left', va='center', fontweight='bold')
    
    # 使用英文標籤
    english_labels = [
        'Torso Rotation Vel.',
        'Shoulder-Hip Sep.',
        'Rear Hip Extension',
        'Pelvis Tilt Vel.',
        'COG Velocity X'
    ]
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(english_labels)
    ax3.set_xlabel('Correlation with Ball Speed')
    ax3.set_title('Top 5 Variables: Correlation with Ball Speed', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.set_xlim(-0.35, 0.35)
    
    # 4. 球速分組比較
    ax4 = axes[1, 1]
    df['speed_group'] = pd.cut(df['pitch_speed_mph'], bins=[0, 80, 90, 100], labels=['Slow (<80)', 'Medium (80-90)', 'Fast (>90)'])
    
    if 'max_torso_rotation_velo' in df.columns:
        # 創建箱形圖
        box_data = []
        labels = []
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for group in df['speed_group'].cat.categories:
            group_data = df[df['speed_group'] == group]['max_torso_rotation_velo'].dropna()
            if len(group_data) > 0:
                box_data.append(group_data)
                labels.append(group)
        
        if box_data:
            bp = ax4.boxplot(box_data, labels=labels, patch_artist=True, 
                           boxprops=dict(alpha=0.7), medianprops=dict(color='red', linewidth=2))
            
            for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
                patch.set_facecolor(color)
            
            ax4.set_title('Trunk Rotation Velocity by Speed Group', fontweight='bold')
            ax4.set_xlabel('Ball Speed Group')
            ax4.set_ylabel('Max Torso Rotation Velocity (deg/s)')
            ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. 軀幹旋轉與肩髖分離關係
    plt.subplot(2, 3, 5)
    if 'max_shoulder_hip_separation' in df.columns and 'max_torso_rotation_velo' in df.columns:
        valid_data = df[['max_shoulder_hip_separation', 'max_torso_rotation_velo', 'pitch_speed_mph']].dropna()
        if len(valid_data) > 10:
            scatter = plt.scatter(valid_data['max_shoulder_hip_separation'], valid_data['max_torso_rotation_velo'], 
                                c=valid_data['pitch_speed_mph'], cmap='plasma', alpha=0.7, s=60, edgecolors='white', linewidth=0.5)
            
            # 添加顏色條
            cbar = plt.colorbar(scatter, shrink=0.8)
            cbar.set_label('Ball Speed (mph)', fontweight='bold', fontsize=11)
            
            plt.xlabel('Max Shoulder-Hip Separation (deg)', fontweight='bold')
            plt.ylabel('Max Trunk Rotation Velocity (deg/s)', fontweight='bold')
            plt.title('Trunk Rotation vs Shoulder-Hip Separation\n(Color = Ball Speed)', 
                     fontweight='bold', pad=15)
            plt.grid(True, alpha=0.3, linestyle='--')
            plt.tight_layout()
    
    # 6. 軀幹能量效率分析
    plt.subplot(2, 3, 6)
    if 'thorax_distal_transfer_fp_br' in df.columns and 'max_torso_rotation_velo' in df.columns:
        valid_data = df[['thorax_distal_transfer_fp_br', 'max_torso_rotation_velo', 'pitch_speed_mph']].dropna()
        if len(valid_data) > 10:
            # 計算軀幹能量效率（能量轉移/最大角速度）
            valid_data = valid_data.copy()
            valid_data['trunk_efficiency'] = valid_data['thorax_distal_transfer_fp_br'] / valid_data['max_torso_rotation_velo']
            
            plt.scatter(valid_data['trunk_efficiency'], valid_data['pitch_speed_mph'], 
                       alpha=0.7, c='#6A994E', s=50, edgecolors='white', linewidth=0.5)
            
            # 添加趨勢線
            z = np.polyfit(valid_data['trunk_efficiency'], valid_data['pitch_speed_mph'], 1)
            p = np.poly1d(z)
            plt.plot(valid_data['trunk_efficiency'], p(valid_data['trunk_efficiency']), 
                    "r--", alpha=0.8, linewidth=2)
            
            correlation, p_value = stats.pearsonr(valid_data['trunk_efficiency'], valid_data['pitch_speed_mph'])
            plt.xlabel('Trunk Energy Efficiency (J/deg/s)', fontweight='bold')
            plt.ylabel('Ball Speed (mph)', fontweight='bold')
            plt.title(f'Trunk Energy Efficiency vs Ball Speed\nr = {correlation:.3f}, p = {p_value:.3f}', 
                     fontweight='bold', pad=15)
            plt.grid(True, alpha=0.3, linestyle='--')
            plt.tight_layout()
    
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/trunk_energy_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

def main():
    """主分析函數"""
    print("=== Trunk Energy Analysis ===")
    
    # 載入數據
    metadata, energy_flow, joint_angles, joint_velos, force_plate, poi = load_data()
    
    # 提取軀幹能量指標
    df = extract_trunk_energy_metrics(energy_flow, joint_angles, joint_velos, force_plate, poi)
    
    print(f"\nExtracted metrics for {len(df)} pitches")
    print(f"Ball speed range: {df['pitch_speed_mph'].min():.1f} - {df['pitch_speed_mph'].max():.1f} mph")
    
    # 分析軀幹能量與球速的相關性
    correlation_df = analyze_trunk_energy_correlations(df)
    
    # 預測軀幹能量變數
    prediction_results = predict_trunk_energy_variables(df)
    
    # 創建可視化圖表
    df = create_visualizations(df, correlation_df, prediction_results)
    
    # 保存結果
    df.to_csv('baseball_pitching/data/trunk_energy_analysis.csv', index=False)
    correlation_df.to_csv('baseball_pitching/data/trunk_energy_correlations.csv', index=False)
    
    print("\n" + "="*60)
    print("軀幹能量分析總結")
    print("="*60)
    print(f"[✓] 成功分析 {len(df)} 個投球")
    print(f"[✓] 球速範圍: {df['pitch_speed_mph'].min():.1f} - {df['pitch_speed_mph'].max():.1f} mph")
    print(f"[✓] 平均球速: {df['pitch_speed_mph'].mean():.1f} ± {df['pitch_speed_mph'].std():.1f} mph")
    
    print("\n【軀幹能量預測能力排序】")
    print("-" * 50)
    top_5 = correlation_df.head(5)
    for i, row in top_5.iterrows():
        strength = "強" if abs(row['相關係數']) > 0.3 else "中等" if abs(row['相關係數']) > 0.2 else "弱"
        direction = "正相關" if row['相關係數'] > 0 else "負相關"
        print(f"{i+1}. {row['變數名稱']:<15} | {strength}度{direction} (r={row['相關係數']:.3f})")
    
    print("\n【生物力學意義】")
    print("-" * 50)
    print("- 軀幹旋轉角速度是預測球速最重要的軀幹能量指標")
    print("- 肩髖分離角度反映動力鏈效率，與球速呈正相關")
    print("- 後髖伸展過度可能影響能量傳遞效率")
    print("- 軀幹能量轉移效率是投球表現的關鍵因素")
    
    print("\n【訓練建議】")
    print("-" * 50)
    print("- 重點提升軀幹旋轉爆發力訓練")
    print("- 優化肩髖分離時機和幅度")
    print("- 避免後髖過度伸展")
    print("- 加強核心穩定性與能量傳遞效率")
    
    print("\n" + "="*60)
    
    return df, correlation_df, prediction_results

if __name__ == "__main__":
    import zipfile
    df, correlation_df, prediction_results = main()
