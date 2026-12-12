import pandas as pd
import numpy as np

def check_angles():
    """檢查落地時的三個角度數據"""
    
    # 讀取數據
    joint_angles = pd.read_csv('data/full_sig/joint_angles.csv')
    metadata = pd.read_csv('data/metadata.csv')
    
    # 合併數據
    data = joint_angles.merge(metadata[['session_pitch', 'pitch_speed_mph']], 
                            on='session_pitch', how='left')
    
    # 過濾有球速數據的記錄
    data = data[data['pitch_speed_mph'].notna()]
    
    print("=== 落地時(FP)角度數據檢查 ===")
    print("投球編號     | torso_angle_z | pelvis_angle_z | torso_pelvis_angle_z | torso-pelvis | pelvis-torso | 差異")
    print("-" * 105)
    
    # 檢查前5個投球的落地時數據
    unique_pitches = data['session_pitch'].unique()[:5]
    
    for pitch_id in unique_pitches:
        pitch_data = data[data['session_pitch'] == pitch_id].copy()
        
        if len(pitch_data) > 0:
            # 獲取落地時間
            fp_time = pitch_data['fp_100_time'].iloc[0]
            
            if not pd.isna(fp_time):
                # 找到最接近落地時間的數據點
                time_diff = np.abs(pitch_data['time'] - fp_time)
                fp_idx = np.argmin(time_diff)
                fp_row = pitch_data.iloc[fp_idx]
                
                torso = fp_row['torso_angle_z']
                pelvis = fp_row['pelvis_angle_z']
                torso_pelvis = fp_row['torso_pelvis_angle_z']
                diff1 = torso - pelvis if not pd.isna(torso) and not pd.isna(pelvis) else np.nan
                diff2 = pelvis - torso if not pd.isna(torso) and not pd.isna(pelvis) else np.nan
                
                # 計算與直接數據的差異
                error1 = abs(diff1 - torso_pelvis) if not pd.isna(diff1) and not pd.isna(torso_pelvis) else np.nan
                error2 = abs(diff2 - torso_pelvis) if not pd.isna(diff2) and not pd.isna(torso_pelvis) else np.nan
                
                better_calc = "pelvis-torso" if error2 < error1 else "torso-pelvis"
                smaller_error = min(error1, error2) if not pd.isna(error1) and not pd.isna(error2) else error1 if not pd.isna(error1) else error2
                
                print(f"{pitch_id:<12} | {torso:11.2f} | {pelvis:12.2f} | {torso_pelvis:17.2f} | {diff1:10.2f} | {diff2:10.2f} | {smaller_error:4.2f}({better_calc})")
                
                # 如果差異太大，打印更多細節
                if smaller_error > 0.5:
                    print(f"  -> 時間: fp_time={fp_time:.3f}, actual_time={fp_row['time']:.3f}, diff={abs(fp_row['time']-fp_time):.6f}")
    
    print(f"\n=== 整體統計 ===")
    
    # 計算所有投球的落地時數據統計
    results = []
    for pitch_id in data['session_pitch'].unique():
        pitch_data = data[data['session_pitch'] == pitch_id].copy()
        
        if len(pitch_data) > 0:
            fp_time = pitch_data['fp_100_time'].iloc[0]
            
            if not pd.isna(fp_time):
                time_diff = np.abs(pitch_data['time'] - fp_time)
                fp_idx = np.argmin(time_diff)
                fp_row = pitch_data.iloc[fp_idx]
                
                torso = fp_row['torso_angle_z']
                pelvis = fp_row['pelvis_angle_z']
                torso_pelvis = fp_row['torso_pelvis_angle_z']
                
                if not pd.isna(torso) and not pd.isna(pelvis) and not pd.isna(torso_pelvis):
                    diff1 = torso - pelvis
                    diff2 = pelvis - torso
                    error1 = abs(diff1 - torso_pelvis)
                    error2 = abs(diff2 - torso_pelvis)
                    
                    results.append({
                        'torso_pelvis_direct': torso_pelvis,
                        'torso_minus_pelvis': diff1,
                        'pelvis_minus_torso': diff2,
                        'error_torso_minus': error1,
                        'error_pelvis_minus': error2
                    })
    
    if results:
        results_df = pd.DataFrame(results)
        print(f"樣本數: {len(results)}")
        print(f"torso-pelvis 平均誤差: {results_df['error_torso_minus'].mean():.3f}")
        print(f"pelvis-torso 平均誤差: {results_df['error_pelvis_minus'].mean():.3f}")
        
        from scipy import stats
        r1, p1 = stats.pearsonr(results_df['torso_pelvis_direct'], results_df['torso_minus_pelvis'])
        r2, p2 = stats.pearsonr(results_df['torso_pelvis_direct'], results_df['pelvis_minus_torso'])
        
        print(f"直接數據 vs torso-pelvis 相關性: r = {r1:.3f}, p = {p1:.4f}")
        print(f"直接數據 vs pelvis-torso 相關性: r = {r2:.3f}, p = {p2:.4f}")

if __name__ == "__main__":
    check_angles() 