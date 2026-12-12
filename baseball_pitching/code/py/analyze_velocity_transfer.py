import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def analyze():
    # 1. Load data
    data_path = 'd:/baseball/pitching/obp/baseball_pitching/data/full_sig/linear_kinematics.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    # 2. Extract metrics per pitch
    res = []
    
    for pid, group in df.groupby('session_pitch'):
        # Get event times
        fp_time = group['fp_100_time'].iloc[0]
        mer_time = group['MER_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        
        # Valid windows
        # Pelvis peak usually before/at FP, then deceleration until MER/BR
        # Shoulder acceleration starts after FP, peaks around MER/BR
        
        # Filter for FP to BR phase
        phase_df = group[(group['time'] >= fp_time - 0.2) & (group['time'] <= br_time + 0.1)]
        
        if phase_df.empty:
            continue
            
        # Pelvis Metrics
        peak_pelvis_val = phase_df['pelvis_linear_velocity'].max()
        peak_pelvis_time = phase_df.loc[phase_df['pelvis_linear_velocity'] == peak_pelvis_val, 'time'].iloc[0]
        
        # Velocity at BR
        idx_br = np.argmin(np.abs(phase_df['time'] - br_time))
        pelvis_br_val = phase_df.iloc[idx_br]['pelvis_linear_velocity']
        
        idx_mer = np.argmin(np.abs(phase_df['time'] - mer_time))
        pelvis_mer_val = phase_df.iloc[idx_mer]['pelvis_linear_velocity']
        
        pelvis_decel_br = peak_pelvis_val - pelvis_br_val
        pelvis_decel_mer = peak_pelvis_val - pelvis_mer_val
        
        # Shoulder Metrics
        peak_shoulder_val = phase_df['shoulder_linear_velocity'].max()
        idx_fp = np.argmin(np.abs(phase_df['time'] - fp_time))
        shoulder_fp_val = phase_df.iloc[idx_fp]['shoulder_linear_velocity']
        
        shoulder_accel = peak_shoulder_val - shoulder_fp_val

        # Ball speed (if available? Might need metadata)
        # For now focus on the user's question: decel vs accel
        
        res.append({
            'session_pitch': pid,
            'peak_pelvis_velo': peak_pelvis_val,
            'pelvis_decel_to_br': pelvis_decel_br,
            'pelvis_decel_to_mer': pelvis_decel_mer,
            'peak_shoulder_velo': peak_shoulder_val,
            'shoulder_accel_from_fp': shoulder_accel
        })
        
    res_df = pd.DataFrame(res)
    
    # 3. Correlation Analysis
    # Does pelvis decel predict shoulder accel?
    r, p = stats.pearsonr(res_df['pelvis_decel_to_br'], res_df['shoulder_accel_from_fp'])
    res_br = f"Correlation (Decel to BR vs Shoulder Accel): r = {r:.3f}, p = {p:.3e}"
    
    r_mer, p_mer = stats.pearsonr(res_df['pelvis_decel_to_mer'], res_df['shoulder_accel_from_fp'])
    res_mer = f"Correlation (Decel to MER vs Shoulder Accel): r = {r_mer:.3f}, p = {p_mer:.3e}"
    
    r2, p2 = stats.pearsonr(res_df['pelvis_decel_to_br'], res_df['peak_shoulder_velo'])
    res_peak = f"Correlation (Decel to BR vs Peak Shoulder Velo): r = {r2:.3f}, p = {p2:.3e}"
    
    print(res_br)
    print(res_mer)
    print(res_peak)

    with open('analysis_results.txt', 'w', encoding='utf-8') as f:
        f.write(res_br + "\n" + res_mer + "\n" + res_peak + "\n")

    # 4. Scatter Plot
    plt.figure(figsize=(10, 8))
    sns.regplot(data=res_df, x='pelvis_decel_to_br', y='shoulder_accel_from_fp', 
                scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    plt.title(f'Pelvis Deceleration vs Shoulder Acceleration\nr = {r:.3f}, p = {p:.3e}')
    plt.xlabel('Pelvis Linear Velocity Deceleration (m/s) [Peak to BR]')
    plt.ylabel('Shoulder Linear Velocity Acceleration (m/s) [FP to Peak]')
    plt.tight_layout()
    plt.savefig('d:/baseball/pitching/obp/baseball_pitching/imgs/pelvis_decel_vs_shoulder_accel.png')
    
    # 5. Time series for a sample pitch
    sample_pid = res_df.iloc[0]['session_pitch']
    sample_group = df[df['session_pitch'] == sample_pid].copy()
    br_time = sample_group['BR_time'].iloc[0]
    sample_group['rel_time'] = sample_group['time'] - br_time
    
    plt.figure(figsize=(12, 6))
    plt.plot(sample_group['rel_time'], sample_group['shoulder_linear_velocity'], label='Shoulder Linear Velo', color='tab:blue', linewidth=2)
    plt.plot(sample_group['rel_time'], sample_group['pelvis_linear_velocity'], label='Pelvis Linear Velo', color='tab:orange', linewidth=2)
    
    plt.axvline(sample_group['fp_100_time'].iloc[0] - br_time, color='green', linestyle='--', label='FP')
    plt.axvline(sample_group['MER_time'].iloc[0] - br_time, color='gold', linestyle='--', label='MER')
    plt.axvline(0, color='red', linestyle='-', label='BR')
    
    plt.xlim(-0.5, 0.1)
    plt.title(f'Sample Time Series: Pitch {sample_pid}')
    plt.xlabel('Time (s) relative to Ball Release')
    plt.ylabel('Linear Velocity (m/s)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('d:/baseball/pitching/obp/baseball_pitching/imgs/pelvis_shoulder_velo_timeseries.png')
    
    print("Analysis complete. Plots saved to baseball_pitching/imgs/")
    
    # Return conclusion
    return r, p

if __name__ == "__main__":
    analyze()
