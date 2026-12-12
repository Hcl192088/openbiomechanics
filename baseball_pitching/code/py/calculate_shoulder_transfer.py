import pandas as pd
import numpy as np
import zipfile
import os
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def calculate_shoulder_transfer():
    print("Loading data...")
    
    # Paths
    base_path = 'd:/baseball/pitching/obp/baseball_pitching/data'
    energy_flow_path = os.path.join(base_path, 'full_sig/energy_flow.csv')
    forces_moments_zip = os.path.join(base_path, 'full_sig/forces_moments.zip')
    joint_velos_path = os.path.join(base_path, 'full_sig/joint_velos.csv')
    landmarks_path = os.path.join(base_path, 'full_sig/landmarks.csv')
    poi_path = os.path.join(base_path, 'poi/poi_metrics.csv')
    
    # Load energy flow (just for checking existing STP/JFP columns if needed)
    # We mainly need it for the bounds and existing metrics
    energy_df = pd.read_csv(energy_flow_path)
    
    # Load landmarks for joint center velocities
    landmarks_df = pd.read_csv(landmarks_path)
    
    # Load joint velocities (angular)
    joint_velos_df = pd.read_csv(joint_velos_path)
    
    # Load forces and moments from zip
    with zipfile.ZipFile(forces_moments_zip, 'r') as zf:
        with zf.open('forces_moments.csv') as f:
            forces_moments_df = pd.read_csv(f)
            
    # Load POI for comparison
    poi_df = pd.read_csv(poi_path)
    
    print("Merging data...")
    # Merge necessary columns
    # We need:
    # 1. Shoulder force (upper arm or thorax?) - Blog says 'joint force'
    # 2. Shoulder joint center velocity
    # 3. Shoulder moment
    # 4. Proximal segment angular velocity (torso)
    # 5. Distal segment angular velocity (upper arm)
    
    # Let's use session_pitch and time as keys
    merged = landmarks_df[['session_pitch', 'time', 'shoulder_jc_x', 'shoulder_jc_y', 'shoulder_jc_z', 'fp_100_time', 'BR_time']].copy()
    
    # Add forces/moments
    force_cols = ['shoulder_thorax_force_x', 'shoulder_thorax_force_y', 'shoulder_thorax_force_z',
                  'shoulder_thorax_moment_x', 'shoulder_thorax_moment_y', 'shoulder_thorax_moment_z']
    merged = merged.merge(forces_moments_df[['session_pitch', 'time'] + force_cols], on=['session_pitch', 'time'])
    
    # Add angular velocities
    # torso_velo_x/y/z and shoulder_velo_x/y/z
    velo_cols = ['torso_velo_x', 'torso_velo_y', 'torso_velo_z',
                 'shoulder_velo_x', 'shoulder_velo_y', 'shoulder_velo_z']
    merged = merged.merge(joint_velos_df[['session_pitch', 'time'] + velo_cols], on=['session_pitch', 'time'])

    results = []
    unique_pitches = merged['session_pitch'].unique()
    
    print(f"Processing {len(unique_pitches)} pitches...")
    
    for pitch in unique_pitches:
        group = merged[merged['session_pitch'] == pitch].sort_values('time')
        
        # Define bounds
        fp_time = group['fp_100_time'].iloc[0]
        br_time = group['BR_time'].iloc[0]
        
        if pd.isna(fp_time) or pd.isna(br_time):
            continue
            
        phase = group[(group['time'] >= fp_time) & (group['time'] <= br_time)].copy()
        if len(phase) < 2:
            continue
            
        # 1. Calculate Joint Center Velocity (v_joint)
        # diff / dt
        dt = phase['time'].diff().mean()
        v_joint_x = np.gradient(phase['shoulder_jc_x'], phase['time'])
        v_joint_y = np.gradient(phase['shoulder_jc_y'], phase['time'])
        v_joint_z = np.gradient(phase['shoulder_jc_z'], phase['time'])
        
        # 2. Calculate Joint Force Power (JFP)
        # P_JFP = F dot v
        phase['P_JFP'] = (phase['shoulder_thorax_force_x'] * v_joint_x +
                          phase['shoulder_thorax_force_y'] * v_joint_y +
                          phase['shoulder_thorax_force_z'] * v_joint_z)
                          
        # 3. Calculate STP components
        # P_prox = M dot omega_prox
        phase['P_prox'] = (phase['shoulder_thorax_moment_x'] * np.radians(phase['torso_velo_x']) +
                           phase['shoulder_thorax_moment_y'] * np.radians(phase['torso_velo_y']) +
                           phase['shoulder_thorax_moment_z'] * np.radians(phase['torso_velo_z']))
                           
        # P_dist = M dot (omega_prox + omega_joint) -> relative velo
        # upper_arm absolute velo = torso_velo + shoulder_velo (if conventions match)
        omega_dist_x = np.radians(phase['torso_velo_x'] + phase['shoulder_velo_x'])
        omega_dist_y = np.radians(phase['torso_velo_y'] + phase['shoulder_velo_y'])
        omega_dist_z = np.radians(phase['torso_velo_z'] + phase['shoulder_velo_z'])
        
        phase['P_dist'] = (phase['shoulder_thorax_moment_x'] * omega_dist_x +
                           phase['shoulder_thorax_moment_y'] * omega_dist_y +
                           phase['shoulder_thorax_moment_z'] * omega_dist_z)
                           
        # 4. Filter for transfer (Min of absolute values if signs are opposite? Or shared part?)
        # Blog says: intersection of powers of opposite segments. 
        # In practice, STP transfer = min(|P_prox|, |P_dist|) when signs are opposite. 
        # However, let's look at OBP convention.
        
        # Based on blog: P_transfer_STP = min(|P_prox|, |P_dist|)
        # Let's count which is smaller
        prox_abs = phase['P_prox'].abs()
        dist_abs = phase['P_dist'].abs()
        
        phase['P_transfer_STP'] = np.minimum(prox_abs, dist_abs)
        
        # Total Power Transfer
        phase['P_total_transfer'] = phase['P_JFP'] + phase['P_transfer_STP']
        
        # Integration
        # Energy = sum(P * dt)
        try:
            # np.trapz is the traditional name, np.trapezoid is the new one in 1.25+
            if hasattr(np, 'trapz'):
                energy_transfer = np.trapz(phase['P_total_transfer'], phase['time'])
            else:
                energy_transfer = np.trapezoid(phase['P_total_transfer'], phase['time'])
        except Exception as e:
            print(f"Integration error for {pitch}: {e}")
            continue
        
        # Stats on min
        n_prox_smaller = (prox_abs < dist_abs).sum()
        n_dist_smaller = (dist_abs < prox_abs).sum()
        
        results.append({
            'session_pitch': pitch,
            'calc_shoulder_transfer': energy_transfer,
            'prox_smaller_count': n_prox_smaller,
            'dist_smaller_count': n_dist_smaller,
            'total_frames': len(phase)
        })
        
    print(f"Total calculated results: {len(results)}")
    if not results:
        print("No valid results calculated. Check FP/BR times and data merging.")
        return

    results_df = pd.DataFrame(results)
    
    # Comparison
    print("Merging with POI data...")
    comparison = results_df.merge(poi_df[['session_pitch', 'shoulder_transfer_fp_br', 'pitch_speed_mph']], on='session_pitch')
    
    if comparison.empty:
        print("No overlapping trials found between calculated results and POI data.")
        return
    # Overall analysis
    avg_prox_smaller = comparison['prox_smaller_count'].sum()
    avg_dist_smaller = comparison['dist_smaller_count'].sum()
    
    print("\n--- RESULTS ---")
    print(f"Proximal is smaller in {avg_prox_smaller / (avg_prox_smaller + avg_dist_smaller):.1%} of frames.")
    print(f"Distal is smaller in {avg_dist_smaller / (avg_prox_smaller + avg_dist_smaller):.1%} of frames.")
    
    correlation = comparison['calc_shoulder_transfer'].corr(comparison['shoulder_transfer_fp_br'])
    print(f"Correlation with POI shoulder_transfer_fp_br: {correlation:.4f}")
    
    # Save results
    comparison.to_csv('shoulder_transfer_comparison.csv', index=False)
    print("Results saved to shoulder_transfer_comparison.csv")
    
    # Final report
    with open('shoulder_transfer_report.txt', 'w', encoding='utf-8') as f:
        f.write("Shoulder Transfer Analysis Report\n")
        f.write("=================================\n\n")
        f.write(f"Definition used: Energy Transfer = Integral of (JFP + STP_Transfer) from FP to BR\n")
        f.write(f"STP_Transfer = min(|P_prox|, |P_dist|)\n\n")
        f.write(f"Analysis Summary:\n")
        f.write(f"- Total pitches analyzed: {len(comparison)}\n")
        f.write(f"- Correlation with POI: {correlation:.4f}\n")
        f.write(f"- Min Power Transfer Location:\n")
        f.write(f"  * Proximal (Torso side) is smaller: {avg_prox_smaller / (avg_prox_smaller + avg_dist_smaller):.1%}\n")
        f.write(f"  * Distal (Upper Arm side) is smaller: {avg_dist_smaller / (avg_prox_smaller + avg_dist_smaller):.1%}\n\n")
        f.write(f"Conclusion:\n")
        if avg_prox_smaller > avg_dist_smaller:
            f.write("最小值通常發生在 **近端 (Proximal)**。\n")
        else:
            f.write("最小值通常發生在 **遠端 (Distal)**。\n")
            
    # --- Visualization ---
    plt.figure(figsize=(10, 8))
    
    # 1. Calc vs POI Scatter
    plot_df = comparison.copy()
    plot_df['abs_calc'] = plot_df['calc_shoulder_transfer'].abs()
    
    x = plot_df['abs_calc']
    y = plot_df['shoulder_transfer_fp_br']
    plt.scatter(x, y, alpha=0.5, label='Data Points')
    
    # Regression line
    m, b = np.polyfit(x, y, 1)
    plt.plot(x, m*x + b, color='red', label=f'Fit: y={m:.2f}x+{b:.2f}')
    
    corr_abs = x.corr(y)
    plt.title(f'Shoulder Transfer (Integrated) vs POI\nCorrelation (Abs Calc): {corr_abs:.4f}', fontweight='bold')
    plt.xlabel('Calculated Shoulder Transfer (Abs, J)')
    plt.ylabel('POI Shoulder Transfer (J)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_img = 'shoulder_transfer_scatter.png'
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"Scatter plot saved: {output_img}")
    
    # 2. Calc vs Pitch Speed
    plt.figure(figsize=(10, 8))
    x_speed = plot_df['pitch_speed_mph']
    plt.scatter(x_speed, plot_df['abs_calc'], alpha=0.5, color='green', label='Data Points')
    
    # Regression line
    m_s, b_s = np.polyfit(x_speed, plot_df['abs_calc'], 1)
    plt.plot(x_speed, m_s*x_speed + b_s, color='orange', label=f'Fit: y={m_s:.2f}x+{b_s:.2f}')
    
    plt.title('Calculated Shoulder Transfer vs Pitch Speed', fontweight='bold')
    plt.xlabel('Pitch Speed (mph)')
    plt.ylabel('Calculated Shoulder Transfer (Abs, J)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_img_speed = 'shoulder_transfer_vs_speed.png'
    plt.savefig(output_img_speed, dpi=300, bbox_inches='tight')
    print(f"Speed scatter plot saved: {output_img_speed}")

    print("\nDone.")

if __name__ == "__main__":
    calculate_shoulder_transfer()
