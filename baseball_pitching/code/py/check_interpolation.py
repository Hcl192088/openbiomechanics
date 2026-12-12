import pandas as pd
import numpy as np

def run():
    poi = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv')
    ja = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/full_sig/joint_angles.csv')
    
    sps = poi['session_pitch'].dropna().unique()[:20]
    
    with open('d:/baseball/pitching/obp/fp_times_out.txt', 'w', encoding='utf-8') as f:
        f.write(f"{'Pitch':<10} | {'POI_ER_FP':<10} | {'JA_Z@100':<10} | {'Diff':<10} | {'MinDiff_10ms':<12} | {'Time_Offset':<12}\n")
        f.write("-" * 75 + "\n")
        
        for sp in sps:
            try:
                fp_ext_rot = poi[poi['session_pitch']==sp]['shoulder_external_rotation_fp'].iloc[0]
                
                ja_sp = ja[ja['session_pitch']==sp]
                if len(ja_sp) == 0: continue
                
                fp_100 = ja_sp['fp_100_time'].iloc[0]
                if pd.isna(fp_100): continue
                
                times = ja_sp['time'].values
                z_angles = ja_sp['shoulder_angle_z'].values
                
                # closest to fp_100
                idx_100 = np.argmin(np.abs(times - fp_100))
                adv_z_100 = z_angles[idx_100]
                
                diff = fp_ext_rot - adv_z_100
                
                # Look in a window of +/- 30ms around fp_100
                window_mask = np.abs(times - fp_100) < 0.03
                if not np.any(window_mask): continue
                
                window_angles = z_angles[window_mask]
                window_times = times[window_mask]
                
                abs_diffs = np.abs(window_angles - fp_ext_rot)
                min_idx = np.argmin(abs_diffs)
                min_diff = window_angles[min_idx] - fp_ext_rot
                time_offset = window_times[min_idx] - fp_100
                
                f.write(f"{sp:<10} | {fp_ext_rot:<10.2f} | {adv_z_100:<10.2f} | {diff:<10.2f} | {min_diff:<12.2f} | {time_offset:<12.4f}\n")
            except Exception as e:
                pass
            
run()
