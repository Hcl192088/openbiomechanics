import pandas as pd
import numpy as np

def run():
    poi = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv')
    ja = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/full_sig/joint_angles.csv')
    
    sps = poi['session_pitch'].dropna().unique()[:20]
    
    with open('d:/baseball/pitching/obp/fp_times_out.txt', 'w', encoding='utf-8') as f:
        f.write(f"{'Pitch':<10} | {'Hand':<4} | {'POI_ER_FP':<10} | {'JA_Z@100':<10} | {'JA_Z@10':<10} | {'Diff_100':<10} | {'Diff_10':<10}\n")
        f.write("-" * 85 + "\n")
        
        for sp in sps:
            try:
                fp_ext_rot = poi[poi['session_pitch']==sp]['shoulder_external_rotation_fp'].iloc[0]
                hand = poi[poi['session_pitch']==sp]['p_throws'].iloc[0]
                
                ja_sp = ja[ja['session_pitch']==sp]
                if len(ja_sp) == 0: continue
                
                fp_100 = ja_sp['fp_100_time'].iloc[0]
                fp_10 = ja_sp['fp_10_time'].iloc[0]
                
                times = ja_sp['time'].values
                
                idx_100 = np.argmin(np.abs(times - fp_100)) if not pd.isna(fp_100) else -1
                adv_z_100 = ja_sp['shoulder_angle_z'].iloc[idx_100] if idx_100 != -1 else np.nan
                
                idx_10 = np.argmin(np.abs(times - fp_10)) if not pd.isna(fp_10) else -1
                adv_z_10 = ja_sp['shoulder_angle_z'].iloc[idx_10] if idx_10 != -1 else np.nan
                
                diff100 = fp_ext_rot - adv_z_100
                diff10 = fp_ext_rot - adv_z_10
                
                f.write(f"{sp:<10} | {hand:<4} | {fp_ext_rot:<10.2f} | {adv_z_100:<10.2f} | {adv_z_10:<10.2f} | {diff100:<10.2f} | {diff10:<10.2f}\n")
            except Exception as e:
                pass
            
run()
