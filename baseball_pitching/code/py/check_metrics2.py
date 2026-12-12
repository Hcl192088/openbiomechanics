import pandas as pd
import numpy as np

def run():
    poi = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv')
    ja = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/full_sig/joint_angles.csv')
    
    # Get 20 random pitches
    sps = poi['session_pitch'].dropna().unique()[:20]
    
    print(f"{'Pitch':<15} | {'POI_ER':<10} | {'JA_Z':<10} | {'Diff':<10} | {'Ratio':<10}")
    print("-" * 65)
    
    for sp in sps:
        try:
            fp_ext_rot = poi[poi['session_pitch']==sp]['shoulder_external_rotation_fp'].iloc[0]
            
            ja_sp = ja[ja['session_pitch']==sp]
            if len(ja_sp) == 0: continue
            
            fp_time = ja_sp['fp_100_time'].iloc[0]
            if pd.isna(fp_time): continue
            
            times = ja_sp['time'].values
            idx = np.argmin(np.abs(times - fp_time))
            adv_z = ja_sp['shoulder_angle_z'].iloc[idx]
            
            diff = fp_ext_rot - adv_z
            ratio = fp_ext_rot / adv_z if adv_z != 0 else np.nan
            
            print(f"{sp:<15} | {fp_ext_rot:<10.2f} | {adv_z:<10.2f} | {diff:<10.2f} | {ratio:<10.2f}")
        except Exception as e:
            pass
            
run()
