import pandas as pd
import numpy as np

def run():
    poi = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/poi/poi_metrics.csv')
    ja = pd.read_csv('d:/baseball/pitching/obp/baseball_pitching/data/full_sig/joint_angles.csv')
    
    sp = poi['session_pitch'].iloc[0]
    
    # Standard metrics
    fp_ext_rot = poi[poi['session_pitch']==sp]['shoulder_external_rotation_fp'].iloc[0]
    fp_abd = poi[poi['session_pitch']==sp]['shoulder_abduction_fp'].iloc[0]
    fp_hor_abd = poi[poi['session_pitch']==sp]['shoulder_horizontal_abduction_fp'].iloc[0]
    
    # Advanced metrics at FP
    ja_sp = ja[ja['session_pitch']==sp]
    fp_time = ja_sp['fp_100_time'].iloc[0]
    
    times = ja_sp['time'].values
    idx = np.argmin(np.abs(times - fp_time))
    
    adv_x = ja_sp['shoulder_angle_x'].iloc[idx]
    adv_y = ja_sp['shoulder_angle_y'].iloc[idx]
    adv_z = ja_sp['shoulder_angle_z'].iloc[idx]
    
    print(f"Pitch: {sp}")
    print("Standard (POI):")
    print(f"  Horz Abduction: {fp_hor_abd}")
    print(f"  Abduction:      {fp_abd}")
    print(f"  Ext Rotation:   {fp_ext_rot}")
    print("Advanced (joint_angles @ fp):")
    print(f"  shoulder_angle_x: {adv_x}")
    print(f"  shoulder_angle_y: {adv_y}")
    print(f"  shoulder_angle_z: {adv_z}")
            
run()
