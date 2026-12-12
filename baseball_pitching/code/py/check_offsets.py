import pandas as pd
import numpy as np

# Load data
ja = pd.read_csv('../../data/full_sig/joint_angles.csv')
lm = pd.read_csv('../../data/full_sig/landmarks.csv')
fp = pd.read_csv('../../data/full_sig/force_plate.csv')

pitches = ja['session_pitch'].unique()[:10]  # Just check first 10
results = []

for sp in pitches:
    p_ja = ja[ja['session_pitch'] == sp]
    p_lm = lm[lm['session_pitch'] == sp]
    p_fp = fp[fp['session_pitch'] == sp]
    
    if p_ja.empty or p_lm.empty or p_fp.empty: continue
    
    official_fp = p_ja['fp_100_time'].iloc[0]
    
    # Visual FP (Ankle Z min)
    ankle_z = p_lm['lead_ankle_jc_z']
    min_z_time = p_lm.loc[ankle_z.idxmin(), 'time']
    
    # 100% BW FP (Force)
    # Get mass (need metadata)
    # For now just use a relative measure or the first peak
    # Actually let's just use the offset
    results.append({
        'sp': sp,
        'official': official_fp,
        'visual': min_z_time,
        'offset': min_z_time - official_fp
    })

res_df = pd.DataFrame(results)
print(res_df)
print(f"\nMean offset: {res_df['offset'].mean():.4f}s")
