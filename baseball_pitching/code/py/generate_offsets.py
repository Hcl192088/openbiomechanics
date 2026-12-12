import pandas as pd
import numpy as np

# Load data
ja = pd.read_csv('../../data/full_sig/joint_angles.csv')
lm = pd.read_csv('../../data/full_sig/landmarks.csv')

pitches = ja['session_pitch'].unique()
# Sample some pitches including 2918_1
check_list = list(pitches[:10])
if '2918_1' not in check_list:
    check_list.append('2918_1')

results = []

for sp in check_list:
    p_ja = ja[ja['session_pitch'] == sp]
    p_lm = lm[lm['session_pitch'] == sp]
    
    if p_ja.empty or p_lm.empty: continue
    
    ofp = p_ja['fp_100_time'].iloc[0]
    
    # Visual FP (Ankle Z min)
    ankle_z = p_lm['lead_ankle_jc_z']
    vfp = p_lm.loc[ankle_z.idxmin(), 'time']
    
    results.append({
        'sp': sp,
        'official': ofp,
        'visual': vfp,
        'offset': vfp - ofp
    })

res_df = pd.DataFrame(results)
with open('offsets_report.txt', 'w') as f:
    f.write(res_df.to_string())
    f.write(f"\n\nMean offset: {res_df['offset'].mean():.4f}s")
    f.write(f"\nMax offset: {res_df['offset'].max():.4f}s")
    f.write(f"\nMin offset: {res_df['offset'].min():.4f}s")
