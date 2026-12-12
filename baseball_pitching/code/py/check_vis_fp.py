import pandas as pd
import numpy as np

session_pitch = '2918_1'
lm = pd.read_csv('../../data/full_sig/landmarks.csv')
p_lm = lm[lm['session_pitch'] == session_pitch]

# Check lead ankle height
ankle_z = p_lm['lead_ankle_jc_z']
times = p_lm['time']

# Find minimum Z or when it stabilizes
min_z_idx = ankle_z.idxmin()
min_z_time = p_lm.loc[min_z_idx, 'time']
min_z_val = p_lm.loc[min_z_idx, 'lead_ankle_jc_z']

# Find when it first hits near-ground (e.g. 5cm or sth, let's look at the range)
z_range = ankle_z.max() - ankle_z.min()
print(f"Ankle Z range: {ankle_z.min():.4f} to {ankle_z.max():.4f} (range: {z_range:.4f})")

# Look at 0.86s (Official FP) vs visual
z_at_official = p_lm[p_lm['time'] >= 0.863].iloc[0]['lead_ankle_jc_z']
print(f"Ankle Z at t=0.863s: {z_at_official:.4f}")

# Find when it reaches ~min_z + 0.02 (2cm above floor) after descending
descending = p_lm[(p_lm['time'] > 0.8) & (p_lm['time'] < 1.4)]
if not descending.empty:
    actual_fp_candidates = descending[descending['lead_ankle_jc_z'] <= (ankle_z.min() + 0.01)]
    if not actual_fp_candidates.empty:
        actual_fp_time = actual_fp_candidates.iloc[0]['time']
        print(f"Visual FP (Ankle Z near min): t = {actual_fp_time:.4f}s")
    else:
        print("Could not find point near min ankle Z.")
else:
    print("Empty descending slice.")
