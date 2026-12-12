import pandas as pd
import numpy as np
from scipy.stats import pearsonr

def find_actual_fp(sp, lm_df, meta_p):
    p_lm = lm_df[lm_df['session_pitch'] == sp]
    if p_lm.empty: return None
    
    # Visual check: Ankle Z descending to minimum
    ankle_z = p_lm['lead_ankle_jc_z'].values
    z_times = p_lm['time'].values
    
    # Threshold: min + 1.5cm
    z_min = np.min(ankle_z)
    thresh = z_min + 0.015
    
    # Landing window: Usually occurs after 0.5s in these recordings
    landing_window = (z_times > 0.5)
    landed_idx = np.where((ankle_z <= thresh) & landing_window)[0]
    
    if len(landed_idx) > 0:
        return z_times[landed_idx[0]]
    return None

print("Loading data...")
ja = pd.read_csv('../../data/full_sig/joint_angles.csv')
lm = pd.read_csv('../../data/full_sig/landmarks.csv')
meta = pd.read_csv('../../data/metadata.csv')
poi = pd.read_csv('../../data/poi/poi_metrics.csv')

# Ensure session_pitch is string
for df in [ja, lm, meta, poi]:
    df['session_pitch'] = df['session_pitch'].astype(str)

poi_sub = poi[['session_pitch', 'elbow_varus_moment']]

pitches = ja['session_pitch'].unique()
print(f"Total pitches to process: {len(pitches)}")

results = []
for sp in pitches:
    try:
        m_rows = meta[meta['session_pitch'] == sp]
        if m_rows.empty: continue
        m_p = m_rows.iloc[0]
        
        p_ja = ja[ja['session_pitch'] == sp]
        if p_ja.empty: continue
        
        hss = p_ja['torso_pelvis_angle_z'].values
        times = p_ja['time'].values
        
        ofp = p_ja['fp_100_time'].iloc[0]
        obr = p_ja['BR_time'].iloc[0]
        
        # Recalculate FP based on Ankle Height
        afp = find_actual_fp(sp, lm, m_p)
        if afp is None: afp = ofp
        
        # Find peak HSS relative to the new FP
        # Look in window [afp - 0.2, obr]
        window = (times >= (afp - 0.2)) & (times <= obr)
        if not np.any(window): continue
        
        peak_idx = np.argmax(hss[window])
        pt = times[window][peak_idx]
        
        # New Percentage
        # (Peak - FP) / (BR - FP) * 100
        denom = obr - afp
        if denom <= 0: continue
        
        pct = (pt - afp) / denom * 100
        
        results.append({
            'session_pitch': sp,
            'afp': afp,
            'obr': obr,
            'peak_time': pt,
            'hss_pct': pct
        })
    except Exception:
        continue

res_df = pd.DataFrame(results)
print(f"Processed {len(res_df)} pitches successfully.")

if res_df.empty:
    print("Error: No pitches processed.")
else:
    final_df = res_df.merge(poi_sub, on='session_pitch', how='inner')
    final_df = final_df.dropna(subset=['hss_pct', 'elbow_varus_moment'])
    
    if len(final_df) > 2:
        r, p = pearsonr(final_df['hss_pct'], final_df['elbow_varus_moment'])
        print(f"\nResults (Ankle-Z Based FP):")
        print(f"n = {len(final_df)}")
        print(f"r = {r:.4f}")
        print(f"p = {p:.4e}")
        
        # Check specific outlier 2918_1
        row_2918 = final_df[final_df['session_pitch'] == '2918_1']
        if not row_2918.empty:
            print(f"\nPitch 2918_1 Corrected Result:")
            print(f"  Corrected FP: {row_2918['afp'].values[0]:.3f}s")
            print(f"  HSS Peak Time: {row_2918['peak_time'].values[0]:.3f}s")
            print(f"  Corrected HSS %: {row_2918['hss_pct'].values[0]:.2f}%")
            
        final_df.to_csv('corrected_hss_results.csv', index=False)
    else:
        print("Not enough data points for correlation.")
