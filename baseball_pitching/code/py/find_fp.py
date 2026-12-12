import pandas as pd

meta = pd.read_csv('../../data/metadata.csv')
session_pitch = '2918_1'
p_meta = meta[meta['session_pitch'] == session_pitch].iloc[0]
mass_kg = p_meta['session_mass_kg']
bw_N = mass_kg * 9.80665

print(f"session_mass_kg: {mass_kg:.2f} kg")
print(f"100% BW in Newtons: {bw_N:.2f} N")

try:
    fp_data = pd.read_csv('../../data/full_sig/force_plate.csv')
    p_fp = fp_data[fp_data['session_pitch'] == session_pitch]
    
    # Check if lead_force_z is in Newtons or %BW
    max_z = p_fp['lead_force_z'].max()
    print(f"Max lead_force_z: {max_z:.2f}")
    
    if max_z < 10:
        print("lead_force_z appears to be normalized to Body Weights (BW).")
        threshold = 1.0
    else:
        print("lead_force_z appears to be in Newtons.")
        threshold = bw_N

    # Find first time lead_force_z >= threshold after 0.5s
    fp_candidates = p_fp[(p_fp['time'] > 0.5) & (p_fp['lead_force_z'] >= threshold)]
    
    if not fp_candidates.empty:
        new_fp_time = fp_candidates.iloc[0]['time']
        grf_val = fp_candidates.iloc[0]['lead_force_z']
        print(f"Found new FP time (>= 100% BW): t = {new_fp_time:.4f}s with GRF_z = {grf_val:.2f}")
    else:
        print("Could not find any time where lead_force_z >= 100% BW.")

    # Also check what the old FP time was
    poi = pd.read_csv('../../data/poi/poi_metrics.csv')
    old_fp = poi[poi['session_pitch'] == session_pitch].iloc[0]['fp_100_time']
    print(f"Old fp_100_time: {old_fp:.4f}s")
    
except Exception as e:
    print(f"Error: {e}")
