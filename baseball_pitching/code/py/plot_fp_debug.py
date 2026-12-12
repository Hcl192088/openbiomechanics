import pandas as pd
import matplotlib.pyplot as plt

session_pitch = '2918_1'
fp = pd.read_csv('../../data/full_sig/force_plate.csv')
p_fp = fp[fp['session_pitch'] == session_pitch]

lm = pd.read_csv('../../data/full_sig/landmarks.csv')
p_lm = lm[lm['session_pitch'] == session_pitch]

fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Force Z (N)', color='tab:red')
ax1.plot(p_fp['time'], p_fp['lead_force_z'], color='tab:red', label='Lead Force Z')
ax1.tick_params(axis='y', labelcolor='tab:red')

ax2 = ax1.twinx()
ax2.set_ylabel('Ankle Z (m)', color='tab:blue')
ax2.plot(p_lm['time'], p_lm['lead_ankle_jc_z'], color='tab:blue', label='Ankle Z')
ax2.tick_params(axis='y', labelcolor='tab:blue')

# Mark official FP
official_fp = 0.863
ax1.axvline(x=official_fp, color='green', linestyle='--', label='Official FP (0.863s)')

plt.title(f'Force and Height Analysis for {session_pitch}')
plt.savefig('fp_analysis.png')
print(f"Plot saved to fp_analysis.png")

# Print values around 0.86 and 1.1
print("\nStats at t=0.863s:")
row_fp_early = p_fp.iloc[(p_fp['time']-0.863).abs().argsort()[:1]]
row_lm_early = p_lm.iloc[(p_lm['time']-0.863).abs().argsort()[:1]]
print(f"  Force: {row_fp_early['lead_force_z'].values[0]:.2f} N")
print(f"  Ankle Z: {row_lm_early['lead_ankle_jc_z'].values[0]:.4f} m")

print("\nStats at t=1.100s:")
row_fp_late = p_fp.iloc[(p_fp['time']-1.1).abs().argsort()[:1]]
row_lm_late = p_lm.iloc[(p_lm['time']-1.1).abs().argsort()[:1]]
print(f"  Force: {row_fp_late['lead_force_z'].values[0]:.2f} N")
print(f"  Ankle Z: {row_lm_late['lead_ankle_jc_z'].values[0]:.4f} m")
