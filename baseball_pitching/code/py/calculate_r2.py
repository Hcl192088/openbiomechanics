import pandas as pd
import numpy as np

# Load the comparison data
df = pd.read_csv('d:/baseball/pitching/obp/shoulder_transfer_comparison.csv')

# Calculate magnitude of shoulder transfer
df['abs_calc'] = df['calc_shoulder_transfer'].abs()

# Calculate correlation with pitch speed
r = df['abs_calc'].corr(df['pitch_speed_mph'])
r2 = r**2

print(f"Correlation (r) between Abs Shoulder Transfer and Pitch Speed: {r:.4f}")
print(f"R-squared (r^2): {r2:.4f}")
print(f"Percentage of variance explained: {r2*100:.2f}%")

# Also check POI's correlation for context
r_poi = df['shoulder_transfer_fp_br'].corr(df['pitch_speed_mph'])
r2_poi = r_poi**2
print(f"POI Correlation (r) with Pitch Speed: {r_poi:.4f}")
print(f"POI R-squared (r^2): {r2_poi:.4f}")
