import pandas as pd
df = pd.read_csv('high_performance/data/hp_obp.csv')
cols = ['peak_takeoff_force_[n]_mean_pp', 'peak_power_[w]_mean_pp']
print("Columns present:", [c in df.columns for c in cols])
subset = df[cols].dropna()
print("Sample data:\n", subset.head())
print("\nCorrelation:\n", subset.corr())
print("\nAre they identical?", (subset[cols[0]] == subset[cols[1]]).all())
