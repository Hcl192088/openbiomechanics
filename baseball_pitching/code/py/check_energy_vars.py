import pandas as pd
import numpy as np

# 載入數據
df = pd.read_csv('data/poi/poi_metrics.csv')

# 查找所有能量相關變數
energy_keywords = ['generation', 'absorption', 'transfer']
energy_cols = []

for col in df.columns:
    if any(keyword in col.lower() for keyword in energy_keywords):
        energy_cols.append(col)

print(f"所有能量相關變數 (共 {len(energy_cols)} 個):")
print("="*50)

# 按類型分組
generation_vars = [col for col in energy_cols if 'generation' in col.lower()]
absorption_vars = [col for col in energy_cols if 'absorption' in col.lower()]
transfer_vars = [col for col in energy_cols if 'transfer' in col.lower()]

print("GENERATION 變數:")
for i, var in enumerate(generation_vars, 1):
    print(f"{i:2d}. {var}")

print(f"\nABSORPTION 變數:")
for i, var in enumerate(absorption_vars, 1):
    print(f"{i:2d}. {var}")

print(f"\nTRANSFER 變數:")
for i, var in enumerate(transfer_vars, 1):
    print(f"{i:2d}. {var}")

print(f"\n統計:")
print(f"Generation: {len(generation_vars)} 個")
print(f"Absorption: {len(absorption_vars)} 個") 
print(f"Transfer: {len(transfer_vars)} 個")
print(f"總計: {len(energy_cols)} 個")

# 檢查數據完整性
print(f"\n數據完整性檢查:")
for var in energy_cols:
    valid_count = df[var].notna().sum()
    total_count = len(df)
    percentage = (valid_count / total_count) * 100
    print(f"{var}: {valid_count}/{total_count} ({percentage:.1f}%)") 