import pandas as pd
m = pd.read_csv('../../data/metadata.csv')
p = m[m['session_pitch']=='2918_1'].iloc[0]
with open('debug_meta_clean.txt', 'w', encoding='utf-8') as f:
    for k, v in p.items():
        f.write(f"{k}: {v}\n")
