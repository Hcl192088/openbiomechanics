import pandas as pd
df = pd.read_csv('../../data/full_sig/landmarks.csv', nrows=0)
with open('landmark_cols.txt', 'w') as f:
    f.write('\n'.join(df.columns.tolist()))
