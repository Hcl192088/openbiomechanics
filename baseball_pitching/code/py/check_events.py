import pandas as pd
import ezc3d

metadata = pd.read_csv('../../data/metadata.csv')
p = metadata[metadata['session_pitch']=='2918_1'].iloc[0]
user_id = int(p['user'])
c3d_path = f'../../data/c3d/{user_id:06d}/{p["filename_new"]}'
print(f"Loading {c3d_path}...")

c = ezc3d.c3d(c3d_path)
event_params = c['parameters'].get('EVENT')
if event_params:
    times = event_params.get('TIMES', {}).get('value', [])
    labels = event_params.get('LABELS', {}).get('value', [])
    print("C3D Internal Events:")
    for i in range(len(labels)):
        lbl = labels[i].decode('utf-8') if isinstance(labels[i], bytes) else str(labels[i])
        t = times[1][i] if len(times) > 1 else times[i]
        print(f"  {lbl}: time = {t}")

print("\nPOI times:")
poi = pd.read_csv('../../data/poi/poi_metrics.csv')
p_poi = poi[poi['session_pitch']=='2918_1'].iloc[0]
print(p_poi.filter(like='fp_'))
