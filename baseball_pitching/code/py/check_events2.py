import pandas as pd
import ezc3d

with open('events.txt', 'w', encoding='utf-8') as f:
    metadata = pd.read_csv('../../data/metadata.csv')
    p = metadata[metadata['session_pitch']=='2918_1'].iloc[0]
    user_id = int(p['user'])
    c3d_path = f'../../data/c3d/{user_id:06d}/{p["filename_new"]}'
    f.write(f"Metadata start: {p.get('start_frame')} end: {p.get('end_frame')}\n")

    c = ezc3d.c3d(c3d_path)
    f.write(f"C3D first: {c['header']['points']['first_frame']} frames: {c['data']['points'].shape[2]}\n")
    
    event_params = c['parameters'].get('EVENT')
    if event_params:
        times = event_params.get('TIMES', {}).get('value', [])
        labels = event_params.get('LABELS', {}).get('value', [])
        f.write("C3D Events:\n")
        for i in range(len(labels)):
            lbl = labels[i].decode('utf-8') if isinstance(labels[i], bytes) else str(labels[i])
            t = times[1][i] if len(times) > 1 else times[i]
            f.write(f"  {lbl}: time = {t}\n")

    poi = pd.read_csv('../../data/poi/poi_metrics.csv')
    p_poi = poi[poi['session_pitch']=='2918_1'].iloc[0]
    f.write("\nPOI fp_ events:\n")
    for k, v in p_poi.items():
        if 'fp_' in k.lower():
            f.write(f"  {k}: {v}\n")
    f.write("\nEvent times from poi_metrics and other info:\n")
    for k, v in p_poi.items():
        if 'time' in k.lower():
            f.write(f"  {k}: {v}\n")
