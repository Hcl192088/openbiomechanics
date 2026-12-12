import pandas as pd
import ezc3d

metadata = pd.read_csv('../../data/metadata.csv')
p = metadata[metadata['session_pitch']=='2918_1'].iloc[0]
user_id = int(p['user'])
c3d_path = f'../../data/c3d/{user_id:06d}/{p["filename_new"]}'

c = ezc3d.c3d(c3d_path)
fps = c['header']['points']['frame_rate']
first = c['header']['points']['first_frame']
frames = c['data']['points'].shape[2]

ja = pd.read_csv('../../data/full_sig/joint_angles.csv')
p_ja = ja[ja['session_pitch']=='2918_1']
ja_start = p_ja['time'].min()
ja_end = p_ja['time'].max()
ja_len = len(p_ja)
fp_time = p_ja['fp_100_time'].iloc[0]

with open('debug_time.txt', 'w') as f:
    f.write(f"C3D: fps={fps}, first={first}, n={frames}\n")
    f.write(f"JA: start={ja_start}, end={ja_end}, n={ja_len}\n")
    f.write(f"FP Time in JA: {fp_time}\n")
    f.write(f"Calculated C3D [0] time: {(first + 0 - 1) / fps}\n")
    f.write(f"Calculated C3D [312] time: {(first + 312 - 1) / fps}\n")
    f.write(f"Calculated C3D [n-1] time: {(first + frames - 1 - 1) / fps}\n")
