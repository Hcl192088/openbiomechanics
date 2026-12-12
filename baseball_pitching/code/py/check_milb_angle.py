
import pandas as pd
import os

def check_angle_correlation():
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    metadata_path = os.path.join('baseball_pitching', 'data', 'metadata.csv')
    
    if not os.path.exists(data_path) or not os.path.exists(metadata_path):
        print("Error: Files not found.")
        return

    df = pd.read_csv(data_path)
    metadata = pd.read_csv(metadata_path)
    
    if 'session' in metadata.columns:
        meta_unique = metadata[['session', 'playing_level']].drop_duplicates()
        df = df.merge(meta_unique, on='session', how='left')
    
    milb_df = df[df['playing_level'] == 'milb']
    target = 'pitch_speed_mph'
    
    features = ['rear_grf_x_max', 'rear_grf_mag_max', 'rear_grf_angle_at_max', 'stride_length']
    
    print(f"MiLB Analysis (n={len(milb_df)})")
    print(f"{'Feature':<25} | {'Corr':<8} | {'Mean':<8}")
    print("-" * 50)
    
    for f in features:
        if f in milb_df.columns:
            corr = milb_df[f].corr(milb_df[target])
            mean = milb_df[f].mean()
            print(f"{f:<25} | {corr:.4f}   | {mean:.2f}")

if __name__ == "__main__":
    check_angle_correlation()





