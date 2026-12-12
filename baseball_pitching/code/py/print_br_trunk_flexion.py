
import pandas as pd
import os

def main():
    poi_path = '../../data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print("POI data not found.")
        return

    df = pd.read_csv(poi_path)
    
    # Sort by pitch speed descending
    df = df.sort_values('pitch_speed_mph', ascending=False)
    
    # Select Fast and Median
    fast_pitch = df.iloc[0]
    median_pitch = df.iloc[len(df)//2]
    
    print("-" * 30)
    print(f"Fast Pitch ({fast_pitch['session_pitch']}):")
    print(f"  Speed: {fast_pitch['pitch_speed_mph']} mph")
    print(f"  Trunk Flexion at BR: {fast_pitch['torso_anterior_tilt_br']:.2f} deg")
    print("-" * 30)
    print(f"Median Pitch ({median_pitch['session_pitch']}):")
    print(f"  Speed: {median_pitch['pitch_speed_mph']} mph")
    print(f"  Trunk Flexion at BR: {median_pitch['torso_anterior_tilt_br']:.2f} deg")
    print("-" * 30)

if __name__ == "__main__":
    main()
