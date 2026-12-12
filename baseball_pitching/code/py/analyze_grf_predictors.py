
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Set style for plots
plt.style.use('ggplot')

def analyze_leg_grf_predictors():
    # Load the data
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    metadata_path = os.path.join('baseball_pitching', 'data', 'metadata.csv')
    
    if not os.path.exists(data_path):
        print(f"Error: File not found at {data_path}")
        return
    
    if not os.path.exists(metadata_path):
        print(f"Error: Metadata file not found at {metadata_path}")
        # We'll proceed without levels if metadata is missing, but user asked for levels
        metadata = None
    else:
        metadata = pd.read_csv(metadata_path)

    df = pd.read_csv(data_path)
    
    # Merge metadata to get 'playing_level' if not already in df (it's usually not in poi_metrics)
    # Assuming 'session' or 'session_pitch' can be used to merge. 
    # Let's check if 'playing_level' is in df.
    if 'playing_level' not in df.columns and metadata is not None:
        # Ensure session is same type
        # poi_metrics: session (int), session_pitch (str)
        # metadata: likely has session or file name. 
        # Let's try to merge on 'session' if available in metadata
        if 'session' in metadata.columns:
             # Drop duplicates in metadata if one session has multiple rows (it shouldn't for session-level info)
             # Use 'session_mass_kg' instead of 'weight_kg'
             if 'session_mass_kg' in metadata.columns:
                meta_unique = metadata[['session', 'playing_level', 'session_mass_kg']].drop_duplicates()
             else:
                # Fallback if column name is different
                meta_unique = metadata[['session', 'playing_level']].drop_duplicates()
             
             df = df.merge(meta_unique, on='session', how='left')
    
    target = 'pitch_speed_mph'
    
    # Define feature groups
    rear_leg_features = ['rear_grf_x_max', 'rear_grf_y_max', 'rear_grf_z_max', 'rear_grf_mag_max']
    lead_leg_features = ['lead_grf_x_max', 'lead_grf_y_max', 'lead_grf_z_max', 'lead_grf_mag_max']
    
    # Create normalized features (force / weight) if weight is available
    # Weight is usually in kg in metadata. Force in N.
    # Normalized = N / (kg * 9.81) or just N / kg (body weights). Let's use BW.
    
    normalized_rear = []
    normalized_lead = []
    
    # Check for mass column (merged from metadata)
    mass_col = 'session_mass_kg'
    
    if mass_col in df.columns:
        print("Calculating normalized forces (BW)...")
        for col in rear_leg_features:
            norm_col = f"{col}_norm"
            df[norm_col] = df[col] / (df[mass_col] * 9.81)
            normalized_rear.append(norm_col)
            
        for col in lead_leg_features:
            norm_col = f"{col}_norm"
            df[norm_col] = df[col] / (df[mass_col] * 9.81)
            normalized_lead.append(norm_col)
    else:
        print("Weight data not found, skipping normalized analysis.")

    # Helper to get R2
    def get_r2(data, x_col, y_col):
        if x_col not in data.columns or y_col not in data.columns:
            return 0
        valid = data[[x_col, y_col]].dropna()
        if len(valid) < 10: return 0
        return valid[x_col].corr(valid[y_col]) ** 2

    # 1. Compare Rear vs Lead (Overall, Absolute)
    print("\n--- 1. Rear vs Lead (Absolute) ---")
    rear_max_r2 = max([get_r2(df, f, target) for f in rear_leg_features])
    lead_max_r2 = max([get_r2(df, f, target) for f in lead_leg_features])
    
    # Find best single predictor for each
    best_rear = max(rear_leg_features, key=lambda f: get_r2(df, f, target))
    best_lead = max(lead_leg_features, key=lambda f: get_r2(df, f, target))
    
    print(f"Best Rear Feature: {best_rear} (R2={get_r2(df, best_rear, target):.4f})")
    print(f"Best Lead Feature: {best_lead} (R2={get_r2(df, best_lead, target):.4f})")

    # 2. Absolute vs Normalized
    print("\n--- 2. Absolute vs Normalized ---")
    if normalized_rear:
        best_rear_norm = max(normalized_rear, key=lambda f: get_r2(df, f, target))
        best_lead_norm = max(normalized_lead, key=lambda f: get_r2(df, f, target))
        
        print(f"Best Rear (Abs): {best_rear} (R2={get_r2(df, best_rear, target):.4f})")
        print(f"Best Rear (Norm): {best_rear_norm} (R2={get_r2(df, best_rear_norm, target):.4f})")
        print(f"Best Lead (Abs): {best_lead} (R2={get_r2(df, best_lead, target):.4f})")
        print(f"Best Lead (Norm): {best_lead_norm} (R2={get_r2(df, best_lead_norm, target):.4f})")
    else:
        print("Skipping normalized comparison.")

    # 3. By Level (e.g. College)
    print("\n--- 3. Analysis by Playing Level ---")
    if 'playing_level' in df.columns:
        levels = df['playing_level'].dropna().unique()
        for level in levels:
            subset = df[df['playing_level'] == level]
            if len(subset) < 20: continue # Skip small groups
            
            print(f"\n[Level: {level}] (n={len(subset)})")
            
            # Recalc bests for this level
            l_best_rear = max(rear_leg_features, key=lambda f: get_r2(subset, f, target))
            l_best_lead = max(lead_leg_features, key=lambda f: get_r2(subset, f, target))
            
            print(f"  Best Rear: {l_best_rear} (R2={get_r2(subset, l_best_rear, target):.4f})")
            print(f"  Best Lead: {l_best_lead} (R2={get_r2(subset, l_best_lead, target):.4f})")
            
            if normalized_rear:
                l_best_rear_norm = max(normalized_rear, key=lambda f: get_r2(subset, f, target))
                l_best_lead_norm = max(normalized_lead, key=lambda f: get_r2(subset, f, target))
                print(f"  Best Rear (Norm): {l_best_rear_norm} (R2={get_r2(subset, l_best_rear_norm, target):.4f})")
                print(f"  Best Lead (Norm): {l_best_lead_norm} (R2={get_r2(subset, l_best_lead_norm, target):.4f})")

    else:
        print("Playing level data not available.")

if __name__ == "__main__":
    analyze_leg_grf_predictors()

