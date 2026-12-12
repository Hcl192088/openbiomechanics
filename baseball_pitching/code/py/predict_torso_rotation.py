
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import zipfile
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def load_data():
    # Load POI metrics
    poi_path = '../../data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return None, None
    
    df = pd.read_csv(poi_path)
    
    # Load Joint Velos for Time Series (just one file or extract from zip if needed)
    # Assuming joint_velos.zip is in ../../data/full_sig/
    zip_path = '../../data/full_sig/joint_velos.zip'
    
    # For time series, we'll just grab the first chunk or a specific pitch later
    # We need to handle the zip file
    return df, zip_path

def filter_variables(df):
    # Target
    target = 'max_torso_rotational_velo'
    
    # Exclude downstream/outcome variables
    # Exclude: pitch_speed, arm metrics, BR events, MER events, downstream energy
    
    # Potential Predictors (Upstream/Core/Legs)
    predictors = [
        # Pelvis (Driver)
        'max_pelvis_rotational_velo',
        'pelvis_rotation_fp',
        'pelvis_anterior_tilt_fp',
        'pelvis_lateral_tilt_fp',
        
        # Timing / Separation
        'max_rotation_hip_shoulder_separation',
        'rotation_hip_shoulder_separation_fp',
        'timing_peak_torso_to_peak_pelvis_rot_velo',
        
        # Legs / GRF
        'lead_knee_extension_angular_velo_fp', 
        'lead_knee_extension_angular_velo_max',
        'stride_length',
        'stride_angle',
        'rear_grf_x_max', 'rear_grf_y_max', 'rear_grf_z_max', 'rear_grf_mag_max',
        'lead_grf_x_max', 'lead_grf_y_max', 'lead_grf_z_max', 'lead_grf_mag_max',
        'peak_rfd_rear', 'peak_rfd_lead',
        
        # Center of Mass
        'max_cog_velo_x',
        'cog_velo_pkh',
        
        # Torso Setup (at FP)
        'torso_rotation_fp',
        'torso_anterior_tilt_fp',
        'torso_lateral_tilt_fp',
        'torso_rotation_min', # Counter rotation
        
        # Early Energy (PKH to FP)
        'rear_hip_generation_pkh_fp',
        'rear_knee_generation_pkh_fp'
    ]
    
    # Check which cols exist
    existing_predictors = [c for c in predictors if c in df.columns]
    
    # Drop NaNs in these columns, but keep session_pitch for identification
    cols_to_keep = ['session_pitch', target] + existing_predictors
    df_clean = df[cols_to_keep].dropna()
    
    return df_clean, target, existing_predictors

def train_model(df, target, predictors):
    X = df[predictors]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"Model R2: {r2:.4f}")
    print(f"Model MAE: {mae:.4f}")
    
    # Feature Importance
    importances = pd.DataFrame({
        'feature': predictors,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, importances, y_test, y_pred

def plot_scatter(y_test, y_pred, feature_data, target_data, top_feature_name):
    # Plot 1: Predicted vs Actual
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    
    # Ideal line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel('Actual Torso Rotation Velocity (deg/s)')
    plt.ylabel('Predicted Torso Rotation Velocity (deg/s)')
    plt.title('Predicted vs Actual Torso Rotation Velocity (Upstream Predictors Only)')
    plt.tight_layout()
    plt.savefig('../../imgs/torso_velo_prediction_scatter.png')
    plt.close()
    
    # Plot 2: Top Feature vs Target
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=feature_data, y=target_data, alpha=0.6)
    sns.regplot(x=feature_data, y=target_data, scatter=False, color='red')
    
    plt.xlabel(f'{top_feature_name}')
    plt.ylabel('Max Torso Rotation Velocity (deg/s)')
    plt.title(f'Correlation: {top_feature_name} vs Torso Velocity')
    plt.tight_layout()
    plt.savefig('../../imgs/torso_velo_top_feature.png')
    plt.close()

def plot_time_series(zip_path, poi_df):
    # Find a representative pitch (e.g., median velocity)
    median_velo_idx = poi_df['max_torso_rotational_velo'].argsort()[len(poi_df)//2]
    rep_pitch_id = poi_df.iloc[median_velo_idx]['session_pitch']
    
    # Find a high velocity pitch
    high_velo_idx = poi_df['max_torso_rotational_velo'].argmax()
    high_pitch_id = poi_df.iloc[high_velo_idx]['session_pitch']
    
    print(f"Representative Pitch: {rep_pitch_id}")
    print(f"High Velo Pitch: {high_pitch_id}")

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open('joint_velos.csv') as f:
                # Read efficiently: we can't filter easily without reading all or using chunks
                # But the file is large. Let's read in chunks and filter for our pitches.
                
                relevant_rows = []
                header = pd.read_csv(f, nrows=0).columns.tolist()
                
                # Reset file pointer
                f.seek(0)
                
                # Iterate
                chunk_size = 10000
                for chunk in pd.read_csv(f, chunksize=chunk_size):
                    matches = chunk[chunk['session_pitch'].isin([rep_pitch_id, high_pitch_id])]
                    if not matches.empty:
                        relevant_rows.append(matches)
                        
                ts_data = pd.concat(relevant_rows)
                
    except Exception as e:
        print(f"Error reading zip: {e}")
        return

    if ts_data.empty:
        print("No time series data found for selected pitches.")
        return

    # Plot
    plt.figure(figsize=(12, 6))
    
    # Plot High Velo
    high_data = ts_data[ts_data['session_pitch'] == high_pitch_id].sort_values('time')
    # Normalize time to BR? Or just plot. Let's center on max torso velo or just plot index if time is consistent
    # Usually we align to Foot Plant or BR. 'time' column is likely raw time.
    # We can align by peak torso velo index for visualization.
    
    def align_series(df, col):
        peak_idx = df[col].argmax()
        df = df.reset_index(drop=True)
        df['rel_frame'] = df.index - peak_idx
        return df

    high_data = align_series(high_data, 'torso_velo_z')
    
    plt.plot(high_data['rel_frame'], high_data['torso_velo_z'], label=f'High Velo Pitch (Torso)', color='red')
    plt.plot(high_data['rel_frame'], high_data['pelvis_velo_z'], label=f'High Velo Pitch (Pelvis)', color='salmon', linestyle='--')
    
    # Representative
    rep_data = ts_data[ts_data['session_pitch'] == rep_pitch_id].sort_values('time')
    rep_data = align_series(rep_data, 'torso_velo_z')
    
    plt.plot(rep_data['rel_frame'], rep_data['torso_velo_z'], label=f'Median Pitch (Torso)', color='blue')
    plt.plot(rep_data['rel_frame'], rep_data['pelvis_velo_z'], label=f'Median Pitch (Pelvis)', color='skyblue', linestyle='--')
    
    plt.xlim(-50, 50) # frames around peak
    plt.xlabel('Frames (0 = Peak Torso Velo)')
    plt.ylabel('Angular Velocity (deg/s)')
    plt.title('Pelvis and Torso Rotation Velocity Sequencing')
    plt.legend()
    plt.tight_layout()
    plt.savefig('../../imgs/torso_pelvis_velo_timeseries.png')
    plt.close()

def main():
    df, zip_path = load_data()
    if df is None:
        return
        
    df_clean, target, predictors = filter_variables(df)
    print(f"N samples: {len(df_clean)}")
    print(f"Predictors: {predictors}")
    
    model, importances, y_test, y_pred = train_model(df_clean, target, predictors)
    
    print("\nTop 10 Importances:")
    print(importances.head(10))
    
    # Plots
    top_feature = importances.iloc[0]['feature']
    plot_scatter(y_test, y_pred, df_clean[top_feature], df_clean[target], top_feature)
    
    plot_time_series(zip_path, df_clean)
    
    print("\nAnalysis Complete.")

if __name__ == "__main__":
    main()

