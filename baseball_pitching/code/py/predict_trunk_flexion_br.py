
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def load_data():
    # Load POI metrics
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return None
    
    df = pd.read_csv(poi_path)
    return df

def filter_variables(df):
    # Target: Trunk Flexion at Ball Release
    target = 'torso_anterior_tilt_br'
    
    # Exclude downstream/outcome variables
    # Include: FP metrics, max values before BR, velocities, GRF, separation
    
    # Potential Predictors (Upstream factors that could influence trunk flexion at BR)
    predictors = [
        # Pelvis kinematics
        'max_pelvis_rotational_velo',
        'pelvis_rotation_fp',
        'pelvis_anterior_tilt_fp',
        'pelvis_lateral_tilt_fp',
        
        # Torso kinematics at FP and early phase
        'torso_rotation_fp',
        'torso_anterior_tilt_fp',
        'torso_lateral_tilt_fp',
        'torso_rotation_min',  # Counter rotation
        'max_torso_rotational_velo',
        
        # Hip-shoulder separation
        'max_rotation_hip_shoulder_separation',
        'rotation_hip_shoulder_separation_fp',
        
        # Lead leg kinematics
        'lead_knee_extension_angular_velo_fp', 
        'lead_knee_extension_angular_velo_max',
        'lead_knee_extension_angular_velo_br',
        'lead_knee_extension_from_fp_to_br',
        
        # Stride mechanics
        'stride_length',
        'stride_angle',
        
        # Ground reaction forces
        'rear_grf_x_max', 'rear_grf_y_max', 'rear_grf_z_max', 'rear_grf_mag_max',
        'lead_grf_x_max', 'lead_grf_y_max', 'lead_grf_z_max', 'lead_grf_mag_max',
        
        # Center of Mass
        'max_cog_velo_x',
        'cog_velo_pkh',
        
        # Energy (early phase)
        'rear_hip_generation_pkh_fp',
        'rear_knee_generation_pkh_fp',
        'pelvis_lumbar_transfer_fp_br',
        
        # Timing
        'timing_peak_torso_to_peak_pelvis_rot_velo',
        
        # Shoulder position at FP
        'shoulder_horizontal_abduction_fp',
        'shoulder_abduction_fp',
        'shoulder_external_rotation_fp',
        
        # Elbow at FP
        'elbow_flexion_fp',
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

def plot_results(y_test, y_pred, df_clean, target, importances):
    # Plot 1: Predicted vs Actual
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    
    # Ideal line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    r2 = r2_score(y_test, y_pred)
    plt.xlabel('Actual Trunk Flexion at BR (deg)')
    plt.ylabel('Predicted Trunk Flexion at BR (deg)')
    plt.title(f'Predicted vs Actual Trunk Flexion at Ball Release (R²={r2:.3f})')
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/trunk_flexion_br_prediction_scatter.png', dpi=300)
    plt.close()
    
    # Plot 2: Top 10 Feature Importances
    top_10 = importances.head(10)
    plt.figure(figsize=(12, 8))
    sns.barplot(data=top_10, y='feature', x='importance', palette='viridis')
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature')
    plt.title('Top 10 Predictors of Trunk Flexion at Ball Release')
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/trunk_flexion_br_top_predictors.png', dpi=300)
    plt.close()
    
    # Plot 3: Scatter plots for top 3 predictors
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx in range(3):
        if idx < len(importances):
            feature = importances.iloc[idx]['feature']
            importance = importances.iloc[idx]['importance']
            
            ax = axes[idx]
            
            # Get data for this feature
            x_data = df_clean[feature]
            y_data = df_clean[target]
            
            # Scatter plot
            ax.scatter(x_data, y_data, alpha=0.5)
            
            # Regression line
            z = np.polyfit(x_data, y_data, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x_data.min(), x_data.max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.8)
            
            # Correlation
            corr = x_data.corr(y_data)
            
            ax.set_xlabel(feature)
            ax.set_ylabel('Trunk Flexion at BR (deg)')
            ax.set_title(f'{feature}\nImportance: {importance:.3f}, r={corr:.3f}')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/trunk_flexion_br_top3_scatter.png', dpi=300)
    plt.close()

def main():
    df = load_data()
    if df is None:
        return
        
    df_clean, target, predictors = filter_variables(df)
    print(f"N samples: {len(df_clean)}")
    print(f"N predictors: {len(predictors)}")
    
    model, importances, y_test, y_pred = train_model(df_clean, target, predictors)
    
    print("\n=== Top 15 Predictors of Trunk Flexion at Ball Release ===")
    for idx, row in importances.head(15).iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")
    
    # Check pelvis_anterior_tilt_fp specifically
    pelvis_ant = importances[importances['feature'] == 'pelvis_anterior_tilt_fp']
    if not pelvis_ant.empty:
        rank = importances.index[importances['feature'] == 'pelvis_anterior_tilt_fp'].tolist()[0] + 1
        print(f"\n*** pelvis_anterior_tilt_fp rank: #{rank}, importance: {pelvis_ant['importance'].values[0]:.4f} ***")
    
    # Generate plots
    plot_results(y_test, y_pred, df_clean, target, importances)
    
    print("\nAnalysis Complete. Images saved to baseball_pitching/imgs/")

if __name__ == "__main__":
    main()
