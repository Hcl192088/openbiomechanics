
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import pearsonr
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def extract_br_pelvis():
    print("="*80)
    print("Extracting pelvis_anterior_tilt at BR from full signal data")
    print("="*80)
    
    # Load joint angles
    joint_angles_path = 'baseball_pitching/data/full_sig/joint_angles.csv'
    if not os.path.exists(joint_angles_path):
        print(f"Error: {joint_angles_path} not found.")
        return None
    
    print("\nLoading joint_angles.csv...")
    joint_angles = pd.read_csv(joint_angles_path)
    
    print(f"Total rows: {len(joint_angles)}")
    print(f"Unique pitches: {joint_angles['session_pitch'].nunique()}")
    
    # Extract pelvis_anterior_tilt at BR
    br_pelvis_list = []
    
    for session_pitch, group in joint_angles.groupby('session_pitch'):
        br_time = group['BR_time'].iloc[0]
        
        if pd.notna(br_time):
            # Find closest time to BR
            br_idx = np.argmin(np.abs(group['time'] - br_time))
            pelvis_ant_tilt_br = group['pelvis_angle_x'].iloc[br_idx]
            torso_ant_tilt_br = group['torso_angle_x'].iloc[br_idx]
            
            br_pelvis_list.append({
                'session_pitch': session_pitch,
                'pelvis_anterior_tilt_br': pelvis_ant_tilt_br,
                'torso_anterior_tilt_br': torso_ant_tilt_br
            })
    
    br_pelvis_df = pd.DataFrame(br_pelvis_list)
    print(f"\nExtracted BR pelvis data for {len(br_pelvis_df)} pitches")
    
    return br_pelvis_df

def test_correlation_and_rf(br_pelvis_df):
    # Load POI data
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    df_poi = pd.read_csv(poi_path)
    
    # Merge BR pelvis data
    df = df_poi.merge(br_pelvis_df[['session_pitch', 'pelvis_anterior_tilt_br']], 
                      on='session_pitch', how='left')
    
    target = 'torso_anterior_tilt_br'
    
    print("\n" + "="*80)
    print("PART 1: Direct Correlation Test")
    print("="*80)
    
    valid_data = df[['pelvis_anterior_tilt_br', target]].dropna()
    corr, p_value = pearsonr(valid_data['pelvis_anterior_tilt_br'], valid_data[target])
    
    print(f"\npelvis_anterior_tilt_br vs {target}")
    print(f"Correlation: r = {corr:.4f}")
    print(f"P-value: {p_value:.10f}")
    print(f"Samples: {len(valid_data)}")
    print(f"R-squared (correlation) = {corr**2:.4f}")
    
    # Scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(valid_data['pelvis_anterior_tilt_br'], valid_data[target], alpha=0.5)
    
    # Regression line
    z = np.polyfit(valid_data['pelvis_anterior_tilt_br'], valid_data[target], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid_data['pelvis_anterior_tilt_br'].min(), 
                         valid_data['pelvis_anterior_tilt_br'].max(), 100)
    plt.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
    
    plt.xlabel('Pelvis Anterior Tilt at BR (deg)')
    plt.ylabel('Trunk Flexion at BR (deg)')
    plt.title(f'BR Pelvis Anterior Tilt vs BR Trunk Flexion\nr={corr:.3f}, p<0.001, n={len(valid_data)}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('baseball_pitching/imgs/br_pelvis_vs_br_trunk_correlation.png', dpi=300)
    plt.close()
    print("\nScatter plot saved: br_pelvis_vs_br_trunk_correlation.png")
    
    print("\n" + "="*80)
    print("PART 2: Random Forest with pelvis_anterior_tilt_br")
    print("="*80)
    
    # Predictors
    predictors = [
        'pelvis_anterior_tilt_br',  # New BR predictor
        'pelvis_anterior_tilt_fp',
        'torso_lateral_tilt_fp',
        'torso_anterior_tilt_fp',
        'shoulder_horizontal_abduction_fp',
        'lead_knee_extension_from_fp_to_br',
        'rotation_hip_shoulder_separation_fp',
        'rear_grf_x_max',
        'max_torso_rotational_velo',
        'pelvis_lateral_tilt_fp',
        'timing_peak_torso_to_peak_pelvis_rot_velo',
        'elbow_flexion_fp',
        'max_pelvis_rotational_velo',
        'torso_rotation_fp',
        'lead_grf_x_max',
        'torso_rotation_min',
    ]
    
    existing_predictors = [c for c in predictors if c in df.columns]
    cols_to_keep = ['session_pitch', target] + existing_predictors
    df_clean = df[cols_to_keep].dropna()
    
    print(f"\nSamples: {len(df_clean)}")
    print(f"Predictors: {len(existing_predictors)}")
    
    X = df_clean[existing_predictors]
    y = df_clean[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"\nModel R²: {r2:.4f}")
    print(f"Model MAE: {mae:.4f}")
    
    importances = pd.DataFrame({
        'feature': existing_predictors,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n=== Feature Importances (Top 16) ===")
    for idx, row in importances.head(16).iterrows():
        marker = " ⭐⭐⭐" if row['feature'] == 'pelvis_anterior_tilt_br' else ""
        print(f"{idx+1:2d}. {row['feature']:45s} {row['importance']:.4f} ({row['importance']*100:5.2f}%){marker}")
    
    pelvis_br_row = importances[importances['feature'] == 'pelvis_anterior_tilt_br']
    if not pelvis_br_row.empty:
        rank = list(importances['feature']).index('pelvis_anterior_tilt_br') + 1
        imp = pelvis_br_row['importance'].values[0]
        
        print("\n" + "="*80)
        print(f"*** PELVIS_ANTERIOR_TILT_BR Summary ***")
        print(f"Rank: #{rank} / {len(existing_predictors)}")
        print(f"Feature Importance: {imp:.4f} ({imp*100:.2f}%)")
        print(f"Pearson Correlation: r = {corr:.4f} (R-squared = {corr**2:.4f})")
        print("="*80)
    
    print("\n" + "="*80)
    print("EXPLANATION: Why RF Importance ≠ Correlation")
    print("="*80)
    print(f"""
KEY FINDING:
- Correlation: r = {corr:.4f} (R-squared = {corr**2:.4f}) --> Strong relationship when alone
- RF Importance: {imp:.4f} ({imp*100:.2f}%) --> Lower importance in multivariate model

WHY THE DIFFERENCE?

1. MULTICOLLINEARITY (共線性):
   - pelvis_anterior_tilt_br correlates with OTHER predictors
   - Example: torso_lateral_tilt_fp, torso_anterior_tilt_fp, etc.
   - Random Forest SPLITS predictive power among correlated features
   - Each gets LOWER importance, but TOGETHER they explain more

2. CONDITIONAL vs MARGINAL IMPORTANCE:
   - Correlation = MARGINAL effect (ignore other variables)
   - RF Importance = CONDITIONAL effect (given all other variables)
   - Question changes from "How much does pelvis predict?" 
     to "How much EXTRA does pelvis add given we know everything else?"

3. INFORMATION REDUNDANCY:
   - If torso_lateral_tilt_fp already predicts well
   - And it's correlated with pelvis_anterior_tilt_br
   - Then pelvis adds LESS NEW INFORMATION
   - High correlation, but low incremental value

4. ANALOGY:
   - Correlation = How useful is a flashlight in the dark? (Very useful!)
   - RF Importance = How useful is a flashlight when 10 other lights are on? (Less useful!)
   
BOTH METRICS ARE CORRECT:
- Use CORRELATION to understand pairwise relationships
- Use RF IMPORTANCE to understand incremental predictive value
- They answer DIFFERENT questions!
""")

if __name__ == "__main__":
    br_pelvis_df = extract_br_pelvis()
    if br_pelvis_df is not None:
        test_correlation_and_rf(br_pelvis_df)
