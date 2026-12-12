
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

def test_br_pelvis():
    # Load POI metrics
    poi_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(poi_path):
        print(f"Error: {poi_path} not found.")
        return
    
    df = pd.read_csv(poi_path)
    
    # Target
    target = 'torso_anterior_tilt_br'
    
    print("="*80)
    print("PART 1: Check BR pelvis correlation with BR trunk flexion")
    print("="*80)
    
    # Check if pelvis_anterior_tilt_br exists
    if 'pelvis_anterior_tilt_br' not in df.columns:
        print("pelvis_anterior_tilt_br not found in columns!")
        print("\nAvailable pelvis columns:")
        pelvis_cols = [col for col in df.columns if 'pelvis' in col.lower()]
        for col in pelvis_cols:
            print(f"  - {col}")
        return
    
    # Direct correlation test
    valid_data = df[['pelvis_anterior_tilt_br', target]].dropna()
    corr, p_value = pearsonr(valid_data['pelvis_anterior_tilt_br'], valid_data[target])
    
    print(f"\nDirect Correlation Test:")
    print(f"pelvis_anterior_tilt_br vs {target}")
    print(f"Correlation: r = {corr:.4f}")
    print(f"P-value: {p_value:.6f}")
    print(f"Samples: {len(valid_data)}")
    print(f"R² = {corr**2:.4f}")
    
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
    print("PART 2: Random Forest with pelvis_anterior_tilt_br included")
    print("="*80)
    
    # Predictors including BR pelvis
    predictors = [
        # Include BR pelvis
        'pelvis_anterior_tilt_br',
        
        # Original predictors
        'max_pelvis_rotational_velo',
        'pelvis_rotation_fp',
        'pelvis_anterior_tilt_fp',
        'pelvis_lateral_tilt_fp',
        'torso_rotation_fp',
        'torso_anterior_tilt_fp',
        'torso_lateral_tilt_fp',
        'torso_rotation_min',
        'max_torso_rotational_velo',
        'max_rotation_hip_shoulder_separation',
        'rotation_hip_shoulder_separation_fp',
        'lead_knee_extension_angular_velo_fp', 
        'lead_knee_extension_angular_velo_max',
        'lead_knee_extension_angular_velo_br',
        'lead_knee_extension_from_fp_to_br',
        'stride_length',
        'stride_angle',
        'rear_grf_x_max', 'rear_grf_y_max', 'rear_grf_z_max', 'rear_grf_mag_max',
        'lead_grf_x_max', 'lead_grf_y_max', 'lead_grf_z_max', 'lead_grf_mag_max',
        'max_cog_velo_x',
        'cog_velo_pkh',
        'rear_hip_generation_pkh_fp',
        'rear_knee_generation_pkh_fp',
        'pelvis_lumbar_transfer_fp_br',
        'timing_peak_torso_to_peak_pelvis_rot_velo',
        'shoulder_horizontal_abduction_fp',
        'shoulder_abduction_fp',
        'shoulder_external_rotation_fp',
        'elbow_flexion_fp',
    ]
    
    # Check which cols exist
    existing_predictors = [c for c in predictors if c in df.columns]
    
    # Drop NaNs
    cols_to_keep = ['session_pitch', target] + existing_predictors
    df_clean = df[cols_to_keep].dropna()
    
    print(f"\nN samples: {len(df_clean)}")
    print(f"N predictors: {len(existing_predictors)}")
    
    # Train model
    X = df_clean[existing_predictors]
    y = df_clean[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    
    # Feature Importance
    importances = pd.DataFrame({
        'feature': existing_predictors,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n=== Top 15 Feature Importances ===")
    for idx, row in importances.head(15).iterrows():
        print(f"{row['feature']:45s} {row['importance']:.4f}")
    
    # Find pelvis_anterior_tilt_br rank
    pelvis_br_row = importances[importances['feature'] == 'pelvis_anterior_tilt_br']
    if not pelvis_br_row.empty:
        rank = importances.index[importances['feature'] == 'pelvis_anterior_tilt_br'].tolist()[0] + 1
        print("\n" + "="*80)
        print(f"*** pelvis_anterior_tilt_br rank: #{rank}")
        print(f"*** Feature importance: {pelvis_br_row['importance'].values[0]:.4f} ({pelvis_br_row['importance'].values[0]*100:.2f}%)")
        print("="*80)
    
    print("\n" + "="*80)
    print("PART 3: Explanation - Why Random Forest differs from Correlation")
    print("="*80)
    print("""
Random Forest Feature Importance vs Pearson Correlation:

1. CORRELATION (r={:.3f}):
   - Measures LINEAR relationship between TWO variables
   - Univariate analysis (one predictor at a time)
   - Ignores other predictors
   - Simple statistical association
   
2. RANDOM FOREST IMPORTANCE ({:.4f}):
   - Measures INCREMENTAL predictive power
   - Multivariate analysis (all predictors together)
   - Accounts for redundancy with other predictors
   - Shows unique contribution after considering all other variables
   
3. WHY THE DIFFERENCE:
   
   a) MULTICOLLINEARITY:
      - If pelvis_anterior_tilt_br is highly correlated with other predictors
        (e.g., torso_lateral_tilt_fp, torso_anterior_tilt_fp)
      - Random Forest splits the predictive power among correlated features
      - Each feature gets lower importance even though together they explain a lot
   
   b) NON-LINEAR RELATIONSHIPS:
      - Random Forest can capture non-linear patterns
      - Other features might have better non-linear relationships
      - Linear correlation might overestimate or underestimate true importance
   
   c) INTERACTION EFFECTS:
      - Random Forest considers feature interactions
      - pelvis_anterior_tilt_br might work through other features
      - Its effect might be mediated by other variables
   
   d) INCREMENTAL vs TOTAL VALUE:
      - Correlation shows TOTAL predictive value alone
      - RF importance shows INCREMENTAL value given other features
      - If other features already predict well, adding pelvis adds less
      
4. WHICH IS MORE USEFUL?
   - Correlation: Understanding simple relationships
   - RF Importance: Building predictive models with multiple features
   - Both are correct for different purposes!
""".format(corr, pelvis_br_row['importance'].values[0] if not pelvis_br_row.empty else 0))

if __name__ == "__main__":
    test_br_pelvis()
