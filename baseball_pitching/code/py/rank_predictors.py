import pandas as pd
import numpy as np

def get_top_predictors():
    df = pd.read_csv('baseball_pitching/data/poi/poi_metrics.csv')
    target = 'pitch_speed_mph'
    
    # Exclude non-biomechanical or ID columns
    exclude = ['session', 'p_throws', 'pitch_type', 'session_pitch', 'session_height_m', 'session_weight_kg', 'height_in', 'weight_lbs', 'age']
    
    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c not in exclude and c != target]
    
    correlations = []
    for f in features:
        if df[f].isna().sum() > len(df) * 0.5: continue
        r = df[target].corr(df[f])
        if not np.isnan(r):
            correlations.append({'feature': f, 'r': r, 'abs_r': abs(r)})
            
    corr_df = pd.DataFrame(correlations).sort_values('abs_r', ascending=False)
    
    print("=== Top 15 Biomechanical Predictors of Pitch Speed (mph) ===")
    for i, row in corr_df.head(15).iterrows():
        print(f"{row['feature']:<45} | r = {row['r']:.4f} (R^2 = {row['r']**2:.4f})")

if __name__ == "__main__":
    get_top_predictors()
