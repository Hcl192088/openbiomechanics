import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.mediation import Mediation
import matplotlib.pyplot as plt
import os

# 設置路徑
BASE_DIR = r'D:\baseball\pitching\obp\baseball_pitching'
POI_FILE = os.path.join(BASE_DIR, 'data', 'poi', 'poi_metrics.csv')
METADATA_FILE = os.path.join(BASE_DIR, 'data', 'metadata.csv')

def perform_cma():
    print("正在載入資料...")
    # 載入資料
    poi_df = pd.read_csv(POI_FILE)
    meta_df = pd.read_csv(METADATA_FILE)

    # 合併資料 (基於 session_pitch)
    # 我們需要 pitch_speed_mph, max_pelvis_rotational_velo, max_torso_rotational_velo
    # 以及 confounders: session_mass_kg, session_height_m, age_yrs
    
    # 注意：兩邊都有 pitch_speed_mph，我們以 POI 的為主，並檢查一致性
    df = pd.merge(poi_df, meta_df[['session_pitch', 'session_mass_kg', 'session_height_m', 'age_yrs', 'playing_level']], 
                  on='session_pitch', how='inner')

    # 定義變數
    # A (Exposure): 骨盆旋轉速度
    # B (Mediator): 軀幹旋轉速度 
    # C (Outcome): 球速
    
    exposure = 'max_pelvis_rotational_velo'
    mediator = 'max_torso_rotational_velo'
    outcome = 'pitch_speed_mph'
    confounders = ['session_mass_kg', 'session_height_m', 'age_yrs']

    # 清洗資料：移除缺失值
    cols_to_use = [exposure, mediator, outcome] + confounders
    df_clean = df[cols_to_use].dropna().copy()
    
    print(f"原始樣本數: {len(df)}, 清洗後樣本數: {len(df_clean)}")

    # 標準化變數 (Z-score)，使結果更容易解釋
    for col in cols_to_use:
        df_clean[col] = (df_clean[col] - df_clean[col].mean()) / df_clean[col].std()

    # 1. 中介模型 (Mediator Model): 骨盆速度 -> 軀幹速度
    print("\n[Step 1] 建立中介模型 (Mediator Model)...")
    X_med = sm.add_constant(df_clean[[exposure] + confounders])
    y_med = df_clean[mediator]
    model_med = sm.OLS(y_med, X_med)  # 不要先 .fit()，Mediation 會處理
    
    # 2. 結果模型 (Outcome Model): 骨盆速度 + 軀幹速度 -> 球速
    print("[Step 2] 建立結果模型 (Outcome Model)...")
    X_out = sm.add_constant(df_clean[[exposure, mediator] + confounders])
    y_out = df_clean[outcome]
    model_out = sm.OLS(y_out, X_out)  # 不要先 .fit()

    # 3. 執行中介分析 (Mediation Analysis)
    print("[Step 3] 執行反事實架構下的中介效應拆解 (CMA)...")
    # n_rep 設置模擬次數，為了準確性建議 1000+，測試時可設小一點
    med = Mediation(model_out, model_med, exposure, mediator).fit(n_rep=500)
    
    # 產出結果摘要
    summary = med.summary()
    print("\n" + "="*60)
    print("因果中介分析結果總結 (單位: 標準差)")
    print("-" * 60)
    print(summary)
    print("="*60)

    # 視覺化邏輯 (選配)
    try:
        plot_results(df_clean, exposure, mediator, outcome)
    except Exception as e:
        print(f"繪圖時發生錯誤: {e}")
    
    return med, df_clean

def plot_results(df, exposure, mediator, outcome):
    # 這裡可以加入簡單的相關性或路徑分析圖
    plt.figure(figsize=(10, 6))
    plt.title("Variable Relationships (Standardized)")
    plt.scatter(df[exposure], df[mediator], alpha=0.3, label='Pelvis -> Torso')
    plt.scatter(df[mediator], df[outcome], alpha=0.3, label='Torso -> Ball Speed')
    plt.xlabel("Standardized Value (X or Mediator)")
    plt.ylabel("Standardized Value (Mediator or Y)")
    plt.legend()
    plt.grid(True)
    plt.savefig('mediation_plot.png')
    print("\n[Output] 相關性分佈圖已保存至 'mediation_plot.png'")

if __name__ == "__main__":
    try:
        med_result, data = perform_cma()
        print("\n分析完成！")
        print("ACME (Indirect Effect): 透過軀幹速度傳導的效應")
        print("ADE (Direct Effect): 骨盆速度對球速的直接效應")
    except Exception as e:
        print(f"分析過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()
