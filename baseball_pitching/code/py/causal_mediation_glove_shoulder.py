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

def perform_cma_glove():
    print("正在載入資料...")
    poi_df = pd.read_csv(POI_FILE)
    meta_df = pd.read_csv(METADATA_FILE)

    # 合併資料
    df = pd.merge(poi_df, meta_df[['session_pitch', 'session_mass_kg', 'session_height_m', 'age_yrs']], 
                  on='session_pitch', how='inner')

    # 定義變數
    exposure = 'glove_shoulder_horizontal_abduction_fp'
    mediator = 'max_torso_rotational_velo'
    outcome = 'pitch_speed_mph'
    confounders = ['session_mass_kg', 'session_height_m', 'age_yrs']

    # 清洗資料
    cols_to_use = [exposure, mediator, outcome] + confounders
    df_clean = df[cols_to_use].dropna().copy()
    
    print(f"原始樣本數: {len(df)}, 清洗後樣本數: {len(df_clean)}")

    # 標準化變數 (Z-score)
    for col in cols_to_use:
        df_clean[col] = (df_clean[col] - df_clean[col].mean()) / df_clean[col].std()

    # 1. 中介模型 (Mediator Model): 手套手外展 -> 軀幹速度
    print("\n[Step 1] 建立中介模型 (Mediator Model)...")
    X_med = sm.add_constant(df_clean[[exposure] + confounders])
    y_med = df_clean[mediator]
    model_med = sm.OLS(y_med, X_med) # 不調用 .fit()

    # 2. 結果模型 (Outcome Model): 手套手外展 + 軀幹速度 -> 球速
    print("[Step 2] 建立結果模型 (Outcome Model)...")
    X_out = sm.add_constant(df_clean[[exposure, mediator] + confounders])
    y_out = df_clean[outcome]
    model_out = sm.OLS(y_out, X_out) # 不調用 .fit()

    # 3. 執行中介分析 (Mediation Analysis)
    print("[Step 3] 執行反事實架構下的中介效應拆解 (CMA)...")
    med = Mediation(model_out, model_med, exposure, mediator).fit(n_rep=500)
    
    # 產出結果摘要
    summary = med.summary()
    print("\n" + "="*60)
    print("因果中介分析結果 (手套手): 單位為標準差")
    print("-" * 60)
    print(summary)
    print("="*60)
    
    # 繪圖
    plt.figure(figsize=(10, 6))
    plt.title("Glove Shoulder (A) -> Torso Velo (B) -> Pitch Speed (C)")
    plt.scatter(df_clean[exposure], df_clean[mediator], alpha=0.3, label='Glove Abduction -> Torso Velo')
    plt.scatter(df_clean[mediator], df_clean[outcome], alpha=0.3, label='Torso Velo -> Ball Speed')
    plt.xlabel("Standardized X/Mediator")
    plt.ylabel("Standardized Mediator/Y")
    plt.legend()
    plt.grid(True)
    plt.savefig('glove_mediation_plot.png')
    print("\n[Output] 相關性分佈圖已保存至 'glove_mediation_plot.png'")

    return med

if __name__ == "__main__":
    try:
        perform_cma_glove()
        print("\n分析完成！請檢視 ACME (間接效應) 與 ADE (直接效應)。")
    except Exception as e:
        print(f"分析過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()
