import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import os

def analyze_rear_hip_rotation_speed():
    # 載入數據
    data_path = 'baseball_pitching/data/poi/poi_metrics.csv'
    if not os.path.exists(data_path):
        print(f"找不到數據文件: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    
    # 檢查必要的欄位
    x_col = 'max_rear_hip_internal_rotation_velo'
    y_col = 'pitch_speed_mph'
    
    if x_col not in df.columns or y_col not in df.columns:
        print(f"數據中缺少必要欄位: {x_col} 或 {y_col}")
        return
    
    # 移除缺失值
    df_plot = df[[x_col, y_col]].dropna()
    
    if len(df_plot) < 10:
        print("有效數據點太少，無法進行分析。")
        return
    
    # 設置繪圖風格
    plt.style.use('seaborn-v0_8')
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # 繪製散布圖
    sns.regplot(x=x_col, y=y_col, data=df_plot, 
                scatter_kws={'alpha':0.5, 's':60, 'color':'#3498db'},
                line_kws={'color':'#e74c3c', 'lw':2}, ax=ax)
    
    # 計算相關係數
    r, p = stats.pearsonr(df_plot[x_col], df_plot[y_col])
    
    # 設置標題和標籤 (統一英文)
    ax.set_title(f'Rear Hip Internal Rotation Velocity vs Pitch Speed\nr = {r:.3f}, p = {p:.3e}', 
                 fontsize=15, fontweight='bold')
    ax.set_xlabel('Max Rear Hip Internal Rotation Velocity (deg/s)', fontsize=12)
    ax.set_ylabel('Pitch Speed (mph)', fontsize=12)
    
    # 儲存圖片
    output_path = 'baseball_pitching/imgs/rear_hip_rotation_vs_speed.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"圖片已儲存至: {output_path}")
    
    # 寫入結論到 ult_mechanics.md
    conclusion = f"後髖內旋速度與球速的相關性為 r = {r:.3f} (p = {p:.3e})。"
    with open('baseball_pitching/ult_mechanics.md', 'a', encoding='utf-8') as f:
        f.write(f"\n- {conclusion}\n")
    print(f"結論已寫入 ult_mechanics.md")

if __name__ == "__main__":
    analyze_rear_hip_rotation_speed()
