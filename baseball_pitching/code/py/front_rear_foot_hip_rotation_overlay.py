# -*- coding: utf-8 -*-
"""
front_rear_foot_hip_rotation_overlay.py
--------------------------------------
產製兩張疊圖：
1. 前腳外旋(+) / 後腳內旋(+) 與骨盆旋轉角度疊圖
2. 前腳外旋(+) / 後腳內旋(+) 與骨盆旋轉角速度疊圖

分組方式：球速 > 90 mph 為高速組 (fast)，其餘為低速組 (slow)。

輸入檔案（相對於此腳本所在的兩層上層目錄）：
- baseball_pitching/data/metadata.csv
- baseball_pitching/data/full_sig/joint_angles.zip (內含 joint_angles.csv)
- baseball_pitching/data/full_sig/joint_velos.zip  (內含 joint_velos.csv)

輸出圖檔：
- baseball_pitching/imgs/front_rear_foot_hip_angle_overlay.png
- baseball_pitching/imgs/front_rear_foot_hip_velo_overlay.png
"""

import os
import sys
import zipfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# ---------------------------- 圖表字體設定 -----------------------------
# 自動偵測系統已安裝的中文字體，避免缺字警告。
_candidate_cjk_fonts = [
    'Microsoft JhengHei',       # Windows 繁中
    'Microsoft YaHei',          # Windows 簡中
    'PingFang TC', 'PingFang SC',  # macOS
    'SimHei', 'SimSun',            # 通用中文黑體 / 宋體
    'Noto Sans CJK TC', 'Noto Sans CJK SC',  # Noto 字體
]

_chosen_font = None
for _f in _candidate_cjk_fonts:
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        _chosen_font = _f
        break
    except Exception:
        continue

# 若找不到就仍使用 DejaVu Sans（可能會缺字）
if _chosen_font is None:
    _chosen_font = 'DejaVu Sans'

# ---------------------------- 嘗試自動下載 Noto Sans CJK -----------------------------
# 若系統缺乏中文字體且仍使用 DejaVu Sans，嘗試下載 Google Noto Sans TC 字體並註冊至 matplotlib。
# 下載失敗或無網路時會忽略，僅提示可能仍會出現缺字警告。
if _chosen_font == 'DejaVu Sans':
    try:
        import requests  # 可能未安裝；若缺少則 ImportError 會被捕捉

        noto_url = 'https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTF/TraditionalChinese/NotoSansTC-Regular.otf'
        cache_dir = os.path.join(os.path.expanduser('~'), '.fonts')  # 使用使用者家目錄快取
        os.makedirs(cache_dir, exist_ok=True)
        local_font_path = os.path.join(cache_dir, 'NotoSansTC-Regular.otf')

        # 若檔案不存在才下載
        if not os.path.exists(local_font_path):
            print('⚙️  正在下載 Noto Sans CJK 字體以避免缺字...')
            resp = requests.get(noto_url, timeout=15)
            if resp.status_code == 200:
                with open(local_font_path, 'wb') as f:
                    f.write(resp.content)
            else:
                raise RuntimeError(f'Download failed with status {resp.status_code}')

        # 將字體註冊至 matplotlib，並選做為首選字體
        font_manager.fontManager.addfont(local_font_path)
        _chosen_font = 'Noto Sans TC'
        print('✅ 已載入 Noto Sans TC 字體，將用於中文顯示')
    except Exception as _e:
        # 包含 requests 缺失、網路錯誤等
        print(f'⚠️  無法自動下載中文字體（{_e}），可能仍會看到缺字警告')

# 讓 matplotlib 明確使用該中文字體，並避免回退到 Arial
plt.rcParams['font.sans-serif'] = [_chosen_font]
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12})


# ---------------------------- 輔助函式 -----------------------------

def _read_zipped_csv(zip_path: str, inner_name: Optional[str] = None) -> pd.DataFrame:
    """從 zip 讀取目標 csv 為 DataFrame"""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"找不到 {zip_path}")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        target = inner_name
        if target is None:
            for name in zf.namelist():
                if name.lower().endswith('.csv'):
                    target = name
                    break
        if target is None:
            raise ValueError(f"{zip_path} 未包含任何 csv 檔")
        with zf.open(target) as f:
            return pd.read_csv(f)


def _find_column(columns: List[str], include_all: List[str], include_any: List[str] = None) -> Optional[str]:
    """在 columns 中尋找同時包含 include_all 且至少包含 include_any 之一的欄位（皆忽略大小寫）"""
    include_any = include_any or []
    for col in columns:
        low = col.lower()
        if all(tok in low for tok in include_all) and (not include_any or any(tok in low for tok in include_any)):
            return col
    return None


def _detect_columns(angle_cols: List[str], velo_cols: List[str]) -> Tuple[str, str, str, str, str]:
    """嘗試偵測所需欄位名稱，回傳 tuple：
    (lead_foot_angle, rear_foot_angle, pelvis_angle_z, lead_foot_velo, rear_foot_velo, pelvis_velo_z)
    若偵測失敗則引發 ValueError"""
    # 關鍵字定義
    lead_indicators = ['lead', 'front', 'stride']
    rear_indicators = ['rear', 'trail', 'back', 'drive']

    # ---------- Angle Columns ----------
    # --- Lead / Rear angles: prefer hip first, then ankle/foot
    lead_angle = _find_column(angle_cols, include_all=['hip', 'angle', 'z'], include_any=lead_indicators)
    if lead_angle is None:
        lead_angle = _find_column(angle_cols, include_all=['ankle', 'angle', 'z'], include_any=lead_indicators)
    if lead_angle is None:
        lead_angle = _find_column(angle_cols, include_all=['foot', 'angle', 'z'], include_any=lead_indicators)

    rear_angle = _find_column(angle_cols, include_all=['hip', 'angle', 'z'], include_any=rear_indicators)
    if rear_angle is None:
        rear_angle = _find_column(angle_cols, include_all=['ankle', 'angle', 'z'], include_any=rear_indicators)
    if rear_angle is None:
        rear_angle = _find_column(angle_cols, include_all=['foot', 'angle', 'z'], include_any=rear_indicators)

    # Hip/Pelvis angle detection: prefer pelvis first
    # pelvis_angle = _find_column(angle_cols, include_all=['pelvis', 'angle', 'z'])
    # if pelvis_angle is None:
    #     pelvis_angle = _find_column(angle_cols, include_all=['hip', 'angle', 'z'])
    pelvis_angle = None

    # ---------- Velocity Columns ----------
    # 角速度欄位：先嘗試 ankle / foot，若無則退而求其次找 knee，再找 hip。
    def _search_velo(cols: List[str], pos_indicators: List[str]):
        # search order: hip -> ankle/foot -> knee
        for key in [['hip', 'velo', 'z'], ['ankle', 'velo', 'z'], ['foot', 'velo', 'z'], ['knee', 'velo', 'z']]:
            found = _find_column(cols, include_all=key, include_any=pos_indicators)
            if found:
                return found
        return None

    lead_velo = _search_velo(velo_cols, lead_indicators)
    rear_velo = _search_velo(velo_cols, rear_indicators)

    # Hip/Pelvis velocity detection: prefer pelvis first
    # pelvis_velo = _find_column(velo_cols, include_all=['pelvis', 'velo', 'z'])
    # if pelvis_velo is None:
    #     pelvis_velo = _find_column(velo_cols, include_all=['hip', 'velo', 'z'])
    pelvis_velo = None

    missing = [name for name in [lead_angle, rear_angle, pelvis_angle, lead_velo, rear_velo, pelvis_velo] if name is None]
    # 暫時不檢查 pelvis 欄位
    missing = [name for name in [lead_angle, rear_angle, lead_velo, rear_velo] if name is None]
    if missing:
        raise ValueError("❌ 欄位偵測失敗，無法找到必要欄位")

    return lead_angle, rear_angle, pelvis_angle, lead_velo, rear_velo, pelvis_velo


def _aggregate_group(df: pd.DataFrame, sessions: List[str], time_range: Tuple[float, float],
                     vars_list: List[str]) -> dict:
    """對指定 sessions 提取並以 FP 為原點正規化時間序列，回傳每個變數的 (time, mean, sem)"""
    collected = {var: [] for var in vars_list + ['normalized_time']}
    for sp in sessions:
        pitch = df[df['session_pitch'] == sp]
        if len(pitch) == 0:
            continue
        # 取得 foot plant 時間
        if 'fp_100_time' not in pitch.columns:
            continue
        fp_time = pitch.iloc[0]['fp_100_time']
        if pd.isna(fp_time):
            continue
        # 正規化時間
        pitch = pitch.copy()
        pitch['normalized_time'] = pitch['time'] - fp_time
        # 篩選時間範圍
        mask = (pitch['normalized_time'] >= time_range[0]) & (pitch['normalized_time'] <= time_range[1])
        pitch = pitch.loc[mask]
        if len(pitch) < 10:
            continue
        for var in vars_list:
            if var not in pitch.columns:
                break
        else:
            # 變數皆存在
            for var in vars_list + ['normalized_time']:
                collected[var].append(pitch[var].values)
    # 若無資料
    if len(collected['normalized_time']) == 0:
        return {var: (np.array([]), np.array([]), np.array([])) for var in vars_list}

    # 為計算平均，先插值到統一 time grid
    time_grid = np.linspace(time_range[0], time_range[1], 150)
    results = {}
    for var in vars_list:
        interp_values = []
        for t, v in zip(collected['normalized_time'], collected[var]):
            if len(t) < 2:
                continue
            # 確保數據是數值型別並移除 NaN 值
            try:
                t = np.asarray(t, dtype=float)
                v = np.asarray(v, dtype=float)
                
                # 移除 NaN 值
                valid_mask = ~(np.isnan(t) | np.isnan(v))
                if np.sum(valid_mask) < 2:
                    continue
                t = t[valid_mask]
                v = v[valid_mask]
                
                # 確保時間序列是遞增的
                sort_idx = np.argsort(t)
                t = t[sort_idx]
                v = v[sort_idx]
                
                interp = np.interp(time_grid, t, v)
                interp_values.append(interp)
            except (ValueError, TypeError) as e:
                print(f"⚠️  插值錯誤 {var}: {e}")
                continue
                
        if len(interp_values) == 0:
            results[var] = (time_grid, np.full_like(time_grid, np.nan), np.full_like(time_grid, np.nan))
            continue
        arr = np.vstack(interp_values)
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0])
        results[var] = (time_grid, mean, sem)
    return results


# ---------------------------- 主流程 -----------------------------

def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
    data_dir = os.path.join(root_dir, 'data')
    img_dir = os.path.join(root_dir, 'imgs')
    os.makedirs(img_dir, exist_ok=True)

    # 讀取檔案
    meta_path = os.path.join(data_dir, 'metadata.csv')
    ja_zip = os.path.join(data_dir, 'full_sig', 'joint_angles.zip')
    jv_zip = os.path.join(data_dir, 'full_sig', 'joint_velos.zip')

    try:
        metadata = pd.read_csv(meta_path)
    except FileNotFoundError:
        print(f'❌ 找不到 {meta_path}')
        return

    try:
        angles_df = _read_zipped_csv(ja_zip)
    except Exception as e:
        print(f'❌ 讀取 joint_angles 失敗: {e}')
        return

    try:
        velos_df = _read_zipped_csv(jv_zip)
    except Exception as e:
        print(f'❌ 讀取 joint_velos 失敗: {e}')
        return

    # 欄位偵測
    try:
        lead_ang_col, rear_ang_col, pelvis_ang_col, lead_vel_col, rear_vel_col, pelvis_vel_col = _detect_columns(
            angles_df.columns.tolist(), velos_df.columns.tolist()
        )
    except ValueError as ve:
        print(ve)
        return

    print('✅ 偵測到欄位:')
    print(f'   Lead hip angle: {lead_ang_col}')
    print(f'   Rear hip angle: {rear_ang_col}')
    # print(f'   pelvis angle      : {pelvis_ang_col}')
    print(f'   Lead hip velo : {lead_vel_col}')
    print(f'   Rear hip velo : {rear_vel_col}')
    # print(f'   pelvis velo       : {pelvis_vel_col}')

    # 合併角度與速度（只保留所需欄位，以節省記憶體）
    common_cols = ['session_pitch', 'time', 'fp_100_time']
    # angles_keep = common_cols + [lead_ang_col, rear_ang_col, pelvis_ang_col]
    # velos_keep = common_cols + [lead_vel_col, rear_vel_col, pelvis_vel_col]
    angles_keep = common_cols + [lead_ang_col, rear_ang_col]
    velos_keep = common_cols + [lead_vel_col, rear_vel_col]

    angles_df = angles_df[angles_keep]
    velos_df = velos_df[velos_keep]

    df = angles_df.merge(velos_df, on=['session_pitch', 'time', 'fp_100_time'], how='left', suffixes=("", "_vel"))

    # 速度分組
    fast_sessions = metadata[metadata['pitch_speed_mph'] > 90.0]['session_pitch'].astype(str).tolist()
    slow_sessions = metadata[metadata['pitch_speed_mph'] <= 90.0]['session_pitch'].astype(str).tolist()

    print(f'快速組 (>90 mph): {len(fast_sessions)} 筆')
    print(f'低速組 (<=90 mph): {len(slow_sessions)} 筆')

    # 時間範圍
    t_range = (-1.0, 0.5)

    # 角度/速度欄位列表
    # angle_vars = [lead_ang_col, rear_ang_col, pelvis_ang_col]
    # velo_vars = [lead_vel_col, rear_vel_col, pelvis_vel_col]
    angle_vars = [lead_ang_col, rear_ang_col]
    velo_vars = [lead_vel_col, rear_vel_col]

    # 聚合
    fast_angles = _aggregate_group(df, fast_sessions, t_range, angle_vars)
    slow_angles = _aggregate_group(df, slow_sessions, t_range, angle_vars)
    fast_velos = _aggregate_group(df, fast_sessions, t_range, velo_vars)
    slow_velos = _aggregate_group(df, slow_sessions, t_range, velo_vars)

    # ------------------------- 繪圖 -------------------------
    sns.set_style('whitegrid')

    def _plot_overlay(fast_data, slow_data, vars_list, title, ylabel, out_path, invert_rear=False):
        # colors = {'fast': ['red', 'blue', 'green'], 'slow': ['orange', 'skyblue', 'lime']}
        # labels = ['Lead hip', 'Rear hip', 'Hip']
        colors = {'fast': ['red', 'blue'], 'slow': ['orange', 'skyblue']}
        labels = ['Lead hip (外旋+)', 'Rear hip (內旋+)']

        plt.figure(figsize=(10, 6))
        for idx, var in enumerate(vars_list):
            # fast
            t, mean, sem = fast_data[var]
            if invert_rear and idx == 1:  # 後腳：將外旋數據轉為內旋數據（反向）
                mean = -mean
            plt.plot(t, mean, color=colors['fast'][idx], linewidth=2, label=f'Fast {labels[idx]}')
            plt.fill_between(t, mean - sem, mean + sem, color=colors['fast'][idx], alpha=0.2)
            # slow
            t2, mean2, sem2 = slow_data[var]
            if invert_rear and idx == 1:  # 後腳：將外旋數據轉為內旋數據（反向）
                mean2 = -mean2
            plt.plot(t2, mean2, color=colors['slow'][idx], linewidth=2, linestyle='--', label=f'Slow {labels[idx]}')
            plt.fill_between(t2, mean2 - sem2, mean2 + sem2, color=colors['slow'][idx], alpha=0.2)

        plt.axvline(0, color='black', linestyle='--', label='FP')
        plt.xlabel('Time relative to FP (s)')
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        print(f'✅ 已輸出: {out_path}')
        plt.close()

    # 角度疊圖
    out_angle = os.path.join(img_dir, 'front_rear_foot_hip_angle_overlay.png')
    # _plot_overlay(fast_angles, slow_angles, angle_vars, 'Lead/Rear Hip & Hip Rotation Angles', 'Angle (°)', out_angle, invert_rear=True)
    _plot_overlay(fast_angles, slow_angles, angle_vars, 'Lead/Rear Hip Rotation Angles (生物力學正確版)', 'Angle (°)', out_angle, invert_rear=True)

    # 角速度疊圖
    out_velo = os.path.join(img_dir, 'front_rear_foot_hip_velo_overlay.png')
    # _plot_overlay(fast_velos, slow_velos, velo_vars, 'Lead/Rear Hip & Hip Rotation Angular Velocity', 'Angular velocity (°/s)', out_velo, invert_rear=True)
    _plot_overlay(fast_velos, slow_velos, velo_vars, 'Lead/Rear Hip Rotation Angular Velocity (生物力學正確版)', 'Angular velocity (°/s)', out_velo, invert_rear=True)

    # ------------------------- 驗證版本 -------------------------
    # 創建驗證圖：前腳外旋為正，後腳內旋為正
    def _plot_verification(fast_data, slow_data, vars_list, title, ylabel, out_path):
        """
        驗證版本：直接使用原始數據，不做任何正負號處理
        """
        colors = {'fast': ['red', 'blue'], 'slow': ['orange', 'skyblue']}
        labels = ['Lead hip (原始數據)', 'Rear hip (原始數據)']
        
        plt.figure(figsize=(10, 6))
        for idx, var in enumerate(vars_list):
            # fast - 直接使用原始數據
            t, mean, sem = fast_data[var]
            plt.plot(t, mean, color=colors['fast'][idx], linewidth=2, label=f'Fast {labels[idx]}')
            plt.fill_between(t, mean - sem, mean + sem, color=colors['fast'][idx], alpha=0.2)
            
            # slow - 直接使用原始數據
            t2, mean2, sem2 = slow_data[var]
            plt.plot(t2, mean2, color=colors['slow'][idx], linewidth=2, linestyle='--', label=f'Slow {labels[idx]}')
            plt.fill_between(t2, mean2 - sem2, mean2 + sem2, color=colors['slow'][idx], alpha=0.2)
        
        plt.axvline(0, color='black', linestyle='--', label='FP')
        plt.xlabel('Time relative to FP (s)')
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        print(f'✅ 已輸出驗證圖: {out_path}')
        plt.close()
    
    # 輸出驗證版本的角速度圖
    out_velo_verify = os.path.join(img_dir, 'front_rear_foot_hip_velo_verification.png')
    _plot_verification(fast_velos, slow_velos, velo_vars, 
                      'Lead/Rear Hip Rotation Angular Velocity (原始數據驗證版)', 
                      'Angular velocity (°/s)', out_velo_verify)
    
    # 同時也檢查原始數據的數值範圍和符號
    print("\n📊 數據檢查:")
    for i, var in enumerate(velo_vars):
        if var in fast_velos:
            t, mean, sem = fast_velos[var]
            fp_idx = np.argmin(np.abs(t))  # FP 時間點索引
            fp_mean = mean[fp_idx] if not np.isnan(mean[fp_idx]) else "NaN"
            max_val = np.nanmax(mean)
            min_val = np.nanmin(mean)
            label = "前腳" if i == 0 else "後腳"
            print(f"   {label} ({var}): FP時={fp_mean:.1f}°/s, 最大值={max_val:.1f}°/s, 最小值={min_val:.1f}°/s")


if __name__ == '__main__':
    main() 