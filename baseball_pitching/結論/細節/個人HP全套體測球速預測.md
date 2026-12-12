---
up: "[[HP球速預測模型驗證]]"
---

# 個人 HP 全套體測球速預測（2026-04-25 VALD）

## 摘要

**初步支持（群體層級估計）**：套用 2026-04-25 的完整 5 項 VALD ForceDecks 報告（CMJ、SJ、IMTP、Hop Test、PPU，共 22 項精確對應欄位，全數落在訓練資料範圍內），不含競技層級（HP-only）的多組驗證模型預測球速集中在 **126–133 km/h（78.5–82.5 mph）**，80% 經驗預測區間約 **120–141 km/h**。

- 最佳完整 profile 模型（`vald_22_full` / Extra Trees，complete-profile 5-fold GroupKFold MAE = 3.62 mph / 5.8 km/h）：預測 **132.3 km/h（82.2 mph）**，80% 區間 **122.8–141.1 km/h**。
- 核心 15 欄集成模型（`vald_15_core` / Ensemble，MAE = 3.63 mph）：預測 **129.3 km/h（80.3 mph）**，80% 區間 **120.2–138.3 km/h**。
- 精簡 6 欄集成模型（`six_selected` / Ensemble，每項測試 1 指標 + 體重，MAE = 3.64 mph）：預測 **126.3 km/h（78.5 mph）**，80% 區間 **117.1–134.8 km/h**。
- 15 欄標準化空間中最相近的 15 位 OBP 選手（10 位大學、5 位高中）：實際球速中位數 **136.5 km/h（84.8 mph）**，範圍 **120.1–145.0 km/h**。

與實際最快球速 **116 km/h（72.1 mph）** 相比，所有模型與 15 位體能最接近選手的實際球速皆高出 10–20 km/h（且低於 15-NN 最小值 120.1 km/h）。這支持先前單看 CMJ 的結論：**下肢相對爆發力與相對肌力在資料集中屬頂尖水準（PR 92–98），目前球速落差主要來自動作／能量傳遞效率，而非下肢基礎爆發力不足**。

![個人全套 HP 體測球速預測](../../imgs/ken_hp_pitch_speed_prediction.png)

## 個人體能輪廓特徵（相對 OBP 投手資料集）

| 面向 | 代表指標 | 個人數值 | OBP 中位數 | 百分位 (PR) |
|---|---|---:|---:|---:|
| 相對爆發力與肌力（極強） | SJ Power / BM | 66.8 W/kg | 51.8 W/kg | 97.8% |
| | SJ Jump Height | 46.5 cm | 34.5 cm | 97.3% |
| | IMTP Relative Strength | 4.43 | 3.42 | 94.9% |
| | CMJ Jump Height | 49.3 cm | 38.6 cm | 93.2% |
| | CMJ RSI-mod | 0.74 m/s | 0.55 m/s | 92.9% |
| | CMJ Power / BM | 64.9 W/kg | 54.2 W/kg | 92.5% |
| 絕對輸出（中段） | PPU Eccentric Peak Force | 913 N | 876 N | 61.3% |
| | SJ Peak Power | 4431 W | 4368 W | 51.7% |
| | IMTP Net Peak Force (Net of BW) | 2895 N | 2890 N | 50.4% |
| | CMJ Peak Power | 4312 W | 4544 W | 42.3% |
| | Hop Test Best RSI | 2.35 | 2.44 | 42.0% |
| | IMTP Peak Vertical Force | 3549 N | 3746 N | 40.9% |
| 相對限制因子（偏低） | Body Weight | 66.5 kg (146.6 lbs) | 83.4 kg (183.9 lbs) | 18.5% |
| | PPU Takeoff Peak Force | 913 N | 1127 N | 16.4% |

## 欄位對應與驗證細節

- 訓練樣本：`high_performance/data/hp_obp.csv` 中 `pitch_speed_mph > 40` 的 1,086 列（734 位選手），5-fold `GroupKFold`（依 `athlete_uid` 分組）。另清理 1 筆 `rsi-modified_[m/s]_mean_cmj` 明顯異常值（`258.92 m/s`）。
- 體重取 4 項站立測驗平均（CMJ 66.4、SJ 66.3、HT 66.5、IMTP 66.7 → **66.475 kg / 146.55 lbs**）；PPU 報告的 45.1 kg 為伏地挺身手部承重，未作為全身體重。
- 經檢核 `hp_obp.csv` 中 `(peak_vertical_force_[n]_max_imtp - net_peak_vertical_force_[n]_max_imtp) / BW_N` 中位數為 `1.0014`，故 `net_peak_vertical_force_[n]_max_imtp` 對應 VALD 報告的 `Peak Vertical Force (Net of BW) [N]` 最大值（**2895 N**），而非扣除起拉預負荷的 `Net Peak Vertical Force [N]`（2802 N）；`relative_strength` 對應 `2895 / (66.7 × 9.80665) = 4.426`。
- Hop Test 報告提供 `Mean Jump Height` 而非 `Best Jump Height`，依資料原則不混用，僅納入精確對應的 `Best RSI (Flight/Contact Time)`（2 reps 平均 **2.35**）。

## 解讀限制

- 完整 15/22 欄模型在無缺值子樣本（n = 400）的 MAE 約 3.6 mph（5.8 km/h），屬於群體層級的體能天花板估計，無法直接預測單一投手目前的技術轉換率。
- OBP 資料集體重中位數為 83.4 kg，你的體重在 PR 18.5 且相對下肢爆發力極高，屬於資料集中較少見的「輕量高相對爆發力」組合；這也使納入相對指標的模型（129–133 km/h）略高於純絕對指標模型（126 km/h）。

## 重現資料

- 原始報告：`ken_data/建豐CMJ.pdf`、`建豐SJ.pdf`、`建豐IMTP.pdf`、`建豐HT.pdf`、`建豐PPU.pdf`
- 整理後個人數據表：`ken_data/ken_hp_profile.csv`
- 分析腳本：`baseball_pitching/code/py/predict_ken_pitch_speed_from_hp.py`
- 模型預測與鄰近選手輸出：`baseball_pitching/data/hp_pitch_speed_prediction/ken_hp_model_predictions.csv`、`ken_hp_nearest_neighbors.csv`、`ken_hp_prediction_summary.json`
- 分析日期：2026-12-08
