# torso_velo 與 pelvis_velo 座標系稽核

**結論**　這六欄是胸廓／骨盆相對實驗室的角速度，分量寫在各節段自身的座標。用它們算肩部剛體速度時，必須先恢復匯出符號、轉成 rad/s，再轉到實驗室座標。驗證後，胸廓旋轉仍只解釋約兩成逐球肩部向本壘峰速變異，同投手內約 0.2%。骨盆旋轉來源的髖力矩功率原本就用同框的角速度和力矩，通過功率抽查。

## 逐球驗證

分析窗為 FP（`fp_poi_time`）至 BR（`BR_time`），328 球右投、83 球左投。以下先在每球全部窗內幀串接 XYZ 計算 Pearson r 和每分量 RMSE，再取各投球側的中位數。角速度誤差單位 rad/s，剛體速度誤差單位 m/s。全數逐球資料含各軸 r 與 RMSE。

| 比較 | 右投 r／RMSE | 左投 r／RMSE |
|---|---:|---:|
| 胸廓，landmark 近似框旋轉後 ω vs 同框微分 ω | 0.9893／1.043 | 0.9966／0.856 |
| 胸廓，ZYX 框旋轉後 ω vs landmark 微分 ω | 0.9917／0.930 | 0.9974／0.742 |
| 胸廓，ZYX 框旋轉後 ω vs ZYX 微分 ω | 0.99992／0.090 | 0.99995／0.089 |
| 肩相對胸廓中點速度，直接把 CSV 當 lab ω | 0.795／1.159 | −0.732／3.130 |
| 肩相對胸廓中點速度，landmark 近似框轉換後的 ω×r | 0.953／0.678 | 0.930／0.665 |
| 肩相對胸廓中點速度，ZYX 框轉換後的 ω×r | 0.959／0.651 | 0.937／0.649 |
| 肩相對胸廓中點速度，三點 landmark 微分 ω×r | 0.970／0.592 | 0.946／0.599 |
| 骨盆，ZYX 框旋轉後 ω vs ZYX 微分 ω | 0.99990／0.061 | 0.99995／0.057 |
| 骨盆，半髖距向量速度 vs 轉換後 ω×r | 0.99980／0.017 | 0.99965／0.017 |

- **定義與符號。** [CMO.v3s L444–484](../../code/v3d/CMO.v3s#L444) 的參考節段為 Virtual Lab，分解基底為 RPV／RTA。[README](../../README.md#full-signal) 說明匯出有鏡射與改號。逐軸與 ZYX 重建框微分比對得出以下乘號，依 X/Y/Z 排列，乘在 CSV 向量後再左乘旋轉矩陣。左投旋轉矩陣用 `M R M`，`M = diag(1, −1, 1)`。這些符號是針對此批角速度欄位的實測對齊。
  
  | 節段 | 右投 | 左投 |
  |---|---|---|
  | RTA 胸廓 | −、＋、＋ | ＋、＋、− |
  | RPV 骨盆 | ＋、＋、＋ | −、＋、− |

- **各軸。** X 為左右軸，繞它轉動是局部前後傾／屈伸分量。Y 為前後軸，繞它轉動是局部側傾分量。Z 為長軸，繞它轉動是軸向分量。胸廓 X 與投球肩至手套肩大致同向，骨盆 X 與後髖至前髖的逐球方向餘弦中位數約 1.000。局部 X 的物理分量與 Euler 前傾角導數、朝本壘俯仰速率是三個不同測量，見 [[軀幹前屈速度重算]]。
- **重建。** 胸廓三點框取 distal→proximal 為 Z，Thorax_AP 偏移去掉 Z 分量後定 X（右投取反、左投取正），以 Z×X 定 Y。以 CMO 的 ZYX 角重建為對照，X/Y 對齊餘弦約 0.989（右）／0.992（左），Z 約 0.9997／0.9998。胸廓模型以 C7、CLAV、STRN、T10 最佳追蹤，輸出三點框只是近似。改以肩線輔助定框時，肩部剛體檢查 r 為 0.983／0.969，因該框也使用肩點，列作幾何診斷。骨盆只有兩個髖關節中心，能獨立驗證髖線方向與其速度，繞髖線的姿態需用骨盆角補足。未處理原始 C3D 的靜態骨盆標點。
- [稽核腳本](../../code/py/audit_segment_velocity_frames.py) · [逐球指標](../../code/py/segment_velocity_frame_audit_outputs/per_pitch.csv) · [分側摘要](../../code/py/segment_velocity_frame_audit_outputs/summary.csv)

## 腳本與結論

grep 掃描 `code/py/*.py` 頂層共 266 支（含本次兩支），以欄名字首、Visual3D 訊號名和 joint_velos 找到 94 支候選，再檢查向量運算、動態組欄、前屈別名與具名筆記。其餘主要是局部標量、讀表，或用 landmark 微分獨立算空間 ω。掃描限頂層 Python，未逐一執行或驗證間接匯入與動態欄位選擇。大型 CSV 僅讀所需欄位，全量做事件窗／時間鍵檢查，輸出逐球和摘要。

| 腳本（省略 .py） | 判定 | 涉及的結論 |
|---|---|---|
| analyze_shoulder_linear_from_torso_velo | 受影響（解讀） | [[能量轉移與軀幹旋轉]]、[[投球手]]。原回歸合法測得局部兩軸的樣本內關聯，空間旋轉解讀須換成 lab 分量或 ω×r。相同樣本與峰值已重跑，主要來源的說法仍不支持。 |
| calculate_shoulder_transfer | 受影響 | 相加 RTA 絕對角速度與 RAR 解析的肩相對角速度，再乘 RTA 力矩，遠端功率／轉移有座標錯配。細節筆記未找到直接引用，現行證據見 [[肩部STP分解驗證]]。歷史腳本由該驗證取代。 |
| analyze_pitching_batch_aa、analyze_pitching_batch_ab | 受影響（前屈代理） | q39、q44–q48 與 [[同投手內快球的肩部鏈：確認性檢驗]] 的前段；重算見 [[軀幹前屈速度重算]]。 |
| analyze_pitching_batch_ar、analyze_pitching_batch_aw、analyze_lead_knee_trunk_flexion_mediation | 受影響（前屈代理） | [[上弦前腳垂直衝量與胸廓前屈]]、[[最大外旋胸廓前屈與放球肘伸展]]、[[放球胸廓前屈速度與球速]]、[[前膝伸展速度與軀幹前屈速度中介分析]]，由另一項重算處理。 |
| analyze_pelvis_rotation_sources | 正常，同框配對 | [[骨盆旋轉來源]]。RPV 髖力矩 × RPV ω。固定原有符號抽查 403 球、114,183 幀，與官方節段功率減關節力功率之 r 為前髖右 0.9964／左 0.9972，後髖左右均 0.9991。「落地前後髖力矩主要帶動旋轉」維持原判定。 |
| analyze_pelvis_tilt_drivers | 正常，同框配對 | 同為 RPV 髖力矩 × RPV ω，既有官方功率驗證。 |
| validate_shoulder_stp_decomposition | 正常，同框配對 | RTA 肩力矩 × RTA ω，既有官方胸廓側 STP 驗證 r = 0.99486。 |
| analyze_glove_power_split | 正常，同框配對 | RTA 手套肩力矩 × RTA ω，既有官方功率驗證。另一路關節力先轉到 lab 再配速度。 |
| align_shoulder_power_formula、plot_stp_bottleneck_cumulative_timeline | 正常，同框配對 | 胸廓側力矩功率使用／沿用官方對齊的 RTA 公式。 |
| validate_arm_absolute_velocity_vector_sum、analyze_upper_arm_stp_axis_components | 正常，有轉框 | 將胸廓項轉入上臂基底後再合成，與官方上臂 STP 對照。既有符號驗證的限制仍見 [[肩部STP分解驗證]]。 |
| analyze_pelvis_rotation_force_lever、analyze_glove_force_lever_split、analyze_pitching_batch_ad | 正常，局部欄位作標量 | 剛體項各自使用姿態／landmark 微分的 lab ω。CSV z 用作驗證、定峰或轉速增量。 |
| analyze_pitching_batch_s、analyze_pitching_batch_u、analyze_pitching_batch_v、analyze_pitching_batch_x、analyze_pitching_batch_y、analyze_pitching_batch_def | 正常，向量來源另算 | 相關叉積用姿態或 landmark 推導的空間 ω。 |
| validate_arm_limited_during_trunk_acceleration | 正常，標量 | 用 XYZ 的歐氏範數，旋轉基底及符號調整不改變範數。 |
| 轉速峰值、時序、SPM，如 analyze_pelvis_rotation_timing_fp_poi、analyze_trunk_deceleration_before_br_speed、pelvis_velocity_spm_* | 僅標量 | Z 作局部軸向轉速、峰值、時點或幅度。 |
| interactive_regression、trunk_energy_analysis、trunk_energy_analysis_clean | 僅標量（探索） | X 的標籤含前屈速率解讀問題，單純改負號或取絕對值仍是局部分量。 |

## 肩部向本壘峰速重算

保留原 411 球、FP 至 BR 內每球 `shoulder_linear_velocity` 的峰值幀和 OLS。資料生成腳本以肩關節中心 lab X 的後向差分算此欄。使用三軸最貼合的 ZYX 基底旋轉角速度。另用同峰值幀 `(ω_lab × r)_x` 檢查純旋轉在向本壘方向上的訊號，r 為胸廓中點至投球肩。

| 預測項 | 逐球 R²（投手叢集 bootstrap 95% CI） | 投手間 R²（100 人） | 同投手內 R² |
|---|---:|---:|---:|
| 原局部 z/x | 0.1596［0.070，0.318］ | 0.1958 | 0.0131 |
| 實驗室 z/x | 0.0430［0.003，0.163］ | 0.0411 | 0.0097 |
| 剛體旋轉向本壘速度 | 0.2094［0.099，0.387］ | 0.2556 | 0.0021 |

在逐球峰值的總速度問題中，旋轉項本身仍不足以解釋大部分變異。這個端點包含胸廓中點平移，與前節逐幀扣掉平移後檢查旋轉運動是否對齊，是不同問題。分析日期 2026-12-09。叢集重抽 2,000 次，seed 0。[重算腳本](../../code/py/analyze_shoulder_linear_from_torso_velo_labfix.py) · [摘要](../../code/py/shoulder_linear_from_torso_velo_labfix_outputs/summary.csv) · [逐球](../../code/py/shoulder_linear_from_torso_velo_labfix_outputs/per_pitch.csv)

## 建議 Known Data Fact

`torso_velo_{x,y,z}` 與 `pelvis_velo_{x,y,z}` 為相對 Virtual Lab、分別在 RTA／RPV 局部基底解析的角速度（deg/s，含匯出改號與投球側鏡射）；與 lab 向量運算前，依節段與投球側還原符號並轉至 lab。
