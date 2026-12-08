# 前髖 JFP 的原始標記點位比較

落地後，以同一個官方前髖力比較點位，Harrington 骨盆回歸髖中心重建的功率最接近官方值。Bell 和 Davis 也比公開髖點接近，但把同一股力改套在大腿遠端的膝點，誤差約為 Harrington 的兩倍。

**狀態**　初步支持骨盆回歸髖中心是較好的重建點；官方點位及速度來源仍待確認。

| 候選點 | FP→BR 功率 r | RMSE（W） | 重建／官方絕對功率中位數比 |
| --- | ---: | ---: | ---: |
| Harrington | 0.911 | 369 | 1.25 |
| Bell | 0.904 | 393 | 1.27 |
| Davis，動態腿長代理 | 0.904 | 393 | 1.28 |
| 公開 `lead_hip` | 0.905 | 478 | 1.67 |
| 大腿標記固定的近端髖點 | 0.743 | 695 | 1.28 |
| 公開膝中心 | 0.359 | 812 | 0.86 |
| 膝內外標記中點 | 0.352 | 821 | 0.88 |

投手等權時，Harrington 比公開髖點少 **98 W** RMSE［95% CI −132 至 −63 W］。在骨盆旋轉峰落在 FP→BR 內的共同 384 球，Harrington 的前髖力臂淨功為 **+25、+78 J**（FP→峰、峰→BR），同一批球以公開髖點估計是 **+40、+111 J**。

## 方法與待確認項目

沿用 [[落地後前髖JFP的關節點驗證]] 的手別力符號與骨盆 ZYX 旋轉，左投還原鏡像後把 `lead_hip_pelvis_force` 轉入實驗室座標。速度取對齊後位置的中心差分，與同一股前髖力作內積，目標是 `energy_flow.csv` 的 `lead_hip_energy_transfer_jfp`。膝端候選檢驗的是把前髖力套在遠端的點位假說。大腿固定的髖點則從觸地前的公開髖點取得偏移。Harrington、Bell 以觸地前骨盆寬深的中位數定尺度。Davis 以同側 ASIS 至內踝的動態距離中位數代理臨床腿長，採 7 mm 標記半徑和 Vicon 的 ASIS 至大轉子回歸式。

共同比較 402 球、100 位投手、20,727 個畫格；8 球缺前腳觸地，1 球標記配對驗證失敗。事件使用 `fp_poi_time` 至 `BR_time`。關節力、參考中心與旋轉軸相同時，力臂估計對髖點選擇敏感。投手等權的配對 RMSE 差使用 2,000 次 session 叢集重抽，seed 0。這裡的 r 與整體 RMSE 是對官方逐幀功率的一致性檢查。

**待驗證假說**　官方速度來自大腿模型的近端點或其節段運動學。需要 OBP 的 Visual3D 能量匯出命令或實際輸入的關節點速度才可確認。

來源（2026-12-08）　[腳本](../../code/py/analyze_pitching_batch_s.py)、[點位比較](../../code/py/pitching_batch_s_outputs/S2_power_validation.csv)、[投手等權誤差差](../../code/py/pitching_batch_s_outputs/S2_rmse_contrasts.csv)、[逐球力臂功](../../code/py/pitching_batch_s_outputs/S2_per_pitch.csv)、[排除清單](../../code/py/pitching_batch_s_outputs/S2_excluded.csv)、[Harrington](https://pubmed.ncbi.nlm.nih.gov/16584737/)、[Bell](https://www.sciencedirect.com/science/article/abs/pii/0021929090900547)、[Davis 公式實作](https://has-motion.com/wiki/doku.php?id=visual3d%3Atutorials%3Amodeling%3Abuilding_a_conventional_gait_model)。
