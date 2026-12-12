# Pelvis rotation timing diagnostic

FP definition: `fp_poi_time` only. `fp_10_time` and `fp_100_time` are not used.
Onset definition: first PKH-to-FP frame where abs(velocity) >= 20% of that pitch's PKH-to-FP max abs velocity for at least 5 consecutive frames.

Valid pitches: 411
Top quartile threshold: >= 87.900 mph; bottom quartile threshold: <= 81.400 mph.

## Regressions
model,n,slope,intercept,r,r2,p
pitch_speed_mph ~ pkh_fp_duration,411,-0.5426790942657002,85.05334293271038,-0.01042760379030491,0.00010873492080758134,0.8330729117934801
pkh_fp_duration ~ pitch_speed_mph,411,-0.0002003668870913679,0.6613550182814822,-0.01042760379030491,0.00010873492080758134,0.8330729117934801
pitch_speed_mph ~ pelvis_onset_time_from_fp,411,1.8065299639188375,85.14926343628483,0.06446575985846156,0.004155834194128834,0.19213142346075374
pitch_speed_mph ~ pelvis_onset_phase_pct,411,0.010803505202666026,84.03707489284751,0.05723886797724263,0.0032762880073162123,0.2469348233458925
pitch_speed_mph ~ torso_onset_minus_pelvis_onset,411,1.626608734016924,84.46926916836384,0.06314414167389198,0.003987182627732543,0.20142364169216212
pitch_speed_mph ~ torso_pelvis_angle_z_fp,411,0.21056612211991074,78.42986138277251,0.30465620715644026,0.09281540455894784,2.824803314925269e-10

## 90 mph group summary
group,n,pitch_speed_mph_mean,pitch_speed_mph_sd,pitch_speed_mph_median,pkh_fp_duration_mean,pkh_fp_duration_sd,pkh_fp_duration_median,pelvis_onset_time_from_fp_mean,pelvis_onset_time_from_fp_sd,pelvis_onset_time_from_fp_median,pelvis_onset_phase_pct_mean,pelvis_onset_phase_pct_sd,pelvis_onset_phase_pct_median,pelvis_peak_velo_time_from_fp_mean,pelvis_peak_velo_time_from_fp_sd,pelvis_peak_velo_time_from_fp_median,pelvis_peak_velo_phase_pct_mean,pelvis_peak_velo_phase_pct_sd,pelvis_peak_velo_phase_pct_median,pelvis_angle_change_pkh_fp_mean,pelvis_angle_change_pkh_fp_sd,pelvis_angle_change_pkh_fp_median,pelvis_fp_completion_of_pkh_br_mean,pelvis_fp_completion_of_pkh_br_sd,pelvis_fp_completion_of_pkh_br_median,torso_onset_minus_pelvis_onset_mean,torso_onset_minus_pelvis_onset_sd,torso_onset_minus_pelvis_onset_median,torso_peak_minus_pelvis_peak_mean,torso_peak_minus_pelvis_peak_sd,torso_peak_minus_pelvis_peak_median,torso_pelvis_angle_z_fp_mean,torso_pelvis_angle_z_fp_sd,torso_pelvis_angle_z_fp_median,torso_pelvis_angle_z_mer_mean,torso_pelvis_angle_z_mer_sd,torso_pelvis_angle_z_mer_median
high_gt90,53,91.45660377358492,1.0822891398758367,91.1,0.7035113207547169,0.12935334086312897,0.6889,-0.2363754716981132,0.15655369797079502,-0.1612,66.07397942784259,21.517103542366545,77.82891174878179,-0.0057622641509433945,0.009878458039419656,0.0,99.13335785333504,1.5190457913040027,100.0,71.09387169811322,12.523970746231116,69.6035,0.49739183602517206,0.06709460515720385,0.5079268419783158,0.15110188679245282,0.14789204546477866,0.07780000000000009,0.0057622641509433945,0.009878458039419656,0.0,32.63984339622642,4.357734296208269,33.1154,7.288764150943395,6.635766367516796,7.3884
low_le90,358,83.70391061452514,4.197349612302771,84.45,0.6356296089385476,0.08002759338808146,0.6278000000000001,-0.24819217877094973,0.17018011185467563,-0.15695000000000003,61.05229309853833,25.432426510107454,74.13678531190396,-0.004663966480446926,0.011039073100729197,0.0,99.26209776310922,1.726675011123742,100.0,68.55259748603352,17.446984286870215,67.70915,0.47970204472900313,0.10230418017158309,0.4853241780295946,0.14305363128491622,0.18794848428726546,0.06525000000000003,0.0037410614525139646,0.013815096114862159,0.0,29.37367597765363,7.02582279377735,29.4609,6.112680446927375,7.394882271558138,7.00535

## Quartile group summary
group,n,pitch_speed_mph_mean,pitch_speed_mph_sd,pitch_speed_mph_median,pkh_fp_duration_mean,pkh_fp_duration_sd,pkh_fp_duration_median,pelvis_onset_time_from_fp_mean,pelvis_onset_time_from_fp_sd,pelvis_onset_time_from_fp_median,pelvis_onset_phase_pct_mean,pelvis_onset_phase_pct_sd,pelvis_onset_phase_pct_median,pelvis_peak_velo_time_from_fp_mean,pelvis_peak_velo_time_from_fp_sd,pelvis_peak_velo_time_from_fp_median,pelvis_peak_velo_phase_pct_mean,pelvis_peak_velo_phase_pct_sd,pelvis_peak_velo_phase_pct_median,pelvis_angle_change_pkh_fp_mean,pelvis_angle_change_pkh_fp_sd,pelvis_angle_change_pkh_fp_median,pelvis_fp_completion_of_pkh_br_mean,pelvis_fp_completion_of_pkh_br_sd,pelvis_fp_completion_of_pkh_br_median,torso_onset_minus_pelvis_onset_mean,torso_onset_minus_pelvis_onset_sd,torso_onset_minus_pelvis_onset_median,torso_peak_minus_pelvis_peak_mean,torso_peak_minus_pelvis_peak_sd,torso_peak_minus_pelvis_peak_median,torso_pelvis_angle_z_fp_mean,torso_pelvis_angle_z_fp_sd,torso_pelvis_angle_z_fp_median,torso_pelvis_angle_z_mer_mean,torso_pelvis_angle_z_mer_sd,torso_pelvis_angle_z_mer_median
bottom_quartile,104,78.36249999999998,2.8049951110145512,79.25,0.6627673076923076,0.08449787432531447,0.6625000000000001,-0.28549807692307694,0.21379337769393242,-0.22915000000000008,57.26222870043595,30.418560640938622,63.02067496328425,-0.0013894230769230754,0.005569279785917671,0.0,99.7964726894405,0.8323419182812555,100.0,64.88707115384615,19.13132053373218,64.5651,0.4466762991975365,0.11418318934387293,0.46149776527380026,0.14203846153846153,0.26451222348017434,0.044399999999999995,-0.0017875000000000018,0.015553750757336936,0.0,26.994053846153843,7.608518199187257,27.7821,7.338082692307692,7.340411424852514,7.33985
middle_50,203,85.12068965517241,1.8339929702947269,85.3,0.6222911330049261,0.074790787542218,0.6139000000000001,-0.22769556650246306,0.14249398017526,-0.15280000000000005,63.12314833815119,23.030373034222617,74.72310126582279,-0.005324137931034482,0.01159928977941414,0.0,99.15255580579117,1.8265773950560626,100.0,69.77440640394089,16.648030603434137,68.4728,0.49445868177425434,0.09454770541952191,0.49253031707769335,0.13642512315270935,0.14205267085273565,0.06659999999999999,0.005324137931034482,0.01159928977941414,0.0,30.27437290640394,6.582143280795076,30.1112,4.9956581280788175,7.5871637456977385,5.745
top_quartile,104,90.23076923076923,1.5299011277829802,90.3,0.6691211538461539,0.11260308646813755,0.6611,-0.24487211538461542,0.15828194302176052,-0.1625000000000001,63.35933597559948,22.242961041300454,76.06142612814104,-0.007209615384615379,0.012615528412721682,0.0,98.87593247252347,1.9515502963633105,100.0,71.12831923076924,14.310517037819551,70.19835,0.4929389596692287,0.08020609647741801,0.4984554453829847,0.16110865384615383,0.15347189750062426,0.08055000000000001,0.007209615384615379,0.012615528412721682,0.0,31.65969615384615,5.542322602928895,32.1263,7.6669701923076925,6.268027093730821,7.89545

## Group comparisons
comparison,metric,n_a,n_b,mean_a,mean_b,mean_diff_a_minus_b,welch_t,p
high_gt90 vs low_le90,pkh_fp_duration,53,358,0.7035113207547169,0.6356296089385476,0.06788171181616931,3.716587409270417,0.0004562635344813781
high_gt90 vs low_le90,pelvis_onset_time_from_fp,53,358,-0.2363754716981132,-0.24819217877094973,0.011816707072836524,0.5069482477349914,0.6137518060766595
high_gt90 vs low_le90,pelvis_onset_phase_pct,53,358,66.07397942784259,61.05229309853833,5.021686329304259,1.546613324337705,0.12615119223047352
high_gt90 vs low_le90,pelvis_peak_velo_time_from_fp,53,358,-0.0057622641509433945,-0.004663966480446926,-0.001098297670496469,-0.7435881297750129,0.45952401667085485
high_gt90 vs low_le90,pelvis_peak_velo_phase_pct,53,358,99.13335785333504,99.26209776310922,-0.1287399097741826,-0.5652923690177207,0.5735986984783223
high_gt90 vs low_le90,pelvis_angle_change_pkh_fp,53,358,71.09387169811322,68.55259748603352,2.541274212079699,1.3019850202174006,0.19643265485325082
high_gt90 vs low_le90,pelvis_fp_completion_of_pkh_br,53,358,0.49739183602517206,0.47970204472900313,0.017689791296168933,1.655548564076272,0.10120727453705858
high_gt90 vs low_le90,torso_onset_minus_pelvis_onset,53,358,0.15110188679245282,0.14305363128491622,0.0080482555075366,0.3559111317862098,0.7228536366963036
high_gt90 vs low_le90,torso_peak_minus_pelvis_peak,53,358,0.0057622641509433945,0.0037410614525139646,0.00202120269842943,1.3117156170867499,0.19313026398499847
high_gt90 vs low_le90,torso_pelvis_angle_z_fp,53,358,32.63984339622642,29.37367597765363,3.2661674185727883,4.636794426389674,1.0977068528737386e-05
high_gt90 vs low_le90,torso_pelvis_angle_z_mer,53,358,7.288764150943395,6.112680446927375,1.17608370401602,1.1858670397947595,0.23954569481031343
top_quartile vs bottom_quartile,pkh_fp_duration,104,104,0.6691211538461539,0.6627673076923076,0.006353846153846265,0.46026580072974027,0.6458487972550362
top_quartile vs bottom_quartile,pelvis_onset_time_from_fp,104,104,-0.24487211538461542,-0.28549807692307694,0.040625961538461514,1.557485497026854,0.12102088819859617
top_quartile vs bottom_quartile,pelvis_onset_phase_pct,104,104,63.35933597559948,57.26222870043595,6.0971072751635305,1.6500249084089034,0.10060174624183611
top_quartile vs bottom_quartile,pelvis_peak_velo_time_from_fp,104,104,-0.007209615384615379,-0.0013894230769230754,-0.005820192307692304,-4.304124138385386,3.1092974975354594e-05
top_quartile vs bottom_quartile,pelvis_peak_velo_phase_pct,104,104,98.87593247252347,99.7964726894405,-0.9205402169170327,-4.424747057309302,1.9331263078700143e-05
top_quartile vs bottom_quartile,pelvis_angle_change_pkh_fp,104,104,71.12831923076924,64.88707115384615,6.241248076923085,2.6640769842404017,0.008380548595359463
top_quartile vs bottom_quartile,pelvis_fp_completion_of_pkh_br,104,104,0.4929389596692287,0.4466762991975365,0.046262660471692196,3.3810778328533164,0.0008810969753117198
top_quartile vs bottom_quartile,torso_onset_minus_pelvis_onset,104,104,0.16110865384615383,0.14203846153846153,0.019070192307692302,0.6359437513774221,0.5256926468701184
top_quartile vs bottom_quartile,torso_peak_minus_pelvis_peak,104,104,0.007209615384615379,-0.0017875000000000018,0.008997115384615381,4.581518885740647,8.16625640314436e-06
top_quartile vs bottom_quartile,torso_pelvis_angle_z_fp,104,104,31.65969615384615,26.994053846153843,4.6656423076923055,5.054688136648064,1.0168490999492837e-06
top_quartile vs bottom_quartile,torso_pelvis_angle_z_mer,104,104,7.6669701923076925,7.338082692307692,0.32888750000000044,0.34747730731537546,0.728596221203387

## Debug-only FP event duration regressions
These rows compare legacy FP event columns to locate older results. Main analysis uses `fp_poi_time` only.
model,n,slope,intercept,r,r2,p,fp_column
pitch_speed_mph ~ fp_poi_time_minus_pkh,411,-0.5426790942657002,85.05334293271038,-0.01042760379030491,0.00010873492080758134,0.8330729117934801,fp_poi_time
pitch_speed_mph ~ fp_10_time_minus_pkh,403,0.008937711927004318,84.77210414292922,0.00018988291447657028,3.6055521210116507e-08,0.9969680199552973,fp_10_time
pitch_speed_mph ~ fp_100_time_minus_pkh,403,-0.8188525239175941,85.30611021110631,-0.017850208868372398,0.0003186299566445206,0.7209002851599282,fp_100_time

## Curve pointwise cluster screen
This is a pointwise cluster screen for discussion. It is not formal permutation-corrected SPM.
comparison,window,variable,grid_start,grid_end,n_points,mean_diff_a_minus_b,min_pointwise_p,note
high_gt90 vs low_le90,fp_relative_seconds,pelvis_angle_z,-0.006000000000000005,0.0,3,2.7134183913534073,0.04164702396333864,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,fp_relative_seconds,pelvis_velo_z,-0.16799999999999998,-0.10499999999999998,22,21.38077545412608,0.009183989688356311,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,fp_relative_seconds,pelvis_velo_z,-0.06,-0.01799999999999996,15,28.404866886168648,0.037124767898173434,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,fp_relative_seconds,torso_pelvis_angle_z,-0.04799999999999999,0.0,17,2.315796781767824,1.0977068528737386e-05,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,fp_relative_seconds,torso_velo_z,-0.291,-0.11399999999999999,60,19.416567979635982,0.00016719411053091817,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,pelvis_angle_z,27.0,70.0,44,-3.9459813206118004,0.007278028520441413,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,pelvis_angle_z,100.0,100.0,1,2.76017611995362,0.04164702396333866,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,pelvis_velo_z,0.0,32.0,33,-16.895915790334186,0.00012473911579830997,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_angle_z,37.0,59.0,23,-2.9018227937470193,0.027981354057190905,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_pelvis_angle_z,95.0,100.0,6,2.6103112249104723,8.113699663467046e-06,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_velo_z,0.0,3.0,4,-7.481584155673328,0.013719681955394388,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_velo_z,8.0,31.0,24,-15.92602870454139,1.5376541053134695e-06,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_velo_z,58.0,77.0,20,28.177943584909126,3.2091722857311612e-09,pointwise cluster screen only; not formal permutation-corrected SPM
high_gt90 vs low_le90,pkh_fp_phase_pct,torso_velo_z,84.0,93.0,10,-36.533092546865355,0.0006048100787550557,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,pelvis_angle_z,-0.3,-0.153,50,-3.313968259157511,0.011545416973489396,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,pelvis_angle_z,-0.06899999999999998,0.0,24,5.227290859820151,3.0460312721339787e-06,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,pelvis_velo_z,-0.3,-0.3,1,-13.293157692307716,0.046548656831029316,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,pelvis_velo_z,-0.16799999999999998,-0.009000000000000008,54,57.070671811264816,2.1238966457134286e-08,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,torso_angle_z,-0.3,-0.183,40,-3.5383473200613063,0.004351079665088791,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,torso_pelvis_angle_z,-0.3,-0.204,33,2.601117908904366,0.00034952551083395077,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,torso_pelvis_angle_z,-0.08099999999999999,0.0,28,4.00822629822228,4.9595044831945056e-08,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,fp_relative_seconds,torso_velo_z,-0.23399999999999999,-0.09899999999999998,46,26.201408163731397,2.6134540824851056e-05,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,pelvis_angle_z,46.0,77.0,32,-3.5579666763639297,0.004316737937110933,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,pelvis_angle_z,91.0,100.0,10,5.250830155666198,3.04603127213405e-06,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,pelvis_velo_z,36.0,49.0,14,-19.037383441359232,0.0002016850350861143,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,pelvis_velo_z,74.0,98.0,25,52.280718247351395,1.107888934250226e-05,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_angle_z,42.0,72.0,31,-3.7096974671059972,0.0015041255003887105,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_pelvis_angle_z,36.0,68.0,33,2.5196621093166085,8.43866454333286e-05,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_pelvis_angle_z,88.0,100.0,13,4.135497693856446,3.866376285191214e-08,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_velo_z,14.0,16.0,3,-10.08031496252628,0.038700363880688385,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_velo_z,23.0,54.0,32,-18.27856780289535,0.000433478563150005,pointwise cluster screen only; not formal permutation-corrected SPM
top_quartile vs bottom_quartile,pkh_fp_phase_pct,torso_velo_z,63.0,81.0,19,27.41869518998551,1.1416293461503358e-06,pointwise cluster screen only; not formal permutation-corrected SPM
