# 阶段 1 外部 Benchmark 靶子表

更新时间：2026-12-04T12:29:41.624684+00:00；状态：running。

阶段 1 可用 GPU：[0, 1]；进程分配：{'stage1_idpfold2_gpu.py': 0, 'stage1_starling_gpu.py': 0, 'stage1_oracle_gpu.py': 0, 'stage1_starling_holdouts.py': 0, 'stage1_idpfold2_helper_gpu.py': 1}。各卡空闲时自动占位。阶段 1 完整验收之前不启动 RouseAtlas 训练。

CPU 物理与探针基线：40/40。逆向设计 OpenMM 完整轨迹：48/48。

|模型|赛道|已保存预测|支持范围目标|测试总数|双口径已评分|
|---|---|---:|---:|---:|---|
|STARLING|task1|4016|4016|4204|True|
|STARLING|task3_alphaflex|609|609|778|True|
|STARLING|tier1_allatom|1833|1833|1833|True|
|IDPFold2|task1|1883|4204|4204|False|
|IDPFold2|task3_alphaflex|0|778|778|False|
|IDPFold2|tier1_allatom|1155|1833|1833|False|

|模型|湿实验 PED|湿实验 SAXS|未覆盖 SAXS|
|---|---:|---:|---:|
|STARLING|8/8|64/75|11|

封版独立重复轨迹参考：100 条链，每条轨迹 990 帧；数值为误差均值 [母蛋白 Bootstrap 95% CI]。各长度分层沿用封版重复轨迹协议。完整统计见 [封版参考 JSON](benchmark_protocol/replicate_noise_baseline.json)。

|长度分层|链数|Rg W1 (Å)|REE W1 (Å)|距离均值 MAE (Å)|距离方差 MAE (Å²)|
|---|---:|---:|---:|---:|---:|
|all|100|0.27257 [0.243874, 0.303946]|1.27511 [1.12684, 1.4369]|0.386173 [0.348761, 0.424393]|6.34772 [5.45412, 7.25952]|
|24-39|25|0.162821 [0.1422, 0.184407]|0.738503 [0.658834, 0.826175]|0.22558 [0.197176, 0.258034]|2.42815 [2.15244, 2.68584]|
|40-59|25|0.218599 [0.187786, 0.249685]|0.939883 [0.831321, 1.05442]|0.319574 [0.281869, 0.35927]|3.95016 [3.48949, 4.46837]|
|60-89|25|0.311422 [0.262677, 0.366553]|1.37977 [1.17539, 1.61329]|0.430114 [0.370075, 0.500909]|6.13479 [5.55466, 6.66501]|
|90-149|25|0.397438 [0.328305, 0.468381]|2.0423 [1.65347, 2.44235]|0.569422 [0.484585, 0.660038]|12.8778 [11.4247, 14.4988]|

模型在 100 条独立重复轨迹靶子上的误差：预测系综为每条链 32 帧，比值为模型误差均值除以封版重复轨迹差异均值，用作该协议下的经验参考。各长度分层的模型结果同时写入总 CSV。

|模型|链数|指标|模型误差均值|重复轨迹差异均值|比值|
|---|---:|---|---:|---:|---:|
|STARLING|100|Rg W1 (Å)|1.71217|0.27257|6.28156|
|STARLING|100|REE W1 (Å)|6.27365|1.27511|4.92007|
|STARLING|100|距离均值 MAE (Å)|2.51907|0.386173|6.52317|
|STARLING|100|距离方差 MAE (Å²)|26.6295|6.34772|4.19512|

|方法|赛道|口径|指标|同源簇/靶子宏平均|四档长度等权均值|
|---|---|---|---|---:|---:|
|gaussian_chain|task1|lt40|macro_mean_distance_mae|16.493|20.5288|
|gaussian_chain|task1|lt40|ree_w1|31.9575|39.1801|
|gaussian_chain|task1|lt40|rg_w1|13.1236|16.3611|
|gaussian_chain|task1|lt40|sampled_mean_distance_mae|16.493|20.5288|
|flory_saw|task1|lt40|macro_mean_distance_mae|16.4121|20.483|
|flory_saw|task1|lt40|ree_w1|31.8696|39.1953|
|flory_saw|task1|lt40|rg_w1|13.0548|16.3234|
|flory_saw|task1|lt40|sampled_mean_distance_mae|16.4121|20.483|
|obs_bootstrap|task1|lt40|macro_mean_distance_mae|4.79965|6.21936|
|obs_bootstrap|task1|lt40|ree_w1|15.0703|18.9417|
|obs_bootstrap|task1|lt40|rg_w1|3.47924|4.42928|
|obs_bootstrap|task1|lt40|sampled_mean_distance_mae|4.79965|6.21936|
|composition_prior|task1|lt40|macro_mean_distance_mae|16.4121|20.483|
|composition_prior|task1|lt40|ree_w1|31.8696|39.1953|
|composition_prior|task1|lt40|rg_w1|13.0548|16.3234|
|composition_prior|task1|lt40|sampled_mean_distance_mae|16.4121|20.483|
|gaussian_chain|task1|lt30|macro_mean_distance_mae|16.5111|20.7055|
|gaussian_chain|task1|lt30|ree_w1|31.9929|39.6184|
|gaussian_chain|task1|lt30|rg_w1|13.1346|16.5017|
|gaussian_chain|task1|lt30|sampled_mean_distance_mae|16.5111|20.7055|
|flory_saw|task1|lt30|macro_mean_distance_mae|16.4212|20.6545|
|flory_saw|task1|lt30|ree_w1|31.8766|39.6276|
|flory_saw|task1|lt30|rg_w1|13.0567|16.4548|
|flory_saw|task1|lt30|sampled_mean_distance_mae|16.4212|20.6545|
|obs_bootstrap|task1|lt30|macro_mean_distance_mae|4.7877|6.09612|
|obs_bootstrap|task1|lt30|ree_w1|15.1462|18.8574|
|obs_bootstrap|task1|lt30|rg_w1|3.40301|4.25243|
|obs_bootstrap|task1|lt30|sampled_mean_distance_mae|4.7877|6.09612|
|composition_prior|task1|lt30|macro_mean_distance_mae|16.4212|20.6545|
|composition_prior|task1|lt30|ree_w1|31.8766|39.6276|
|composition_prior|task1|lt30|rg_w1|13.0567|16.4548|
|composition_prior|task1|lt30|sampled_mean_distance_mae|16.4212|20.6545|
|gaussian_chain|task2|lt40|macro_mean_distance_mae|16.4439|20.4793|
|gaussian_chain|task2|lt40|ree_w1|31.7141|39.0888|
|gaussian_chain|task2|lt40|rg_w1|13.083|16.3241|
|gaussian_chain|task2|lt40|sampled_mean_distance_mae|16.4439|20.4793|
|gaussian_chain|task2|lt40|scd_mae|2.13882|2.68399|
|gaussian_chain|task2|lt40|shd_mae|0.396079|0.37576|
|flory_saw|task2|lt40|macro_mean_distance_mae|16.4273|20.4671|
|flory_saw|task2|lt40|ree_w1|31.6844|39.0673|
|flory_saw|task2|lt40|rg_w1|13.0698|16.3144|
|flory_saw|task2|lt40|sampled_mean_distance_mae|16.4273|20.4671|
|flory_saw|task2|lt40|scd_mae|2.13882|2.68399|
|flory_saw|task2|lt40|shd_mae|0.396079|0.37576|
|obs_bootstrap|task2|lt40|macro_mean_distance_mae|4.75056|6.11125|
|obs_bootstrap|task2|lt40|ree_w1|14.7417|18.6146|
|obs_bootstrap|task2|lt40|rg_w1|3.42752|4.34425|
|obs_bootstrap|task2|lt40|sampled_mean_distance_mae|4.75056|6.11125|
|obs_bootstrap|task2|lt40|scd_mae|2.13882|2.68399|
|obs_bootstrap|task2|lt40|shd_mae|0.396079|0.37576|
|composition_prior|task2|lt40|macro_mean_distance_mae|16.4273|20.4671|
|composition_prior|task2|lt40|ree_w1|31.6844|39.0673|
|composition_prior|task2|lt40|rg_w1|13.0698|16.3144|
|composition_prior|task2|lt40|sampled_mean_distance_mae|16.4273|20.4671|
|composition_prior|task2|lt40|scd_mae|2.13882|2.68399|
|composition_prior|task2|lt40|shd_mae|0.396079|0.37576|
|gaussian_chain|task2|lt30|macro_mean_distance_mae|16.5101|20.7441|
|gaussian_chain|task2|lt30|ree_w1|31.9241|39.6736|
|gaussian_chain|task2|lt30|rg_w1|13.1424|16.5436|
|gaussian_chain|task2|lt30|sampled_mean_distance_mae|16.5101|20.7441|
|gaussian_chain|task2|lt30|scd_mae|2.25818|2.91408|
|gaussian_chain|task2|lt30|shd_mae|0.386026|0.364993|
|flory_saw|task2|lt30|macro_mean_distance_mae|16.4902|20.7299|
|flory_saw|task2|lt30|ree_w1|31.886|39.646|
|flory_saw|task2|lt30|rg_w1|13.1267|16.5324|
|flory_saw|task2|lt30|sampled_mean_distance_mae|16.4902|20.7299|
|flory_saw|task2|lt30|scd_mae|2.25818|2.91408|
|flory_saw|task2|lt30|shd_mae|0.386026|0.364993|
|obs_bootstrap|task2|lt30|macro_mean_distance_mae|4.71927|6.06072|
|obs_bootstrap|task2|lt30|ree_w1|14.8404|18.4225|
|obs_bootstrap|task2|lt30|rg_w1|3.3638|4.25341|
|obs_bootstrap|task2|lt30|sampled_mean_distance_mae|4.71927|6.06072|
|obs_bootstrap|task2|lt30|scd_mae|2.25818|2.91408|
|obs_bootstrap|task2|lt30|shd_mae|0.386026|0.364993|
|composition_prior|task2|lt30|macro_mean_distance_mae|16.4902|20.7299|
|composition_prior|task2|lt30|ree_w1|31.886|39.646|
|composition_prior|task2|lt30|rg_w1|13.1267|16.5324|
|composition_prior|task2|lt30|sampled_mean_distance_mae|16.4902|20.7299|
|composition_prior|task2|lt30|scd_mae|2.25818|2.91408|
|composition_prior|task2|lt30|shd_mae|0.386026|0.364993|
|gaussian_chain|task3_alphaflex|lt40|macro_mean_distance_mae|11.4337|9.78159|
|gaussian_chain|task3_alphaflex|lt40|ree_w1|31.4071|24.6741|
|gaussian_chain|task3_alphaflex|lt40|rg_w1|9.63084|8.0504|
|gaussian_chain|task3_alphaflex|lt40|sampled_mean_distance_mae|11.4337|9.78159|
|gaussian_chain|task3_alphaflex|lt40|scd_mae|1.83529|1.74676|
|gaussian_chain|task3_alphaflex|lt40|shd_mae|0.166882|0.186093|
|flory_saw|task3_alphaflex|lt40|macro_mean_distance_mae|11.4337|9.78145|
|flory_saw|task3_alphaflex|lt40|ree_w1|31.4071|24.6739|
|flory_saw|task3_alphaflex|lt40|rg_w1|9.63084|8.05029|
|flory_saw|task3_alphaflex|lt40|sampled_mean_distance_mae|11.4337|9.78145|
|flory_saw|task3_alphaflex|lt40|scd_mae|1.83529|1.74676|
|flory_saw|task3_alphaflex|lt40|shd_mae|0.166882|0.186093|
|obs_bootstrap|task3_alphaflex|lt40|macro_mean_distance_mae|3.22687|2.82977|
|obs_bootstrap|task3_alphaflex|lt40|ree_w1|16.009|12.4188|
|obs_bootstrap|task3_alphaflex|lt40|rg_w1|2.65421|2.25706|
|obs_bootstrap|task3_alphaflex|lt40|sampled_mean_distance_mae|3.22687|2.82977|
|obs_bootstrap|task3_alphaflex|lt40|scd_mae|1.83529|1.74676|
|obs_bootstrap|task3_alphaflex|lt40|shd_mae|0.166882|0.186093|
|composition_prior|task3_alphaflex|lt40|macro_mean_distance_mae|11.4337|9.78145|
|composition_prior|task3_alphaflex|lt40|ree_w1|31.4071|24.6739|
|composition_prior|task3_alphaflex|lt40|rg_w1|9.63084|8.05029|
|composition_prior|task3_alphaflex|lt40|sampled_mean_distance_mae|11.4337|9.78145|
|composition_prior|task3_alphaflex|lt40|scd_mae|1.83529|1.74676|
|composition_prior|task3_alphaflex|lt40|shd_mae|0.166882|0.186093|
|gaussian_chain|task3_alphaflex|lt30|macro_mean_distance_mae|12.4666|10.2932|
|gaussian_chain|task3_alphaflex|lt30|ree_w1|32.288|24.8639|
|gaussian_chain|task3_alphaflex|lt30|rg_w1|10.4728|8.48008|
|gaussian_chain|task3_alphaflex|lt30|sampled_mean_distance_mae|12.4666|10.2932|
|gaussian_chain|task3_alphaflex|lt30|scd_mae|2.06118|1.83587|
|gaussian_chain|task3_alphaflex|lt30|shd_mae|0.191974|0.245365|
|flory_saw|task3_alphaflex|lt30|macro_mean_distance_mae|12.4662|10.2896|
|flory_saw|task3_alphaflex|lt30|ree_w1|32.2874|24.8577|
|flory_saw|task3_alphaflex|lt30|rg_w1|10.4725|8.47706|
|flory_saw|task3_alphaflex|lt30|sampled_mean_distance_mae|12.4662|10.2896|
|flory_saw|task3_alphaflex|lt30|scd_mae|2.06118|1.83587|
|flory_saw|task3_alphaflex|lt30|shd_mae|0.191974|0.245365|
|obs_bootstrap|task3_alphaflex|lt30|macro_mean_distance_mae|3.52234|2.94818|
|obs_bootstrap|task3_alphaflex|lt30|ree_w1|15.6464|12.1929|
|obs_bootstrap|task3_alphaflex|lt30|rg_w1|2.94012|2.43413|
|obs_bootstrap|task3_alphaflex|lt30|sampled_mean_distance_mae|3.52234|2.94818|
|obs_bootstrap|task3_alphaflex|lt30|scd_mae|2.06118|1.83587|
|obs_bootstrap|task3_alphaflex|lt30|shd_mae|0.191974|0.245365|
|composition_prior|task3_alphaflex|lt30|macro_mean_distance_mae|12.4662|10.2896|
|composition_prior|task3_alphaflex|lt30|ree_w1|32.2874|24.8577|
|composition_prior|task3_alphaflex|lt30|rg_w1|10.4725|8.47706|
|composition_prior|task3_alphaflex|lt30|sampled_mean_distance_mae|12.4662|10.2896|
|composition_prior|task3_alphaflex|lt30|scd_mae|2.06118|1.83587|
|composition_prior|task3_alphaflex|lt30|shd_mae|0.191974|0.245365|
|gaussian_chain|tier1_allatom|lt40|macro_mean_distance_mae|5.41539|5.62917|
|gaussian_chain|tier1_allatom|lt40|ree_w1|14.4956|11.178|
|gaussian_chain|tier1_allatom|lt40|rg_w1|2.74373|3.00974|
|gaussian_chain|tier1_allatom|lt40|sampled_mean_distance_mae|5.41539|5.62917|
|flory_saw|tier1_allatom|lt40|macro_mean_distance_mae|5.41539|5.62917|
|flory_saw|tier1_allatom|lt40|ree_w1|14.4956|11.178|
|flory_saw|tier1_allatom|lt40|rg_w1|2.74373|3.00974|
|flory_saw|tier1_allatom|lt40|sampled_mean_distance_mae|5.41539|5.62917|
|obs_bootstrap|tier1_allatom|lt40|macro_mean_distance_mae|0.873432|0.76272|
|obs_bootstrap|tier1_allatom|lt40|ree_w1|4.01008|2.98811|
|obs_bootstrap|tier1_allatom|lt40|rg_w1|0.160248|0.14646|
|obs_bootstrap|tier1_allatom|lt40|sampled_mean_distance_mae|0.873432|0.76272|
|composition_prior|tier1_allatom|lt40|macro_mean_distance_mae|5.41539|5.62917|
|composition_prior|tier1_allatom|lt40|ree_w1|14.4956|11.178|
|composition_prior|tier1_allatom|lt40|rg_w1|2.74373|3.00974|
|composition_prior|tier1_allatom|lt40|sampled_mean_distance_mae|5.41539|5.62917|
|gaussian_chain|tier1_allatom|lt30|macro_mean_distance_mae|5.43132|6.23925|
|gaussian_chain|tier1_allatom|lt30|ree_w1|14.9741|12.6419|
|gaussian_chain|tier1_allatom|lt30|rg_w1|2.76169|3.34737|
|gaussian_chain|tier1_allatom|lt30|sampled_mean_distance_mae|5.43132|6.23925|
|flory_saw|tier1_allatom|lt30|macro_mean_distance_mae|5.43132|6.23925|
|flory_saw|tier1_allatom|lt30|ree_w1|14.9741|12.6419|
|flory_saw|tier1_allatom|lt30|rg_w1|2.76169|3.34737|
|flory_saw|tier1_allatom|lt30|sampled_mean_distance_mae|5.43132|6.23925|
|obs_bootstrap|tier1_allatom|lt30|macro_mean_distance_mae|0.87333|0.904846|
|obs_bootstrap|tier1_allatom|lt30|ree_w1|4.08636|3.52216|
|obs_bootstrap|tier1_allatom|lt30|rg_w1|0.165695|0.17892|
|obs_bootstrap|tier1_allatom|lt30|sampled_mean_distance_mae|0.87333|0.904846|
|composition_prior|tier1_allatom|lt30|macro_mean_distance_mae|5.43132|6.23925|
|composition_prior|tier1_allatom|lt30|ree_w1|14.9741|12.6419|
|composition_prior|tier1_allatom|lt30|rg_w1|2.76169|3.34737|
|composition_prior|tier1_allatom|lt30|sampled_mean_distance_mae|5.43132|6.23925|
|biophysics|albatross|lt40|albatross_target_0_family_mae|27.9259|-|
|biophysics|albatross|lt40|albatross_target_1_family_mae|66.9876|-|
|biophysics|albatross|lt40|albatross_target_2_family_mae|1.35625|-|
|biophysics|albatross|lt40|albatross_target_3_family_mae|5.79035|-|
|biophysics|albatross|lt40|albatross_target_4_family_mae|1.46552|-|
|biophysics|albatross|lt40|albatross_target_5_family_mae|0.0852669|-|
|biophysics|albatross|lt40|albatross_target_6_family_mae|5.88952|-|
|biophysics|albatross|lt30|albatross_target_0_family_mae|27.8667|-|
|biophysics|albatross|lt30|albatross_target_1_family_mae|66.8389|-|
|biophysics|albatross|lt30|albatross_target_2_family_mae|1.36453|-|
|biophysics|albatross|lt30|albatross_target_3_family_mae|5.8007|-|
|biophysics|albatross|lt30|albatross_target_4_family_mae|1.47412|-|
|biophysics|albatross|lt30|albatross_target_5_family_mae|0.0847641|-|
|biophysics|albatross|lt30|albatross_target_6_family_mae|5.87082|-|
|plm|albatross|lt40|albatross_target_0_family_mae|25.9544|-|
|plm|albatross|lt40|albatross_target_1_family_mae|65.9266|-|
|plm|albatross|lt40|albatross_target_2_family_mae|0.705465|-|
|plm|albatross|lt40|albatross_target_3_family_mae|3.12469|-|
|plm|albatross|lt40|albatross_target_4_family_mae|0.0683813|-|
|plm|albatross|lt40|albatross_target_5_family_mae|0.0270907|-|
|plm|albatross|lt40|albatross_target_6_family_mae|2.99855|-|
|plm|albatross|lt30|albatross_target_0_family_mae|25.8986|-|
|plm|albatross|lt30|albatross_target_1_family_mae|65.8005|-|
|plm|albatross|lt30|albatross_target_2_family_mae|0.704568|-|
|plm|albatross|lt30|albatross_target_3_family_mae|3.12338|-|
|plm|albatross|lt30|albatross_target_4_family_mae|0.0682872|-|
|plm|albatross|lt30|albatross_target_5_family_mae|0.0269669|-|
|plm|albatross|lt30|albatross_target_6_family_mae|2.96835|-|
|biophysics|disprot_pu|lt40|test_pu_risk|0.567404|-|
|biophysics|disprot_pu|lt40|positive_vs_unlabeled_auroc|0.475721|-|
|biophysics|disprot_pu|lt40|positive_vs_unlabeled_average_precision|0.1817|-|
|biophysics|disprot_pu|lt30|test_pu_risk|0.566646|-|
|biophysics|disprot_pu|lt30|positive_vs_unlabeled_auroc|0.46791|-|
|biophysics|disprot_pu|lt30|positive_vs_unlabeled_average_precision|0.177166|-|
|plm|disprot_pu|lt40|test_pu_risk|0.441109|-|
|plm|disprot_pu|lt40|positive_vs_unlabeled_auroc|0.553564|-|
|plm|disprot_pu|lt40|positive_vs_unlabeled_average_precision|0.218923|-|
|plm|disprot_pu|lt30|test_pu_risk|0.441499|-|
|plm|disprot_pu|lt30|positive_vs_unlabeled_auroc|0.549604|-|
|plm|disprot_pu|lt30|positive_vs_unlabeled_average_precision|0.221854|-|
|STARLING|task1|lt40|macro_mean_distance_mae|3.92035|5.20107|
|STARLING|task1|lt40|ree_w1|11.5334|14.8572|
|STARLING|task1|lt40|rg_w1|2.856|3.79826|
|STARLING|task1|lt40|sampled_mean_distance_mae|3.92035|5.20107|
|STARLING|task1|lt30|macro_mean_distance_mae|3.89831|5.24173|
|STARLING|task1|lt30|ree_w1|11.4537|14.9971|
|STARLING|task1|lt30|rg_w1|2.83974|3.82992|
|STARLING|task1|lt30|sampled_mean_distance_mae|3.89831|5.24173|
|STARLING|task3_alphaflex|lt40|macro_mean_distance_mae|17.6002|12.5329|
|STARLING|task3_alphaflex|lt40|ree_w1|32.5718|23.6529|
|STARLING|task3_alphaflex|lt40|rg_w1|12.4024|8.80283|
|STARLING|task3_alphaflex|lt40|sampled_mean_distance_mae|17.6002|12.5329|
|STARLING|task3_alphaflex|lt30|macro_mean_distance_mae|16.4712|12.4184|
|STARLING|task3_alphaflex|lt30|ree_w1|31.3151|23.7276|
|STARLING|task3_alphaflex|lt30|rg_w1|11.4047|8.64261|
|STARLING|task3_alphaflex|lt30|sampled_mean_distance_mae|16.4712|12.4184|
|STARLING|tier1_allatom|lt40|macro_mean_distance_mae|20.6222|21.6637|
|STARLING|tier1_allatom|lt40|ree_w1|49.1947|51.4217|
|STARLING|tier1_allatom|lt40|rg_w1|16.8759|17.7685|
|STARLING|tier1_allatom|lt40|sampled_mean_distance_mae|20.6222|21.6637|
|STARLING|tier1_allatom|lt30|macro_mean_distance_mae|21.0459|25.4571|
|STARLING|tier1_allatom|lt30|ree_w1|50.3154|61.3464|
|STARLING|tier1_allatom|lt30|rg_w1|17.2185|20.8311|
|STARLING|tier1_allatom|lt30|sampled_mean_distance_mae|21.0459|25.4571|
|ESM-IF1|oracle_task3|lt30|oracle_mean_distance_mae|20.3228|13.7611|
|ESM-IF1|oracle_task3|lt30|oracle_ree_w1|35.9285|24.7554|
|ESM-IF1|oracle_task3|lt30|oracle_rg_w1|14.5816|10.0375|
|ESM-IF1|oracle_task3|lt30|scd_mae|3.62836|2.34641|
|ESM-IF1|oracle_task3|lt30|shd_mae|0.569766|0.590914|
|ESM-IF1|oracle_task2|lt40|oracle_mean_distance_mae|5.8786|5.8786|
|ESM-IF1|oracle_task2|lt40|oracle_ree_w1|12.4062|12.4062|
|ESM-IF1|oracle_task2|lt40|oracle_rg_w1|4.52147|4.52147|
|ESM-IF1|oracle_task2|lt40|scd_mae|6.78021|6.78021|
|ESM-IF1|oracle_task2|lt40|shd_mae|0.719949|0.719949|
|composition_prior|oracle_task3|lt40|oracle_mean_distance_mae|18.4306|12.1832|
|composition_prior|oracle_task3|lt40|oracle_ree_w1|32.1386|21.7931|
|composition_prior|oracle_task3|lt40|oracle_rg_w1|13.0178|8.78044|
|composition_prior|oracle_task3|lt40|scd_mae|1.18985|0.910502|
|composition_prior|oracle_task3|lt40|shd_mae|0.216469|0.144736|
|composition_prior|oracle_task2|lt30|oracle_mean_distance_mae|2.89321|2.89321|
|composition_prior|oracle_task2|lt30|oracle_ree_w1|6.22492|6.22492|
|composition_prior|oracle_task2|lt30|oracle_rg_w1|1.73168|1.73168|
|composition_prior|oracle_task2|lt30|scd_mae|2.56576|2.56576|
|composition_prior|oracle_task2|lt30|shd_mae|0.309225|0.309225|
|composition_prior|oracle_task3|lt30|oracle_mean_distance_mae|18.4306|12.1832|
|composition_prior|oracle_task3|lt30|oracle_ree_w1|32.1386|21.7931|
|composition_prior|oracle_task3|lt30|oracle_rg_w1|13.0178|8.78044|
|composition_prior|oracle_task3|lt30|scd_mae|1.18985|0.910502|
|composition_prior|oracle_task3|lt30|shd_mae|0.216469|0.144736|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_mean_distance_mae|18.6254|18.6254|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_ree_w1|43.6728|43.6728|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_rg_w1|14.9245|14.9245|
|CA-ProteinMPNN|oracle_task2|lt40|scd_mae|117.701|117.701|
|CA-ProteinMPNN|oracle_task2|lt40|shd_mae|2.11167|2.11167|
|ESM-IF1|oracle_task2|lt30|oracle_mean_distance_mae|5.8786|5.8786|
|ESM-IF1|oracle_task2|lt30|oracle_ree_w1|12.4062|12.4062|
|ESM-IF1|oracle_task2|lt30|oracle_rg_w1|4.52147|4.52147|
|ESM-IF1|oracle_task2|lt30|scd_mae|6.78021|6.78021|
|ESM-IF1|oracle_task2|lt30|shd_mae|0.719949|0.719949|
|ESM-IF1|oracle_task3|lt40|oracle_mean_distance_mae|20.3228|13.7611|
|ESM-IF1|oracle_task3|lt40|oracle_ree_w1|35.9285|24.7554|
|ESM-IF1|oracle_task3|lt40|oracle_rg_w1|14.5816|10.0375|
|ESM-IF1|oracle_task3|lt40|scd_mae|3.62836|2.34641|
|ESM-IF1|oracle_task3|lt40|shd_mae|0.569766|0.590914|
|composition_prior|oracle_task2|lt40|oracle_mean_distance_mae|2.89321|2.89321|
|composition_prior|oracle_task2|lt40|oracle_ree_w1|6.22492|6.22492|
|composition_prior|oracle_task2|lt40|oracle_rg_w1|1.73168|1.73168|
|composition_prior|oracle_task2|lt40|scd_mae|2.56576|2.56576|
|composition_prior|oracle_task2|lt40|shd_mae|0.309225|0.309225|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_mean_distance_mae|19.2655|12.8617|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_ree_w1|30.9292|20.7672|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_rg_w1|12.7714|8.87139|
|CA-ProteinMPNN|oracle_task3|lt40|scd_mae|30.5668|17.2926|
|CA-ProteinMPNN|oracle_task3|lt40|shd_mae|0.33974|0.273707|
|CA-ProteinMPNN|oracle_task3|lt30|oracle_mean_distance_mae|19.2655|12.8617|
|CA-ProteinMPNN|oracle_task3|lt30|oracle_ree_w1|30.9292|20.7672|
|CA-ProteinMPNN|oracle_task3|lt30|oracle_rg_w1|12.7714|8.87139|
|CA-ProteinMPNN|oracle_task3|lt30|scd_mae|30.5668|17.2926|
|CA-ProteinMPNN|oracle_task3|lt30|shd_mae|0.33974|0.273707|
|CA-ProteinMPNN|oracle_task2|lt30|oracle_mean_distance_mae|18.6254|18.6254|
|CA-ProteinMPNN|oracle_task2|lt30|oracle_ree_w1|43.6728|43.6728|
|CA-ProteinMPNN|oracle_task2|lt30|oracle_rg_w1|14.9245|14.9245|
|CA-ProteinMPNN|oracle_task2|lt30|scd_mae|117.701|117.701|
|CA-ProteinMPNN|oracle_task2|lt30|shd_mae|2.11167|2.11167|
|STARLING|PED_ca_unmodified|independent_holdout|rg_w1|4.13992|-|
|STARLING|PED_ca_unmodified|independent_holdout|ree_w1|16.5158|-|
|STARLING|PED_ca_unmodified|independent_holdout|sampled_mean_distance_mae|5.59653|-|
|STARLING|PED_ca_modified|independent_holdout|rg_w1|7.67033|-|
|STARLING|PED_ca_modified|independent_holdout|ree_w1|10.6522|-|
|STARLING|PED_ca_modified|independent_holdout|sampled_mean_distance_mae|10.0378|-|
|STARLING|SAXS_all_eligible_xray|independent_holdout|mean_reduced_chi2|503.521|-|
|STARLING|SAXS_all_eligible_xray|independent_holdout|median_reduced_chi2|149.162|-|
|STARLING|SAXS_multi_domain_idr|independent_holdout|mean_reduced_chi2|39.4701|-|
|STARLING|SAXS_multi_domain_idr|independent_holdout|median_reduced_chi2|39.4701|-|
|STARLING|SAXS_ordered_control|independent_holdout|mean_reduced_chi2|595.381|-|
|STARLING|SAXS_ordered_control|independent_holdout|median_reduced_chi2|190.403|-|
|STARLING|SAXS_pure_IDR|independent_holdout|mean_reduced_chi2|20.5925|-|
|STARLING|SAXS_pure_IDR|independent_holdout|median_reduced_chi2|20.5925|-|
|STARLING|SAXS_unresolved|independent_holdout|mean_reduced_chi2|484.954|-|
|STARLING|SAXS_unresolved|independent_holdout|median_reduced_chi2|131.833|-|

已完成分数见 [CSV](01_benchmark_scores.csv)，包含同源簇宏平均与四档长度等权均值；未完成项不填虚构分数。

STARLING 官方上限 380 残基，以 NPZ 的完整链长计算覆盖率，超范围列为不支持。Tier-1 无折叠域标签，按正向全原子赛道 task=1 评分。

STARLING/IDPFold2 正向生成均给定完整真实序列；AlphaFlex 的这部分结果属于给定序列的结构域赛道评分。未知序列逆向设计单独通过共同靶子和 OpenMM 裁判比较。

PED/SAXS 为独立盲测集，封版未提供相对训练集的 lt30 标签，不能宣称已提供其 lt30 子集；主表和逆向设计同时输出 lt40/lt30。

OpenMM 采用同一 CALVADOS2 力场与完整 250 帧预算；长于周期盒的直线初始化改为无重叠全链螺旋，逐帧检查与续跑。Task 3 的该柔性物理裁判不约束结构域刚体。

BioEmu 为可选项，当前未推理。完整原始结果位于 phase1/，运行状态见 01_phase_status.json。
