# RouseAtlas 实验进度快照 20261204T123005Z

固定状态时间：2026-12-04T12:29:41.624684+00:00。Stage 0 完成；Stage 1 进行中；Stage 2/3 尚未启动。

已完成 CPU 物理/统计与探针基线 40/40、STARLING 支持范围内三赛道双口径评分、100 条重复轨迹与 8 PED/64 SAXS 评测，以及三种逆向设计方法共 48 条真实 CUDA OpenMM 轨迹（每条 250 帧）和 12 份双口径评分。

|IDPFold2 赛道|完成预测|总数|
|---|---:|---:|
|task1|1883|4204|
|task3_alphaflex|0|778|
|tier1_allatom|1155|1833|

完整已完成指标见 [汇总 CSV](01_benchmark_scores.csv) 与 [外部靶子表](01_benchmark_leaderboard.md)。下表摘录已有正式评分，低值为较小误差：

|方法|赛道|口径|指标|宏平均|
|---|---|---|---|---:|
|STARLING|task1|lt40|ree_w1|11.5334|
|STARLING|task1|lt40|rg_w1|2.856|
|STARLING|task3_alphaflex|lt40|ree_w1|32.5718|
|STARLING|task3_alphaflex|lt40|rg_w1|12.4024|
|STARLING|tier1_allatom|lt40|ree_w1|49.1947|
|STARLING|tier1_allatom|lt40|rg_w1|16.8759|
|ESM-IF1|oracle_task2|lt40|oracle_mean_distance_mae|5.8786|
|ESM-IF1|oracle_task2|lt40|oracle_ree_w1|12.4062|
|ESM-IF1|oracle_task2|lt40|oracle_rg_w1|4.52147|
|composition_prior|oracle_task3|lt40|oracle_mean_distance_mae|18.4306|
|composition_prior|oracle_task3|lt40|oracle_ree_w1|32.1386|
|composition_prior|oracle_task3|lt40|oracle_rg_w1|13.0178|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_mean_distance_mae|18.6254|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_ree_w1|43.6728|
|CA-ProteinMPNN|oracle_task2|lt40|oracle_rg_w1|14.9245|
|ESM-IF1|oracle_task3|lt40|oracle_mean_distance_mae|20.3228|
|ESM-IF1|oracle_task3|lt40|oracle_ree_w1|35.9285|
|ESM-IF1|oracle_task3|lt40|oracle_rg_w1|14.5816|
|composition_prior|oracle_task2|lt40|oracle_mean_distance_mae|2.89321|
|composition_prior|oracle_task2|lt40|oracle_ree_w1|6.22492|
|composition_prior|oracle_task2|lt40|oracle_rg_w1|1.73168|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_mean_distance_mae|19.2655|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_ree_w1|30.9292|
|CA-ProteinMPNN|oracle_task3|lt40|oracle_rg_w1|12.7714|

范围与修复记录：

- 主测试与逆向设计均保存 lt40 和 lt30；独立 PED/SAXS 无封版 lt30 标签，不虚构其子集。
- STARLING 官方链长上限 380；超限目标标为不支持。SAXS 11/75 超限，覆盖率明确保留。
- record_id 可对应 d0/d1；逆向靶子已按冻结文件名严格匹配，8 条受影响 ProteinMPNN Task2 设计重新生成并完整重跑，旧结果撤回，所有当前 OpenMM 结果已验收。
- 重复模拟差异是有限轨迹的经验参考，不是理论误差下界。Task3 的 CALVADOS 裁判不约束域刚体。
- 长链保留完整残基，重计算阈值为普通链 >640、域条件链 >384。局部窗口仅为显式可选实验。
- IDPFold2 使用官方 EMA、FP32、dt=0.005、原始逐目标/分块种子、主测试 8 构象。两 CUDA 流的加速实验在所测样本上逐元素复现原结果；长链 >640 保留顺序分块推理。
- 全量测试 45 项，44 通过、1 项跳过（本次 CPU 验证未启用 CUDA）。数据、测试小样本和正式长跑各自的证据范围独立标注。
- IDPFold2 全量与独立评测仍在运行；BioEmu 可选项未运行。本快照不代表旗舰训练或完整 Stage1 完成。

ModelScope 归档目录：`results/RouseAtlas/20261204T123005Z/`，包含逐靶子评分压缩包和代码归档。
