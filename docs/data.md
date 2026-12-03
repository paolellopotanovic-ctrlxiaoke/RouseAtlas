# 训练数据契约

训练入口接收 CSV，表头为 `path,group,split`。每行的 NPZ 是一个裁剪到真实长度的单链窗口。路径相对 CSV，组按同源家族、同一构建体及其轨迹来源事先合并，split 取 train、valid、test。加载器检查同组跨集、重复路径、同块跨角色和重复帧号。不同名称的同源序列由建库者先聚类。输入坐标单位为 Å。

| NPZ 键 | 形状 / 约定 |
| --- | --- |
| seq_target / seq_known_mask / region_id | int64 [L]，词表 ACDEFGHIKLMNPQRSTVWY；bool [L]；int64 [L]。坐标生成入口接受全部序列已知、region_id 全 0、L ≥ 4 的自由链。 |
| ca / ca_mask | [T,L,3] / bool [T,L]。无效观测在构建经验矩前屏蔽。槽位和监督块需要完整坐标。 |
| source_ff_id | 整数标量，0 CALVADOS2，1 Mpipi，2 AA_MD，3 WetLab_PED。 |
| weights | [T] 正权重，所选观测或目标块内重新归一化。 |
| role / block / frame_id | 整数 [T]。角色 0 用作观测，1 提取干净生成槽位，2 独立估计监督统计。每个连续轨迹块有唯一角色，frame_id 在文件内唯一。 |
| rho | 可选 [T,T] 帧间相关矩阵，用于加权方差的集中度修正。缺省采用独立帧假设。 |
| albatross | 可选，单链连续性质向量 [P]，NaN 表示缺失。需固定列顺序和单位。 |
| joint_protected_v1 | 可选，逐残基 [L]，1 为实验标注阳性、0 为未标记、−1 为忽略。 |

从轨迹生成 NPZ 时先做单位换算、链与残基对齐、周期边界解包，再分块并写 manifest。间隔由轨迹自相关时间或独立重复实验决定。简单重编号不足以保证统计独立。真实 64 帧对照至少需要 64 个候选观测帧，重复单帧对照只需一个候选帧；slot 块至少 1 帧，独立统计块至少 2 帧。未提供适用的 rho 时，应先以去相关帧建立独立样本近似。集中度趋近 1 时跳过方差监督。

外部任务 2、3 可提交一个带 `seq_target[L]`、布尔 `seq_known_mask[L]` 和 `sequence_posterior[L,20]` 的 NPZ。运行 `rouseatlas score predictions.npz` 得到未知位点的 NLL、Brier 分数和序列恢复率。坐标标准化辅助函数接受已知域掩码，分开处理锁定及未锁定域。前向自由链入口与域标准化工具各自测试。
