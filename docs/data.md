# 训练数据契约

训练入口接收 CSV，表头为 `path,group,split`。每行的 NPZ 是一个裁剪到真实长度的单链窗口。路径相对 CSV，组按同源家族、同一构建体及其轨迹来源事先合并，`split` 取 `train`、`valid`、`test`。加载器强制检查同组跨集、重复路径、同块跨角色和重复帧号。不同名称的同源序列由建库者先按序列聚类（如 30% 一致度）划分组。输入坐标单位为 Å。

| NPZ 键 | 形状 / 约定 |
| --- | --- |
| `seq_target` / `seq_known_mask` / `region_id` | `int64 [L]`，词表 `ACDEFGHIKLMNPQRSTVWY`；`bool [L]`；`int64 [L]`（`L ≥ 4`）。`0` 表示目标 IDR，正整数表示独立折叠结构域。任务 1 要求全链 `seq_known_mask=True`；任务 2 允许未知位点（若全 `True` 则自动将 `region_id == 0` 标为待预测未知序列）；任务 3 要求同时含折叠域（`region_id > 0` 且序列已知）与目标 IDR（`region_id == 0`）。 |
| `ca` / `ca_mask` | `float32 [T,L,3]` / `bool [T,L]`。无效观测在构建经验矩前屏蔽。生成槽位块（角色 1）和独立统计监督块（角色 2）需要完整有效坐标。 |
| `source_ff_id` | 整数标量，`0` CALVADOS2 / AF-CALVADOS，`1` Mpipi，`2` AA_MD（如 ATLAS / BioEmu / DESRES 全原子 MD），`3` WetLab_PED，`4` AlphaFlex 生成构象（中性来源条件，兼容旧检查点）。 |
| `weights` | `float32 [T]` 正权重，所选观测块或目标块内重新归一化。 |
| `role` / `block` / `frame_id` | 整数 `[T]`。角色 `0` 用作条件观测候选池，`1` 提取干净生成槽位，`2` 独立估计监督统计。每个连续轨迹块必须具有唯一角色，`frame_id` 在文件内唯一。 |
| `rho` | 可选 `float32 [T,T]` 对称半正定帧间自相关矩阵，用于加权方差监督的集中度（$\lambda = w^\top \rho w$）修正；缺省采用去相关独立帧假设。 |
| `domain_ref_ca` / `pose_clamped` | 任务 3（及带域任务 1）提供独立结构域参考 `float32 [L,3]` 与布尔标量 `pose_clamped`。正整数 `region_id` 各标识一个独立折叠结构域；模板仅读取正编号位点，绝不泄露角色 1/2 的 IDR 坐标。 |
| `mismatched_domain_ref_ca` | 可选 `float32 [L,3]` 同长度层错配结构域参考坐标（用于任务 3 `mismatched_pose` 消融）；缺省时由 `mismatched_template` 生成确定性错配几何对照。 |
| `dom_surf_feat` / `has_surf_mask` | 可选 `float32 [L,D]` 折叠结构域预计算表面标量特征（如静电势、Kyte-Doolittle 疏水性、SASA、局部曲率）与 `bool [L]` 有效掩码。加载器强制对目标 IDR 位点（`region_id == 0`）及无效位点置零，同时保留 `AF-CALVADOS`（`source_ff_id == 0`）中来自 AF2 折叠域的表面特征。`train` 与 `sweep` 在 `domain_surface` / `sparse_hint` 模式下会自动识别特征维度 `D`（也可显式指定 `--surface-dim D`）。 |
| `bb_ncaco` / `has_real_bb` / `backmapped` | 可选 `float32 [T,L,4,3]` 四原子主链坐标 `(N, CA, C, O)` 及布尔标量 `has_real_bb`、`backmapped`。主链插件（`backbone=True`）严格过滤伪主链：仅当 `has_real_bb=True`、`backmapped=False` 且 `source_ff_id ∈ {2, 3}`（真实全原子 MD 或 PED 实验系综）时激活二面角/氢键观测与相对四原子监督损失；CG 轨迹或重构主链自动置零屏蔽。 |
| `albatross` | 可选，单链连续性质向量 `[P]`，`NaN` 表示缺失，需固定列顺序和单位。 |
| `joint_protected_v1` | 可选，逐残基 `[L]`，`1` 为实验标注阳性、`0` 为未标记、`-1` 为忽略。 |

## 数据切分与帧块准则

从轨迹生成 NPZ 时先做单位换算、链与残基对齐、周期边界解包，再按自相关时间或独立重复实验分块并写 `manifest.csv`。真实 64 帧对照至少需要 64 个角色 `0` 候选观测帧；重复单帧对照（`repeat64`）只需 1 个候选帧；槽位块（角色 `1`）至少 1 帧，独立统计块（角色 `2`）至少 2 帧。当集中度 $\lambda \to 1$ 时自动跳过方差监督。

## 结构域标准化、序列后验归档与探针

- **结构域参考架**：未锁定多域（`pose_clamped=False`）分别去质心并通过 SVD 主轴消歧得到各域局部模板，生成阶段以首域为参考系，其余域由 `RigidDomains` 预测逐槽位四元数旋转与平移（7 自由度 `SE(3)` 位姿）；锁定多域（`pose_clamped=True`）统一保持在首域刚体坐标系中。若提供四原子 `bb_ncaco`，在向首域对齐目标帧时同步施加同一正交旋转矩阵。
- **后验归档与离线评分**：`rouseatlas eval --dump-dir DIR` 可将模型生成的逐位点后验 `sequence_posterior[L,20]`、采样序列与坐标保存为 `.npz`；同样支持外部模型生成的归档通过 `rouseatlas score predictions.npz` 或 `rouseatlas score-matrix --manifest submissions.csv` 统一审计未知位点的 `NLL`、`Brier` 与恢复率。
- **冻结表征探针**：探针模式的每个 NPZ 只需 `seq_target`（可选 `source_ff_id`）及 `albatross` 或 `joint_protected_v1` 标签，在零轨迹输入（`kobs=0`）下提取宏观特征 `h` 与跨槽位微观涨落方差拼接表征，训练线性探针并在测试集一次性汇报指标。
