# 实验协议

## 设计与配对

`controlled` 在 `C`、8 帧、帧内协方差、2 层 × 2 次共享循环、`RoPE`、屏蔽 Helmholtz 先验的参考单元附近展开，共 180 个控制变量单元（任务 1 含 53 项 `forward`，任务 2 含 58 项 `inverse`，任务 3 含 69 项 `domain`）。它给出通信阶梯、观测层级 × 帧数、深度 × 混合器、序列范式 × 物理场、先验和结构域条件分辨率六组正交消融。`full` 枚举全部合法组合。细胞 ID 仅由架构配置哈希确定。

| 因素 | 对照和主读数 |
| --- | --- |
| 通信拓扑 (`topology`) | `A` 无观测（`level=none, kobs=0`）。`B`（任务 2/3）先采样序列边缘后验，构象槽位按软边缘分布独立采样而不锁定离散单序列。`B+` 与 `C` 在任务 2/3 均先采样单一确定性序列并在全部 $K_{\text{slot}}$ 个构象槽位间共享锁定，`B+` 关闭跨槽位几何均值/方差回传，`C` 开启跨槽位回传。 |
| 观测层级 (`level × kobs`) | 单帧 (`single`)、单帧重复 64 次 (`repeat64`，集中度 $\lambda=1$ 退化对照)、平均距离 (`distance`)、32+24 维双尺度 `RBF`、二面角圆盘矩 (`disk`)、帧内协方差 (`cov`)，对其余层级扫描 $K_{\text{obs}} \in \{1,4,8,16,64\}$，报告稀有接触 `ECE`、`Rg W₁` 与 `Ree W₁`。 |
| 循环主干 (`core × loops × mixer`) | 12 层独立权重 `(12,1)`，或 `core ∈ {2,3}` 搭配 `loops ∈ {2,4,6,8}` 共享权重循环，各比较 `Bi-Mamba2`、`RoPE` 和膨胀卷积 (`conv`)。测试时支持同一检查点 `eval --loops M` 零重训深度外推。 |
| 序列范式与物理场 (`sequence × physics`) | 任务 1 使用固定序列对比物理场开关。任务 2/3 对比连续单纯形贝叶斯流网络 (`BFN`)、掩码离散扩散 (`MDLM`) 与无传递泄漏严格因果自回归解码器 (`AR`)，并交叉检验 $\omega(\gamma)$ 精度门控软物理场与期望 `SCD / SHD` 多肽电荷/疏水模式损失。 |
| 高斯先验 (`prior`) | 零质心白噪声 (`white`)、纯 `Rouse` 链先验 (`rouse`)、带 $1/L^2$ 屏蔽项的离散 Helmholtz 先验 (`screened`，默认 $b_0=3.8\text{ Å}$)，以 `FFT` 基下的 `DCT-II` 精确采样并在对应精度内积下训练。 |
| 结构域条件与主链 (`context × backbone`) | 任务 3 阶梯对比 `endpoints`（仅锚点标记且屏蔽域序列与帧观测）、`domain_sequence`（仅域序列）、`domain_ca`（域参考模板 + IDR 观测）、`domain_surface`（叠加域表面标量特征）、`mismatched_pose`（错配域几何负对照）和 `sparse_hint`（锚点-IDR 平均距离与回转半径稀疏提示），并在真实全原子数据上交叉 `± backbone` 四原子 `(N, CA, C, O)` 插件。 |

## 估计量与架构细节

- **循环几何更新**：每次循环从最新坐标重算 $\pm 8$ 局部距离特征，并按 32 个查询位点分块对全链直接读取 `z[i,j]` 汇聚无阈值有向等变力（训练期使用激活重计算控制显存）。自由链输出满足精确边界包络 $\sin(\pi t/2) x_t + 2\sin(\pi t/2)\cos(\pi t/2)\,\text{softplus}(s)\,\Delta x$（在 $t=0$ 归零、$t=1$ 回到中心化输入且中间时刻不设人为位移上限）；带结构域条件采用 $\cos(\pi t/2)\,\text{softplus}(s)$ 包络并经 `RigidDomains` 施加首域对齐及次级域逐槽位刚体位姿变换。
- **逆向序列通道与防泄漏保证**：
  - `BFN` 在连续高斯充分统计量通道 $y \sim \mathcal{N}(\gamma e_s, \gamma I)$（$\gamma(s)=\gamma_{\max}s^2$）上训练交叉熵 + `0.5 Brier` 混合目标；
  - `MDLM` 按吸收态掩码率采样未揭示位点并按置信度逐步去掩码；
  - `AR` 在双向主干输入端将所有未知 IDR 位点严格置为均匀分布 $1/20$（目标盲化），仅在主干顶层通过严格有向无环秩掩码（已知结构域位点秩 `0`，未知 IDR 位点秩 `1..K` 仅关注严格小于自身秩的键值及 `BOS` 槽）计算自回归似然，彻底阻断双向层传递性未来信息泄漏。
  - 开启 `physics=True` 时，循环内软物理场按位点精度几何平均 $\omega_{ij}=\sqrt{\pi_i\pi_j}$ 动态门控，并对期望 `SCD` 与 `SHD` 施加 $\omega(\gamma)$ 加权 `SmoothL1` 正则。
- **四原子主链插件 (`backbone=True`)**：在真实全原子源（`source_ff_id ∈ {2,3}` 且非回映）上提取 $(\phi,\psi)$ 二面角圆盘一/二阶矩 `[L,5]` 与平滑 `O...N` 氢键频率图 `[L,L,1]`，并在微观头由单位四元数刚体旋转理想肽平面放置 `(N, CA, C, O)`，汇报 `torsion_order_mae`、`backbone_hbond_mae` 与 `peptide_bond_mae`。
- **结构与分布指标**：`macro_mean_distance_mae`、`macro_variance_mae` 来自宏观统计头（方差目标经 $1 - w^\top \rho w$ 修正）；`sampled_mean_distance_mae`、`rg_w1`、`ree_w1`、`bond_violation_rate`（相邻 `Cα` 偏离 `[3.5, 4.1]` Å 比例）、`nonbonded_ca_clash_rate`（序列间隔 $|i-j| \ge 3$ 且距离 `< 3.6` Å 比例）及 `block_distance_covariance_r`（最多 8 个连续块中心距离跨帧协方差的 Pearson 相关）由生成系综直接重算。任务 2/3 同时输出未知位点的 `seq_nll`、`seq_brier`、`seq_recovery`、`scd_mae`、`shd_mae` 与采样序列。

## 冻结探针与配对审计

```bash
rouseatlas probe --checkpoint RUN/model.pt --manifest /data/probes.csv --task albatross --out albatross.pt
rouseatlas probe --checkpoint RUN/model.pt --manifest /data/pu.csv --task joint_protected_v1 --prior 0.1 --out pu.pt
```

`eval` 每条测试链输出一行带预算印章的 JSON。`rouseatlas compare A.jsonl B.jsonl --metric <metric>` 严格核对 `task`、`split_hash`、`frame_manifest_hash`、`seed`、`train_tokens`、`nfe`、`slots` 与参数量容差，在独立同源组上进行 2,000 次配对 bootstrap 汇报均值差与 95% 置信区间。
