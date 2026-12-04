# RouseAtlas

已完成实验与指标见 [2026-12-04 进度快照](reports/20261204T123005Z/README.md)：Stage 0 已验收，Stage 1 进行中，旗舰训练与消融尚未启动。快照包含双口径评分、覆盖率与验证凭据；完整逐靶子结果的 ModelScope 归档路径列在快照中。服务器脚本的执行说明见 [scripts/README.md](scripts/README.md)。

IDR 系综与逆向设计的 PyTorch 研究代码（EB-IDR V4.5）。统一主干同时覆盖**正向构象系综预测**、**稀疏构象到未知序列逆向生成（BFN / MDLM / AR）**、**折叠结构域条件下的序列-构象-刚体位姿联合设计**（含四原子主链插件 `(N, CA, C, O)`），以及**第二阶段冻结表征探针（ALBATROSS / 平滑 nnPU）**。实验清单覆盖 V4.5 的六个正交架构开关，每行带稳定 ID 和执行模式（`forward` / `inverse` / `domain`）。

| 任务 | 控制变量清单 | 全组合 | 当前能力 |
| --- | ---: | ---: | --- |
| 1 · 已知序列推断自由链系综 | 53 | 7,290 | 训练、保存和加载检查点、随机局部化采样、独立统计与几何评测 |
| 2 · 稀疏观测与未知序列逆向设计 | 58 | 32,562 | `BFN` / `MDLM` / `AR` 端到端训练与采样、`A / B / B+ / C` 拓扑耦合、`SCD / SHD` 多肽物理模式监督及离线后验评分 |
| 3 · 结构域条件联合设计 | 69 | 390,744 | 6 档结构域上下文消融、独立域参考架与多槽位 `SE(3)` 刚体位姿头、真实四原子 `(N, CA, C, O)` 主链观测与重建 |
| 4 · 第二阶段冻结表征探针 | — | — | 零轨迹盲测（`kobs=0`）`ALBATROSS` 连续回归与 `joint_protected_v1` 平滑 `nnPU` |

[180 行控制变量实验表](experiments/controlled.tsv) 与 [27 行 Gate-1 核心清单](experiments/gate1.tsv) 可直接按 `task`、`id` 和 `execution` 调度训练与评测，同时也支持 `score` / `score-matrix` 对外部已导出后验进行回溯审计。

## 五分钟跑通

使用 Python 3.10+ 和 PyTorch 2.5+。以下命令从仓库根目录执行。示例使用程序生成的合成轨迹，训练、验证和测试各用严格隔离的同源组（`--task 1|2|3` 分别生成自由链、未知序列与双结构域+四原子主链样例）。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v

# 任务 1：正向构象系综生成
rouseatlas demo runs/fixture_t1 --task 1
rouseatlas train --manifest runs/fixture_t1/manifest.csv --task 1 --out runs/demo_t1 --steps 3 --slots 4 --width 32 --device cpu
rouseatlas eval --manifest runs/fixture_t1/manifest.csv --checkpoint runs/demo_t1/model.pt --slots 4 --nfe 8 --device cpu

# 任务 2：稀疏构象逆向序列生成（默认 BFN，可通过 --cell 切换 MDLM / AR / B / B+ / A）
rouseatlas demo runs/fixture_t2 --task 2
rouseatlas train --manifest runs/fixture_t2/manifest.csv --task 2 --out runs/demo_t2 --steps 3 --slots 4 --width 32 --device cpu
rouseatlas eval --manifest runs/fixture_t2/manifest.csv --checkpoint runs/demo_t2/model.pt --slots 4 --nfe 8 --device cpu

# 任务 3：折叠结构域条件与四原子主链联合设计（例如选定 domain_surface + backbone 单元）
rouseatlas demo runs/fixture_t3 --task 3
rouseatlas train --manifest runs/fixture_t3/manifest.csv --cell df2f694c88272fb4 --out runs/demo_t3 --steps 3 --slots 4 --width 32 --device cpu
rouseatlas eval --manifest runs/fixture_t3/manifest.csv --checkpoint runs/demo_t3/model.pt --slots 4 --nfe 8 --device cpu --dump-dir runs/demo_t3/preds
```

## 在 H20 上运行矩阵

```bash
rouseatlas matrix --task 1 --suite controlled > forward.jsonl
rouseatlas matrix --task 2 --suite controlled > inverse.jsonl
rouseatlas matrix --task 3 --suite controlled > domain.jsonl
head -1 inverse.jsonl
```

从 JSONL 或 `experiments/gate1.tsv` 取要跑的 `id`，变量 `CELL` 和 `OTHER_CELL` 各填一个（支持任务 1、2、3 任意细胞）。完整字段规定见 [数据契约](docs/data.md)。

```bash
python -m rouseatlas.sweep --manifest /data/idr/manifest.csv --out runs/ablation \
  --cells "$CELL" "$OTHER_CELL" --seeds 2026 2027 2028 --steps 10000 --nfe 32 --slots 8 --device cuda
```

同一 seed 使用相同的链与候选帧次序。训练表记录实际参数量、槽位残基数和配对抽样日程的哈希。可用 `--target-params` 和 `--tolerance` 自动按真实架构开关（含序列头、主链插件与表面维度）搜索等参数量宽度，再通过 `rouseatlas compare A.jsonl B.jsonl --metric ree_w1`（或 `seq_nll`）执行 2,000 次组级配对 bootstrap 检验并拒绝预算不一致的比较。

CUDA 上主干使用 BF16 autocast，谱运算、几何、经验矩、刚体四元数与 SDE 全程锁定 FP32。RoPE 与膨胀卷积直接可用；Bi-Mamba2 需要在目标 CUDA 环境安装匹配的 `mamba-ssm`，矩阵不会将它静默回退成其他混合器。

## 仓库结构

- `matrix.py` 和 `sweep.py` 生成 180 个控制变量 / 全组合实验并调度等预算配对训练与评测。
- `observations.py` 逐帧计算带有效掩码的 `Cα` 经验矩（单帧、重复 64 帧、距离、双尺度 RBF、圆盘二面角矩、帧内协方差）。
- `geometry.py` 以 FFT 实现 `DCT-II`、逆变换、零质心 `Rouse` 与屏蔽 Helmholtz 精度算子。
- `context.py` 实现独立结构域典范化、6 档上下文消融、错配位姿对照、多槽位 `SE(3)` 刚体位姿头及四原子 `(N, CA, C, O)` 二面角/氢键特征与刚体肽平面重建。
- `model.py` 实现共享循环宏观主干、无泄漏严格因果 `AR` 解码器、`BFN / MDLM` 软序列头、$\omega(\gamma)$ 门控软物理场与 `SCD / SHD` 多肽描述符、分块全链等变坐标头和跨槽位反馈。
- `engine.py` 实现联合训练目标、有限精度随机局部化 `Cα` 采样器、`BFN / MDLM / AR` 序列采样器、`A / B / B+ / C` 拓扑评测、`W₁` 与稀有接触校准。
- `probes.py` 支持冻结主干的 `ALBATROSS` 连续回归与 `joint_protected_v1` 平滑 `nnPU` 风险。
- `audit.py` 提供配对组 bootstrap 统计检验以及对 `eval --dump-dir` 或外部提交后验的离线审计。

运行口径和模型近似见 [实验协议](docs/experiments.md)。新检查点记录 `architecture_version=2`；旧检查点兼容加载 `v1` 坐标模型。
