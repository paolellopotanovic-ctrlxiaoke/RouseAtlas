# RouseAtlas

IDR 系综建模的 PyTorch 研究代码。给定一条已知序列，以及零、一或多帧 Cα 观测，模型预测总体距离统计，并采样同一序列的新构象。实验清单覆盖 V4.5 的六个架构开关，每行带稳定 ID 和执行状态。

| 任务 | 控制变量清单 | 全组合 | 当前能力 |
| --- | ---: | ---: | --- |
| 1 · 已知序列推断自由链系综 | 53 | 7,290 | 训练、保存和加载检查点、随机局部化采样、独立评测 |
| 2 · 稀疏观测与未知序列 | 58 | 32,562 | 实验设计与外部已有后验的离线评分 |
| 3 · 结构域条件设计 | 69 | 390,744 | 实验设计、独立域坐标标准化、主链来源筛选、外部已有后验的离线评分 |

[180 行控制变量实验表](experiments/controlled.tsv) 可以直接按 task、ID 和 execution 筛选。清单行数表示配置数量。实际生物学性能需要真实训练和独立测试。任务 2、3 的 AR、MDLM、BFN 生成训练器与联合序列 SDE 未实现。此版本也未实现自由结构域的 SE(3) 位姿头、学习式全原子表面编码器和局部肽平面输出。

## 五分钟跑通

使用 Python 3.10+ 和 PyTorch 2.5+。以下命令从仓库根目录执行。示例使用程序产生的随机链，训练、验证和测试各用独立的组。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
rouseatlas demo runs/fixture
rouseatlas train --manifest runs/fixture/manifest.csv --out runs/demo --steps 3 --slots 4 --width 32 --device cpu
rouseatlas eval --manifest runs/fixture/manifest.csv --checkpoint runs/demo/model.pt --slots 4 --nfe 8 --device cpu
```

## 在 H20 上运行矩阵

```bash
rouseatlas matrix --task 1 --suite controlled > forward.jsonl
rouseatlas matrix --task 3 --suite full > domain-protocol.jsonl
head -1 forward.jsonl
```

从 JSONL 取要跑的 ID，变量 `CELL` 和 `OTHER_CELL` 各填一个。主清单有样本路径、按同源家族分组的标识、数据集划分。完整字段规定见 [数据契约](docs/data.md)。

```bash
python -m rouseatlas.sweep --manifest /data/idr/manifest.csv --out runs/ablation \
  --cells "$CELL" "$OTHER_CELL" --seeds 2026 2027 2028 --steps 10000 --nfe 32 --slots 8 --device cuda
```

同一 seed 使用相同的链与候选帧次序。训练表记录实际参数量、槽位残基数和配对抽样日程的哈希。可用 `--target-params` 和 `--tolerance` 搜索宽度，再通过 `rouseatlas compare A.jsonl B.jsonl --metric ree_w1` 拒绝不匹配的比较。固定种子和步数保证抽样预算可比。每种模型的 FLOPs 和实测 GPU 时间需要独立报告。

CUDA 上主干使用 BF16 autocast，谱运算、几何、经验矩和 SDE 使用 FP32。RoPE 与 dilated convolution 直接可用。Bi-Mamba2 需要在目标 CUDA 环境安装匹配的 `mamba-ssm` 和依赖。矩阵不会将它自动替换成另一种模型。SDPA 内核由 PyTorch 按设备和注意力偏置选择，实际使用的 kernel 应在 H20 上 profiling。

## 仓库结构

- `matrix.py` 和 `sweep.py` 生成实验并调度配对训练。
- `observations.py` 逐帧计算经验矩和带有效掩码的残基对统计。
- `geometry.py` 以 FFT 实现 DCT-II、逆变换、Rouse 与屏蔽精度。
- `model.py` 实现宏观共享循环、局部等变坐标头和跨槽位反馈。
- `engine.py` 实现独立目标块监督、有限精度 SDE、W₁ 与接触校准。
- `probes.py` 支持冻结主干的连续回归与 nnPU 风险。标签由数据提供方准备。
- `context.py` 和 `audit.py` 提供结构域预处理及对外部已生成预测的离线评测。

运行口径和模型近似见 [实验协议](docs/experiments.md)。
