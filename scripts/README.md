# 服务器实验与归档脚本

从仓库根目录执行，先检查并加载 `environment.sh`。它将缓存、临时文件与依赖放在公共项目目录。封版数据在 `data/ROUSEATLAS_V45/`；第三方源码和权重分别位于 `external/`、`.cache/`，不随 Git 提交。第三方模型的许可证与使用条件仍适用。

- `download_release.py`、`prepare_and_verify.py`、`audit_plm_cache.py`：拉取、封版验收与防泄漏特征检查。
- `build_benchmark_targets.py`：冻结测试靶子、观测帧、种子和双口径评测协议。
- `stage1_baselines.py`、`stage1_starling_gpu.py`、`stage1_starling_holdouts.py`：CPU 基线与 STARLING 正式评分。
- `stage1_mpnn_gpu.py`、`stage1_if1_gpu.py`、`stage1_oracle_gpu.py`、`stage1_oracle_followup.py`：冻结逆向目标、设计序列与可恢复 OpenMM 模拟。
- `verify_stage1_oracles.py`、`stage1_validation.py`：逐靶子身份、观测角色、轨迹与结果验收；验证失败必须修复，不能视为完成。
- `fetch_idpfold2_modelscope.py`、`stage1_idpfold2_gpu.py`、`stage1_idpfold2_helper_gpu.py`：官方权重校验与共享任务队列。后者使用文件锁避免双卡重复任务；结果按完整链保存。
- `idpfold2_memory.py`、`idpfold2_streams.py` 及对应 `profile_*.py`、`verify_*.py`：分块、CUDA 流与恢复一致性检查。性能结论仅覆盖报告中列出的验证样本。
- `gpu_placeholder_supervisor.py`、`gpu_lease.py`：有工作租约时释放相应 GPU，租约退出或进程结束后恢复占位。先配置 `results/gpu_control/policy.json` 再启动调度。
- `stage1_monitor.py`：读取已有冻结协议、恢复阶段 1 队列并更新报告；保持阶段 2 关闭。不要在已有 monitor 运行时重复启动。
- `export_progress_snapshot.py`：复制已完成结果与当时进度，不修改运行中的模型工作进程。
- `publish_snapshot.py`：将本地 Git 提交与逐靶子分数归档并上传 ModelScope 的独立时间戳目录。仅新增归档，不同步删除远端其他文件。

这些脚本假设已有 `results/benchmark_protocol/` 与所需第三方权重。首次执行需检查脚本入口及依赖，不能将所有脚本批量运行。一次性进程迁移脚本和已撤回的单卡策略脚本不纳入本次发布。

归档示例：

```bash
source environment.sh
python scripts/publish_snapshot.py prepare --snapshot results/publication_snapshot.json
# GitHub 用当前仓库配置的凭据推送；ModelScope 使用服务器本地配置的凭据。
git push origin main
python scripts/publish_snapshot.py upload --snapshot results/publication_snapshot.json
```

ModelScope 令牌可通过 `MODELSCOPE_API_TOKEN`、`MODELSCOPE_TOKEN` 或 SDK 本地配置提供。不要把令牌写进命令行、报告、仓库文件或聊天记录。`prepare` 会生成清单和校验和；`upload` 成功后另外记录上传回执，准备好归档不等于上传完成。
