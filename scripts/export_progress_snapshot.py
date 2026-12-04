"""Freeze completed scores and evidence; never label unfinished Stage1 complete."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def export():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    public = ROOT/'reports'/stamp
    detail = ROOT/'tmp/publish'/stamp/'detail'
    public.mkdir(parents=True)
    detail.mkdir(parents=True)
    selected = ['00_phase_status.json', '00_data_verify_current.json', '00_plm_cache_audit.json',
        '01_phase_status.json', '01_benchmark_scores.csv', '01_benchmark_leaderboard.md',
        'starling_all_scores_verified.json', 'oracle_all_complete_verified.json',
        'oracle_composition_complete_verified.json', 'oracle_proteinmpnn_complete_verified.json',
        'idpfold2_weights.json', 'idpfold2_longest_full_sampler_verified.json',
        'idpfold2_streams_profile.json', 'idpfold2_single_streams_profile.json',
        'idpfold2_stream_resume_verified.json', 'idpfold2_single_stream_resume_verified.json',
        'replicate_reference_report_verified.json', '01_partial_identity_audit_current.json']
    for name in selected:
        source = ROOT/'results'/name
        if source.exists():
            shutil.copy2(source, public/name)
    for name in ['scope.json', 'jobs.json', 'oracle_targets.json', 'replicate_noise_baseline.json',
                 'full_chain_coverage.json']:
        dest = public/'benchmark_protocol'/name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT/'results/benchmark_protocol'/name, dest)
    shutil.copy2(ROOT/'logs/prepublish_tests_20261204.log', public/'tests.txt')
    state = json.loads((public/'01_phase_status.json').read_text())
    # Live monitor files publish independently. Capture a matching status/CSV/
    # Markdown set while the actual model workers keep running.
    for attempt in range(20):
        before = (ROOT/'results/01_phase_status.json').read_bytes()
        scores = (ROOT/'results/01_benchmark_scores.csv').read_bytes()
        board = (ROOT/'results/01_benchmark_leaderboard.md').read_bytes()
        after = (ROOT/'results/01_phase_status.json').read_bytes()
        if before == after and json.loads(after)['updated'].encode() in board:
            (public/'01_phase_status.json').write_bytes(after)
            (public/'01_benchmark_scores.csv').write_bytes(scores)
            (public/'01_benchmark_leaderboard.md').write_bytes(board)
            state = json.loads(after)
            break
    else:
        raise RuntimeError('Could not capture matching live report files')
    jobs = json.loads((ROOT/'results/benchmark_protocol/jobs.json').read_text())
    files = []
    for job in jobs:
        if job['kind'] not in ('polymer', 'probe'):
            continue
        marker = ROOT/'results/phase1'/(job['id']+'.complete.json')
        if not marker.exists() or json.loads(marker.read_text())['returncode'] != 0:
            continue
        files.extend((ROOT/'results/phase1').glob(job['id']+'.*'))
    files.extend((ROOT/'results/phase1').glob('STARLING/*/lt*.json*'))
    files.extend((ROOT/'results/phase1').glob('STARLING/holdouts/*.json'))
    files.extend((ROOT/'results/phase1/oracle').glob('*_task*_lt*.json'))
    files.extend((ROOT/'results/phase1/oracle').glob('*designs.jsonl'))
    files.extend((ROOT/'results/benchmark_protocol').glob('*'))
    for source in sorted(set(files)):
        if not source.is_file():
            continue
        dest = detail/source.relative_to(ROOT/'results')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    shutil.copytree(public, detail/'snapshot')
    metrics = list(csv.DictReader((public/'01_benchmark_scores.csv').open()))
    lines = [f'# RouseAtlas 实验进度快照 {stamp}', '',
        f"固定状态时间：{state['updated']}。Stage 0 完成；Stage 1 进行中；Stage 2/3 尚未启动。", '',
        '已完成 CPU 物理/统计与探针基线 40/40、STARLING 支持范围内三赛道双口径评分、'
        '100 条重复轨迹与 8 PED/64 SAXS 评测，以及三种逆向设计方法共 48 条真实 CUDA OpenMM 轨迹'
        '（每条 250 帧）和 12 份双口径评分。', '',
        '|IDPFold2 赛道|完成预测|总数|', '|---|---:|---:|']
    for row in state['external_ensembles']:
        if row['method'] == 'IDPFold2':
            lines.append(f"|{row['view']}|{row['predicted']}|{row['target']}|")
    lines += ['', '完整已完成指标见 [汇总 CSV](01_benchmark_scores.csv) 与'
        ' [外部靶子表](01_benchmark_leaderboard.md)。下表摘录已有正式评分，低值为较小误差：', '',
        '|方法|赛道|口径|指标|宏平均|', '|---|---|---|---|---:|']
    for row in metrics:
        if row['scope'] == 'lt40' and row['metric'] in ('rg_w1', 'ree_w1',
                'oracle_rg_w1', 'oracle_ree_w1', 'oracle_mean_distance_mae') and (
                row['method'] == 'STARLING' or row['view'].startswith('oracle_task')):
            lines.append('|'+ '|'.join([row['method'], row['view'], row['scope'], row['metric'],
                                      f"{float(row['group_macro_mean']):.6g}"])+'|')
    lines += ['', '范围与修复记录：', '',
        '- 主测试与逆向设计均保存 lt40 和 lt30；独立 PED/SAXS 无封版 lt30 标签，不虚构其子集。',
        '- STARLING 官方链长上限 380；超限目标标为不支持。SAXS 11/75 超限，覆盖率明确保留。',
        '- record_id 可对应 d0/d1；逆向靶子已按冻结文件名严格匹配，8 条受影响 ProteinMPNN '
        'Task2 设计重新生成并完整重跑，旧结果撤回，所有当前 OpenMM 结果已验收。',
        '- 重复模拟差异是有限轨迹的经验参考，不是理论误差下界。Task3 的 CALVADOS 裁判不约束域刚体。',
        '- 长链保留完整残基，重计算阈值为普通链 >640、域条件链 >384。局部窗口仅为显式可选实验。',
        '- IDPFold2 使用官方 EMA、FP32、dt=0.005、原始逐目标/分块种子、主测试 8 构象。'
        '两 CUDA 流的加速实验在所测样本上逐元素复现原结果；长链 >640 保留顺序分块推理。',
        '- 全量测试 45 项，44 通过、1 项跳过（本次 CPU 验证未启用 CUDA）。'
        '数据、测试小样本和正式长跑各自的证据范围独立标注。',
        '- IDPFold2 全量与独立评测仍在运行；BioEmu 可选项未运行。'
        '本快照不代表旗舰训练或完整 Stage1 完成。', '',
        'ModelScope 归档目录：`results/RouseAtlas/'+stamp+'/`，包含逐靶子评分压缩包和代码归档。', '']
    (public/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    shutil.copy2(public/'README.md', detail/'snapshot/README.md')
    for base in (public, detail):
        entries = []
        for path in sorted(base.rglob('*')):
            if path.is_file() and path.name != 'SHA256SUMS':
                entries.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(base)))
        (base/'SHA256SUMS').write_text('\n'.join(entries)+'\n')
    result = dict(stamp=stamp, public=str(public), detail=str(detail),
                  snapshot_status_time=state['updated'], full_stage1_complete=False)
    (ROOT/'results/publication_snapshot.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    export()
