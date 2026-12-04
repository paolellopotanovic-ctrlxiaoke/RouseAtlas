"""Resume mandatory stage-1 queues using GPU policy; keep stage2 closed."""
import csv
import fcntl
import hashlib
import io
import importlib
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import stage1_validation
from stage1_replicate_report import reference_score_rows, replicate_markdown

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / 'results/phase1'
PYTHON = str(ROOT / '.venv/bin/python')
lock = (ROOT / 'results/stage1_monitor.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
jobs = json.loads((ROOT / 'results/benchmark_protocol/jobs.json').read_text())
coverage = json.loads((ROOT / 'results/benchmark_protocol/full_chain_coverage.json').read_text())
noise_source = ROOT / 'data/ROUSEATLAS_V45/replicates_100/replicate_noise_baseline.json'
noise_copy = ROOT / 'results/benchmark_protocol/replicate_noise_baseline.json'
noise_sha256 = hashlib.sha256(noise_source.read_bytes()).hexdigest()
assert hashlib.sha256(noise_copy.read_bytes()).hexdigest() == noise_sha256
noise_reference = json.loads(noise_copy.read_text())
attempts = {}
scored_oracle = -1
oracle_score_job = None
children = []


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(value)
    temp.replace(path)


def live(script):
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = p.joinpath('cmdline').read_bytes().split(b'\0')
            if any(Path(a.decode()).name == script for a in args if a):
                found.append(int(p.name))
        except (OSError, UnicodeError):
            pass
    return found


def start(script, retry_backoff=True):
    stamp, count = attempts.get(script, (0, 0))
    cooldown = min(1800, 30 * 2**count) if retry_backoff else 30
    if time.time() - stamp < cooldown:
        return
    policy = json.loads((ROOT/'results/gpu_control/policy.json').read_text(encoding='utf-8'))
    env = os.environ.copy()
    gpu = policy.get('worker_gpus', {}).get(script, 0)
    env['ROUSEATLAS_PHYSICAL_GPU'] = str(gpu)
    with (ROOT / 'logs' / ('monitor_' + script + '.log')).open('ab', buffering=0) as f:
        p = subprocess.Popen([PYTHON, '-u', 'scripts/' + script], stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True, env=env)
    attempts[script] = (time.time(), count + 1 if retry_backoff else 0)
    children.append(p)
    print(json.dumps({'event': 'queue_started', 'script': script, 'pid': p.pid, 'physical_gpu': gpu}), flush=True)
    return p


while True:
    try:
        # Reap only our children; existing detached workers remain untouched.
        children[:] = [p for p in children if p.poll() is None]
        if not live('gpu_placeholder_supervisor.py'):
            start('gpu_placeholder_supervisor.py')
        cpu_jobs = [j for j in jobs if j['kind'] in ('polymer', 'probe')]
        cpu_done = sum((OUT / (j['id'] + '.complete.json')).exists() for j in cpu_jobs)
        external = []
        score_rows = []
        for j in cpu_jobs:
            if not (OUT / (j['id'] + '.complete.json')).exists():
                continue
            p = OUT / (j['id'] + ('.summary.json' if j['kind'] == 'polymer' else '.json'))
            if not p.exists():
                continue
            result = json.loads(p.read_text())
            if j['kind'] == 'polymer':
                for metric, v in result['metrics'].items():
                    score_rows.append(dict(method=j['method'], view=j['view'], scope=j['scope'],
                        metric=metric, group_macro_mean=v['group_macro_mean'],
                        length_band_equal_mean=v.get('length_band_equal_mean'), samples=result['samples']))
            else:
                for i, metric in enumerate(result.get('family_metrics_per_target', [])):
                    score_rows.append(dict(method=j['method'], view=j['view'], scope=j['scope'],
                        metric=f'albatross_target_{i}_family_mae', group_macro_mean=metric['macro_mae'],
                        length_band_equal_mean=None, samples=metric['groups']))
                for metric, v in result.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        score_rows.append(dict(method=j['method'], view=j['view'], scope=j['scope'],
                            metric=metric, group_macro_mean=v, length_band_equal_mean=None, samples=None))
        for method in ('STARLING', 'IDPFold2'):
            for view in ('task1', 'task3_alphaflex', 'tier1_allatom'):
                d = OUT / method / view
                cov = coverage[view + '_lt40']
                target = cov['STARLING_supported_full_chain'] if method == 'STARLING' else cov['total']
                n = len(list((d / 'predictions').glob('*.npz')))
                scored = all((d / (scope + '.jsonl')).exists() for scope in ('lt40', 'lt30'))
                external.append(dict(method=method, view=view, predicted=n, target=target,
                    total_targets=cov['total'], scores_both_scopes=scored))
                for scope in ('lt40', 'lt30'):
                    predfile, summary = d / (scope + '.jsonl'), d / (scope + '.summary.json')
                    if predfile.exists() and not summary.exists():
                        with (ROOT / 'logs/stage1_external_summaries.log').open('ab') as log:
                            subprocess.run([PYTHON, '-m', 'rouseatlas.benchmarks', 'summarize',
                                str(predfile), '--out', str(summary)], stdout=log, stderr=subprocess.STDOUT, check=True)
                    if summary.exists():
                        result = json.loads(summary.read_text())
                        for metric, v in result['metrics'].items():
                            score_rows.append(dict(method=method, view=view, scope=scope, metric=metric,
                                group_macro_mean=v['group_macro_mean'], length_band_equal_mean=v.get('length_band_equal_mean'),
                                samples=result['samples']))
        oracle_n = len(list((OUT / 'oracle').glob('*/task*/*.npz')))
        oracle_pending_failures = []
        for p in (OUT / 'oracle').glob('*/task*/*.failure.json'):
            failure = json.loads(p.read_text(encoding='utf-8'))
            oracle_pending_failures.append(dict(path=str(p.relative_to(ROOT)),
                method=failure['method'], task=failure['task'], record_id=failure['record_id'],
                error_type=failure['error'].split('(', 1)[0], attempts=failure.get('attempts', 1),
                last_failure_unix=failure.get('updated')))
        oracle_scores = list((OUT / 'oracle').glob('*_task*_lt*.json'))
        for p in oracle_scores:
            result = json.loads(p.read_text())
            for metric, v in result['summary']['metrics'].items():
                score_rows.append(dict(method=result['method'], view='oracle_task'+str(result['task']),
                    scope=result['scope'], metric=metric, group_macro_mean=v['group_macro_mean'],
                    length_band_equal_mean=v.get('length_band_equal_mean'), samples=result['summary']['samples']))
        if oracle_score_job is not None and oracle_score_job.poll() is not None:
            if oracle_score_job.returncode:
                scored_oracle = -1
            oracle_score_job = None
        # Metadata is published after the archive: refresh only complete pairs.
        score_ready_n = sum(p.with_suffix('.json').exists()
                            for p in (OUT / 'oracle').glob('*/task*/*.npz'))
        if score_ready_n != scored_oracle and not live('score_oracle_trajectories.py'):
            launched = start('score_oracle_trajectories.py', retry_backoff=False)
            if launched is not None:
                oracle_score_job = launched
                scored_oracle = score_ready_n
        frames = []
        for p in (OUT / 'oracle').glob('*/task*/*.resume/progress.json'):
            j = json.loads(p.read_text())
            if j['completed_frames'] < j['frames']:
                frames.append(dict(path=str(p.relative_to(ROOT)), length=len(j['sequence']),
                    completed_frames=j['completed_frames'], frames=j['frames']))
        wet = {m: (OUT / m / 'holdouts/wetlab.json').exists() for m in ('STARLING', 'IDPFold2')}
        floors = {m: any((OUT / m / 'holdouts' / n).exists() for n in ('replicate_floor.json', 'replicate-floor.json'))
                  for m in ('STARLING', 'IDPFold2')}
        wetlab_coverage = {}
        floor_results = {}
        for method in ('STARLING', 'IDPFold2'):
            wetfile = OUT / method / 'holdouts/wetlab.json'
            if wetfile.exists():
                result = json.loads(wetfile.read_text())
                wetlab_coverage[method] = {'PED': len(result['ped_ensembles']),
                    'SAXS': result.get('saxs_summary', {}).get('all_eligible_xray', {}).get('curves', 0),
                    'missing': result.get('missing_predictions', [])}
                for geometry, strata in result['ped_summary'].items():
                    for stratum, metrics in strata.items():
                        for metric, value in metrics.items():
                            score_rows.append(dict(method=method, view='PED_'+geometry+'_'+stratum,
                                scope='independent_holdout', metric=metric,
                                group_macro_mean=value['protein_macro_mean'], length_band_equal_mean=None,
                                samples=value['proteins']))
                for stratum, value in result['saxs_summary'].items():
                    for metric in ('mean_reduced_chi2', 'median_reduced_chi2'):
                        score_rows.append(dict(method=method, view='SAXS_'+stratum, scope='independent_holdout',
                            metric=metric, group_macro_mean=value[metric], length_band_equal_mean=None, samples=value['curves']))
            floorfile = next((OUT/method/'holdouts'/n for n in ('replicate_floor.json', 'replicate-floor.json') if (OUT/method/'holdouts'/n).exists()), None)
            if floorfile:
                result = json.loads(floorfile.read_text())
                floor_results[method] = result
                for band, value in result['by_length'].items():
                    for metric, scores in value['metrics'].items():
                        for stat in ('mean', 'replicate_floor_mean', 'ratio_to_floor'):
                            score_rows.append(dict(method=method, view='replicates_100_'+band,
                                scope='independent_holdout', metric=metric+'_'+stat,
                                group_macro_mean=scores.get(stat), length_band_equal_mean=None, samples=value['proteins']))
        score_rows.extend(reference_score_rows(noise_reference))
        done = cpu_done == 40 and all(e['scores_both_scopes'] and e['predicted'] == e['target'] for e in external)
        done = done and oracle_n == 48 and len(oracle_scores) == 12 and all(wet.values()) and all(floors.values())
        validation = {'complete': False, 'errors': ['Full identity audit awaits remaining mandatory results']}
        if done:
            validation = importlib.reload(stage1_validation).validate_stage1(ROOT)
            done = validation['complete']
            atomic(ROOT / 'results/01_completion_audit.json', json.dumps(validation, indent=2))
        now = datetime.now(timezone.utc).isoformat()
        policy = json.loads((ROOT/'results/gpu_control/policy.json').read_text(encoding='utf-8'))
        status = dict(stage=1, status='complete' if done else 'running', updated=now,
            model_training_allowed=bool(done), work_gpus=policy.get('work_gpus', [0]),
            placeholder_only_gpus=policy.get('placeholder_only_gpus', [1]),
            worker_gpus=policy.get('worker_gpus', {}),
            cpu_done=cpu_done, cpu_total=40, external_ensembles=external, oracle_complete=oracle_n,
            oracle_target=48, oracle_frames_in_progress=frames, wetlab_scored=wet,
            oracle_failures_pending_rerun=oracle_pending_failures,
            wetlab_coverage=wetlab_coverage, completion_audit=validation,
            replicate_floor_scored=floors,
            sealed_noise_reference=dict(source=str(noise_source.relative_to(ROOT)), sha256=noise_sha256,
                proteins=noise_reference['by_length']['all']['proteins'],
                frames_per_trajectory=noise_reference['frames_per_trajectory']),
            optional_bioemu='not run; optional and isolated compatible runtime pending')
        worker_scripts = ['gpu_placeholder_supervisor.py', 'stage1_baselines.py',
            'stage1_starling_gpu.py', 'stage1_idpfold2_gpu.py', 'stage1_oracle_gpu.py',
            'stage1_idpfold2_helper_gpu.py', 'stage1_mpnn_gpu.py',
            'verify_idpfold2_longest.py', 'score_oracle_trajectories.py']
        workers = {name: live(name) for name in worker_scripts}
        primary_pids = workers['stage1_idpfold2_gpu.py']
        queue_capable = bool(primary_pids) and all(
            (ROOT/'results/idpfold2_workers'/f'{pid}.json').exists() and
            json.loads((ROOT/'results/idpfold2_workers'/f'{pid}.json').read_text()).get('loaded_queue_locking')
            for pid in primary_pids)
        helper_gpu = policy.get('worker_gpus', {}).get('stage1_idpfold2_helper_gpu.py', 0)
        helper_eligible = (oracle_n == 48 and not oracle_pending_failures and queue_capable
                           and helper_gpu in policy.get('work_gpus', [])
                           and helper_gpu not in policy.get('placeholder_only_gpus', []))
        status['idpfold2_helper'] = dict(eligible=helper_eligible, primary_queue_locking=queue_capable,
            physical_gpu=helper_gpu, worker_pids=workers['stage1_idpfold2_helper_gpu.py'])
        holder = ROOT / 'results/gpu_control/heartbeat_gpu1.json'
        try:
            heartbeat = json.loads(holder.read_text())
            heartbeat['age_seconds'] = time.time() - heartbeat['updated_unix']
            heartbeat['process_exists'] = Path('/proc/' + str(heartbeat['pid'])).exists()
        except (OSError, ValueError):
            heartbeat = {'unavailable': True}
        atomic(ROOT / 'results/01_worker_status.json', json.dumps(dict(updated=now,
            workers=workers, gpu1_placeholder=heartbeat, allowed_work_gpus=status['work_gpus'],
            worker_gpus=status['worker_gpus'],
            active_gpu_leases=[json.loads(p.read_text(encoding='utf-8'))
                for p in (ROOT/'results/gpu_control').glob('lease_*.json') if p.exists()]), indent=2))
        atomic(ROOT / 'results/01_phase_status.json', json.dumps(status, indent=2))
        lines = ['# 阶段 1 外部 Benchmark 靶子表', '', f'更新时间：{now}；状态：{status["status"]}。', '',
            f'阶段 1 可用 GPU：{status["work_gpus"]}；进程分配：{status["worker_gpus"]}。各卡空闲时自动占位。阶段 1 完整验收之前不启动 RouseAtlas 训练。', '',
            f'CPU 物理与探针基线：{cpu_done}/40。逆向设计 OpenMM 完整轨迹：{oracle_n}/48。', '',
            '|模型|赛道|已保存预测|支持范围目标|测试总数|双口径已评分|', '|---|---|---:|---:|---:|---|']
        for e in external:
            lines.append(f'|{e["method"]}|{e["view"]}|{e["predicted"]}|{e["target"]}|{e["total_targets"]}|{e["scores_both_scopes"]}|')
        if oracle_pending_failures:
            causes = dict(Counter(r['error_type'] for r in oracle_pending_failures))
            lines += ['', f'OpenMM 待补跑失败记录：{len(oracle_pending_failures)} 条，最近错误类型计数：{causes}。每条完整补跑成功后才移除失败标记。']
        lines += ['', '|模型|湿实验 PED|湿实验 SAXS|未覆盖 SAXS|', '|---|---:|---:|---:|']
        for method, value in wetlab_coverage.items():
            lines.append(f'|{method}|{value["PED"]}/8|{value["SAXS"]}/75|{len(value["missing"])}|')
        lines += replicate_markdown(noise_reference, floor_results)
        lines += ['', '|方法|赛道|口径|指标|同源簇/靶子宏平均|四档长度等权均值|', '|---|---|---|---|---:|---:|']
        visible = {'rg_w1', 'ree_w1', 'macro_mean_distance_mae', 'oracle_rg_w1', 'oracle_ree_w1',
            'oracle_mean_distance_mae', 'scd_mae', 'shd_mae', 'test_pu_risk',
            'positive_vs_unlabeled_auroc', 'positive_vs_unlabeled_average_precision',
            'mean_reduced_chi2', 'median_reduced_chi2', 'sampled_mean_distance_mae'}
        for r in score_rows:
            if r['metric'] not in visible and not r['metric'].startswith('albatross_target_'):
                continue
            val = '-' if r['group_macro_mean'] is None else f'{r["group_macro_mean"]:.6g}'
            bal = '-' if r['length_band_equal_mean'] is None else f'{r["length_band_equal_mean"]:.6g}'
            lines.append(f'|{r["method"]}|{r["view"]}|{r["scope"]}|{r["metric"]}|{val}|{bal}|')
        lines += ['', '已完成分数见 [CSV](01_benchmark_scores.csv)，包含同源簇宏平均与四档长度等权均值；未完成项不填虚构分数。', '',
            'STARLING 官方上限 380 残基，以 NPZ 的完整链长计算覆盖率，超范围列为不支持。Tier-1 无折叠域标签，按正向全原子赛道 task=1 评分。', '',
            'STARLING/IDPFold2 正向生成均给定完整真实序列；AlphaFlex 的这部分结果属于给定序列的结构域赛道评分。未知序列逆向设计单独通过共同靶子和 OpenMM 裁判比较。', '',
            'PED/SAXS 为独立盲测集，封版未提供相对训练集的 lt30 标签，不能宣称已提供其 lt30 子集；主表和逆向设计同时输出 lt40/lt30。', '',
            'OpenMM 采用同一 CALVADOS2 力场与完整 250 帧预算；长于周期盒的直线初始化改为无重叠全链螺旋，逐帧检查与续跑。Task 3 的该柔性物理裁判不约束结构域刚体。', '',
            'BioEmu 为可选项，当前未推理。完整原始结果位于 phase1/，运行状态见 01_phase_status.json。']
        atomic(ROOT / 'results/01_benchmark_leaderboard.md', '\n'.join(lines) + '\n')
        if score_rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(score_rows[0]))
            writer.writeheader();writer.writerows(score_rows)
            atomic(ROOT / 'results/01_benchmark_scores.csv', buf.getvalue())
        atomic(ROOT / 'results/01_parallel_progress.md', '\n'.join(lines[:13]) + '\n')
        requirements = {
            'stage1_baselines.py': cpu_done < 40,
            'stage1_starling_gpu.py': any(not e['scores_both_scopes'] for e in external if e['method'] == 'STARLING'),
            'stage1_idpfold2_gpu.py': any(not e['scores_both_scopes'] for e in external if e['method'] == 'IDPFold2') or not wet['IDPFold2'] or not floors['IDPFold2'],
            'stage1_oracle_gpu.py': oracle_n < 48,
            'stage1_starling_holdouts.py': not wet['STARLING'] or not floors['STARLING'],
        }
        mpnn_records = [json.loads(line) for line in (OUT/'oracle/ProteinMPNN_designs.jsonl').read_text().splitlines()
                        if line.strip()] if (OUT/'oracle/ProteinMPNN_designs.jsonl').exists() else []
        expected_designs = {(r['task'], r['record_id']) for r in
                            json.loads((ROOT/'results/benchmark_protocol/oracle_targets.json').read_text())}
        requirements['stage1_mpnn_gpu.py'] = {(r['task'], r['record_id']) for r in mpnn_records} != expected_designs
        requirements['stage1_idpfold2_helper_gpu.py'] = helper_eligible and requirements['stage1_idpfold2_gpu.py']
        for script, required in requirements.items():
            if required and not live(script):
                start(script)
        if done:
            print('All mandatory stage-1 scores verified; no stage-2 training launched.', flush=True)
            break
    except Exception as exc:
        print(json.dumps({'event': 'monitor_error', 'error': repr(exc)}), flush=True)
    time.sleep(30)
