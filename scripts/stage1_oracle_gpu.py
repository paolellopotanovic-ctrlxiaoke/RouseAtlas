"""Shared frozen, length/family-stratified inverse targets and resumable CUDA oracle."""
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from gpu_lease import gpu_lease, identity
from oracle_simulation import simulate_resumable
from rouseatlas.benchmarks import ALPHABET, _load_openmm_simulator, select_test_rows
from rouseatlas.data import draw, load
from oracle_targets import frozen_row

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'data/ROUSEATLAS_V45'
OUT = ROOT / 'results/phase1/oracle'
OUT.mkdir(parents=True, exist_ok=True)
PROTOCOL = ROOT / 'results/benchmark_protocol/oracle_targets.json'
VIEWS = [(2, 's01_task1_task2/manifest_40pct.csv'), (3, 'task3_alphaflex/manifest_40pct_static.csv')]


def freeze():
    if PROTOCOL.exists():
        return json.loads(PROTOCOL.read_text())
    rows_out = []
    for task, name in VIEWS:
        manifest = RELEASE / name
        rows = list(csv.DictReader(manifest.open()))
        tests = [r for r in rows if r['split'] == 'test']
        selected = set()
        # 8 per task, two representatives per length bin; prefer strict lt30.
        # Select deterministically before examining any model prediction/score.
        for lower, upper in [(0, 50), (50, 100), (100, 250), (250, 100000)]:
            candidates = [r for r in tests if lower <= int(r['length']) < upper]
            candidates.sort(key=lambda r: (str(r.get('lt30_to_train', '')).lower() not in ('true', '1'), hashlib.sha256(('2026:' + r['record_id']).encode()).hexdigest()))
            used_groups = set()
            for r in candidates:
                if r['group'] in used_groups:
                    continue
                used_groups.add(r['group'])
                selected.add(r['record_id'])
                rows_out.append({'task': task, 'manifest': name, 'record_id': r['record_id'], 'group': r['group'], 'file': Path(r['path']).name, 'length': int(r['length']), 'lt30': str(r.get('lt30_to_train', '')).lower() in ('true', '1'), 'seed': 2026 + tests.index(r), 'observation_protocol': 'draw kobs=8, first observation; no role1/2 geometry supplied to inverse models'})
                if len(used_groups) == 2:
                    break
    PROTOCOL.write_text(json.dumps(rows_out, indent=2))
    return rows_out


def composition_designs(targets):
    cached = OUT / 'composition_prior_designs.jsonl'
    if cached.exists():
        records = [json.loads(line) for line in cached.read_text().splitlines() if line.strip()]
        if {(r['task'], r['record_id']) for r in records} == {(r['task'], r['record_id']) for r in targets}:
            return records
    result = []
    for task, name in VIEWS:
        all_rows, tests, _ = select_test_rows(RELEASE / name)
        counts = np.ones(20)
        for r in all_rows:
            if r['split'] == 'train':
                with np.load(r['path'], allow_pickle=False) as d:
                    counts += np.bincount(d['seq_target'], minlength=20)
        prior = torch.tensor(counts / counts.sum(), dtype=torch.float32)
        for target in targets:
            if target['task'] != task:
                continue
            row = frozen_row(tests, target)
            s = load(row['path'], 'cpu', task=task)
            rng = torch.Generator().manual_seed(target['seed'])
            ids, _, _ = draw(s, min(8, int((s['role'] == 0).sum())), 8, rng)
            unknown = ~s['seq_known_mask']
            seq = s['seq_target'].clone()
            seq[unknown] = torch.multinomial(prior, int(unknown.sum()), replacement=True, generator=rng)
            seq_str = ''.join(ALPHABET[int(t)] for t in seq)
            result.append({**target, 'sampled_sequence': seq_str, 'method': 'composition_prior', 'observation_frame_ids': s['frame_id'][ids].tolist()})
    (OUT / 'composition_prior_designs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in result))
    return result


if __name__ == '__main__':
    assert json.loads((ROOT / 'results/00_phase_status.json').read_text())['status'] == 'complete'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    targets = freeze()
    designs = composition_designs(targets)
    mpnn = OUT / 'ProteinMPNN_designs.jsonl'
    if mpnn.exists():
        for rec in map(json.loads, mpnn.read_text().splitlines()):
            designs.append({**rec, 'sampled_sequence': rec['designed_sequence'], 'method': 'CA-ProteinMPNN'})
    if1 = OUT / 'ESM_IF1_designs.jsonl'
    if if1.exists():
        for rec in map(json.loads, if1.read_text().splitlines()):
            designs.append({**rec, 'sampled_sequence': rec['designed_sequence'], 'method': 'ESM-IF1'})
    # Validate view-specific observations before accepting either cached designs
    # or cached trajectories. A record_id alone does not identify a d0/d1 view.
    source_rows = {}
    expected_observations = {}
    for target in targets:
        name = target['manifest']
        if name not in source_rows:
            source_rows[name] = select_test_rows(RELEASE/name)[1]
        source = frozen_row(source_rows[name], target)
        sample = load(source['path'], 'cpu', task=target['task'])
        ids, _, _ = draw(sample, min(8, int((sample['role'] == 0).sum())), 8,
                         torch.Generator().manual_seed(target['seed']))
        expected_observations[(target['task'], target['record_id'])] = sample['frame_id'][ids].tolist()
    for rec in designs:
        if rec.get('observation_frame_ids') != expected_observations[(rec['task'], rec['record_id'])]:
            raise ValueError('Design observation does not match frozen file: ' + rec['file'])
    runtime = {'pid': os.getpid(), 'birth': identity(os.getpid()), 'started_unix': time.time(),
               'worker_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'target_view_protocol': 'frozen_filename_v1', 'design_observations_verified': len(designs)}
    runtime_path = ROOT/'results/oracle_workers'/f'{os.getpid()}.json'
    runtime_path.parent.mkdir(exist_ok=True)
    runtime_path.write_text(json.dumps(runtime, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'event': 'oracle_worker_runtime', **runtime}), flush=True)
    simulate = _load_openmm_simulator(RELEASE)
    # CUDA requires a common cutoff within a force group. Keep both original
    # cutoffs and energies unchanged, placing each force in its own group.
    original_system_for = simulate.__globals__['system_for']
    def cuda_system_for(*args, **kwargs):
        system = original_system_for(*args, **kwargs)
        for i, force in enumerate(system.getForces()):
            force.setForceGroup(i)
        return system
    simulate.__globals__['system_for'] = cuda_system_for
    for rec in designs:
        dest = OUT / rec['method'] / f"task{rec['task']}" / (Path(rec['file']).stem + '.npz')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        began = time.time()
        print(json.dumps({'event': 'starting_cuda_oracle', 'target': rec}), flush=True)
        try:
            coords, stride, initialization = simulate_resumable(simulate, rec['sampled_sequence'],
                True, True, rec['seed'], 250, dest.parent / (dest.stem + '.resume'))
        except Exception as exc:
            failure = dest.with_suffix('.failure.json')
            previous = json.loads(failure.read_text()) if failure.exists() else {}
            failure.write_text(json.dumps({**rec, 'status': 'failed_pending_repair',
                'attempts': previous.get('attempts', 0) + 1, 'error': repr(exc), 'updated': time.time()}, indent=2))
            print(json.dumps({'event': 'oracle_failed_pending_repair', 'path': str(dest), 'error': repr(exc)}), flush=True)
            continue
        tmp = dest.with_suffix('.part.npz')
        np.savez_compressed(tmp, ca_A=coords, sequence=rec['sampled_sequence'], seed=rec['seed'])
        tmp.replace(dest)
        dest.with_suffix('.json').write_text(json.dumps({**rec, 'frames': 250, 'stride': stride,
            'coordinate_unit': 'angstrom', 'platform': 'CUDA', 'physical_gpu': 0,
            'target_view_protocol': 'frozen_filename_v1', 'worker_pid': os.getpid(),
            'worker_source_sha256': runtime['worker_source_sha256'],
            'initialization': initialization, 'precision': 'mixed',
            'elapsed_s': time.time() - began}, indent=2))
        dest.with_suffix('.failure.json').unlink(missing_ok=True)
        print(json.dumps({'event': 'oracle_saved', 'path': str(dest), 'elapsed_s': time.time() - began}), flush=True)
