"""Resumable STARLING inference on frozen targets, with explicit length coverage."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from gpu_lease import gpu_lease
from rouseatlas.benchmarks import ALPHABET, select_test_rows

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'data/ROUSEATLAS_V45'
OUT = ROOT / 'results/phase1/STARLING'
OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = ROOT / '.cache/models/starling'


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    while not (ROOT / 'results/starling_weights.json').exists():
        time.sleep(5)
    import starling
    from starling import configs
    # Do not permit package defaults to write weights under the account home.
    configs.DEFAULT_MODEL_DIR = str(WEIGHTS)
    encoder = str(WEIGHTS / 'STARLING_v2.0.0_ViT_VAE_2025_10_14.ckpt')
    ddpm = str(WEIGHTS / 'STARLING_v2.0.0_ViT_DDPM_2025_10_14.ckpt')
    jobs = json.loads((ROOT / 'results/benchmark_protocol/jobs.json').read_text())
    jobs = [j for j in jobs if j['kind'] == 'external_ensemble' and j['method'] == 'STARLING']
    views = {}
    for job in jobs:
        views[job['view']] = job
    for view, job in views.items():
        pred_dir = OUT / view / 'predictions'
        pred_dir.mkdir(parents=True, exist_ok=True)
        _, selected, _ = select_test_rows(RELEASE / job['manifest'])
        supported, unsupported = [], []
        for i, row in enumerate(selected):
            with np.load(row['path'], allow_pickle=False) as data:
                seq = ''.join(ALPHABET[int(t)] for t in data['seq_target'])
            if len(seq) > configs.MAX_SEQUENCE_LENGTH:
                unsupported.append({'record_id': row.get('record_id'), 'file': row['path'].name, 'length': len(seq)})
                continue
            supported.append(row)
            dest = pred_dir / (row['path'].stem + '.npz')
            if dest.exists():
                continue
            seed = 2026 + i
            began = time.time()
            print(json.dumps({'event': 'starling_start', 'view': view, 'index': i, 'file': row['path'].name, 'length': len(seq)}), flush=True)
            with gpu_lease([0]):
                torch.manual_seed(seed)
                np.random.seed(seed)
                ens = starling.generate(seq, conformations=8, device='cuda', steps=30, batch_size=8,
                    return_structures=True, return_single_ensemble=True, num_cpus_mds=2,
                    show_progress_bar=False, show_per_step_progress_bar=False,
                    encoder_path=encoder, ddpm_path=ddpm)
                # STARLING returns SSProtein; its mdtraj trajectory uses nanometers.
                ca = np.asarray(ens.trajectory.traj.xyz, dtype=np.float32) * 10.0
            if ca.shape != (8, len(seq), 3) or not np.isfinite(ca).all():
                raise ValueError('Invalid STARLING coordinate array')
            temp = dest.with_suffix('.part.npz')
            np.savez_compressed(temp, ca_A=ca, sequence=seq, seed=seed)
            temp.replace(dest)
            print(json.dumps({'event': 'starling_saved', 'view': view, 'completed': len(list(pred_dir.glob('*.npz'))), 'elapsed_s': time.time() - began}), flush=True)
        coverage = {'total': len(selected), 'supported': len(supported), 'unsupported': unsupported,
                    'length_limit': configs.MAX_SEQUENCE_LENGTH, 'method': 'STARLING', 'cropping': False}
        (OUT / view / 'coverage.json').write_text(json.dumps(coverage, indent=2))
        # Score both scopes using the unchanged source manifest when supported.
        # Otherwise explicitly freeze a supported-only manifest with absolute paths.
        import csv
        all_rows = list(csv.DictReader((RELEASE / job['manifest']).open()))
        by_name = {r['path'].name: r['path'] for r in supported}
        subset = [r for r in all_rows if Path(r['path']).name in by_name and r['split'] == 'test']
        for r in subset:
            r['path'] = str(by_name[Path(r['path']).name])
        m = OUT / view / 'supported_manifest.csv'
        with m.open('w') as f:
            writer = csv.DictWriter(f, fieldnames=subset[0].keys())
            writer.writeheader()
            writer.writerows(subset)
        for strict in (False, True):
            scope = 'lt30' if strict else 'lt40'
            cmd = [str(ROOT / '.venv/bin/python'), '-m', 'rouseatlas.benchmarks', 'external-ensemble', '--manifest', str(m),
                   '--pred-dir', str(pred_dir), '--method-name', 'STARLING', '--task', str(job['task']), '--out', str(OUT / view / f'{scope}.jsonl')]
            if strict:
                cmd.append('--lt30-only')
            subprocess.run(cmd, check=True)
