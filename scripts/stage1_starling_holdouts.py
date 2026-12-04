"""Independent STARLING replicate/PED/SAXS queue; skip unsupported lengths explicitly."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from gpu_lease import gpu_lease

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'data/ROUSEATLAS_V45'
OUT = ROOT / 'results/phase1/STARLING/holdouts'
OUT.mkdir(parents=True, exist_ok=True)


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    import starling
    from starling import configs
    weights = ROOT / '.cache/models/starling'
    configs.DEFAULT_MODEL_DIR = str(weights)
    jobs = []
    for row in map(json.loads, (RELEASE / 'replicates_100/replicate_manifest.jsonl').read_text().splitlines()):
        jobs.append({'kind': 'replicate', 'key': row['record_id'], 'sequence': row['sequence']})
    wet = RELEASE / 'wetlab_priority'
    for row in map(json.loads, (wet / 'ped_manifest.jsonl').read_text().splitlines()):
        jobs.append({'kind': 'wetlab', 'key': row['ensemble_id'].replace('::', '_'), 'sequence': row['sequence']})
    annotations = {r['accession']: r['sequence'] for r in map(json.loads, (wet / 'saxs_annotations.jsonl').read_text().splitlines()) if r.get('sequence')}
    for row in map(json.loads, (wet / 'saxs_scoring_manifest.jsonl').read_text().splitlines()):
        if row.get('eligible_for_s01_xray_scoring') and row['accession'] in annotations:
            jobs.append({'kind': 'wetlab', 'key': row['accession'], 'sequence': annotations[row['accession']]})
    coverage = []
    for i, job in enumerate(jobs):
        length = len(job['sequence'])
        supported = length <= configs.MAX_SEQUENCE_LENGTH and all(a in configs.VALID_AA for a in job['sequence'])
        coverage.append({**job, 'length': length, 'supported': supported})
        (OUT / 'coverage.json').write_text(json.dumps(coverage, indent=2))
        if not supported:
            continue
        dest = OUT / job['kind'] / (job['key'] + '.npz')
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            continue
        with gpu_lease([0]):
            torch.manual_seed(2026+i)
            np.random.seed(2026+i)
            ens = starling.generate(job['sequence'], conformations=32, device='cuda', steps=30,
                batch_size=8, num_cpus_mds=2, return_structures=True, return_single_ensemble=True,
                show_progress_bar=False, show_per_step_progress_bar=False,
                encoder_path=str(weights / 'STARLING_v2.0.0_ViT_VAE_2025_10_14.ckpt'),
                ddpm_path=str(weights / 'STARLING_v2.0.0_ViT_DDPM_2025_10_14.ckpt'))
            ca = np.asarray(ens.trajectory.traj.xyz, dtype=np.float32)*10
        if ca.shape != (32, length, 3) or not np.isfinite(ca).all():
            raise ValueError('Invalid holdout ensemble')
        temp = dest.with_suffix('.part.npz')
        np.savez_compressed(temp, ca_A=ca, sequence=job['sequence'], seed=2026+i)
        temp.replace(dest)
        print(json.dumps({'event': 'starling_holdout_saved', 'kind': job['kind'], 'key': job['key'], 'length': length}), flush=True)
    subprocess.run([str(ROOT / '.venv/bin/python'), '-m', 'rouseatlas.benchmarks', 'replicate-floor',
                    '--release-root', str(RELEASE), '--pred-dir', str(OUT / 'replicate'),
                    '--out', str(OUT / 'replicate_floor.json')], check=True)
    subprocess.run([str(ROOT / '.venv/bin/python'), '-m', 'rouseatlas.benchmarks', 'wetlab',
                    '--release-root', str(RELEASE), '--pred-dir', str(OUT / 'wetlab'), '--allow-partial',
                    '--out', str(OUT / 'wetlab.json')], check=True)
