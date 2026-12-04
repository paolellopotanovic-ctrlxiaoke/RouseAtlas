"""Use saved real CUDA trajectories with the same oracle metrics; no resimulation."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rouseatlas.benchmarks import encode_sequence, select_test_rows, summarize_records
from rouseatlas.data import block_weights, draw, load
from rouseatlas.engine import targets, wasserstein
from rouseatlas.geometry import center, rg
from rouseatlas.model import RESIDUE_PARAMETERS, polymer_descriptors
from oracle_targets import frozen_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/phase1/oracle'


if __name__ == '__main__':
    rows_by_manifest = {}
    grouped = defaultdict(list)
    props = torch.tensor(RESIDUE_PARAMETERS, dtype=torch.float32)
    for p in OUT.glob('*/task*/*.npz'):
        if not p.with_suffix('.json').exists():
            continue  # A worker publishes metadata immediately after the archive.
        meta = json.loads(p.with_suffix('.json').read_text())
        name = meta['manifest']
        if name not in rows_by_manifest:
            _, rows, _ = select_test_rows(ROOT / 'data/ROUSEATLAS_V45' / name)
            rows_by_manifest[name] = rows
        source = frozen_row(rows_by_manifest[name], meta)
        s = load(source['path'], 'cpu', task=meta['task'])
        _, _, held = draw(s, 0, 8, torch.Generator().manual_seed(meta['seed']))
        with np.load(p) as data:
            pred = center(torch.tensor(data['ca_A'], dtype=torch.float32))
            seq = encode_sequence(str(data['sequence']))
        true = s['ca'][held]
        w, _ = block_weights(s, held)
        mean_t, _, _ = targets(s, held)
        pair = torch.triu(torch.ones_like(mean_t, dtype=torch.bool), 1)
        emp = sum(torch.cdist(x, x) for x in pred) / len(pred)
        ree = lambda x: torch.linalg.vector_norm(x[:, 0]-x[:, -1], dim=-1)
        pat = polymer_descriptors(F.one_hot(seq, 20).float(), props)
        ref = polymer_descriptors(F.one_hot(s['seq_target'], 20).float(), props)
        rec = {'file': meta['file'], 'group': meta['group'], 'length': len(seq), 'task': meta['task'],
               'initialization': meta.get('initialization', 'reference_extended'),
               'precision': meta.get('precision', 'platform_default'),
               'lt30_to_train': bool(meta['lt30']), 'oracle_simulator': 'openmm',
               'target_view_protocol': 'frozen_filename_v1',
               'oracle_rg_w1': wasserstein(rg(pred), rg(true), w),
               'oracle_ree_w1': wasserstein(ree(pred), ree(true), w),
               'oracle_mean_distance_mae': float((emp-mean_t)[pair].abs().mean()),
               'scd_mae': float((pat[0]-ref[0]).abs()), 'shd_mae': float((pat[1]-ref[1]).abs())}
        grouped[(meta['method'], meta['task'])].append(rec)
    for (method, task), records in grouped.items():
        for strict in (False, True):
            selected = [{**r, 'lt30_only': strict} for r in records
                        if not strict or r['lt30_to_train']]
            if not selected:
                continue
            scope = 'lt30' if strict else 'lt40'
            result = {'method': method, 'task': task, 'scope': scope, 'target_protocol': 'benchmark_protocol/oracle_targets.json',
                      'target_view_protocol': 'frozen_filename_v1',
                      'task3_note': 'flexible CALVADOS whole-chain oracle; domain rigidity is not constrained' if task == 3 else None,
                      'summary': summarize_records(selected, 2026), 'records': selected}
            dest = OUT / f'{method}_task{task}_{scope}.json'
            temp = dest.with_suffix('.tmp');temp.write_text(json.dumps(result, indent=2));temp.replace(dest)
            print(json.dumps({'scored': str(dest), 'targets': len(selected)}), flush=True)
