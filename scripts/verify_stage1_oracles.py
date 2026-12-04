"""Audit all actual frozen oracle trajectories, scores and retained checkpoints."""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from oracle_targets import frozen_row
from rouseatlas.benchmarks import select_test_rows
from rouseatlas.data import draw, load
from stage1_validation import check_oracle_identity

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/phase1/oracle'
METHODS = {'composition_prior':'composition_prior_designs.jsonl',
           'CA-ProteinMPNN':'ProteinMPNN_designs.jsonl',
           'ESM-IF1':'ESM_IF1_designs.jsonl'}
METRICS = ('oracle_rg_w1','oracle_ree_w1','oracle_mean_distance_mae','scd_mae','shd_mae')


def verify():
    targets = json.loads((ROOT/'results/benchmark_protocol/oracle_targets.json').read_text())
    assert len(targets) == 16
    target_keys = {(r['task'],r['record_id']) for r in targets}
    sources, observations, ca_hashes = {}, {}, {}
    for target in targets:
        manifest = target['manifest']
        if manifest not in sources:
            sources[manifest] = select_test_rows(ROOT/'data/ROUSEATLAS_V45'/manifest)[1]
        row = frozen_row(sources[manifest],target)
        sample = load(row['path'],'cpu',task=target['task'])
        ids,_,_ = draw(sample,min(8,int((sample['role']==0).sum())),8,
                      torch.Generator().manual_seed(target['seed']))
        key = target['task'],target['record_id']
        observations[key] = sample['frame_id'][ids].tolist()
        ca_hashes[key] = hashlib.sha256(sample['ca'][ids[0]].numpy().tobytes()).hexdigest()
    trajectories, scores = [], []
    for method, filename in METHODS.items():
        records = [json.loads(line) for line in (OUT/filename).read_text().splitlines() if line.strip()]
        assert len(records)==16 and {(r['task'],r['record_id']) for r in records}==target_keys
        designs = {(r['task'],r['record_id']):r for r in records}
        for target in targets:
            key = target['task'],target['record_id']
            design = designs[key]
            assert design['observation_frame_ids']==observations[key]
            if 'observed_ca_sha256' in design:
                assert design['observed_ca_sha256']==ca_hashes[key]
            sequence = design.get('sampled_sequence',design.get('designed_sequence'))
            path = OUT/method/f"task{target['task']}"/target['file']
            assert path.exists(), str(path)
            errors = check_oracle_identity(path,target,sequence,observations[key])
            assert not errors, errors
            with np.load(path,allow_pickle=False) as data:
                ca = data['ca_A']
                assert ca.shape==(250,len(sequence),3) and np.isfinite(ca).all()
                max_bond = float(np.max(np.linalg.norm(np.diff(ca,axis=1),axis=-1)))
                assert max_bond<5.0,(path,max_bond)
            assert not path.with_suffix('.failure.json').exists()
            trajectories.append(dict(method=method,task=target['task'],file=target['file'],
                length=len(sequence),seed=target['seed'],frames=250,max_adjacent_ca_A=max_bond,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for task in (2,3):
            for scope in ('lt40','lt30'):
                expected = {r['file'] for r in targets if r['task']==task and (scope=='lt40' or r['lt30'])}
                path = OUT/f'{method}_task{task}_{scope}.json'
                result = json.loads(path.read_text())
                assert result['target_view_protocol']=='frozen_filename_v1'
                assert result['method']==method and result['task']==task and result['scope']==scope
                records = result['records']
                assert len(records)==len(expected) and {r['file'] for r in records}==expected
                assert all(r['lt30_only']==(scope=='lt30') and r['target_view_protocol']=='frozen_filename_v1'
                           and all(math.isfinite(r[k]) for k in METRICS) for r in records)
                assert all(k in result['summary']['metrics'] for k in METRICS)
                scores.append(dict(file=str(path.relative_to(ROOT)),targets=len(records),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert not list(OUT.rglob('*.failure.json'))
    checkpoint = json.loads((ROOT/'results/oracle_view_repair_checkpoint.json').read_text())
    work = ROOT/checkpoint['work']
    with np.load(work.with_suffix('.npz'),allow_pickle=False) as saved:
        for filename,digest in checkpoint['frame_sha256'].items():
            path = work/filename
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            index = int(path.stem.split('_')[1])
            assert np.array_equal(np.load(path,allow_pickle=False),saved['ca_A'][index])
    report = dict(status='verified_all_48_exact_frozen_views_and_both_scope_scores',
        verified_unix=time.time(),target_view_protocol='frozen_filename_v1',
        complete_trajectories=len(trajectories),score_files=len(scores),
        preserved_esm1028_frames_verified=len(checkpoint['frame_sha256']),
        trajectories=trajectories,scores=scores,full_stage1_complete=False)
    (ROOT/'results/oracle_all_complete_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    repair_path = ROOT/'results/oracle_view_repair.json'
    repair = json.loads(repair_path.read_text())
    repair.update(status='all_oracle_exact_view_repairs_complete_remaining_stage1_pending',
        updated_unix=time.time(),final_oracle_receipt='results/oracle_all_complete_verified.json',
        full_stage1_complete=False)
    repair_path.write_text(json.dumps(repair,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trajectories','scores')}),flush=True)


if __name__=='__main__':
    verify()
