"""Check both loaded workers, immutable predictions, resumed parts and new outputs."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from gpu_lease import identity
from rouseatlas.benchmarks import select_test_rows
from rouseatlas.model import ALPHABET

ROOT=Path(__file__).resolve().parents[1]


def main():
    transition=json.loads((ROOT/'results/idpfold2_mid_stream_transition.json').read_text())
    snapshot=json.loads((ROOT/'results/idpfold2_mid_stream_transition_before.json').read_text())
    sampler_hash=hashlib.sha256((ROOT/'scripts/idpfold2_streams.py').read_bytes()).hexdigest()
    worker_hash=hashlib.sha256((ROOT/'scripts/stage1_idpfold2_gpu.py').read_bytes()).hexdigest()
    for name,digest in snapshot['published_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    jobs=json.loads((ROOT/'results/benchmark_protocol/jobs.json').read_text())
    source_rows={}
    for job in jobs:
        if job['kind']=='external_ensemble' and job['method']=='IDPFold2':
            _,rows,_=select_test_rows(ROOT/'data/ROUSEATLAS_V45'/job['manifest'])
            source_rows[job['view']]={r['path'].name:(i,r) for i,r in enumerate(rows)}
    verified=[]
    deadline=time.monotonic()+900
    for worker in transition['new_workers']:
        pid=worker['pid']
        runtime_path=ROOT/'results/idpfold2_workers'/f'{pid}.json'
        while not runtime_path.exists():
            assert identity(pid)==worker['birth'],'Worker exited before publishing runtime'
            if time.monotonic()>deadline:raise TimeoutError('Still awaiting worker runtime')
            time.sleep(1)
        runtime=json.loads(runtime_path.read_text())
        assert identity(pid)==worker['birth']==runtime['birth']
        assert runtime['worker_source_sha256']==worker_hash
        assert runtime['stream_sampler_source_sha256']==sampler_hash
        assert runtime['stream_concurrency_max_length']==640
        assert runtime['loaded_short_streams'] and runtime['loaded_queue_locking']
        candidate=None
        while candidate is None:
            for meta_path in (ROOT/'results/phase1/IDPFold2').glob('*/predictions/*.json'):
                meta=json.loads(meta_path.read_text())
                if meta.get('worker_pid')==pid and meta_path.with_suffix('.npz').exists():
                    candidate=meta_path,meta
                    break
            if candidate is None:
                assert identity(pid)==worker['birth'],'Worker exited before new prediction'
                if time.monotonic()>deadline:raise TimeoutError('Still awaiting first committed prediction')
                time.sleep(3)
        meta_path,meta=candidate
        path=meta_path.with_suffix('.npz')
        view=path.parents[1].name
        index,row=source_rows[view][path.name]
        with np.load(row['path'],allow_pickle=False) as source:
            sequence=''.join(ALPHABET[int(a)] for a in source['seq_target'])
        with np.load(path,allow_pickle=False) as saved:
            assert str(saved['sequence'])==sequence and int(saved['seed'])==2026+index
            assert saved['ca_A'].shape==(8,len(sequence),3) and np.isfinite(saved['ca_A']).all()
        micro=4 if len(sequence)<=384 else 1
        mode=f'two_cuda_streams_batch{micro}' if len(sequence)<=640 else 'sequential_original'
        assert meta['sampler_execution']==mode and meta['microbatch']==micro
        assert meta['dt']==.005 and meta['physical_gpu']==worker['gpu'] and meta['full_chain']
        assert meta['pair_row_chunk_size']==(64 if len(sequence)>640 else None)
        verified.append(dict(**worker,prediction=str(path.relative_to(ROOT)),length=len(sequence),
            frames=8,seed=2026+index,sampler_execution=mode,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),runtime=runtime))
    parts_verified=[]
    for part in snapshot['saved_parts']:
        path=ROOT/part['file'];prediction=ROOT/part['prediction']
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest()==part['file_sha256']
            mode='saved_part_unchanged'
        else:
            while not prediction.exists():
                if time.monotonic()>deadline:raise TimeoutError('Still awaiting resumed part publication')
                time.sleep(3)
            with np.load(prediction,allow_pickle=False) as saved:
                offset=part['offset'];arr=saved['ca_A'][offset:offset+part['shape'][0]]
                assert list(arr.shape)==part['shape']
                assert hashlib.sha256(arr.tobytes()).hexdigest()==part['array_sha256']
            mode='identical_in_completed_prediction'
        parts_verified.append(dict(file=part['file'],verification=mode))
    for name,digest in snapshot['published_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    report=dict(status='verified',verified_unix=time.time(),workers=verified,
        preserved_predictions=snapshot['prediction_count'],
        preserved_published_artifact_hashes=len(snapshot['published_sha256']),
        saved_parts=parts_verified,stream_concurrency_max_length=640,full_stage1_complete=False)
    (ROOT/'results/idpfold2_mid_stream_transition_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
