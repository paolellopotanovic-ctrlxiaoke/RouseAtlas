"""Verify retained artifacts and reproduce the first streamed production target."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import gc
import hashlib
import json
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from profile_idpfold2_batching import (ROOT, restypes, R3NFlowMatcher,
    generating_predict, ProteinTransformerAF3)
from gpu_lease import gpu_lease, identity


def main():
    transition = json.loads((ROOT/'results/idpfold2_stream_transition.json').read_text())
    snapshot = json.loads((ROOT/'results/idpfold2_stream_transition_before.json').read_text())
    pid = transition['new_pid']
    assert identity(pid) == transition['new_birth']
    runtime = json.loads((ROOT/'results/idpfold2_workers'/f'{pid}.json').read_text())
    assert all(runtime[key] for key in ('loaded_queue_locking','loaded_short_streams',
                                       'loaded_pair_chunking','loaded_gpu_policy_utf8'))
    for name, digest in snapshot['files_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    path = ROOT/'results/phase1/IDPFold2/task1/predictions/rec_9cfbecf17a11e718d55bb068_d1.npz'
    deadline = time.monotonic()+180
    while not path.exists():
        assert identity(pid) == transition['new_birth'], 'Replacement worker exited'
        if time.monotonic() > deadline:
            raise TimeoutError('First production target not yet committed')
        time.sleep(1)
    meta = json.loads(path.with_suffix('.json').read_text())
    assert meta['worker_pid'] == pid and meta['sampler_execution'] == 'two_cuda_streams_batch4'
    with np.load(path, allow_pickle=False) as data:
        seq, actual, seed = str(data['sequence']), data['ca_A'].copy(), int(data['seed'])
    assert actual.shape == (8,len(seq),3) and np.isfinite(actual).all()
    key = hashlib.sha256(seq.encode()).hexdigest()
    emb = torch.from_numpy(np.load(ROOT/'data/idpfold2_esm650_cache'/(key+'.npy')).copy())
    cfg = OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    model = ProteinTransformerAF3(**cfg.model).eval()
    checkpoint = torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                            map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    gc.collect()
    baseline = []
    with gpu_lease([1]), torch.inference_mode():
        model.cuda()
        flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)
        for offset in (0,4):
            torch.manual_seed(seed+offset)
            random.seed(seed+offset)
            np.random.seed(seed+offset)
            batch = dict(nres=torch.tensor(len(seq),device='cuda'),nsamples=4,
                dt=torch.tensor(float(cfg.dt),device='cuda'),plm_emb=emb[None].cuda(),
                residue_type=torch.tensor([[restypes.index(a) for a in seq]],device='cuda'))
            pred = generating_predict(batch=batch,flow_matching=flow,model=model,
                target_pred=cfg.target_pred,guidance_weight=cfg.guidance_weight,
                autoguidance_ratio=0.0,schedule_args=cfg.schedule,sampling_args=cfg.sampling,
                motif_conditioning=False,self_conditioning=cfg.self_conditioning,device='cuda')
            baseline.append(pred.float().cpu().numpy()*10.0)
        model.cpu()
        del pred,batch
        torch.cuda.empty_cache()
    expected = np.concatenate(baseline)
    error = float(np.max(np.abs(actual-expected)))
    assert np.array_equal(actual,expected), error
    for name, digest in snapshot['files_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    report = dict(status='verified',**{k:v for k,v in transition.items() if k!='status'},
        preserved_artifact_sha256_verified=len(snapshot['files_sha256']),
        production_target=str(path.relative_to(ROOT)),length=len(seq),seed=seed,frames=8,
        original_sequential_vs_streamed_max_abs_A=error,
        production_npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        runtime=runtime,verified_unix=time.time(),full_stage1_complete=False)
    (ROOT/'results/idpfold2_stream_transition_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
