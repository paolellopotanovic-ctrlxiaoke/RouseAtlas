"""Verify production single-sample streams resume the exact original eight slots."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='1'

import gc
import hashlib
import json
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from profile_idpfold2_batching import ROOT, ProteinTransformerAF3
from gpu_lease import gpu_lease
from idpfold2_streams import streamed_parts


def main():
    profile=json.loads((ROOT/'results/idpfold2_single_streams_profile.json').read_text())
    assert profile['status']=='profiled_not_applied'
    assert all(t['baseline_vs_saved_max_abs_A']==t['concurrent_vs_baseline_max_abs_A']==0
               for t in profile['targets'])
    target=profile['targets'][0]
    source=ROOT/'results/phase1/IDPFold2/task1/predictions'/target['file']
    with np.load(source,allow_pickle=False) as saved:
        sequence,original=str(saved['sequence']),saved['ca_A'].copy()
    assert hashlib.sha256(original.tobytes()).hexdigest()==target['original_sha256']
    key=hashlib.sha256(sequence.encode()).hexdigest()
    emb=torch.from_numpy(np.load(ROOT/'data/idpfold2_esm650_cache'/(key+'.npy')).copy())
    cfg=OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    model=ProteinTransformerAF3(**cfg.model).eval()
    ckpt=torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                    map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    del ckpt
    gc.collect()
    folder=ROOT/'results/idpfold2_single_stream_resume_validation'
    folder.mkdir(exist_ok=True)
    dest=folder/'validation.npz'
    for p in folder.glob('validation.frames_*.npy'):p.unlink()
    preserved={}
    for offset in (0,3,7):
        part=dest.with_name(dest.stem+f'.frames_{offset}.npy')
        np.save(part,original[offset:offset+1],allow_pickle=False)
        preserved[part.name]=hashlib.sha256(part.read_bytes()).hexdigest()
    started=time.monotonic()
    with gpu_lease([1]):
        frames,resumed=streamed_parts(model,cfg,sequence,emb,dest,8,target['seed'])
    assert resumed==[0,3,7],resumed
    actual=np.concatenate(frames)
    assert np.array_equal(actual,original),float(np.max(np.abs(actual-original)))
    for name,digest in preserved.items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    cached,offsets=streamed_parts(model,cfg,sequence,emb,dest,8,target['seed'])
    assert offsets==list(range(8)) and np.array_equal(np.concatenate(cached),original)
    report=dict(status='verified',length=len(sequence),seed=target['seed'],slots=8,microbatch=1,
        original_vs_streamed_max_abs_A=0.0,resumed_offsets=resumed,cached_offsets=offsets,
        saved_parts_unchanged=preserved,elapsed_s=time.monotonic()-started,
        implementation_sha256=hashlib.sha256((ROOT/'scripts/idpfold2_streams.py').read_bytes()).hexdigest(),
        verified_unix=time.time())
    (ROOT/'results/idpfold2_single_stream_resume_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
