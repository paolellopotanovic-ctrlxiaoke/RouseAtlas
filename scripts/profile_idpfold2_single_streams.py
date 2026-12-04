"""Profile unchanged single-sample trajectories on two streams, outside production."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import random
import time
import types

import numpy as np
import torch
from omegaconf import OmegaConf
from gpu_lease import gpu_lease
from profile_idpfold2_batching import (ROOT, restypes, R3NFlowMatcher,
    generating_predict, ProteinTransformerAF3)


def run():
    candidates=[]
    pred_dir=ROOT/'results/phase1/IDPFold2/task1/predictions'
    for path in pred_dir.glob('*.json'):
        meta=json.loads(path.read_text())
        if meta.get('microbatch')==1 and 384<meta.get('length',0)<=640:
            candidates.append((path,meta))
    selected=[min(candidates,key=lambda r:abs(r[1]['length']-458)),
              max(candidates,key=lambda r:r[1]['length'])]
    cfg=OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    assert cfg.sampling.sampling_mode=='vf' and not cfg.self_conditioning
    model=ProteinTransformerAF3(**cfg.model).eval()
    ckpt=torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                    map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    del ckpt
    gc.collect()
    path=ROOT/'results/idpfold2_single_streams_profile.json'
    report=dict(status='profiling_not_applied',dtype='float32',dt=float(cfg.dt),
        microbatch=1,slots=8,physical_gpu=1,targets=[])
    path.write_text(json.dumps(report,indent=2)+'\n')
    for meta_path,meta in selected:
        with np.load(meta_path.with_suffix('.npz'),allow_pickle=False) as saved:
            sequence,previous=str(saved['sequence']),saved['ca_A'].copy()
        n,seed=len(sequence),meta['seed']
        key=hashlib.sha256(sequence.encode()).hexdigest()
        embedding=torch.from_numpy(np.load(ROOT/'data/idpfold2_esm650_cache'/(key+'.npy')).copy())
        with gpu_lease([1]),torch.inference_mode():
            model.cuda()
            emb_gpu=embedding[None].cuda()
            residue_type=torch.tensor([[restypes.index(a) for a in sequence]],device='cuda')
            original=R3NFlowMatcher(zero_com=True,scale_ref=1.0)
            def predict(flow,stream):
                with torch.inference_mode(),torch.cuda.stream(stream):
                    batch=dict(nres=torch.tensor(n,device='cuda'),nsamples=1,
                        dt=torch.tensor(float(cfg.dt),device='cuda'),plm_emb=emb_gpu,
                        residue_type=residue_type)
                    pred=generating_predict(batch=batch,flow_matching=flow,model=model,
                        target_pred=cfg.target_pred,guidance_weight=cfg.guidance_weight,
                        autoguidance_ratio=0.0,schedule_args=cfg.schedule,
                        sampling_args=cfg.sampling,motif_conditioning=False,
                        self_conditioning=cfg.self_conditioning,device='cuda')
                    return pred.float().cpu().numpy()*10.0
            default=torch.cuda.current_stream()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            baseline=[]
            for offset in range(8):
                torch.manual_seed(seed+offset)
                random.seed(seed+offset)
                np.random.seed(seed+offset)
                baseline.append(predict(original,default))
            baseline=np.concatenate(baseline)
            sequential_s=time.monotonic()-started
            sequential_peak=torch.cuda.max_memory_allocated()/2**30
            flows=[]
            for offset in range(8):
                flow=R3NFlowMatcher(zero_com=True,scale_ref=1.0)
                torch.manual_seed(seed+offset)
                reference=flow.sample_reference(n,shape=(1,),device='cuda',dtype=torch.float32,
                    mask=torch.ones(1,n,device='cuda',dtype=torch.bool))
                def fixed(self,nres,shape=(),dtype=None,device=None,mask=None,ref=reference):
                    assert int(nres)==n and shape==(1,)
                    return ref.clone()
                flow.sample_reference=types.MethodType(fixed,flow)
                flows.append(flow)
            streams=[torch.cuda.Stream(),torch.cuda.Stream()]
            for stream in streams:stream.wait_stream(default)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            outputs=[]
            with ThreadPoolExecutor(max_workers=2) as pool:
                for start in range(0,8,2):
                    futures=[pool.submit(predict,flows[start+i],streams[i]) for i in range(2)]
                    outputs.extend(f.result() for f in futures)
            torch.cuda.synchronize()
            concurrent_s=time.monotonic()-started
            concurrent_peak=torch.cuda.max_memory_allocated()/2**30
            actual=np.concatenate(outputs)
            model.cpu()
            del emb_gpu,residue_type,flows,streams
            torch.cuda.empty_cache()
        item=dict(file=meta_path.with_suffix('.npz').name,length=n,seed=seed,
            sequential_s=sequential_s,sequential_peak_GiB=sequential_peak,
            concurrent_s=concurrent_s,concurrent_peak_GiB=concurrent_peak,
            baseline_vs_saved_max_abs_A=float(np.max(np.abs(baseline-previous))),
            concurrent_vs_baseline_max_abs_A=float(np.max(np.abs(actual-baseline))),
            original_sha256=hashlib.sha256(baseline.tobytes()).hexdigest(),
            concurrent_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
            speedup=sequential_s/concurrent_s)
        report['targets'].append(item)
        path.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(item),flush=True)
    report.update(status='profiled_not_applied',updated_unix=time.time())
    path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    run()
