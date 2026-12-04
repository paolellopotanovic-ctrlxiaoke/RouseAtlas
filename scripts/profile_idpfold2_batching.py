"""Measure FP32 official 4+4 versus 8 samples with identical initial references."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import gc
import hashlib
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from gpu_lease import gpu_lease

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'external/IDPFold2'))
from src.common.residue_constants import restypes
from src.model.flow_matching.r3flow import R3NFlowMatcher
from src.model.integral import generating_predict
from src.model.protein_transformer import ProteinTransformerAF3


def run():
    candidates = []
    for p in (ROOT/'results/phase1/IDPFold2/task1/predictions').glob('*.json'):
        m = json.loads(p.read_text())
        if m.get('physical_gpu') == 1 and m.get('microbatch') == 4:
            candidates.append((m['length'], p.with_suffix('.npz'), m))
    selected = [min(candidates, key=lambda r: abs(r[0]-64)),
                max((r for r in candidates if r[0] <= 384), key=lambda r: r[0])]
    cfg = OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    assert cfg.sampling.sampling_mode == 'vf' and not cfg.self_conditioning
    model = ProteinTransformerAF3(**cfg.model).eval()
    ckpt = torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                      map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    del ckpt
    gc.collect()
    flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)
    original_reference = flow.sample_reference
    report = {'status': 'profiling', 'checkpoint': 'results/idpfold2_weights.json',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'physical_gpu': 1, 'dtype': 'float32', 'dt': float(cfg.dt), 'targets': []}
    result_path = ROOT/'results/idpfold2_batching_profile.json'
    result_path.write_text(json.dumps(report, indent=2)+'\n')
    for length, path, meta in selected:
        with np.load(path, allow_pickle=False) as saved:
            sequence = str(saved['sequence'])
            previous = saved['ca_A'].copy()
        seed = meta['seed']
        emb_path = ROOT/'data/idpfold2_esm650_cache'/(hashlib.sha256(sequence.encode()).hexdigest()+'.npy')
        embedding = torch.from_numpy(np.load(emb_path, allow_pickle=False).copy())
        references = []
        initial_hashes = []
        runs = []
        with gpu_lease([1]), torch.inference_mode():
            model.cuda()
            emb_gpu = embedding[None].cuda()
            residue_type = torch.tensor([[restypes.index(a) for a in sequence]], device='cuda')
            for offset in (0, 4):
                torch.manual_seed(seed+offset)
                references.append(original_reference(length, shape=(4,), dtype=torch.float32,
                                  device='cuda', mask=torch.ones(4,length,device='cuda',dtype=torch.bool)))
                initial_hashes.append(hashlib.sha256(references[-1].cpu().numpy().tobytes()).hexdigest())

            def predict(count):
                batch = dict(nres=torch.tensor(length, device='cuda'), nsamples=count,
                             dt=torch.tensor(float(cfg.dt), device='cuda'), plm_emb=emb_gpu,
                             residue_type=residue_type)
                return generating_predict(batch=batch, flow_matching=flow, model=model,
                    target_pred=cfg.target_pred, guidance_weight=cfg.guidance_weight,
                    autoguidance_ratio=0.0, schedule_args=cfg.schedule, sampling_args=cfg.sampling,
                    motif_conditioning=False, self_conditioning=cfg.self_conditioning, device='cuda')

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            outputs = []
            for offset in (0, 4):
                torch.manual_seed(seed+offset)
                random.seed(seed+offset)
                np.random.seed(seed+offset)
                outputs.append(predict(4).cpu().numpy()*10.0)
            torch.cuda.synchronize()
            baseline = np.concatenate(outputs)
            runs.append(dict(microbatch=4, elapsed_s=time.monotonic()-started,
                             peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))

            def fixed_reference(self, n, shape=(), dtype=None, device=None, mask=None):
                assert n == length and shape == (8,)
                return torch.cat(references, dim=0).clone()
            flow.sample_reference = types.MethodType(fixed_reference, flow)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            combined = predict(8).cpu().numpy()*10.0
            torch.cuda.synchronize()
            runs.append(dict(microbatch=8, elapsed_s=time.monotonic()-started,
                             peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))
            flow.sample_reference = original_reference
            del emb_gpu, residue_type, references
            model.cpu()
            torch.cuda.empty_cache()
        item = dict(file=path.name, length=length, seed=seed, slots=8, runs=runs,
                    initial_reference_sha256=initial_hashes,
                    baseline_vs_saved_max_abs_A=float(np.max(np.abs(baseline-previous))),
                    combined_vs_baseline_max_abs_A=float(np.max(np.abs(combined-baseline))),
                    combined_vs_baseline_rms_A=float(np.sqrt(np.mean((combined-baseline)**2))),
                    speedup=runs[0]['elapsed_s']/runs[1]['elapsed_s'])
        report['targets'].append(item)
        result_path.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(item), flush=True)
    report['status'] = 'profiled_not_applied'
    report['updated_unix'] = time.time()
    result_path.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run()
