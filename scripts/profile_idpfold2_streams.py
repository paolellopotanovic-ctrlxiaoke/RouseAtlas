"""Test two original 4-sample batches on separate streams without regrouping."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import time
import types

import numpy as np
import torch
from omegaconf import OmegaConf
from gpu_lease import gpu_lease
from profile_idpfold2_batching import (ROOT, restypes, R3NFlowMatcher,
                                      generating_predict, ProteinTransformerAF3)


def run():
    batch_report = json.loads((ROOT/'results/idpfold2_batching_profile.json').read_text())
    cfg = OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    assert cfg.sampling.sampling_mode == 'vf' and not cfg.self_conditioning
    model = ProteinTransformerAF3(**cfg.model).eval()
    ckpt = torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                      map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    del ckpt
    gc.collect()
    result_path = ROOT/'results/idpfold2_streams_profile.json'
    report = {'status': 'profiling_not_applied', 'physical_gpu': 1, 'dtype': 'float32',
              'dt': float(cfg.dt), 'microbatch': 4, 'slots': 8,
              'source_sha256': hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
              'targets': []}
    result_path.write_text(json.dumps(report, indent=2)+'\n')
    for target in batch_report['targets']:
        path = ROOT/'results/phase1/IDPFold2/task1/predictions'/target['file']
        with np.load(path, allow_pickle=False) as saved:
            sequence = str(saved['sequence'])
            previous = saved['ca_A'].copy()
        length, seed = len(sequence), target['seed']
        key = hashlib.sha256(sequence.encode()).hexdigest()
        embedding = torch.from_numpy(np.load(ROOT/'data/idpfold2_esm650_cache'/(key+'.npy'),
                                            allow_pickle=False).copy())
        with gpu_lease([1]), torch.inference_mode():
            model.cuda()
            emb_gpu = embedding[None].cuda()
            residue_type = torch.tensor([[restypes.index(a) for a in sequence]], device='cuda')
            flows = []
            for offset in (0, 4):
                flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)
                torch.manual_seed(seed+offset)
                reference = flow.sample_reference(length, shape=(4,), dtype=torch.float32,
                    device='cuda', mask=torch.ones(4,length,device='cuda',dtype=torch.bool))
                assert hashlib.sha256(reference.cpu().numpy().tobytes()).hexdigest() == target['initial_reference_sha256'][offset//4]
                def fixed(self, n, shape=(), dtype=None, device=None, mask=None, ref=reference):
                    assert n == length and shape == (4,)
                    return ref.clone()
                flow.sample_reference = types.MethodType(fixed, flow)
                flows.append(flow)

            def predict(index, stream):
                with torch.inference_mode(), torch.cuda.stream(stream):
                    batch = dict(nres=torch.tensor(length, device='cuda'), nsamples=4,
                        dt=torch.tensor(float(cfg.dt), device='cuda'), plm_emb=emb_gpu,
                        residue_type=residue_type)
                    pred = generating_predict(batch=batch, flow_matching=flows[index], model=model,
                        target_pred=cfg.target_pred, guidance_weight=cfg.guidance_weight,
                        autoguidance_ratio=0.0, schedule_args=cfg.schedule, sampling_args=cfg.sampling,
                        motif_conditioning=False, self_conditioning=cfg.self_conditioning, device='cuda')
                    return pred.cpu().numpy()*10.0

            default = torch.cuda.current_stream()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            baseline = np.concatenate([predict(i, default) for i in range(2)])
            torch.cuda.synchronize()
            sequential_s = time.monotonic()-started
            sequential_peak = torch.cuda.max_memory_allocated()/2**30
            streams = [torch.cuda.Stream() for _ in range(2)]
            for stream in streams:
                stream.wait_stream(default)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(predict, i, streams[i]) for i in range(2)]
                outputs = [task.result() for task in tasks]
            torch.cuda.synchronize()
            concurrent_s = time.monotonic()-started
            concurrent_peak = torch.cuda.max_memory_allocated()/2**30
            combined = np.concatenate(outputs)
            model.cpu()
            del emb_gpu, residue_type, flows, streams
            torch.cuda.empty_cache()
        item = dict(file=path.name, length=length, seed=seed,
            sequential_s=sequential_s, sequential_peak_GiB=sequential_peak,
            concurrent_s=concurrent_s, concurrent_peak_GiB=concurrent_peak,
            baseline_vs_saved_max_abs_A=float(np.max(np.abs(baseline-previous))),
            concurrent_vs_baseline_max_abs_A=float(np.max(np.abs(combined-baseline))),
            concurrent_vs_baseline_rms_A=float(np.sqrt(np.mean((combined-baseline)**2))),
            speedup=sequential_s/concurrent_s)
        report['targets'].append(item)
        result_path.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(item), flush=True)
    report['status'] = 'profiled_not_applied'
    report['updated_unix'] = time.time()
    result_path.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run()
