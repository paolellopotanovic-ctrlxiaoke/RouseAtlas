"""Run original VF microbatches concurrently with their exact references."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import types

import numpy as np
import torch
from src.common.residue_constants import restypes
from src.model.flow_matching.r3flow import R3NFlowMatcher
from src.model.integral import generating_predict


def streamed_parts(model, cfg, sequence, embedding, dest, slots, seed):
    if cfg.sampling.sampling_mode != 'vf' or cfg.self_conditioning:
        raise ValueError('Concurrent execution requires the validated deterministic VF sampler')
    n = len(sequence)
    micro = 4 if n <= 384 else 1
    if n > 640:
        raise ValueError('Concurrent execution is restricted to at most 640 residues')
    arrays, resumed, missing = {}, [], []
    for offset in range(0, slots, micro):
        count = min(micro, slots-offset)
        path = dest.with_name(dest.stem+f'.frames_{offset}.npy')
        if path.exists():
            arr = np.load(path, allow_pickle=False)
            if arr.shape != (count, n, 3) or not np.isfinite(arr).all():
                raise ValueError('Invalid saved full-chain part: ' + str(path))
            arrays[offset] = arr
            resumed.append(offset)
        else:
            missing.append((offset, count, path))
    if not missing:
        return [arrays[i] for i in range(0, slots, micro)], resumed
    if model.training:
        raise ValueError('Concurrent execution is for eval mode only')
    # Caller owns the physical GPU lease until all work finishes and weights
    # return to CPU. Each original microbatch retains its own Gaussian draw.
    with torch.inference_mode():
        model.cuda()
        try:
            emb_gpu = embedding[None].cuda()
            residue_type = torch.tensor([[restypes.index(a) for a in sequence]], device='cuda')
            jobs = []
            default_stream = torch.cuda.current_stream()
            streams = [torch.cuda.Stream() for _ in range(2)]
            for offset, count, path in missing:
                flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)
                torch.manual_seed(seed+offset)
                ref = flow.sample_reference(n, shape=(count,), device='cuda', dtype=torch.float32,
                    mask=torch.ones(count, n, device='cuda', dtype=torch.bool))

                def fixed(self, nres, shape=(), dtype=None, device=None, mask=None, reference=ref):
                    if shape != reference.shape[:-2] or int(nres) != reference.shape[-2]:
                        raise ValueError('Reference shape changed')
                    return reference.clone()
                flow.sample_reference = types.MethodType(fixed, flow)
                jobs.append((offset, count, path, flow))
            for stream in streams:
                stream.wait_stream(default_stream)

            def predict(job, stream):
                offset, count, path, flow = job
                with torch.inference_mode(), torch.cuda.stream(stream):
                    batch = dict(nres=torch.tensor(n, device='cuda'), nsamples=count,
                        dt=torch.tensor(float(cfg.dt), device='cuda'), plm_emb=emb_gpu,
                        residue_type=residue_type)
                    pred = generating_predict(batch=batch, flow_matching=flow, model=model,
                        target_pred=cfg.target_pred, guidance_weight=cfg.guidance_weight,
                        autoguidance_ratio=0.0, schedule_args=cfg.schedule, sampling_args=cfg.sampling,
                        motif_conditioning=False, self_conditioning=cfg.self_conditioning, device='cuda')
                    arr = pred.cpu().numpy()*10.0
                    if arr.shape != (count, n, 3) or not np.isfinite(arr).all():
                        raise ValueError('Invalid concurrent full-chain ensemble')
                    temp = path.with_suffix('.part.npy')
                    np.save(temp, arr, allow_pickle=False)
                    temp.replace(path)
                    return offset, arr

            # Submit at most two original microbatches at a time; stream reuse
            # starts only after the preceding task on that stream is complete.
            with ThreadPoolExecutor(max_workers=2) as executor:
                for start in range(0, len(jobs), 2):
                    futures = [executor.submit(predict, job, streams[i])
                               for i, job in enumerate(jobs[start:start+2])]
                    for future in as_completed(futures):
                        offset, arr = future.result()
                        arrays[offset] = arr
            torch.cuda.synchronize()
        finally:
            model.cpu()
            torch.cuda.empty_cache()
    return [arrays[i] for i in range(0, slots, micro)], resumed
