"""Compare production streamed/resumed 32-slot inference with upstream batch4."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import gc
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from profile_idpfold2_batching import (ROOT, restypes, R3NFlowMatcher,
    generating_predict, ProteinTransformerAF3)
from gpu_lease import gpu_lease
from idpfold2_streams import streamed_parts


def main():
    target = json.loads((ROOT/'results/idpfold2_streams_profile.json').read_text())['targets'][0]
    with np.load(ROOT/'results/phase1/IDPFold2/task1/predictions'/target['file']) as data:
        seq, previous = str(data['sequence']), data['ca_A'].copy()
    key = hashlib.sha256(seq.encode()).hexdigest()
    emb = torch.from_numpy(np.load(ROOT/'data/idpfold2_esm650_cache'/(key+'.npy')).copy())
    cfg = OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
    model = ProteinTransformerAF3(**cfg.model).eval()
    checkpoint = torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',
                            map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    gc.collect()
    out = ROOT/'results/idpfold2_stream_resume_validation'
    out.mkdir(exist_ok=True)
    dest = out/'validation.npz'
    seed, slots, n = target['seed'], 32, len(seq)
    for path in out.glob('validation.frames_*.npy'):
        path.unlink()
    baseline = []
    with gpu_lease([1]), torch.inference_mode():
        model.cuda()
        flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)
        embedding = emb[None].cuda()
        residue_type = torch.tensor([[restypes.index(a) for a in seq]], device='cuda')
        started = time.monotonic()
        for offset in range(0, slots, 4):
            torch.manual_seed(seed+offset)
            random.seed(seed+offset)
            np.random.seed(seed+offset)
            batch = dict(nres=torch.tensor(n, device='cuda'), nsamples=4,
                         dt=torch.tensor(float(cfg.dt), device='cuda'), plm_emb=embedding,
                         residue_type=residue_type)
            pred = generating_predict(batch=batch, flow_matching=flow, model=model,
                target_pred=cfg.target_pred, guidance_weight=cfg.guidance_weight,
                autoguidance_ratio=0.0, schedule_args=cfg.schedule,
                sampling_args=cfg.sampling, motif_conditioning=False,
                self_conditioning=cfg.self_conditioning, device='cuda')
            baseline.append(pred.float().cpu().numpy()*10.0)
            print(json.dumps({'event':'baseline_part','offset':offset}), flush=True)
        baseline_s = time.monotonic()-started
        del pred, batch, embedding, residue_type
        model.cpu()
        torch.cuda.empty_cache()
    preserved = {}
    for offset in (0, 12):
        path = dest.with_name(dest.stem+f'.frames_{offset}.npy')
        np.save(path, baseline[offset//4], allow_pickle=False)
        preserved[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with gpu_lease([1]):
        started = time.monotonic()
        frames, resumed = streamed_parts(model, cfg, seq, emb, dest, slots, seed)
        streamed_s = time.monotonic()-started
    combined, original = np.concatenate(frames), np.concatenate(baseline)
    assert resumed == [0, 12], resumed
    assert np.array_equal(original[:8], previous)
    assert np.array_equal(original, combined), float(np.max(np.abs(original-combined)))
    for name, digest in preserved.items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
    cached, cached_offsets = streamed_parts(model, cfg, seq, emb, dest, slots, seed)
    assert cached_offsets == list(range(0, slots, 4))
    assert np.array_equal(np.concatenate(cached), original)
    report = dict(status='verified', length=n, seed=seed, slots=slots, microbatch=4,
        dtype='float32', dt=float(cfg.dt), resumed_offsets=resumed,
        cached_offsets=cached_offsets, original_vs_streamed_max_abs_A=0.0,
        original_first8_vs_saved_max_abs_A=0.0, saved_parts_unchanged=preserved,
        baseline_s=baseline_s, resumed_streamed_s=streamed_s,
        implementation_sha256=hashlib.sha256((ROOT/'scripts/idpfold2_streams.py').read_bytes()).hexdigest(),
        verified_unix=time.time())
    (ROOT/'results/idpfold2_stream_resume_verified.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
