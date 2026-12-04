"""Official IDPFold2 EMA inference with resumable full-chain predictions."""
import csv
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from gpu_lease import gpu_lease, identity

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PHYSICAL_GPU = int(os.environ.get('ROUSEATLAS_PHYSICAL_GPU', '0'))
if PHYSICAL_GPU not in (0, 1):
    raise ValueError('Expected physical GPU 0 or 1')
sys.path.insert(0, str(ROOT / 'external/IDPFold2'))
from src.common.residue_constants import restypes
from src.model.flow_matching.r3flow import R3NFlowMatcher
from src.model.integral import generating_predict
from src.model.protein_transformer import ProteinTransformerAF3
from idpfold2_memory import set_pair_chunking
from idpfold2_queue import artifact_lock, prediction_claim
from idpfold2_streams import streamed_parts

from rouseatlas.benchmarks import ALPHABET, select_test_rows

RELEASE = ROOT / 'data/ROUSEATLAS_V45'
OUT = ROOT / 'results/phase1/IDPFold2'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'data/idpfold2_esm650_cache'
CACHE.mkdir(exist_ok=True)


class Predictor:
    def __init__(self):
        self.esm = None
        self.model = None
        self.cfg = OmegaConf.load(ROOT / 'external/IDPFold2/src/configs/inference.yaml')
        self.flow = R3NFlowMatcher(zero_com=True, scale_ref=1.0)

    def embedding(self, seq):
        path = CACHE / (hashlib.sha256(seq.encode()).hexdigest() + '.npy')
        with artifact_lock(path):
            return self._embedding(seq)

    def _embedding(self, seq):
        key = hashlib.sha256(seq.encode()).hexdigest()
        path = CACHE / (key + '.npy')
        if path.exists():
            emb = np.load(path, allow_pickle=False)
        else:
            if self.esm is None:
                import esm
                self.esm, alphabet = esm.pretrained.load_model_and_alphabet_local(ROOT / '.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt')
                self.esm.eval()
                self.converter = alphabet.get_batch_converter()
            _, _, tokens = self.converter([('target', seq)])
            with gpu_lease([PHYSICAL_GPU]), torch.inference_mode():
                self.esm.cuda()
                # Exactly the upstream layer-33 representation; full sequence,
                # batch size 1; contacts are not used by IDPFold2.
                rep = self.esm(tokens.cuda(), repr_layers=[33], return_contacts=False)['representations'][33]
                emb = rep[0, 1:len(seq)+1].float().cpu().numpy()
                del rep
                self.esm.cpu()
                torch.cuda.empty_cache()
            temp = path.with_suffix('.part.npy')
            np.save(temp, emb, allow_pickle=False);temp.replace(path)
        if emb.shape != (len(seq), 1280) or not np.isfinite(emb).all():
            raise ValueError('Invalid full-length ESM650 embedding')
        return torch.from_numpy(emb.copy())

    @prediction_claim
    def predict(self, seq, dest, slots, seed):
        if dest.exists():
            return
        emb = self.embedding(seq)
        if self.model is None:
            self.model = ProteinTransformerAF3(**self.cfg.model).eval()
            ckpt = torch.load(ROOT / '.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth', map_location='cpu', weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'], strict=True)
            del ckpt
            gc.collect()
            print(json.dumps({'event': 'idpfold2_official_weights_loaded', 'parameters': sum(p.numel() for p in self.model.parameters())}), flush=True)
        # Microbatching changes throughput, never sequence length, steps or slots.
        micro = 4 if len(seq) <= 384 else 1
        set_pair_chunking(self.model, len(seq) > 640)
        dest.parent.mkdir(parents=True, exist_ok=True)
        frames = []
        resumed_offsets = []
        began = time.monotonic()
        print(json.dumps({'event': 'idpfold2_start', 'file': dest.name, 'length': len(seq), 'slots': slots, 'microbatch': micro}), flush=True)
        concurrent = len(seq) <= 640
        if concurrent:
            with gpu_lease([PHYSICAL_GPU]):
                frames, resumed_offsets = streamed_parts(self.model, self.cfg, seq, emb, dest, slots, seed)
        else:
            for offset in range(0, slots, micro):
                count = min(micro, slots-offset)
                part = dest.with_name(dest.stem + f'.frames_{offset}.npy')
                if part.exists():
                    arr = np.load(part, allow_pickle=False)
                    resumed_offsets.append(offset)
                else:
                    with gpu_lease([PHYSICAL_GPU]), torch.inference_mode():
                        torch.manual_seed(seed+offset)
                        random.seed(seed+offset)
                        np.random.seed(seed+offset)
                        self.model.cuda()
                        batch = {'nres': torch.tensor(len(seq), device='cuda'), 'nsamples': count,
                                 'dt': torch.tensor(float(self.cfg.dt), device='cuda'),
                                 'plm_emb': emb[None].cuda(),
                                 'residue_type': torch.tensor([[restypes.index(a) for a in seq]], device='cuda')}
                        pred = generating_predict(batch=batch, flow_matching=self.flow, model=self.model,
                            target_pred=self.cfg.target_pred, guidance_weight=self.cfg.guidance_weight,
                            autoguidance_ratio=0.0, schedule_args=self.cfg.schedule, sampling_args=self.cfg.sampling,
                            motif_conditioning=False, self_conditioning=self.cfg.self_conditioning, device='cuda')
                        arr = pred.float().cpu().numpy()*10.0  # official model coordinates nm -> A
                        del pred, batch
                        self.model.cpu()
                        torch.cuda.empty_cache()
                    if arr.shape != (count, len(seq), 3) or not np.isfinite(arr).all():
                        raise ValueError('Invalid IDPFold2 ensemble')
                    temp = part.with_suffix('.part.npy');np.save(temp, arr, allow_pickle=False);temp.replace(part)
                frames.append(arr)
        ca = np.concatenate(frames)
        temp = dest.with_suffix('.part.npz')
        np.savez_compressed(temp, ca_A=ca, sequence=seq, seed=seed)
        meta_temp = dest.with_suffix('.part.json')
        meta_temp.write_text(json.dumps({'method': 'IDPFold2', 'length': len(seq), 'frames': slots,
            'seed': seed, 'microbatch': micro, 'dt': float(self.cfg.dt), 'coordinate_unit': 'angstrom',
            'config': 'external/IDPFold2/src/configs/inference.yaml', 'checkpoint_receipt': 'results/idpfold2_weights.json',
            'pair_row_chunk_size': 64 if len(seq) > 640 else None,
            'resumed_frame_offsets': resumed_offsets,
            'physical_gpu': PHYSICAL_GPU,
            'worker_pid': os.getpid(), 'worker_source_sha256': SOURCE_SHA256,
            'elapsed_s': time.monotonic()-began, 'full_chain': True,
            'shared_queue_locking': True,
            'sampler_execution': f'two_cuda_streams_batch{micro}' if concurrent else 'sequential_original'}, indent=2), encoding='utf-8')
        meta_temp.replace(dest.with_suffix('.json'))
        temp.replace(dest)
        for offset in range(0, slots, micro):
            dest.with_name(dest.stem + f'.frames_{offset}.npy').unlink(missing_ok=True)
        print(json.dumps({'event': 'idpfold2_saved', 'path': str(dest), 'elapsed_s': time.monotonic()-began}), flush=True)


def complete_prediction(path):
    return path.exists() and path.with_suffix('.json').exists()


def score_view(view, job):
    folder = OUT / view
    with artifact_lock(folder / 'scores'):
        for strict in (False, True):
            scope = 'lt30' if strict else 'lt40'
            dest = folder / f'{scope}.jsonl'
            if dest.exists():
                continue
            cmd = [str(ROOT / '.venv/bin/python'), '-m', 'rouseatlas.benchmarks', 'external-ensemble',
                   '--manifest', str(RELEASE / job['manifest']), '--pred-dir', str(folder / 'predictions'),
                   '--method-name', 'IDPFold2', '--task', str(job['task']), '--out', str(dest)]
            if strict:
                cmd.append('--lt30-only')
            subprocess.run(cmd, check=True)


def holdout_targets():
    holdouts = []
    for row in map(json.loads, (RELEASE / 'replicates_100/replicate_manifest.jsonl').read_text().splitlines()):
        holdouts.append(('replicate', row['record_id'], row['sequence']))
    wet = RELEASE / 'wetlab_priority'
    for row in map(json.loads, (wet / 'ped_manifest.jsonl').read_text().splitlines()):
        holdouts.append(('wetlab', row['ensemble_id'].replace('::', '_'), row['sequence']))
    annotations = {r['accession']: r['sequence'] for r in map(json.loads, (wet / 'saxs_annotations.jsonl').read_text().splitlines()) if r.get('sequence')}
    for row in map(json.loads, (wet / 'saxs_scoring_manifest.jsonl').read_text().splitlines()):
        if row.get('eligible_for_s01_xray_scoring') and row['accession'] in annotations:
            holdouts.append(('wetlab', row['accession'], annotations[row['accession']]))
    return holdouts


def run_worker(reverse=False):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(PHYSICAL_GPU)
    receipt = ROOT / 'results/idpfold2_weights.json'
    while not receipt.exists():
        time.sleep(5)
    assert json.loads(receipt.read_text())['status'] == 'verified'
    predictor = Predictor()
    runtime = {'pid': os.getpid(), 'birth': identity(os.getpid()), 'started_unix': time.time(),
               'worker_source_sha256': SOURCE_SHA256,
               'pair_chunk_source_sha256': hashlib.sha256((ROOT/'scripts/idpfold2_memory.py').read_bytes()).hexdigest(),
               'loaded_pair_chunking': 'set_pair_chunking' in Predictor.predict.__wrapped__.__code__.co_names,
               'loaded_gpu_policy_utf8': 'utf-8' in gpu_lease.__wrapped__.__code__.co_consts,
               'loaded_queue_locking': bool(getattr(Predictor.predict, 'uses_artifact_lock', False)),
               'loaded_short_streams': 'streamed_parts' in Predictor.predict.__wrapped__.__code__.co_names,
               'stream_concurrency_max_length': 640,
               'stream_sampler_source_sha256': hashlib.sha256((ROOT/'scripts/idpfold2_streams.py').read_bytes()).hexdigest(),
               'queue_order': 'reverse' if reverse else 'forward',
               'physical_gpu': PHYSICAL_GPU}
    assert all(runtime[k] for k in ('loaded_pair_chunking', 'loaded_gpu_policy_utf8', 'loaded_queue_locking'))
    runtime_path = ROOT/'results/idpfold2_workers'/f'{os.getpid()}.json'
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(json.dumps(runtime, indent=2), encoding='utf-8')
    print(json.dumps({'event': 'worker_runtime', **runtime}), flush=True)
    jobs = json.loads((ROOT / 'results/benchmark_protocol/jobs.json').read_text())
    views = {j['view']: j for j in jobs if j['kind'] == 'external_ensemble' and j['method'] == 'IDPFold2'}
    selected = {view: select_test_rows(RELEASE / job['manifest'])[1] for view, job in views.items()}
    ordered_views = list(views)
    if reverse:
        ordered_views.reverse()
    holdouts = holdout_targets()
    # Indices always refer to the original frozen order, including on GPU0.
    # A busy target is skipped, so neither card waits while other work exists.
    while True:
        pending = False
        for view in ordered_views:
            rows = list(enumerate(selected[view]))
            if reverse:
                rows.reverse()
            for i, row in rows:
                dest = OUT / view / 'predictions' / (row['path'].stem + '.npz')
                if complete_prediction(dest):
                    continue
                with np.load(row['path'], allow_pickle=False) as data:
                    seq = ''.join(ALPHABET[int(t)] for t in data['seq_target'])
                if not predictor.predict(seq, dest, slots=8, seed=2026+i):
                    pending = True
            if all(complete_prediction(OUT / view / 'predictions' / (r['path'].stem + '.npz')) for r in selected[view]):
                score_view(view, views[view])
        ordered_holdouts = list(enumerate(holdouts))
        if reverse:
            ordered_holdouts.reverse()
        for i, (kind, key, seq) in ordered_holdouts:
            dest = OUT / 'holdouts' / kind / (key+'.npz')
            if not complete_prediction(dest) and not predictor.predict(seq, dest, slots=32, seed=2026+i):
                pending = True
        if all(complete_prediction(OUT / 'holdouts' / kind / (key+'.npz')) for kind, key, _ in holdouts):
            with artifact_lock(OUT / 'holdouts' / 'scores'):
                for mode, kind in [('replicate-floor', 'replicate'), ('wetlab', 'wetlab')]:
                    dest = OUT / 'holdouts' / f'{mode}.json'
                    if dest.exists():
                        continue
                    subprocess.run([str(ROOT / '.venv/bin/python'), '-m', 'rouseatlas.benchmarks', mode,
                        '--release-root', str(RELEASE), '--pred-dir', str(OUT / 'holdouts' / kind),
                        '--out', str(dest)], check=True)
        if not pending:
            break
        time.sleep(5)


if __name__ == '__main__':
    run_worker()


