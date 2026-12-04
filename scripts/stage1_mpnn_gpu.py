"""Official CA-ProteinMPNN on the same frozen observation-only inverse targets."""
import json
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gpu_lease import gpu_lease
from rouseatlas.benchmarks import ALPHABET, select_test_rows
from rouseatlas.data import draw, load
from oracle_targets import frozen_row

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'results/benchmark_protocol/oracle_targets.json'
OUT = ROOT / 'results/phase1/oracle/ProteinMPNN_designs.jsonl'


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    weights = ROOT / 'external/ProteinMPNN/ca_model_weights/v_48_020.pt'
    while not (PROTOCOL.exists() and weights.exists()):
        time.sleep(5)
    sys.path.insert(0, str(ROOT / 'external/ProteinMPNN'))
    from protein_mpnn_utils import ProteinMPNN
    targets = json.loads(PROTOCOL.read_text())
    rows = {}
    for target in targets:
        if target['manifest'] not in rows:
            _, tests, _ = select_test_rows(ROOT / 'data/ROUSEATLAS_V45' / target['manifest'])
            rows[target['manifest']] = tests
    records = [json.loads(s) for s in OUT.read_text().splitlines()] if OUT.exists() else []
    done = {(r['task'], r['record_id']) for r in records}
    with gpu_lease([0]), torch.no_grad():
        checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
        model = ProteinMPNN(ca_only=True, num_letters=21, node_features=128, edge_features=128,
            hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3, augment_eps=0.0,
            k_neighbors=checkpoint['num_edges']).cuda().eval()
        model.load_state_dict(checkpoint['model_state_dict'])
        alphabet = 'ACDEFGHIKLMNPQRSTVWYX'
        for target in targets:
            if (target['task'], target['record_id']) in done:
                continue
            source = frozen_row(rows[target['manifest']], target)
            s = load(source['path'], 'cpu', task=target['task'])
            rng = torch.Generator().manual_seed(target['seed'])
            ids, _, _ = draw(s, min(8, int((s['role'] == 0).sum())), 8, rng)
            # Only the first permitted observation, never heldout role1/2 frames.
            X = s['ca'][ids[0]][None].cuda()
            known = s['seq_known_mask'][None].cuda()
            native = ''.join(ALPHABET[int(t)] for t in s['seq_target'])
            S = torch.tensor([[alphabet.index(a) for a in native]], device='cuda')
            S = torch.where(known, S, torch.full_like(S, 20))
            mask = s['ca_mask'][ids[0]][None].float().cuda()
            chain = torch.ones_like(S)
            positions = torch.arange(len(native), device='cuda')[None]
            torch.manual_seed(target['seed'])
            sample = model.sample(X, torch.randn_like(mask), S, (~known).float(), chain, positions,
                mask=mask, temperature=0.1, omit_AAs_np=np.array([0.] * 20 + [1.]),
                bias_AAs_np=np.zeros(21), chain_M_pos=torch.ones_like(mask),
                bias_by_res=torch.zeros(1, len(native), 21, device='cuda'))
            seq = ''.join(alphabet[int(t)] for t in sample['S'][0])
            rec = {**target, 'method': 'CA-ProteinMPNN', 'checkpoint': 'ca_model_weights/v_48_020.pt',
                   'designed_sequence': seq, 'temperature': 0.1, 'observation_frame_ids': s['frame_id'][ids].tolist(),
                   'source_file': source['path'].name, 'target_view_protocol': 'frozen_filename_v1',
                   'observed_ca_sha256': hashlib.sha256(s['ca'][ids[0]].numpy().tobytes()).hexdigest()}
            records.append(rec)
            tmp = OUT.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(r) + '\n' for r in records))
            tmp.replace(OUT)
            print(json.dumps({'event': 'mpnn_design_saved', 'task': target['task'], 'file': target['file'], 'length': len(seq)}), flush=True)
