"""ESM-IF1 inverse design using only the frozen, permitted CA observation."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from gpu_lease import gpu_lease
from rouseatlas.benchmarks import ALPHABET, parse_pdb_ensemble, select_test_rows
from rouseatlas.data import draw, load
from oracle_targets import frozen_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/phase1/oracle'
BB = OUT / 'observation_backbones'
BB.mkdir(exist_ok=True)
AA3 = dict(zip('ACDEFGHIKLMNPQRSTVWY', 'ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split()))


def prepare(target):
    _, rows, _ = select_test_rows(ROOT / 'data/ROUSEATLAS_V45' / target['manifest'])
    row = frozen_row(rows, target)
    s = load(row['path'], 'cpu', task=target['task'])
    rng = torch.Generator().manual_seed(target['seed'])
    ids, _, _ = draw(s, min(8, int((s['role'] == 0).sum())), 8, rng)
    pdb = BB / (Path(target['file']).stem + '.pdb')
    rebuilt = pdb.with_suffix('.rebuilt.pdb')
    # Unknown identities are replaced by ALA before geometry reconstruction.
    # Folded-domain identities are permitted by the shared inverse protocol.
    names = [AA3[ALPHABET[int(t)]] if k else 'ALA' for t, k in zip(s['seq_target'], s['seq_known_mask'])]
    if not rebuilt.exists():
        lines = []
        for i, (xyz, name) in enumerate(zip(s['ca'][ids[0]].numpy(), names), 1):
            x, y, z = xyz
            lines.append(f'ATOM  {i:5d}  CA  {name} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C')
        pdb.write_text('\n'.join(lines) + '\nEND\n')
        with pdb.with_suffix('.pulchra.log').open('w') as log:
            subprocess.run([str(ROOT / 'external/pulchra/pulchra'), '-c', '-s', str(pdb)], check=True, stdout=log, stderr=subprocess.STDOUT)
    _, bb = parse_pdb_ensemble(rebuilt)
    if bb is None or bb.shape[1] != len(names):
        # PULCHRA may omit O at an endpoint; ESM-IF only needs N, CA, C.
        atoms = {}
        for line in rebuilt.read_text().splitlines():
            if line.startswith('ATOM') and line[12:16].strip() in ('N', 'CA', 'C'):
                atoms.setdefault(int(line[22:26]), {})[line[12:16].strip()] = [float(line[a:a+8]) for a in (30, 38, 46)]
        coords = np.array([[a[k] for k in ('N', 'CA', 'C')] for _, a in sorted(atoms.items())], dtype=np.float32)
    else:
        coords = bb[0, :, :3]
    if coords.shape != (len(names), 3, 3) or not np.isfinite(coords).all():
        raise ValueError('Invalid reconstructed observation backbone')
    return s, coords, s['frame_id'][ids].tolist()


def sample_cuda(model, alphabet, coords, known_seq, seed):
    # Same autoregressive sampler as upstream, with tensors explicitly on CUDA.
    from esm.inverse_folding.util import CoordBatchConverter
    xyz, confidence, _, _, padding = CoordBatchConverter(alphabet)([(coords, None, None)], device='cuda')
    tokens = torch.full((1, len(coords)+1), alphabet.mask_idx, dtype=torch.long, device='cuda')
    tokens[0, 0] = alphabet.get_idx('<cath>')
    for i, aa in enumerate(known_seq):
        if aa is not None:
            tokens[0, i+1] = alphabet.get_idx(aa)
    torch.manual_seed(seed)
    encoder = model.encoder(xyz, padding, confidence)
    incremental = {}
    for i in range(1, len(coords)+1):
        if tokens[0, i] != alphabet.mask_idx:
            continue
        logits, _ = model.decoder(tokens[:, :i], encoder, incremental_state=incremental)
        probs = torch.softmax(logits[0].transpose(0, 1) / 0.1, dim=-1)
        tokens[:, i] = torch.multinomial(probs, 1).squeeze(-1)
    seq = ''.join(alphabet.get_tok(int(t)) for t in tokens[0, 1:])
    if len(seq) != len(coords) or any(aa not in ALPHABET for aa in seq):
        raise ValueError('ESM-IF1 emitted noncanonical sequence')
    return seq


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    import esm
    path = OUT / 'ESM_IF1_designs.jsonl'
    records = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    done = {(r['task'], r['record_id']) for r in records}
    targets = json.loads((ROOT / 'results/benchmark_protocol/oracle_targets.json').read_text())
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(ROOT / '.cache/torch/hub/checkpoints/esm_if1_gvp4_t16_142M_UR50.pt')
    model.eval()
    for target in targets:
        if (target['task'], target['record_id']) in done:
            continue
        s, coords, frames = prepare(target)
        known = [ALPHABET[int(t)] if k else None for t, k in zip(s['seq_target'], s['seq_known_mask'])]
        with gpu_lease([0]), torch.no_grad():
            model.cuda()
            seq = sample_cuda(model, alphabet, coords, known, target['seed'])
            model.cpu()
            torch.cuda.empty_cache()
        records.append({**target, 'method': 'ESM-IF1', 'designed_sequence': seq, 'actual_chain_length': len(seq),
                        'temperature': 0.1, 'preprocessing': 'PULCHRA -c -s from first observed CA; unknown identities replaced by ALA', 'observation_frame_ids': frames})
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in records));tmp.replace(path)
        print(json.dumps({'event': 'if1_design_saved', 'file': target['file'], 'completed': len(records)}), flush=True)
