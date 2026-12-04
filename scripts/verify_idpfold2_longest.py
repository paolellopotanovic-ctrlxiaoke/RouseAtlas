"""Generate the actual longest frozen test target with the full official sampler."""
import csv
import json
import os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np
from stage1_idpfold2_gpu import Predictor, ROOT, RELEASE, OUT, ALPHABET, select_test_rows

rows = list(csv.DictReader((ROOT/'results/benchmark_protocol/targets_full_chain_coverage.csv').open()))
target = max((r for r in rows if r['view']=='task1' and r['scope']=='lt40'), key=lambda r:int(r['full_chain_length']))
_, selected, _ = select_test_rows(RELEASE/'s01_task1_task2/manifest_40pct.csv')
idx, row = next((i, r) for i, r in enumerate(selected) if r['path'].name == Path(target['path']).name)
with np.load(row['path'], allow_pickle=False) as d:
    seq = ''.join(ALPHABET[int(i)] for i in d['seq_target'])
dest = OUT/'task1/predictions'/row['path'].name
Predictor().predict(seq, dest, slots=8, seed=2026+idx)
print(json.dumps({'longest_target_complete':str(dest),'length':len(seq),'slots':8,'full_official_sampler':True}),flush=True)
