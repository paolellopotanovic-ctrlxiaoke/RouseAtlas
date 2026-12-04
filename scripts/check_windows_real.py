import csv,json
from pathlib import Path
import torch
from rouseatlas.data import load
from rouseatlas.windows import training_window,window_starts
root=Path.cwd();release=root/'data/ROUSEATLAS_V45';torch.set_num_threads(2)
rows=[r for r in csv.DictReader(open(release/'manifest_unified.csv')) if r['split']=='train' and r['modality']=='domain' and int(r['length'])>384]
failed=[];partial=0
for row in rows:
 try:
  s=load(release/row['path'],'cpu',task=3)
  for seed in (2026,2027):
   v=training_window(s,384,128,seed,task=3);partial+=int(v['partial_domain_mask'].any())
   assert len(v['seq_target'])==384
 except Exception as e:failed.append(dict(path=row['path'],error=repr(e)))
r=dict(domain_parents_checked=len(rows),views_per_parent=2,partial_domain_views=partial,failures=failed)
(root/'results/00_windows_real_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
