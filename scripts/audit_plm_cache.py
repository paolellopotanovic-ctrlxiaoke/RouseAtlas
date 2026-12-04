"""Audit every requested sequence view, including masked unknown positions."""
import concurrent.futures,json,time
from pathlib import Path
import numpy as np
from rouseatlas.data import manifest
from rouseatlas.plm import plm_key,cache_entry_path
root=Path.cwd();cache=root/'data/esm2_cache';meta=json.loads((cache/'meta.json').read_text());dim=meta['dim']
manifest_names=['manifest_unified.csv','task4_probes/albatross/manifest_40pct.csv','task4_probes/disprot_pu/manifest_40pct.csv']
paths=list(dict.fromkeys(r['path'] for name in manifest_names for r in manifest(root/'data/ROUSEATLAS_V45'/name)))
def audit(path):
 with np.load(path,allow_pickle=False) as d:
  seq=d['seq_target'];masks=[None]
  if 'region_id' in d:
   known=d['region_id']>0
   if known.any() and (~known).any():masks.append(known)
  keys=[]
  for known in masks:
   key=plm_key(seq,known);arr=np.load(cache_entry_path(cache,key),allow_pickle=False)
   if arr.shape!=(len(seq),dim) or arr.dtype!=np.float16 or not np.isfinite(arr).all():raise ValueError(f'invalid feature {key}')
   if known is not None and not (arr[~known]==0).all():raise ValueError(f'unknown residues nonzero {key}')
   keys.append(key)
  return keys
keys=set();t=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 for i,views in enumerate(pool.map(audit,paths),1):
  keys.update(views)
  if i%10000==0:print(json.dumps(dict(event='cache_audit_progress',samples=i,total=len(paths))),flush=True)
assert len(keys)==meta['total_unique_views']
report=dict(status='complete',samples=len(paths),unique_views=len(keys),dim=dim,manifests=manifest_names,finite_and_shape_checked=True,unknown_positions_zero=True,elapsed_s=time.monotonic()-t)
(root/'results/00_plm_cache_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
