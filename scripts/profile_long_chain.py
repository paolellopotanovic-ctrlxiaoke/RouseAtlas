import json,time
from pathlib import Path
import torch
from rouseatlas.data import manifest,load
from rouseatlas.cli import resolve,infer_surface_dim,seed_all
from rouseatlas.model import Config,EnsemblePosterior
from rouseatlas.engine import loss
root=Path(__file__).resolve().parents[1];torch.set_num_threads(4)
rows=manifest(root/'data/ROUSEATLAS_V45/manifest_unified.csv');row=max(rows,key=lambda r:int(r['length']))
cell=resolve(2,'controlled','287c801750fddadc');surface=infer_surface_dim(rows,cell,0,omni=True)
report=dict(length=int(row['length']),path=str(row['path']),device='cuda:0',width=64,slots=8,loops=8,block_checkpoint=True)
try:
 seed_all(2026);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();t=time.monotonic()
 model=EnsemblePosterior(Config(width=64,core=cell.core,loops=8,mixer=cell.mixer,prior=cell.prior,level=cell.level,communicate=cell.topology=='C',physics=cell.physics,surface_dim=surface,sequence='BFN',backbone=True)).cuda()
 optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
 sample=load(row['path'],'cuda:0',task=0)
 obj=loss(model,sample,cell.kobs,8,2026,context_mode=cell.context,backbone_stage0=True,omni=True)
 obj.backward();optim.step();torch.cuda.synchronize()
 report.update(status='passed',loss=obj.item(),elapsed_s=time.monotonic()-t)
except Exception as e:
 report.update(status='failed',error=repr(e))
finally:
 report.update(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
 (root/'results/00_long_chain_width64_profile.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
