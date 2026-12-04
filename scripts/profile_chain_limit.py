"""Measure complete training updates on real chains, each in a fresh process."""
import argparse,json,time,traceback
from pathlib import Path
import torch
from rouseatlas.cli import resolve,seed_all
from rouseatlas.data import manifest,load
from rouseatlas.model import Config,EnsemblePosterior
from rouseatlas.engine import loss
p=argparse.ArgumentParser();p.add_argument('--length',type=int,required=True);p.add_argument('--modality',default='cg');p.add_argument('--window',type=int,default=0);p.add_argument('--memory-threshold',type=int);a=p.parse_args()
root=Path(__file__).resolve().parents[1];torch.set_num_threads(2)
rows=manifest(root/'data/ROUSEATLAS_V45/manifest_unified.csv')
row=max((r for r in rows if r['modality']==a.modality and int(r['length'])<=a.length),key=lambda r:int(r['length']))
cell=resolve(2,'controlled','287c801750fddadc')
r=dict(requested_length=a.length,length=int(row['length']),modality=a.modality,path=str(row['path']),width=128,slots=8,loops=8,torch_version=str(torch.__version__),updates=0)
stage='load';t=time.monotonic()
try:
 seed_all(2026);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
 s=load(row['path'],'cpu',task=0)
 if a.window:
  from rouseatlas.windows import training_window
  s=training_window(s,a.window,128,2026,task=0)
 s={k:v.cuda() for k,v in s.items()}
 r['effective_length']=len(s['seq_target']);r['window']=a.window
 dim=int(s['dom_surf_feat'].shape[-1]) if 'dom_surf_feat' in s else 0
 model=EnsemblePosterior(Config(width=128,core=cell.core,loops=8,mixer=cell.mixer,prior=cell.prior,level=cell.level,communicate=cell.topology=='C',physics=cell.physics,surface_dim=dim,sequence='BFN',backbone=True)).cuda()
 if a.memory_threshold is not None:model.activation_checkpoint_threshold=a.memory_threshold
 r['activation_checkpoint_threshold']=model.activation_checkpoint_threshold
 optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
 # Distinct forward and inverse views; two microbatches per update also exercise accumulation.
 for update in range(2):
  optim.zero_grad(set_to_none=True)
  for seed in (2026,2027):
   seed_all(seed+update*2);stage=f'forward_{update}_{seed}'
   obj=loss(model,s,cell.kobs,8,seed,context_mode=cell.context,backbone_stage0=True,omni=True)
   if not torch.isfinite(obj):raise FloatingPointError('nonfinite loss')
   stage=f'backward_{update}_{seed}';(obj/2).backward();del obj
  stage='optimizer';torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optim.step();torch.cuda.synchronize();r['updates']+=1
 r['status']='passed'
except Exception as e:r.update(status='failed',stage=stage,error=repr(e),traceback=traceback.format_exc())
r.update(elapsed_s=time.monotonic()-t,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
out=root/'results/chain_limits';out.mkdir(exist_ok=True);(out/(f'{a.modality}_{a.length}'+(f'_window{a.window}' if a.window else '')+(f'_policy{a.memory_threshold}' if a.memory_threshold is not None else '')+'.json')).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='traceback'}),flush=True)
