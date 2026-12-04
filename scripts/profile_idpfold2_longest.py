"""One official forward on the longest frozen test chain; no sampled score."""
import json,time,sys,os
os.environ['CUDA_VISIBLE_DEVICES']='0'
from pathlib import Path
import torch,numpy as np
from omegaconf import OmegaConf
from gpu_lease import gpu_lease
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/IDPFold2'))
from src.model.protein_transformer import ProteinTransformerAF3
from idpfold2_memory import enable_pair_chunking
cfg=OmegaConf.load(ROOT/'external/IDPFold2/src/configs/inference.yaml')
model=ProteinTransformerAF3(**cfg.model).eval()
weights=torch.load(ROOT/'.cache/models/IDPFold2/IDPFold2_ema_0.999_260114.pth',map_location='cpu',weights_only=False)
model.load_state_dict(weights['model_state_dict']);del weights
enable_pair_chunking(model)
n=1458
receipt={'length':n,'microbatch':1,'full_chain':True,'steps_tested':1,'pair_chunk_size':64,'timestamp':time.time()}
try:
 with gpu_lease([0]),torch.inference_mode():
  model.cuda();torch.cuda.reset_peak_memory_stats()
  batch={'x_t':torch.randn(1,n,3,device='cuda'),'t':torch.tensor([.5],device='cuda'),'mask':torch.ones(1,n,dtype=torch.bool,device='cuda'),'plm_embedding':torch.randn(1,n,1280,device='cuda'),'residue_type':torch.zeros(1,n,dtype=torch.long,device='cuda'),'chains':torch.ones(1,n,dtype=torch.long,device='cuda')}
  began=time.monotonic()
  y=model(batch,force_moe_capacity=False)['coors_pred'];torch.cuda.synchronize()
  receipt.update(status='passed',peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,elapsed_s=time.monotonic()-began,finite=bool(y.isfinite().all()))
except Exception as e:
 receipt.update(status='failed',error=repr(e),peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3)
finally:
 (ROOT/'results/idpfold2_longest_chunked_profile.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
