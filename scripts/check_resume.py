"""Interrupt after checkpoint, resume, compare final tensors with uninterrupted training."""
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from rouseatlas.cli import train,save
from rouseatlas.data import demo
from unittest.mock import patch

def main():
 torch.set_num_threads(2)
 with tempfile.TemporaryDirectory(dir=Path('tmp')) as d:
  root=Path(d);demo(root/'data',task=2)
  args=SimpleNamespace(manifest=str(root/'data/manifest.csv'),task=2,suite='controlled',cell=None,device='cpu',out=str(root/'full'),seed=2026,slots=2,width=16,steps=3,grad_accum=1,workers=0,warmup_steps=1,valid_every=1,patience=5,lr=3e-4,surface_dim=0,fixed_steps=True,resume=False)
  train(args)
  full=torch.load(root/'full/model.pt',weights_only=True)
  args.out=str(root/'resumed')
  def interrupt(value,path):
   save(value,path)
   if Path(path).name=='latest.pt' and value['metadata']['completed_steps']==2:raise InterruptedError('intentional test interruption')
  try:
   with patch('rouseatlas.cli.save',side_effect=interrupt):train(args)
  except InterruptedError:pass
  args.resume=True;train(args)
  resumed=torch.load(root/'resumed/model.pt',weights_only=True)
  assert full['train_schedule']==resumed['train_schedule']
  assert full['train_tokens']==resumed['train_tokens']
  for k in full['model']:torch.testing.assert_close(full['model'][k],resumed['model'][k],rtol=0,atol=0)
  print(json.dumps(dict(status='passed',steps=3,interrupted_after=2,identical_parameters=True)))
if __name__=='__main__':main()
