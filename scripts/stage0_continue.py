"""Finish phase zero after overlapping dependencies and early extraction."""
import json,os,subprocess,time
from pathlib import Path
from gpu_lease import gpu_lease
root=Path(__file__).resolve().parents[1];os.chdir(root);python=str(root/'.venv/bin/python');status=root/'results/00_phase_status.json'
def alive(pid):
 try:return bool(Path(f'/proc/{pid}/cmdline').read_bytes())
 except OSError:return False
def state(s):status.write_text(json.dumps(dict(stage=0,status=s),indent=2))
def run(cmd,log,devices=None):
 def execute():
  with open(root/'logs'/log,'ab') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
 if devices is None:execute()
 else:
  with gpu_lease(devices):execute()
try:
 state('extracting_ESM2_and_finishing_dependencies')
 while alive(2899298) or alive(2872411):time.sleep(5)
 (root/'results/plm_early_running').unlink(missing_ok=True)
 run(['/usr/bin/python','-m','pip','--python',python,'install','--no-build-isolation','--no-deps','-e','.'],'stage0_editable.log')
 run([python,'-c',"import torch,transformers,scipy,starling,openmm; assert torch.__version__.startswith('2.5.1'); assert torch.cuda.device_count()==2; print(torch.__version__)"],'stage0_environment_check.log',devices=[0,1])
 run(['/usr/bin/python','-m','pip','--python',python,'check'],'stage0_pip_check.log')
 state('verifying_data_and_cache')
 run([python,'data/ROUSEATLAS_V45/audit_and_tools/verify_partition40.py','data/ROUSEATLAS_V45','--report','results/00_data_verify_current.json'],'stage0_verify_current.log')
 if not (root/'data/esm2_cache/meta.json').exists():
  state('retrying_ESM2_extraction')
  run([python,'-u','-m','rouseatlas.plm','extract','--manifest','data/ROUSEATLAS_V45/manifest_unified.csv','data/ROUSEATLAS_V45/task4_probes/albatross/manifest_40pct.csv','data/ROUSEATLAS_V45/task4_probes/disprot_pu/manifest_40pct.csv','--cache-dir','data/esm2_cache','--model',str(root/'.cache/models/esm2_t30_150M_UR50D'),'--batch-size','32','--device','cuda:0'],'stage0_plm_retry.log',devices=[0])
 run([python,'-u','scripts/audit_plm_cache.py'],'stage0_cache_audit.log')
 state('running_final_tests')
 run([python,'-m','unittest','discover','-s','tests','-v'],'stage0_tests_current.log',devices=[0,1])
 status.write_text(json.dumps(dict(stage=0,status='complete',upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),data_report='results/00_data_verify_current.json',cache_audit='results/00_plm_cache_audit.json'),indent=2))
except Exception as e:
 status.write_text(json.dumps(dict(stage=0,status='failed',error=repr(e)),indent=2));raise
