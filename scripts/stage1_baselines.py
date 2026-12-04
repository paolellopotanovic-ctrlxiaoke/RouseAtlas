"""Phase-gated CPU/PLM baseline queue; full external leaderboard gate remains closed."""
import json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.chdir(root)
status=root/'results/00_phase_status.json'
while True:
 s=json.loads(status.read_text()) if status.exists() else {}
 if s.get('status')=='complete':break
 if s.get('status')=='failed':raise RuntimeError('Phase 0 failed; phase 1 will not run')
 time.sleep(10)
python=str(root/'.venv/bin/python');release=root/'data/ROUSEATLAS_V45';out=root/'results/phase1';out.mkdir(exist_ok=True)
jobs=json.loads((root/'results/benchmark_protocol/jobs.json').read_text())
for job in jobs:
 if job['kind'] not in ('polymer','probe'):continue
 name=job['id'];extension='jsonl' if job['kind']=='polymer' else 'json';dest=out/f'{name}.{extension}';marker=out/f'{name}.complete.json'
 if marker.exists():continue
 if job['kind']=='polymer':
  args=['polymer','--manifest',str(release/job['manifest']),'--task',str(job['task']),'--method',job['method']]
 else:
  args=['probe-baseline','--manifest',str(release/job['manifest']),'--task',job['task'],'--baseline',job['method']]
  if job['method']=='plm':args+=['--plm-cache',str(root/'data/esm2_cache')]
  if job['view']=='disprot_pu':args+=['--prior','.15']
 args+=['--out',str(dest)]
 if job['scope']=='lt30':args+=['--lt30-only']
 with (root/f'logs/phase1_{name}.log').open('ab') as f:
  proc=subprocess.run([python,'-m','rouseatlas.benchmarks',*args],stdout=f,stderr=subprocess.STDOUT)
 result=dict(job=job,returncode=proc.returncode)
 (out/f'{name}.status.json').write_text(json.dumps(result,indent=2))
 if proc.returncode==0:
  marker.write_text(json.dumps(result,indent=2))
  if extension=='jsonl':
   with (root/f'logs/phase1_summary_{name}.log').open('ab') as f:
    subprocess.run([python,'-m','rouseatlas.benchmarks','summarize',str(dest),'--out',str(out/f'{name}.summary.json')],stdout=f,stderr=subprocess.STDOUT,check=True)
 print(json.dumps(dict(id=name,returncode=proc.returncode)),flush=True)
# The monitor owns the aggregate stage gate; this queue publishes CPU evidence.
(root/'results/01_cpu_queue_status.json').write_text(json.dumps({'status':'complete' if all((out/(j['id']+'.complete.json')).exists() for j in jobs if j['kind'] in ('polymer','probe')) else 'incomplete','model_training_allowed':False},indent=2))
