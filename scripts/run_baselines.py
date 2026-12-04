import itertools,json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.chdir(root)
while not (root/'results/00_data_verify.json').exists():
 if (root/'results/verify_exit.json').exists():raise RuntimeError('Data verification failed; inspect logs/data_verify.log')
 time.sleep(10)
release=root/'data/ROUSEATLAS_V45';out=root/'results/baselines';out.mkdir(exist_ok=True)
jobs=[]
for task,rel in [(1,'s01_task1_task2/manifest_40pct.csv'),(2,'s01_task1_task2/manifest_40pct.csv'),(3,'task3_alphaflex/manifest_40pct_static.csv')]:
 for method,lt in itertools.product(['gaussian_chain','flory_saw','obs_bootstrap','composition_prior'],[False,True]):
  name=f'task{task}_{method}'+('_lt30' if lt else '')
  jobs.append((name,['polymer','--manifest',str(release/rel),'--task',str(task),'--method',method,'--out',str(out/f'{name}.jsonl')]+(['--lt30-only'] if lt else [])))
for probe,task in [('albatross','albatross'),('disprot_pu','joint_protected_v1')]:
 for lt in [False,True]:
  name=f'{probe}_biophysics'+('_lt30' if lt else '')
  jobs.append((name,['probe-baseline','--manifest',str(release/f'task4_probes/{probe}/manifest_40pct.csv'),'--task',task,'--baseline','biophysics','--out',str(out/f'{name}.json')]+(['--prior','.15'] if probe=='disprot_pu' else [])+(['--lt30-only'] if lt else [])))
for name,args in jobs:
 marker=out/f'{name}.complete.json'
 if marker.exists():continue
 with (root/f'logs/baseline_{name}.log').open('ab') as f:p=subprocess.run([sys.executable,'-m','rouseatlas.benchmarks',*args],stdout=f,stderr=subprocess.STDOUT)
 record=dict(name=name,returncode=p.returncode)
 (out/f'{name}.status.json').write_text(json.dumps(record))
 if p.returncode==0:marker.write_text(json.dumps(record))
 print(json.dumps(record),flush=True)
