import json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.chdir(root)
env=os.environ.copy();env['PYTHONPATH']=str(root);env['OMP_NUM_THREADS']='4';env['OPENBLAS_NUM_THREADS']='4'
while not (root/'results/00_download.json').exists():time.sleep(10)
with (root/'logs/data_verify.log').open('ab') as f:
 p=subprocess.run(['/usr/bin/python','-u','data/ROUSEATLAS_V45/audit_and_tools/verify_partition40.py','data/ROUSEATLAS_V45','--extract','--report','results/00_data_verify.json'],env=env,stdout=f,stderr=subprocess.STDOUT)
(root/'results/verify_exit.json').write_text(json.dumps(dict(returncode=p.returncode)))
raise SystemExit(p.returncode)
