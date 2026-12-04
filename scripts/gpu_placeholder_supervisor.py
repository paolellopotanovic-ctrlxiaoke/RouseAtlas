"""Maintain idle GPU placeholders, restart on exit, honor live real-work leases."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
from gpu_lease import ROOT,STATE,identity
lock=(STATE/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
children={}
def stop(gpu):
 p=children.pop(gpu,None)
 if p is not None and p.poll() is None:
  p.terminate()
  try:p.wait(timeout=10)
  except subprocess.TimeoutExpired:p.kill();p.wait()
 (STATE/f'holder_{gpu}.json').unlink(missing_ok=True)
while True:
 busy=set()
 for p in STATE.glob('lease_*.json'):
  try:
   j=json.loads(p.read_text())
   if identity(j['pid'])==j['birth']:busy.update(j['devices'])
   else:p.unlink()
  except (OSError,ValueError):pass
 for gpu in (0,1):
  if gpu in busy:stop(gpu);continue
  if gpu not in children or children[gpu].poll() is not None:
   env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None)
   with (ROOT/f'logs/placeholder_gpu{gpu}.log').open('ab') as f:
    child=subprocess.Popen(['/usr/bin/python','-u',str(ROOT/'scripts/gpu_sleep.py'),str(gpu),'8192','--duty','.5','--heartbeat',str(STATE/f'heartbeat_gpu{gpu}.json')],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   children[gpu]=child
   (STATE/f'holder_{gpu}.json').write_text(json.dumps(dict(pid=child.pid,birth=identity(child.pid))))
 (STATE/'status.json').write_text(json.dumps(dict(pid=os.getpid(),busy_gpus=sorted(busy),updated=time.time())))
 time.sleep(2)
