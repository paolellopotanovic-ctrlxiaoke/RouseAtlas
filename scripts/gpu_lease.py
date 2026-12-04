"""GPU work leases consumed by the persistent public-project placeholder supervisor."""
import contextlib,fcntl,json,os,subprocess,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];STATE=ROOT/'results/gpu_control';STATE.mkdir(exist_ok=True)
def identity(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text();return s[s.rfind(')')+2:].split()[19]
 except OSError:return None
@contextlib.contextmanager
def gpu_lease(devices):
 devices=sorted(set(devices))
 if not devices or any(gpu not in (0,1) for gpu in devices):raise ValueError('Expected physical GPU IDs 0 or 1')
 policy=STATE/'policy.json'
 if policy.exists():
  reserved=set(json.loads(policy.read_text(encoding='utf-8')).get('placeholder_only_gpus',[]))
  if reserved.intersection(devices):raise RuntimeError(f'GPU {sorted(reserved.intersection(devices))} reserved for placeholders by user policy')
 locks=[]
 # Serialize real jobs on each GPU as well as coordinating placeholders.
 for gpu in devices:
  lock=(STATE/f'work_gpu{gpu}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX);locks.append(lock)
 token=uuid.uuid4().hex;p=STATE/f'lease_{token}.json'
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(pid=os.getpid(),birth=identity(os.getpid()),devices=devices)),encoding='utf-8');tmp.replace(p)
 try:
  for _ in range(30):
   active=False
   for gpu in devices:
    status=STATE/f'holder_{gpu}.json'
    try:
     j=json.loads(status.read_text(encoding='utf-8'));active|=identity(j['pid'])==j['birth']
    except FileNotFoundError:pass
    except (OSError,ValueError,KeyError):active=True
   if not active:break
   time.sleep(.5)
  else:raise RuntimeError('Placeholder did not release GPU')
  yield
 finally:
  p.unlink(missing_ok=True)
  for lock in reversed(locks):lock.close()
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--devices',nargs='+',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 cmd=a.command[1:] if a.command[:1]==['--'] else a.command
 with gpu_lease(a.devices):raise SystemExit(subprocess.call(cmd))
