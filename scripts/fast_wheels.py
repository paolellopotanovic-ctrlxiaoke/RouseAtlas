"""Verified parallel range downloads of pinned torch runtime wheels."""
import concurrent.futures,hashlib,json,os,shutil,time
from pathlib import Path
import requests
from packaging.requirements import Requirement
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cache/wheels';OUT.mkdir(parents=True,exist_ok=True)
meta=json.loads((ROOT/'results/torch_pypi_metadata.json').read_text())
reqs=[('torch','2.5.1')]
for item in meta['info']['requires_dist']:
 r=Requirement(item)
 if r.name.startswith('nvidia-') or r.name=='triton':reqs.append((r.name,next(iter(r.specifier)).version))
old=ROOT/'tmp/pip-unpack-uwtor5yn'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def get_one(spec):
 name,version=spec;j=requests.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=45).json()
 files=[x for x in j['urls'] if x['filename'].endswith('.whl') and ('manylinux' in x['filename'] and 'x86_64' in x['filename']) and ('cp310' in x['filename'] or 'py3-none' in x['filename'])]
 if not files:raise ValueError(spec)
 item=files[0];p=OUT/item['filename'];expected=item['digests']['sha256']
 if p.exists() and digest(p)==expected:return str(p)
 candidate=old/p.name
 if candidate.exists() and candidate.stat().st_size==item['size'] and digest(candidate)==expected:
  shutil.copy2(candidate,p);print('reuse',p.name,flush=True);return str(p)
 chunk=8*1024**2;parts=[]
 def part(index):
  a=index*chunk;b=min(item['size'],a+chunk)-1;target=OUT/(p.name+f'.part{index}')
  if target.exists() and target.stat().st_size==b-a+1:return target
  for attempt in range(5):
   try:
    r=requests.get(item['url'],headers={'Range':f'bytes={a}-{b}'},timeout=(20,90));r.raise_for_status()
    if r.status_code!=206 or len(r.content)!=b-a+1:raise ValueError('incorrect range response')
    target.write_bytes(r.content);return target
   except Exception:
    if attempt==4:raise
    time.sleep(2**attempt)
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  parts=list(pool.map(part,range((item['size']+chunk-1)//chunk)))
 tmp=p.with_suffix('.partial')
 with tmp.open('wb') as f:
  for q in parts:
   with q.open('rb') as source:shutil.copyfileobj(source,f)
 if digest(tmp)!=expected:raise ValueError('SHA mismatch '+p.name)
 tmp.replace(p)
 for q in parts:q.unlink()
 print('verified',p.name,flush=True);return str(p)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 files=list(pool.map(get_one,reqs))
(ROOT/'results/fast_wheels.json').write_text(json.dumps({'status':'complete','files':files},indent=2))
