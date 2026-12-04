import concurrent.futures,hashlib,json,shutil,time
from pathlib import Path
import requests
root=Path(__file__).resolve().parents[1];dest=root/'.cache/models/esm2_t30_150M_UR50D';dest.mkdir(parents=True,exist_ok=True)
base='https://hf-mirror.com/facebook/esm2_t30_150M_UR50D/resolve/main/'
for name in ['config.json','special_tokens_map.json','tokenizer_config.json','vocab.txt']:
 r=requests.get(base+name,timeout=60);r.raise_for_status();(dest/name).write_bytes(r.content)
name='model.safetensors';url=base+name;head=requests.head(url,allow_redirects=True,timeout=60);head.raise_for_status();size=int(head.headers['content-length']);chunk=8*1024**2
# Hugging Face linked ETag is the LFS object SHA256, captured before redirect.
origin=requests.head(url,allow_redirects=False,timeout=60);expected=origin.headers.get('x-linked-etag','').strip('"')
def part(i):
 a=i*chunk;b=min(size,a+chunk)-1;p=dest/f'weights.part{i}'
 if p.exists() and p.stat().st_size==b-a+1:return p
 for attempt in range(5):
  try:
   r=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(30,120));r.raise_for_status()
   if r.status_code!=206 or len(r.content)!=b-a+1:raise ValueError('invalid range')
   p.write_bytes(r.content);return p
  except Exception:
   if attempt==4:raise
   time.sleep(2**attempt)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:parts=list(pool.map(part,range((size+chunk-1)//chunk)))
p=dest/name;h=hashlib.sha256()
with p.open('wb') as f:
 for q in parts:
  b=q.read_bytes();f.write(b);h.update(b)
if len(expected)==64 and h.hexdigest()!=expected:raise ValueError('ESM2 SHA256 mismatch')
for q in parts:q.unlink()
(root/'results/esm2_weights.json').write_text(json.dumps(dict(path=str(dest),bytes=size,sha256=h.hexdigest(),remote_sha256=expected,status='complete'),indent=2))
print('ESM2 weights ready',size,flush=True)
