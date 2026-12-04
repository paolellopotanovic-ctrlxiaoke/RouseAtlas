"""Download only the V4.5 release, validating remote sizes and hashes."""
import concurrent.futures, hashlib, json, os, time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
RESULT=ROOT/'results'
BASE='https://modelscope.cn/api/v1/datasets/xinshixiaojie/idr/repo'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def download(row):
 p=DATA/row['Path'];p.parent.mkdir(parents=True,exist_ok=True)
 for attempt in range(5):
  try:
   if p.exists() and p.stat().st_size==row['Size'] and sha(p)==row['Sha256']:return dict(path=row['Path'],bytes=row['Size'],status='verified_existing')
   tmp=p.with_name(p.name+'.partial')
   with requests.get(BASE,params={'Revision':'master','FilePath':row['Path']},stream=True,timeout=(30,120)) as r:
    r.raise_for_status()
    with tmp.open('wb') as f:
     for b in r.iter_content(4*1024*1024):f.write(b)
   if tmp.stat().st_size!=row['Size'] or sha(tmp)!=row['Sha256']:raise ValueError('size/hash mismatch')
   tmp.replace(p)
   return dict(path=row['Path'],bytes=row['Size'],status='downloaded_verified')
  except Exception:
   if attempt==4:raise
   time.sleep(min(30,2**attempt))
def main():
 RESULT.mkdir(exist_ok=True)
 j=requests.get(BASE+'/tree',params=dict(Revision='master',Root='ROUSEATLAS_V45',Recursive='true',PageSize=1000),timeout=60).json()
 if j['Code']!=200:raise RuntimeError(j)
 rows=j['Data']['Files']
 if len(rows)!=j['Data']['TotalCount']:raise RuntimeError('Remote listing truncated')
 (RESULT/'remote_tree.json').write_text(json.dumps(j,indent=2))
 rows=[r for r in rows if r['Type']=='blob']
 assert all(r['Path'].startswith('ROUSEATLAS_V45/') and '..' not in Path(r['Path']).parts for r in rows)
 rows.sort(key=lambda r:r['Size'])
 print(json.dumps(dict(event='start',files=len(rows),bytes=sum(r['Size'] for r in rows))),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for i,r in enumerate(pool.map(download,rows),1):
   with (RESULT/'download_files.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   print(f"{i}/{len(rows)} {r['path']} {r['status']}",flush=True)
 (RESULT/'00_download.json').write_text(json.dumps(dict(status='complete',files=len(rows),bytes=sum(r['Size'] for r in rows)),indent=2))
if __name__=='__main__':main()
