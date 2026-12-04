"""Fetch the user-supplied EMA mirror and verify both hosting and upstream hashes."""
import hashlib
import json
from pathlib import Path

import requests

from prefetch_remaining_weights import fetch

ROOT = Path(__file__).resolve().parents[1]
NAME = 'IDPFold2_ema_0.999_260114.pth'
REMOTE = 'weights/IDPFold2/' + NAME
BASE = 'https://modelscope.cn/api/v1/datasets/xinshixiaojie/idr/repo'
DEST = ROOT / '.cache/models/IDPFold2'

if __name__ == '__main__':
    r = requests.get(BASE + '/tree', params={'Revision': 'master', 'Root': 'weights/IDPFold2',
                     'Recursive': 'true', 'PageSize': 100}, timeout=60)
    r.raise_for_status()
    meta = r.json()
    row = next(x for x in meta['Data']['Files'] if x['Path'] == REMOTE)
    revision = row['Revision']
    url = requests.Request('GET', BASE, params={'Revision': revision, 'FilePath': REMOTE}).prepare().url
    fetch(NAME, url, DEST)
    path = DEST / NAME
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            sha.update(chunk)
            md5.update(chunk)
    assert path.stat().st_size == row['Size'], 'ModelScope size mismatch'
    assert sha.hexdigest() == row['Sha256'], 'ModelScope SHA256 mismatch'
    assert md5.hexdigest() == '2b17b791758aa71e434a5d5f71bb6ce1', 'Official Zenodo MD5 mismatch'
    report = {'status': 'verified', 'repo_type': 'dataset', 'repo_id': 'xinshixiaojie/idr',
              'remote_path': REMOTE, 'revision': revision, 'local_path': str(path),
              'bytes': path.stat().st_size, 'sha256': sha.hexdigest(), 'official_md5': md5.hexdigest()}
    (ROOT / 'results/idpfold2_weights.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
