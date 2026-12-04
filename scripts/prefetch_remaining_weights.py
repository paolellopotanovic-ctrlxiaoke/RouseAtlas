"""Download reachable official weights independently of blocked IDPFold2."""
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / '.cache/torch/hub/checkpoints'
DEST.mkdir(parents=True, exist_ok=True)


def fetch(name, url, dest=DEST):
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    receipt = path.with_suffix(path.suffix + '.receipt.json')
    if path.exists() and receipt.exists():
        return json.loads(receipt.read_text())
    r = requests.get(url, headers={'Range': 'bytes=0-0'}, timeout=(20, 60))
    r.raise_for_status()
    content_range = r.headers.get('content-range')
    if not content_range:
        size = len(r.content)
        path.write_bytes(r.content)
    else:
        size = int(content_range.split('/')[-1])
        chunk = 8 * 1024**2
        resolved = r.url

        def part(i):
            a = i * chunk
            b = min(size, a + chunk) - 1
            p = dest / (name + f'.part{i}')
            if p.exists() and p.stat().st_size == b - a + 1:
                return p
            for attempt in range(5):
                try:
                    q = requests.get(resolved, headers={'Range': f'bytes={a}-{b}'}, timeout=(20, 90))
                    q.raise_for_status()
                    if q.status_code != 206 or len(q.content) != b - a + 1:
                        raise ValueError('Invalid weight range')
                    p.write_bytes(q.content)
                    return p
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            parts = list(pool.map(part, range((size + chunk - 1) // chunk)))
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as f:
            for p in parts:
                with p.open('rb') as source:
                    shutil.copyfileobj(source, f)
        tmp.replace(path)
        for p in parts:
            p.unlink()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    info = {'name': name, 'url': url, 'bytes': size, 'sha256': h.hexdigest(),
            'integrity': 'range lengths checked; local SHA256 recorded; no publisher checksum supplied'}
    receipt.write_text(json.dumps(info, indent=2))
    print(json.dumps({'event': 'weights_saved', **info}), flush=True)
    return info


if __name__ == '__main__':
    base = 'https://dl.fbaipublicfiles.com/fair-esm/'
    jobs = [
        ('esm_if1_gvp4_t16_142M_UR50.pt', base + 'models/esm_if1_gvp4_t16_142M_UR50.pt', DEST),
        ('esm2_t33_650M_UR50D.pt', base + 'models/esm2_t33_650M_UR50D.pt', DEST),
        ('esm2_t33_650M_UR50D-contact-regression.pt', base + 'regression/esm2_t33_650M_UR50D-contact-regression.pt', DEST),
        ('checkpoint.ckpt', 'https://hf-mirror.com/microsoft/bioemu/resolve/main/checkpoints/bioemu-v1.1/checkpoint.ckpt', ROOT / '.cache/models/bioemu-v1.1'),
        ('config.yaml', 'https://hf-mirror.com/microsoft/bioemu/resolve/main/checkpoints/bioemu-v1.1/config.yaml', ROOT / '.cache/models/bioemu-v1.1'),
    ]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(json.dumps({'event': 'download_failed', 'error': repr(e)}), flush=True)
