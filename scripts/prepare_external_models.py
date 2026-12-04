"""Fetch official external sources and verified STARLING weights without leasing GPUs."""
import concurrent.futures
import hashlib
import io
import json
import shutil
import tarfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cache/models/starling'
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def weights(asset):
    dest = OUT / asset['name']
    expected = asset['digest'].removeprefix('sha256:')
    if dest.exists() and sha256(dest) == expected:
        return asset
    chunk = 8 * 1024**2
    # Resolve the release redirect once, then concurrently fetch bounded ranges.
    head = requests.get(asset['browser_download_url'], headers={'Range': 'bytes=0-0'}, timeout=(30, 90))
    head.raise_for_status()
    url = head.url

    def part(i):
        a = i * chunk
        b = min(asset['size'], a + chunk) - 1
        p = dest.with_name(dest.name + f'.part{i}')
        if p.exists() and p.stat().st_size == b - a + 1:
            return p
        for attempt in range(5):
            try:
                r = requests.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=(30, 120))
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != b - a + 1:
                    raise ValueError('Invalid range response')
                p.write_bytes(r.content)
                return p
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(part, range((asset['size'] + chunk - 1) // chunk)))
    temp = dest.with_suffix('.partial')
    with temp.open('wb') as f:
        for p in parts:
            with p.open('rb') as src:
                shutil.copyfileobj(src, f)
    if sha256(temp) != expected:
        raise ValueError('STARLING SHA256 mismatch')
    temp.replace(dest)
    for p in parts:
        p.unlink()
    print(json.dumps({'weights_verified': str(dest), 'bytes': asset['size']}), flush=True)
    return asset


def source(repo, name):
    dest = ROOT / 'external' / name
    if (dest / 'SOURCE.json').exists():
        return
    r = requests.get(f'https://api.github.com/repos/{repo}/commits/main', timeout=60)
    commit = r.json()['sha'] if r.ok else 'main'
    r = requests.get(f'https://codeload.github.com/{repo}/tar.gz/{commit}', timeout=(30, 180))
    if r.status_code == 404 and commit == 'main':
        commit = 'master'
        r = requests.get(f'https://codeload.github.com/{repo}/tar.gz/{commit}', timeout=(30, 180))
    r.raise_for_status()
    dest.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content), mode='r:gz') as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts or member.issym() or member.islnk():
                continue
            target = dest.joinpath(*parts).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError('Unsafe source archive')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as f:
                    shutil.copyfileobj(src, f)
    (dest / 'SOURCE.json').write_text(json.dumps({'repo': repo, 'commit': commit, 'archive_sha256': hashlib.sha256(r.content).hexdigest()}, indent=2))
    print(json.dumps({'source_ready': name, 'commit': commit}), flush=True)


def starling():
    r = requests.get('https://api.github.com/repos/idptools/starling/releases/tags/v2.0.0', timeout=60)
    r.raise_for_status()
    assets = [a for a in r.json()['assets'] if a['name'].endswith('.ckpt')]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        done = list(pool.map(weights, assets))
    (ROOT / 'results/starling_weights.json').write_text(json.dumps({'status': 'complete', 'assets': done}, indent=2))


if __name__ == '__main__':
    jobs = [('STARLING', starling), ('IDPFold2', lambda: source('Junjie-Zhu/IDPFold2', 'IDPFold2')),
            ('ProteinMPNN', lambda: source('dauparas/ProteinMPNN', 'ProteinMPNN'))]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as e:
                print(json.dumps({'prepare_failed': name, 'error': repr(e)}), flush=True)
