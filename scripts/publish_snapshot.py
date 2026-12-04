"""Archive a committed snapshot and upload it to an additive dataset directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import importlib.metadata
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def prepare(meta):
    stamp = meta['stamp']
    public, detail = Path(meta['public']), Path(meta['detail'])
    upload = ROOT/'tmp/publish'/stamp/'upload'
    upload.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tracked = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'rouseatlas', 'scripts', 'tests',
                              'docs', 'reports', 'README.md', 'environment.sh'], cwd=ROOT)
    if tracked.returncode:
        raise RuntimeError('Commit tracked code and snapshot changes before archiving')
    subprocess.run(['git', 'archive', '--format=tar.gz', '--prefix=RouseAtlas/',
                    '--output='+str(upload/'rouseatlas_code.tar.gz'), commit], cwd=ROOT, check=True)
    with tarfile.open(upload/'completed_benchmark_details.tar.gz', 'w:gz') as archive:
        archive.add(detail, arcname='completed_benchmark_details')
    # Keep finished predictions and MD trajectories alongside their score tables.
    # Active IDPFold2 outputs and intermediate files are deliberately outside
    # these two verified, completed method directories.
    for receipt, status in [('starling_all_scores_verified.json', 'verified_scores_and_coverage'),
                            ('oracle_all_complete_verified.json', 'verified_all_48_exact_frozen_views_and_both_scope_scores')]:
        if json.loads((public/receipt).read_text())['status'] != status:
            raise RuntimeError('Missing completed-method validation: '+receipt)
    artifacts = []
    for folder in ('phase1/STARLING', 'phase1/oracle'):
        for path in (ROOT/'results'/folder).rglob('*'):
            if path.is_file() and path.suffix in ('.npz', '.json', '.jsonl', '.pdb') and '.part.' not in path.name:
                artifacts.append(path)
    with tarfile.open(upload/'completed_ensembles.tar.gz', 'w:gz', compresslevel=1) as archive:
        for path in sorted(artifacts):
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    source = {'python_packages': sorted(f'{p.metadata["Name"]}=={p.version}'
                                      for p in importlib.metadata.distributions()),
              'third_party_commits': {}}
    for path in sorted((ROOT/'external').iterdir()):
        if (path/'.git').exists():
            source['third_party_commits'][path.name] = subprocess.check_output(
                ['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    (upload/'runtime_provenance.json').write_text(json.dumps(source, indent=2)+'\n')
    for name in ('README.md', '01_benchmark_scores.csv', '01_benchmark_leaderboard.md'):
        shutil.copy2(public/name, upload/name)
    manifest = dict(snapshot=stamp, git_commit=commit, stage1_complete=False,
                    snapshot_status_time=meta['snapshot_status_time'],
                    github='https://github.com/paolellopotanovic-ctrlxiaoke/RouseAtlas',
                    modelscope_repo='xinshixiaojie/idr', repo_type='dataset',
                    path_in_repo='results/RouseAtlas/'+stamp)
    (upload/'publication.json').write_text(json.dumps(manifest, indent=2)+'\n')
    checks = []
    for path in sorted(upload.iterdir()):
        if path.is_file() and path.name != 'SHA256SUMS':
            checks.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name)
    (upload/'SHA256SUMS').write_text('\n'.join(checks)+'\n')
    return upload, manifest


def upload_existing(meta):
    from modelscope_hub import HubApi
    upload = ROOT/'tmp/publish'/meta['stamp']/'upload'
    manifest = json.loads((upload/'publication.json').read_text())
    for line in (upload/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if hashlib.sha256((upload/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Archive checksum mismatch: '+name)
    token = os.environ.get('MODELSCOPE_API_TOKEN') or os.environ.get('MODELSCOPE_TOKEN')
    api = HubApi(token=token) if token else HubApi()
    api.whoami()  # Fail before any writes when credentials are missing.
    result = api.upload_folder(repo_id=manifest['modelscope_repo'], repo_type='dataset',
        folder_path=upload, path_in_repo=manifest['path_in_repo'],
        commit_message='Archive RouseAtlas completed benchmarks '+meta['stamp'],
        max_workers=4, disable_tqdm=True, sync_remote_repo=False,
        tracker_path=ROOT/'.cache/modelscope'/('publish_'+meta['stamp']+'.json'))
    receipt = dict(status='uploaded', updated=datetime.now(timezone.utc).isoformat(),
                   publication=manifest, result=result)
    (ROOT/'results/modelscope_publication.json').write_text(json.dumps(receipt, indent=2, default=str)+'\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'upload'])
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.snapshot.read_text())
    if args.action == 'prepare':
        folder, manifest = prepare(metadata)
        print(json.dumps(dict(status='prepared', folder=str(folder), publication=manifest)))
    else:
        try:
            print(json.dumps(upload_existing(metadata), default=str))
        except Exception as error:
            # SDK exceptions can include HTTP headers; do not print their content.
            print(json.dumps(dict(status='upload_failed', error_type=type(error).__name__)))
            raise SystemExit(1)
