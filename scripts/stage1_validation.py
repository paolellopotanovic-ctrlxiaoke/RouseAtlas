"""Identity-level completion checks for the frozen mandatory stage-1 matrix."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def check_replicate_floor(result, reference):
    """Check reported model errors and ratios against the sealed reference."""
    errors = []
    try:
        expected = reference['by_length']
        if result['evaluated_proteins'] != expected['all']['proteins']:
            errors.append('replicate protein count mismatch')
        if set(result['by_length']) != set(expected):
            errors.append('replicate length strata mismatch')
        for band, group in expected.items():
            actual = result['by_length'][band]
            if actual['proteins'] != group['proteins']:
                errors.append('replicate stratum count mismatch: ' + band)
            if set(actual['metrics']) != set(group['metrics']):
                errors.append('replicate metric identities mismatch: ' + band)
            for metric, ref in group['metrics'].items():
                value = actual['metrics'][metric]
                keys = ('mean', 'median', 'replicate_floor_mean', 'ratio_to_floor')
                if not all(type(value[k]) in (int, float) and math.isfinite(value[k])
                           and value[k] >= 0 for k in keys):
                    errors.append('invalid replicate metric: ' + band + '/' + metric)
                    continue
                if not math.isclose(value['replicate_floor_mean'], ref['mean'], rel_tol=1e-12, abs_tol=1e-12):
                    errors.append('replicate sealed reference mismatch: ' + band + '/' + metric)
                if not math.isclose(value['ratio_to_floor'], value['mean']/ref['mean'], rel_tol=1e-9, abs_tol=1e-12):
                    errors.append('replicate ratio mismatch: ' + band + '/' + metric)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append('invalid replicate score structure: ' + repr(exc))
    return errors


def check_oracle_identity(path, target, designed_sequence, observation_ids=None):
    """Check a saved trajectory against the frozen target and design, not itself."""
    path = Path(path)
    errors = []
    metadata = path.with_suffix('.json')
    if not metadata.exists():
        return ['missing oracle metadata: ' + str(path)]
    try:
        meta = json.loads(metadata.read_text())
        for key in ('task', 'record_id', 'file', 'manifest', 'seed'):
            if meta.get(key) != target[key]:
                errors.append('oracle metadata mismatch ' + key + ': ' + str(path))
        if meta.get('sampled_sequence') != designed_sequence:
            errors.append('oracle design sequence mismatch: ' + str(path))
        if observation_ids is not None and meta.get('observation_frame_ids') != observation_ids:
            errors.append('oracle frozen observation view mismatch: ' + str(path))
        if meta.get('frames') != 250 or meta.get('platform') != 'CUDA':
            errors.append('oracle simulation protocol mismatch: ' + str(path))
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if str(archive['sequence']) != designed_sequence or int(archive['seed']) != target['seed']:
                    errors.append('oracle archive design/seed mismatch: ' + str(path))
    except (KeyError, ValueError, OSError) as exc:
        errors.append('invalid oracle identity: ' + str(path) + ': ' + repr(exc))
    return errors


def validate_stage1(root):
    root = Path(root)
    out = root / 'results/phase1'
    protocol = root / 'results/benchmark_protocol'
    jobs = json.loads((protocol / 'jobs.json').read_text())
    targets = list(csv.DictReader((protocol / 'targets_full_chain_coverage.csv').open()))
    errors = []

    def expect(condition, message):
        if not condition:
            errors.append(message)

    noise_source = root/'data/ROUSEATLAS_V45/replicates_100/replicate_noise_baseline.json'
    noise_copy = protocol/'replicate_noise_baseline.json'
    expect(hashlib.sha256(noise_source.read_bytes()).hexdigest() ==
           hashlib.sha256(noise_copy.read_bytes()).hexdigest(), 'Frozen replicate reference changed')
    noise_reference = json.loads(noise_source.read_text())

    def check_ids(path, expected, key, label):
        if not path.exists():
            errors.append(label + ': missing ' + str(path.relative_to(root)))
            return []
        try:
            records = read_jsonl(path)
            ids = [r[key] for r in records]
            expect(len(ids) == len(set(ids)) and set(ids) == expected, label + ': target identities mismatch')
            return records
        except (KeyError, ValueError) as exc:
            errors.append(label + ': ' + repr(exc))
            return []

    def check_ensemble(path, length, frames, sequence=None, seed=None):
        if not path.exists():
            errors.append('Missing ensemble: ' + str(path.relative_to(root)))
            return
        try:
            with np.load(path, allow_pickle=False) as archive:
                coords = archive['ca_A']
                expect(coords.shape == (frames, length, 3) and np.isfinite(coords).all(),
                       'Invalid full-chain ensemble: ' + str(path.relative_to(root)))
                if sequence is not None:
                    expect(str(archive['sequence']) == sequence, 'Sequence mismatch: ' + str(path.relative_to(root)))
                if seed is not None:
                    expect(int(archive['seed']) == seed, 'Seed mismatch: ' + str(path.relative_to(root)))
        except (KeyError, ValueError, OSError) as exc:
            errors.append(str(path.relative_to(root)) + ': ' + repr(exc))

    for manifest, expected in json.loads((protocol / 'scope.json').read_text())['manifest_hashes'].items():
        path = root / 'data/ROUSEATLAS_V45' / manifest
        expect(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Frozen source manifest changed: ' + manifest)

    for job in jobs:
        if job['kind'] not in ('polymer', 'probe'):
            continue
        label = job['id']
        marker = out / (label + '.complete.json')
        if not marker.exists():
            errors.append(label + ': no success marker')
            continue
        expect(json.loads(marker.read_text()).get('returncode') == 0, label + ': nonzero returncode')
        if job['kind'] == 'polymer':
            expected = {Path(r['path']).name for r in targets if r['view'] == job['view'] and r['scope'] == job['scope']}
            check_ids(out / (label + '.jsonl'), expected, 'file', label)
            summary = out / (label + '.summary.json')
            expect(summary.exists() and json.loads(summary.read_text()).get('samples') == len(expected), label + ': incomplete summary')
        else:
            p = out / (label + '.json')
            if not p.exists():
                errors.append(label + ': missing probe score')
                continue
            result = json.loads(p.read_text())
            expect(result.get('initialization_protocol') == 'seeded_cpu_linear_v1', label + ': probe initialization not reproducible')
            expect(result.get('baseline') == job['method'] and result.get('lt30_only') == (job['scope'] == 'lt30'), label + ': scope/method mismatch')
            expect(bool(result.get('family_metrics_per_target')) if job['view'] == 'albatross'
                   else all(k in result for k in ('test_pu_risk', 'positive_vs_unlabeled_auroc', 'positive_vs_unlabeled_average_precision')),
                   label + ': required probe metrics missing')

    for method in ('STARLING', 'IDPFold2'):
        for view in ('task1', 'task3_alphaflex', 'tier1_allatom'):
            expected_seeds = {}
            if method == 'IDPFold2':
                from rouseatlas.benchmarks import select_test_rows
                manifest = next(j['manifest'] for j in jobs if j['kind'] == 'external_ensemble'
                                and j['method'] == method and j['view'] == view)
                _, ordered_rows, _ = select_test_rows(root/'data/ROUSEATLAS_V45'/manifest)
                expected_seeds = {r['path'].name: 2026+i for i, r in enumerate(ordered_rows)}
            for scope in ('lt40', 'lt30'):
                rows = [r for r in targets if r['view'] == view and r['scope'] == scope]
                if method == 'STARLING':
                    rows = [r for r in rows if r['starling_supported'].lower() in ('true', '1')]
                expected = {Path(r['path']).name for r in rows}
                records = check_ids(out / method / view / (scope + '.jsonl'), expected, 'file', f'{method}/{view}/{scope}')
                expect(all(r.get('lt30_only') == (scope == 'lt30') and r.get('cell_id') == method for r in records),
                       f'{method}/{view}/{scope}: method/scope mismatch')
            for r in [r for r in targets if r['view'] == view and r['scope'] == 'lt40']:
                if method == 'STARLING' and r['starling_supported'].lower() not in ('true', '1'):
                    continue
                predpath = out / method / view / 'predictions' / Path(r['path']).name
                sequence = None
                if predpath.exists():
                    with np.load(root/'data/ROUSEATLAS_V45'/r['path'], allow_pickle=False) as source:
                        from rouseatlas.model import ALPHABET
                        sequence = ''.join(ALPHABET[int(i)] for i in source['seq_target'])
                check_ensemble(predpath, int(r['full_chain_length']), 8, sequence,
                               expected_seeds.get(Path(r['path']).name))
        replicate_rows = read_jsonl(root / 'data/ROUSEATLAS_V45/replicates_100/replicate_manifest.jsonl')
        for i, r in enumerate(replicate_rows):
            check_ensemble(out/method/'holdouts/replicate'/(r['record_id']+'.npz'), len(r['sequence']), 32,
                           r['sequence'], 2026+i if method == 'IDPFold2' else None)
        floor = next((p for p in [out/method/'holdouts/replicate_floor.json', out/method/'holdouts/replicate-floor.json'] if p.exists()), None)
        expect(floor is not None and json.loads(floor.read_text()).get('evaluated_proteins') == 100, method + ': replicate score coverage !=100')
        if floor is not None:
            errors.extend(method + ': ' + error for error in
                          check_replicate_floor(json.loads(floor.read_text()), noise_reference))
        wet = out / method / 'holdouts/wetlab.json'
        if not wet.exists():
            errors.append(method + ': missing wetlab scores')
        else:
            result = json.loads(wet.read_text())
            ped = read_jsonl(root / 'data/ROUSEATLAS_V45/wetlab_priority/ped_manifest.jsonl')
            expect({r['ensemble_id'] for r in result['ped_ensembles']} == {r['ensemble_id'] for r in ped}, method + ': PED identity mismatch')
            count = result.get('saxs_summary', {}).get('all_eligible_xray', {}).get('curves', 0)
            missing = result.get('missing_predictions', [])
            expect(count + len([r for r in missing if r['kind'] == 'SAXS']) == 75, method + ': SAXS coverage mismatch')
            expect(not missing or method == 'STARLING' and all(r['length'] > 380 for r in missing), method + ': unresolved supported wetlab targets')
            for i, r in enumerate(ped):
                check_ensemble(out/method/'holdouts/wetlab'/(r['ensemble_id'].replace('::', '_')+'.npz'),
                               len(r['sequence']), 32, r['sequence'],
                               2026+len(replicate_rows)+i if method == 'IDPFold2' else None)
            wetdir = root / 'data/ROUSEATLAS_V45/wetlab_priority'
            annotations = {r['accession']:r['sequence'] for r in read_jsonl(wetdir/'saxs_annotations.jsonl') if r.get('sequence')}
            saxs_rows = [r for r in read_jsonl(wetdir/'saxs_scoring_manifest.jsonl')
                         if r.get('eligible_for_s01_xray_scoring') and r['accession'] in annotations]
            for i, r in enumerate(saxs_rows):
                seq = annotations[r['accession']]
                if method == 'STARLING' and len(seq) > 380:
                    continue
                check_ensemble(out/method/'holdouts/wetlab'/(r['accession']+'.npz'), len(seq), 32, seq,
                               2026+len(replicate_rows)+len(ped)+i if method == 'IDPFold2' else None)

    oracle_targets = json.loads((protocol / 'oracle_targets.json').read_text())
    from oracle_targets import frozen_row
    from rouseatlas.benchmarks import select_test_rows
    from rouseatlas.data import load, draw
    import torch
    oracle_rows = {}
    observation_ids = {}
    for target in oracle_targets:
        manifest = target['manifest']
        if manifest not in oracle_rows:
            oracle_rows[manifest] = select_test_rows(root/'data/ROUSEATLAS_V45'/manifest)[1]
        source = frozen_row(oracle_rows[manifest], target)
        sample = load(source['path'], 'cpu', task=target['task'])
        ids, _, _ = draw(sample, min(8, int((sample['role'] == 0).sum())), 8,
                         torch.Generator().manual_seed(target['seed']))
        observation_ids[(target['task'], target['record_id'])] = sample['frame_id'][ids].tolist()
    designs_by_method = {}
    for method, filename in (('composition_prior', 'composition_prior_designs.jsonl'),
                             ('CA-ProteinMPNN', 'ProteinMPNN_designs.jsonl'),
                             ('ESM-IF1', 'ESM_IF1_designs.jsonl')):
        path = out / 'oracle' / filename
        records = read_jsonl(path) if path.exists() else []
        identities = [(r['task'], r['record_id']) for r in records]
        expect(len(identities) == len(set(identities)) and set(identities) ==
               {(r['task'], r['record_id']) for r in oracle_targets}, filename + ': missing/duplicate designed targets')
        designs_by_method[method] = {(r['task'], r['record_id']):
            r.get('sampled_sequence', r.get('designed_sequence')) for r in records}
        for record in records:
            expect(record.get('observation_frame_ids') == observation_ids.get((record['task'], record['record_id'])),
                   filename + ': frozen observation view mismatch ' + record['file'])
    for method in ('composition_prior', 'CA-ProteinMPNN', 'ESM-IF1'):
        for task in (2, 3):
            wanted = [r for r in oracle_targets if r['task'] == task]
            for r in wanted:
                dest = out / 'oracle' / method / f'task{task}' / r['file']
                meta = dest.with_suffix('.json')
                expect(meta.exists() and json.loads(meta.read_text()).get('frames') == 250,
                       f'{method}/task{task}: incomplete metadata {r["record_id"]}')
                if meta.exists():
                    seq = json.loads(meta.read_text())['sampled_sequence']
                    check_ensemble(dest, len(seq), 250, seq)
                    expected_sequence = designs_by_method[method].get((task, r['record_id']))
                    expect(isinstance(expected_sequence, str) and bool(expected_sequence),
                           f'{method}/task{task}: missing design sequence {r["record_id"]}')
                    if expected_sequence:
                        errors.extend(check_oracle_identity(dest, r, expected_sequence,
                                      observation_ids[(task, r['record_id'])]))
            for scope in ('lt40', 'lt30'):
                expected = {r['file'] for r in wanted if scope == 'lt40' or r['lt30']}
                p = out / 'oracle' / f'{method}_task{task}_{scope}.json'
                if not p.exists():
                    errors.append(str(p.relative_to(root)) + ': missing oracle scores')
                    continue
                result = json.loads(p.read_text())
                expect(result.get('target_view_protocol') == 'frozen_filename_v1',
                       p.name + ': exact frozen target view not verified')
                actual = [r['file'] for r in result['records']]
                expect(len(actual) == len(set(actual)) and set(actual) == expected,
                       p.name + ': oracle target identities mismatch')
                expect(all(r.get('lt30_only') == (scope == 'lt30') for r in result['records']),
                       p.name + ': oracle scope labels mismatch')
                required = ('oracle_rg_w1', 'oracle_ree_w1', 'oracle_mean_distance_mae', 'scd_mae', 'shd_mae')
                expect(all(k in result['summary']['metrics'] for k in required),
                       p.name + ': required metrics missing')
                expect(all(isinstance(rec.get(k), (int, float)) and math.isfinite(rec[k])
                           for rec in result['records'] for k in required),
                       p.name + ': required per-target metrics missing/nonfinite')
    errors.extend('Unresolved failure: ' + str(p.relative_to(root)) for p in out.rglob('*.failure.json'))
    return {'complete': not errors, 'errors': errors}
