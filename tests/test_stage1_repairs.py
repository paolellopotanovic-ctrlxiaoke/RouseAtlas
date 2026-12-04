import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rouseatlas.benchmarks import baseline_polymer_descriptors, cmd_polymer
from rouseatlas.data import demo
from rouseatlas.model import RESIDUE_PARAMETERS, polymer_descriptors


class Stage1RepairTests(unittest.TestCase):
    def test_replicate_scores_require_sealed_reference_and_finite_ratios(self):
        import copy
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from stage1_validation import check_replicate_floor
        reference = {'by_length': {'all': {'proteins': 2,
            'metrics': {'rg_w1_A': {'mean': .5}}}}}
        correct = {'evaluated_proteins': 2, 'by_length': {'all': {'proteins': 2,
            'metrics': {'rg_w1_A': {'mean': 1., 'median': .8,
                'replicate_floor_mean': .5, 'ratio_to_floor': 2.}}}}}
        self.assertEqual(check_replicate_floor(correct, reference), [])
        for patch in ({'mean': float('nan')}, {'ratio_to_floor': 3.},
                      {'replicate_floor_mean': .25, 'ratio_to_floor': 4.}):
            bad = copy.deepcopy(correct)
            bad['by_length']['all']['metrics']['rg_w1_A'].update(patch)
            self.assertTrue(check_replicate_floor(bad, reference))
        bad = copy.deepcopy(correct)
        bad['by_length']['all']['proteins'] = 1
        self.assertTrue(check_replicate_floor(bad, reference))
        bad['by_length']['all']['metrics'].clear()
        self.assertTrue(check_replicate_floor(bad, reference))

    def test_frozen_oracle_view_does_not_collapse_duplicate_record_ids(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from oracle_targets import frozen_row
        rows = [dict(path=Path('samples/protein_d0.npz'), record_id='protein'),
                dict(path=Path('samples/protein_d1.npz'), record_id='protein')]
        target = dict(file='protein_d0.npz', record_id='protein')
        self.assertIs(frozen_row(rows, target), rows[0])
        self.assertIs(frozen_row(list(reversed(rows)), target), rows[0])
        with self.assertRaises(ValueError):
            frozen_row(rows[1:], target)
        with self.assertRaises(ValueError):
            frozen_row(rows + [rows[0]], target)
        with self.assertRaises(ValueError):
            frozen_row(rows, dict(file='protein_d0.npz', record_id='other'))

    def test_oracle_identity_uses_frozen_design(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from stage1_validation import check_oracle_identity
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.npz'
            target = dict(task=2, record_id='target', file=path.name,
                          manifest='frozen.csv', seed=2026)

            def save(sequence, seed):
                np.savez(path, ca_A=np.zeros((250, 3, 3)), sequence=sequence, seed=seed)
                path.with_suffix('.json').write_text(json.dumps({**target,
                    'seed': seed, 'sampled_sequence': sequence, 'frames': 250, 'platform': 'CUDA'}))

            save('ACD', 2026)
            self.assertEqual(check_oracle_identity(path, target, 'ACD'), [])
            # Archive and metadata agree with each other, but not the design.
            save('ACA', 2026)
            self.assertTrue(any('design' in e for e in check_oracle_identity(path, target, 'ACD')))
            save('ACD', 2027)
            self.assertTrue(any('seed' in e for e in check_oracle_identity(path, target, 'ACD')))

    def test_gpu_policy_survives_native_library_ascii_locale(self):
        import locale
        from unittest.mock import patch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        import gpu_lease
        previous = locale.setlocale(locale.LC_CTYPE)
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state/'policy.json').write_text(json.dumps({'placeholder_only_gpus':[1],
                'instruction':'GPU1持续占位，GPU0运行实验'}, ensure_ascii=False), encoding='utf-8')
            try:
                locale.setlocale(locale.LC_CTYPE, 'C')
                with patch.object(gpu_lease, 'STATE', state):
                    with gpu_lease.gpu_lease([0]):
                        self.assertEqual(len(list(state.glob('lease_*.json'))), 1)
                    self.assertFalse(list(state.glob('lease_*.json')))
                    with self.assertRaisesRegex(RuntimeError, 'reserved for placeholders'):
                        with gpu_lease.gpu_lease([1]):
                            self.fail('GPU1 was acquired')
            finally:
                locale.setlocale(locale.LC_CTYPE, previous)

    def test_probe_seed_independent_of_global_rng(self):
        from rouseatlas.probes import fit_linear_probe
        rng = torch.Generator().manual_seed(97)
        sets = {split: [(torch.randn(12, 5, generator=rng), torch.randn(12, 2, generator=rng))]
                for split in ('train', 'valid', 'test')}
        torch.manual_seed(12)
        a, ra = fit_linear_probe(sets, [str(i) for i in range(12)], 'albatross', None, 3, 2026)
        torch.manual_seed(9871)
        b, rb = fit_linear_probe(sets, [str(i) for i in range(12)], 'albatross', None, 3, 2026)
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], atol=0, rtol=0)
        self.assertEqual(ra, rb)

    def test_exact_descriptors_across_block_boundaries(self):
        rng = torch.Generator().manual_seed(12)
        props = torch.tensor(RESIDUE_PARAMETERS)
        for n in (1, 7, 257, 1028):
            probabilities = torch.softmax(torch.randn(n, 20, generator=rng), -1)
            torch.testing.assert_close(baseline_polymer_descriptors(probabilities, props),
                                       polymer_descriptors(probabilities, props), atol=2e-5, rtol=2e-5)

    def test_seven_observations_preserve_heldout_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'tier1'
            demo(folder)
            path = folder / 'walk-3.npz'
            with np.load(path) as d:
                raw = dict(d)
            raw['role'][:] = 2
            raw['role'][:7] = 0
            raw['role'][7:27] = 1
            raw['block'] = raw['role'].copy()
            np.savez(path, **raw)
            out = Path(tmp) / 'scores.jsonl'
            with contextlib.redirect_stdout(io.StringIO()):
                cmd_polymer(SimpleNamespace(manifest=folder/'manifest.csv', lt30_only=False,
                    task=1, kobs=8, slots=2, seed=2026, method='obs_bootstrap', out=out))
            rec = json.loads(out.read_text())
            self.assertEqual(rec['actual_kobs'], 7)
            self.assertEqual(rec['requested_kobs'], 8)
            self.assertEqual(len(rec['observation_ids']), 7)
            self.assertTrue(set(rec['observation_ids']).issubset(set(raw['frame_id'][:7])))

    def test_long_chain_periodic_initialization_has_no_overlaps(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from oracle_simulation import initial_positions
        for n in (501, 1028, 1496):
            xyz, _ = initial_positions(n, 200.)
            np.testing.assert_allclose(np.linalg.norm(np.diff(xyz, axis=0), axis=1), .38, atol=1e-10)
            delta = xyz[:, None] - xyz[None]
            delta -= 200 * np.round(delta / 200)
            distance = np.linalg.norm(delta, axis=-1)
            distance[np.abs(np.arange(n)[:, None] - np.arange(n)[None]) <= 1] = np.inf
            self.assertGreater(distance.min(), .7)


if __name__ == '__main__':
    unittest.main()
