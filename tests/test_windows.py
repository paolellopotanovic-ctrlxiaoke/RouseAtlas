import tempfile
import unittest
from pathlib import Path
import torch
from rouseatlas.data import demo, load
from rouseatlas.windows import training_window, window_starts


class TrainingWindows(unittest.TestCase):
    def test_tail_and_overlap_cover_every_residue(self):
        starts = window_starts(1496, 512, 128)
        covered = torch.zeros(1496, dtype=torch.bool)
        for start in starts:
            covered[start:start + 512] = True
        self.assertTrue(covered.all())
        self.assertEqual(starts[-1] + 512, 1496)

    def test_axes_and_roles_remain_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo(Path(tmp) / 'data', task=2)
            s = load(Path(tmp) / 'data/walk-0.npz', 'cpu', task=2)
            size = len(s['seq_target']) - 4
            view = training_window(s, size, 2, 7, task=2, start=2)
            for key in ('weights', 'role', 'block', 'frame_id'):
                self.assertIs(view[key], s[key])
            torch.testing.assert_close(view['seq_target'], s['seq_target'][2:2 + size])
            torch.testing.assert_close(view['ca'], s['ca'][:, 2:2 + size])
            torch.testing.assert_close(view['residue_index'], torch.arange(2, 2 + size))
            self.assertEqual(len(s['seq_target']), size + 4)
            repeated = training_window(s, size, 2, 7, task=2)
            torch.testing.assert_close(repeated['ca'], training_window(s, size, 2, 7, task=2)['ca'])

    def test_domain_views_keep_independent_reference_and_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo(Path(tmp) / 'data', task=3)
            s = load(Path(tmp) / 'data/walk-0.npz', 'cpu', task=3)
            size = len(s['seq_target']) - 1
            view = training_window(s, size, 2, 7, task=3)
            start = int(view['window_start'])
            self.assertTrue((view['region_id'] > 0).any())
            self.assertTrue((view['region_id'] == 0).any())
            torch.testing.assert_close(torch.cdist(view['ca'], view['ca']),
                torch.cdist(s['ca'][:, start:start + size], s['ca'][:, start:start + size]), rtol=1e-4, atol=1e-4)
            # Changing target trajectory frames never changes the independent template.
            changed = dict(s); changed['ca'] = s['ca'] + torch.randn_like(s['ca'])
            again = training_window(changed, size, 2, 7, task=3, start=start)
            torch.testing.assert_close(view['template'], again['template'])
            ca = view['bb_ncaco'][..., 1, :]
            torch.testing.assert_close(ca, view['ca'], rtol=1e-4, atol=1e-4)

    def test_short_chains_stay_unchanged(self):
        s = {'seq_target': torch.zeros(16, dtype=torch.long)}
        self.assertIs(training_window(s, 384, 128, 1), s)
