"""Verify inference row chunking against the unchanged upstream model."""
import copy
import sys
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'external/IDPFold2')]
from idpfold2_memory import set_pair_chunking
from src.model.protein_transformer import ProteinTransformerAF3


class IDPFold2MemoryTests(unittest.TestCase):
    def test_chunking_keeps_masked_full_sequence_and_state_dict(self):
        cfg = OmegaConf.load(ROOT / 'external/IDPFold2/src/configs/inference.yaml')
        cfg.model.update(dict(nlayers=1, token_dim=48, pair_repr_dim=32, dim_cond=32,
            nheads=4, plm_out_dim=16, idx_emb_dim=16, t_emb_dim=16, n_experts=2))
        for length in (17, 73, 131):
            torch.manual_seed(2026)
            model = ProteinTransformerAF3(**cfg.model).eval()
            saved = {k: v.clone() for k, v in model.state_dict().items()}
            batch = dict(x_t=torch.randn(2, length, 3), mask=torch.ones(2, length, dtype=torch.bool),
                t=torch.tensor([.37, .7]), plm_emb=torch.randn(2, length, 1280),
                residue_type=torch.randint(0, 20, (2, length)), chains=torch.ones(2, length, dtype=torch.long))
            batch['mask'][1, -3:] = False
            batch['chains'][:, length//2:] = 2
            with torch.inference_mode():
                expected = model(copy.deepcopy(batch), force_moe_capacity=False)['coors_pred']
                set_pair_chunking(model, True)
                actual = model(copy.deepcopy(batch), force_moe_capacity=False)['coors_pred']
                set_pair_chunking(model, False)
                restored = model(copy.deepcopy(batch), force_moe_capacity=False)['coors_pred']
            torch.testing.assert_close(expected, actual, atol=5e-6, rtol=5e-6)
            torch.testing.assert_close(expected, restored, atol=0, rtol=0)
            self.assertEqual(actual.shape, (2, length, 3))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, saved[key], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
