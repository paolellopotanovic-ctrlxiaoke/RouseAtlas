import copy
import tempfile
import unittest
from pathlib import Path
import torch
from rouseatlas.data import demo,load
from rouseatlas.engine import loss
from rouseatlas.model import Config,EnsemblePosterior

class FullChainMemory(unittest.TestCase):
    def test_strict_length_thresholds(self):
        model = EnsemblePosterior(Config(width=16))
        for length, domain, expected in ((640, False, False), (641, False, True),
                                         (384, True, False), (385, True, True),
                                         (512, False, False), (512, True, True)):
            self.assertEqual(model.use_fullchain_checkpoint(length, domain), expected)
        model.eval()
        self.assertFalse(model.use_fullchain_checkpoint(1496, False))
        model.train()
        with torch.no_grad():
            self.assertFalse(model.use_fullchain_checkpoint(1496, False))

    def test_recomputation_preserves_loss_and_every_parameter_gradient(self):
        torch.set_num_threads(2)
        devices = ['cpu'] + (['cuda:1'] if torch.cuda.is_available() else [])
        for device, task in ((d, t) for d in devices for t in (1, 2, 3)):
            with self.subTest(task=task, device=device), tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'data';demo(folder,task=task)
                sample=load(folder/'walk-0.npz',device,task=task)
                cfg=Config(width=16,loops=3,communicate=True,sequence='BFN',backbone=True)
                torch.manual_seed(41)
                baseline=EnsemblePosterior(cfg).to(device)
                saved=copy.deepcopy(baseline)
                baseline.activation_checkpoint_threshold=100000
                baseline.domain_activation_checkpoint_threshold=100000
                saved.activation_checkpoint_threshold=0
                saved.domain_activation_checkpoint_threshold=0
                results=[]
                for model in (baseline,saved):
                    torch.manual_seed(2026)
                    value=loss(model,sample,4,2,2026,context_mode='domain_ca' if task==3 else 'free')
                    value.backward();results.append(value.detach())
                torch.testing.assert_close(*results,rtol=0,atol=0)
                for (name,a),(_,b) in zip(baseline.named_parameters(),saved.named_parameters()):
                    self.assertEqual(a.grad is None,b.grad is None,name)
                    if a.grad is not None:
                        torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-6,msg=name)
