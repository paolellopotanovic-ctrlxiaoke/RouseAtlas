"""Checkpoint-compatible v1 inference."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import center
from .model import ALPHABET, Block


class LegacyPosterior(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % 8 or min(cfg.core, cfg.loops) < 1:
            raise ValueError(
                "width must be divisible by 8; core and loops must be positive"
            )
        self.cfg = cfg
        d = cfg.width
        self.seq = nn.Embedding(20, d)
        self.source = nn.Embedding(4, d)
        self.obs = nn.Linear(6, d)
        self.pairs = nn.Linear(60, d)
        self.sep = nn.Linear(1, d)
        self.phys = nn.Linear(3, d, bias=False)
        self.register_buffer(
            "props",
            torch.tensor(
                [
                    [float(aa in "KR") - float(aa in "DE"), hyd, volume / 200]
                    for aa, hyd, volume in zip(
                        ALPHABET,
                        [
                            1.8,
                            2.5,
                            -3.5,
                            -3.5,
                            2.8,
                            -0.4,
                            -3.2,
                            4.5,
                            -3.9,
                            3.8,
                            1.9,
                            -3.5,
                            -1.6,
                            -3.5,
                            -4.5,
                            -0.8,
                            -0.7,
                            4.2,
                            -0.9,
                            -1.3,
                        ],
                        [
                            88.6,
                            108.5,
                            111.1,
                            138.4,
                            189.9,
                            60.1,
                            153.2,
                            166.7,
                            168.6,
                            166.7,
                            162.9,
                            114.1,
                            112.7,
                            143.8,
                            173.4,
                            89,
                            116.1,
                            140,
                            227.8,
                            193.6,
                        ],
                    )
                ]
            ),
        )
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.core))
        self.local = nn.Linear(17, d)
        self.micro_conv = nn.Conv1d(d, d, 3, padding=1)
        self.clock = nn.Linear(3, 2 * d)
        self.lowrank = nn.Linear(d, 64)
        self.back = nn.Linear(2 * d, d)
        self.back_pair = nn.Linear(d, d)
        self.step = nn.Linear(d, 17)
        self.stats = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2), nn.Softplus())

    def forward(self, seq, source, observation, xt, t, return_features=False):
        node, pair = observation
        n = seq.numel()
        pos = torch.arange(n, device=seq.device)
        h = self.seq(seq) + (
            self.source(source.clamp(max=3)) * (source != 4)
            if source is not None
            else 0
        )
        anchor = self.obs(node)
        zanchor = self.pairs(pair)
        z = self.sep((pos[:, None] - pos).abs().float().log1p()[..., None])
        if self.cfg.physics:
            props = self.props[seq]
            z = z + self.phys(props[:, None] * props[None, :])
        gate = pair[..., 59:60] / (pair[..., 59:60] + node[:, 5, None, None] + 1e-6)
        h = h + anchor * (node[:, 4:5] > 0)
        clock = torch.stack((t, t.sin(), t.cos()))
        offsets = torch.arange(-8, 9, device=seq.device)
        ix = pos[:, None] + offsets
        valid = (ix >= 0) & (ix < n)
        ix = ix.clamp(0, n - 1)
        delta = (xt[:, ix] - xt[:, :, None]) * valid[None, :, :, None]
        lengths = delta.float().square().sum(-1).clamp_min(1e-8).sqrt()
        local = self.local(lengths.log1p())
        outputs = []
        micro = local
        for _ in range(self.cfg.loops):
            if self.cfg.communicate:
                feedback = self.back(
                    torch.cat((micro.mean(0), micro.var(0, unbiased=False)), -1)
                )
                h = h + feedback
                z = z + self.back_pair(feedback[:, None] * feedback[None, :])
            z = (1 - gate) * z + gate * zanchor
            for block in self.blocks:
                h, z = block(h, z, clock)
            u, v = self.lowrank(z.mean(1)).chunk(2, -1)
            weights = (u[:, None] * v[ix]).sum(-1) / math.sqrt(32)
            scale, shift = self.clock(clock).chunk(2, -1)
            micro = F.silu((local + h) * (1 + scale) + shift)
            micro = micro + self.micro_conv(micro.transpose(1, 2)).transpose(1, 2)
            coeff = self.step(micro) + weights
            clean = center(xt + (coeff.float().tanh()[..., None] * delta).sum(-2) / 4)
            outputs.append((clean, self.stats(z).float()))
        if return_features:
            return torch.cat((h.float(), micro.float().var(0, unbiased=False)), dim=-1)
        return outputs
