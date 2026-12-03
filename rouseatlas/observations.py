"""Streaming clean-frame moments with pair-specific missing-data denominators."""

import math

import torch

from .geometry import disk

LEVELS = ("none", "single", "repeat64", "distance", "rbf", "disk", "cov")


def features(x, mask, weights, level, concentration=None):
    if level not in LEVELS:
        raise ValueError(level)
    k, n, _ = x.shape
    dtype = {"device": x.device, "dtype": torch.float32}
    node = torch.zeros(n, 6, **dtype)
    pair = torch.zeros(n, n, 60, **dtype)
    if k == 0 or level == "none":
        return node, pair
    if level in {"single", "repeat64"}:
        # Same sufficient statistics as 64 exact copies with perfect correlation.
        x, mask = x[:1], mask[:1]
        weights = weights.new_ones(1)
        concentration = 1.0
    w = weights.float() / weights.sum()
    node[:, 4] = 1 if len(x) == 1 else 2
    node[:, 5] = w.square().sum() if concentration is None else concentration
    ix = torch.arange(n, device=x.device)
    ell = 3.8 * (ix[:, None] - ix).abs().clamp_min(1).sqrt()
    mass = torch.zeros(n, n, **dtype)
    local_mass = torch.zeros(n, **dtype)
    second = torch.zeros_like(local_mass)
    moments = torch.zeros(n, n, 6, **dtype)
    for frame, valid, weight in zip(x.float(), mask, w):
        frame = torch.where(valid[:, None], frame, 0.0)
        d = torch.cdist(frame, frame, compute_mode="donot_use_mm_for_euclid_dist")
        dw = weight * (valid[:, None] & valid)
        mass += dw
        pair[:, :, 0] += dw * d
        if level in {"rbf", "disk", "cov", "single", "repeat64"}:
            for start, bins, low, high, value in (
                (1, 32, 2.5, 24.0, d),
                (33, 24, 0.0, 4.0, d / ell),
            ):
                grid = torch.linspace(low, high, bins, **dtype)
                basis = torch.exp(
                    -0.5
                    * ((value[..., None] - grid) / ((high - low) / (bins - 1))).square()
                )
                pair[:, :, start : start + bins] += basis * dw[..., None]
        if level in {"disk", "cov", "single", "repeat64"} and n >= 4:
            di = disk(frame)
            mw = weight * valid.unfold(0, 4, 1).all(-1)
            local_mass[1:-2] += mw
            node[1:-2, :2] += mw[:, None] * di
            second[1:-2] += mw * di.square().sum(-1)
        if level in {"cov", "single", "repeat64"}:
            score = (d * valid).sum(-1) / valid.sum().clamp_min(1)
            contact = (
                (1 + torch.cos(math.pi * d.clamp(max=14) / 14)) * 0.5 * valid
            ).sum(-1) / valid.sum().clamp_min(1)
            for j, s in enumerate((score, contact)):
                moments[:, :, 3 * j] += dw * s[:, None]
                moments[:, :, 3 * j + 1] += dw * s
                moments[:, :, 3 * j + 2] += dw * s[:, None] * s
    denom = mass.clamp_min(1e-12)
    pair[:, :, :57] /= denom[..., None]
    pair[:, :, 59] = mass
    moments /= denom[..., None]
    for j in range(2):
        left, right, prod = moments[:, :, 3 * j : 3 * j + 3].unbind(-1)
        pair[:, :, 57 + j] = prod - left * right
    node[:, :2] /= local_mass.clamp_min(1e-12)[:, None]
    node[:, 2] = node[:, :2].square().sum(-1)
    node[:, 3] = (second / local_mass.clamp_min(1e-12) - node[:, 2]).clamp_min(0)
    node[:, 4:] *= (mass.diag() > 0)[:, None]
    return node, pair
