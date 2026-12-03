"""Forward training, stochastic localization and independent sample evaluation."""

import math
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from .data import block_weights, draw
from .geometry import center, energy, noise_like, rg, rotations
from .observations import features


def predict(model, s, obs, xt, t):
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if xt.is_cuda else nullcontext()
    with ctx:
        return model(s["seq_target"], s["source_ff_id"], obs, xt, t)


def observe(s, ids, level):
    weights, concentration = (
        block_weights(s, ids) if ids.numel() else (s["weights"][:0], 0.0)
    )
    return features(s["ca"][ids], s["ca_mask"][ids], weights, level, concentration)


def targets(s, ids):
    w, lam = block_weights(s, ids)

    # Two streaming passes avoid [frames,L,L] storage and catastrophic cancellation.
    def distances(i):
        x = s["ca"][i]
        return torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")

    mean = sum(a * distances(i) for a, i in zip(w, ids))
    variance = sum(a * (distances(i) - mean).square() for a, i in zip(w, ids))
    return mean, variance / (1 - lam).clamp_min(1e-7), bool(1 - lam > 1e-6)


def loss(model, s, kobs, slots, seed):
    rng = torch.Generator().manual_seed(seed)
    ids, selected, held = draw(
        s, 1 if model.cfg.level == "repeat64" else kobs, slots, rng
    )
    obs = observe(s, ids, model.cfg.level)
    x = center(s["ca"][selected])
    x = x @ rotations(len(x), x.device)
    t = torch.rand((), device=x.device)
    angle = t * math.pi / 2
    xt = angle.sin() * x + angle.cos() * noise_like(x, model.cfg.prior)
    outputs = predict(model, s, obs, xt, t)
    mean, var, valid = targets(s, held)
    pair = torch.triu(torch.ones_like(mean, dtype=torch.bool), diagonal=1)
    terms = []
    for pred, stats in outputs:
        coord = energy(pred - x, model.cfg.prior)
        distance = coord.new_zeros(())
        if t > 0.5:
            # O(KL) stencil, normalized over actual supported offsets.
            errors = [
                (
                    torch.linalg.vector_norm(pred[:, j:] - pred[:, :-j], dim=-1)
                    - torch.linalg.vector_norm(x[:, j:] - x[:, :-j], dim=-1)
                )
                .square()
                .flatten()
                for j in range(1, min(17, x.size(1)))
            ]
            distance = torch.cat(errors).mean()
        macro = F.smooth_l1_loss(stats[..., 0][pair], mean[pair])
        if valid:
            macro = macro + F.smooth_l1_loss(stats[..., 1][pair], var[pair])
        terms.append(coord + 0.1 * distance + 0.1 * macro)
    return torch.stack(terms).mean()


@torch.no_grad()
def sample(model, s, obs, slots, steps, tau_max=64.0):
    if steps < 2 or slots < 1 or tau_max <= 0:
        raise ValueError(
            "steps >= 2, slots >= 1 and positive finite precision required"
        )
    shape = s["ca"].new_zeros(slots, len(s["seq_target"]), 3)
    y = torch.zeros_like(shape)
    angle = torch.linspace(0, math.atan(math.sqrt(tau_max)), steps, device=shape.device)
    tau = angle.tan().square()
    for j, precision in enumerate(tau):
        xt = (
            noise_like(shape, model.cfg.prior)
            if j == 0
            else y / (precision * (1 + precision)).sqrt()
        )
        pred, macro = predict(model, s, obs, xt, 2 * angle[j] / math.pi)[-1]
        if j + 1 < steps:
            delta = tau[j + 1] - precision
            y = center(
                y + delta * pred + delta.sqrt() * noise_like(shape, model.cfg.prior)
            )
    return pred, macro


def wasserstein(x, y, weights):
    x = x.detach().cpu().double().numpy()
    y = y.detach().cpu().double().numpy()
    w = weights.detach().cpu().double().numpy()
    order = np.argsort(y)
    grid = np.unique(np.concatenate((x, y)))
    cdf_x = np.searchsorted(np.sort(x), grid[:-1], side="right") / len(x)
    cdf_y = np.r_[0, np.cumsum(w[order]) / w.sum()][
        np.searchsorted(y[order], grid[:-1], side="right")
    ]
    return float(np.sum(np.abs(cdf_x - cdf_y) * np.diff(grid)))


@torch.no_grad()
def evaluate(model, s, kobs, slots, steps, seed):
    ids, _, held = draw(
        s,
        1 if model.cfg.level == "repeat64" else kobs,
        slots,
        torch.Generator().manual_seed(seed),
    )
    obs = observe(s, ids, model.cfg.level)
    pred, macro = sample(model, s, obs, slots, steps)
    true = s["ca"][held]
    w, _ = block_weights(s, held)
    mean, var, valid = targets(s, held)
    pair = torch.triu(torch.ones_like(mean, dtype=torch.bool), 1)
    dist = lambda x: torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    empirical = sum(dist(x) for x in pred) / len(pred)
    contact = sum((dist(x) < 8).float() for x in pred) / len(pred)
    freq = sum(a * (dist(x) < 8).float() for a, x in zip(w, true))
    rare = (freq > 0) & (freq <= 0.1) & pair
    ece = 0.0
    for i in range(10):
        b = rare & ((10 * contact).long().clamp(max=9) == i)
        if b.any():
            ece += float(
                b.sum() / rare.sum() * (contact[b].mean() - freq[b].mean()).abs()
            )
    ree = lambda x: torch.linalg.vector_norm(x[:, 0] - x[:, -1], dim=-1)
    return {
        "nfe": steps,
        "rg_w1": wasserstein(rg(pred), rg(true), w),
        "ree_w1": wasserstein(ree(pred), ree(true), w),
        "macro_mean_distance_mae": float((macro[..., 0] - mean)[pair].abs().mean()),
        "macro_variance_mae": float((macro[..., 1] - var)[pair].abs().mean())
        if valid
        else None,
        "sampled_mean_distance_mae": float((empirical - mean)[pair].abs().mean()),
        "rare_pairs": int(rare.sum()),
        "rare_contact_ece": ece if rare.any() else None,
        "observation_ids": s["frame_id"][ids].tolist(),
    }
