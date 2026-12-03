"""Stage two: probes on frozen, known-sequence representations."""

import torch
from torch.nn import functional as F

from .data import draw, load
from .engine import observe
from .geometry import noise_like


def nnpu(logits, labels, prior, beta=10.0):
    positive = logits[labels == 1]
    unlabeled = logits[labels == 0]
    if not 0 < prior < 1 or positive.numel() == 0 or unlabeled.numel() == 0:
        raise ValueError(
            "nnPU requires a class prior, labeled positives and unlabeled examples"
        )
    risk = F.softplus(unlabeled).mean() - prior * F.softplus(positive).mean()
    return prior * F.softplus(-positive).mean() + F.softplus(risk, beta=beta)


def run_probe(model, rows, task, prior, kobs, slots, epochs, seed):
    import numpy as np

    model.requires_grad_(False).eval()
    device = next(model.parameters()).device
    sets = {}
    for row in rows:
        s = load(row["path"], device)
        ids, _, _ = draw(
            s,
            1 if model.cfg.level == "repeat64" else kobs,
            slots,
            torch.Generator().manual_seed(seed),
        )
        with torch.no_grad():
            inputs = noise_like(
                s["ca"].new_zeros(slots, len(s["seq_target"]), 3), model.cfg.prior
            )
            embedding = model(
                s["seq_target"],
                s["source_ff_id"],
                observe(s, ids, model.cfg.level),
                inputs,
                inputs.new_tensor(0.0),
                return_features=True,
            )
        with np.load(row["path"], allow_pickle=False) as archive:
            labels = torch.as_tensor(archive[task], device=device).float()
        if task == "albatross":
            embedding = embedding.mean(0, keepdim=True)
            labels = labels.reshape(1, -1)
        else:
            labels = labels.reshape(-1, 1)
            if not ((labels == -1) | (labels == 0) | (labels == 1)).all():
                raise ValueError("Expected {-1,0,1} PU labels")
        if labels.shape[0] != len(embedding):
            raise ValueError("Probe label alignment")
        sets.setdefault(row["split"], []).append((embedding, labels))

    def stack(split):
        x, y = zip(*sets[split])
        return torch.cat(x), torch.cat(y)

    train, y = stack("train")
    probe = torch.nn.Linear(train.size(-1), y.size(-1)).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    for _ in range(epochs):
        pred = probe(train)
        valid = y.isfinite()
        if not valid.any():
            raise ValueError("No training labels")
        objective = (
            F.mse_loss(pred[valid], y[valid])
            if task == "albatross"
            else nnpu(pred, y, prior)
        )
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    x, y = stack("test")
    with torch.no_grad():
        pred = probe(x)
        if task == "albatross":
            result = {
                "mae_per_target": [
                    float((a[b.isfinite()] - b[b.isfinite()]).abs().mean())
                    if b.isfinite().any()
                    else None
                    for a, b in zip(pred.T, y.T)
                ]
            }
        else:
            result = {
                "test_pu_risk": float(nnpu(pred, y, prior)),
                "positives": int((y == 1).sum()),
                "unlabeled": int((y == 0).sum()),
            }
    return probe, result
