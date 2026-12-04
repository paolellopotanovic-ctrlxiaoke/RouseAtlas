"""Stage two: probes on frozen, known-sequence representations."""

import hashlib
from copy import deepcopy

import torch
from torch.nn import functional as F

from .geometry import noise_like
from .metrics import rank_metrics
from .observations import features


def nnpu(logits, labels, prior, beta=10.0):
    positive = logits[labels == 1]
    unlabeled = logits[labels == 0]
    if not 0 < prior < 1 or positive.numel() == 0 or unlabeled.numel() == 0:
        raise ValueError(
            "nnPU requires a class prior, labeled positives and unlabeled examples"
        )
    risk = F.softplus(unlabeled).mean() - prior * F.softplus(positive).mean()
    return prior * F.softplus(-positive).mean() + F.softplus(risk, beta=beta)


def family_regression_metrics(predictions, labels, groups, seed):
    """Weight ALBATROSS families equally and resample whole families."""
    import numpy as np

    unique, indices = np.unique(groups, return_inverse=True)
    observed = np.isfinite(labels)
    shape = (len(unique), labels.shape[1])
    sums = np.zeros(shape, dtype=float)
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(sums, indices, np.where(observed, np.abs(predictions - labels), 0.0))
    np.add.at(counts, indices, observed)
    rng = np.random.default_rng(seed % (2**64))
    metrics = []
    for total, count in zip(sums.T, counts.T):
        values = total[count > 0] / count[count > 0]
        interval = None
        if len(values) > 1:
            samples = values[rng.integers(len(values), size=(2000, len(values)))].mean(
                axis=1
            )
            interval = np.quantile(samples, [0.025, 0.975]).tolist()
        metrics.append(
            {
                "groups": len(values),
                "macro_mae": float(values.mean()) if len(values) else None,
                "bootstrap_ci95": interval,
            }
        )
    return metrics


def fit_linear_probe(sets, test_groups, task, prior, epochs, seed, patience=10):
    def stack(split):
        x, y = zip(*sets[split])
        return torch.cat(x), torch.cat(y)

    train, y = stack("train")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        probe = torch.nn.Linear(train.size(-1), y.size(-1)).cpu()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    if epochs < 1 or patience < 1:
        raise ValueError("Positive epochs and patience required")

    def objective(pred, labels):
        if task != "albatross":
            return nnpu(pred, labels, prior)
        mask = labels.isfinite()
        if not mask.any():
            raise ValueError("No finite regression labels in split")
        return F.mse_loss(pred[mask], labels[mask])

    xv, yv = stack("valid")
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        cost = objective(probe(train), y)
        optimizer.zero_grad()
        cost.backward()
        optimizer.step()
        with torch.no_grad():
            valid_loss = objective(probe(xv), yv).item()
        if not torch.isfinite(torch.tensor(valid_loss)):
            raise ValueError("Invalid validation risk")
        if valid_loss < best_loss:
            best_loss, best_epoch, best = (
                valid_loss,
                epoch,
                deepcopy(probe.state_dict()),
            )
        elif epoch - best_epoch >= patience:
            break
    probe.load_state_dict(best)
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
                ],
                "family_metrics_per_target": family_regression_metrics(
                    pred.numpy(), y.numpy(), test_groups, seed
                ),
            }
        else:
            result = {
                "test_pu_risk": float(nnpu(pred, y, prior)),
                "positives": int((y == 1).sum()),
                "unlabeled": int((y == 0).sum()),
            }
            auc, ap = rank_metrics(pred, y)
            result.update(
                positive_vs_unlabeled_auroc=auc,
                positive_vs_unlabeled_average_precision=ap,
            )
    result.update(
        best_epoch=best_epoch, validation_loss=best_loss, observation_frames=0,
        seed=seed, initialization_protocol="seeded_cpu_linear_v1"
    )
    return probe, result


def run_probe(
    model,
    rows,
    task,
    prior,
    kobs,
    slots,
    epochs,
    seed,
    patience=10,
    plm_cache=None,
    lt30_only=False,
):
    import numpy as np

    model.requires_grad_(False).eval()
    device = next(model.parameters()).device
    sets = {}
    test_groups = []
    for row in rows:
        if (
            lt30_only
            and row["split"] == "test"
            and str(row.get("lt30_to_train", "")).lower() not in {"true", "1"}
        ):
            continue
        with np.load(row["path"], allow_pickle=False) as archive:
            seq = torch.as_tensor(archive["seq_target"], device=device)
            if (
                seq.dtype != torch.int64
                or seq.ndim != 1
                or not len(seq)
                or not ((seq >= 0) & (seq < 20)).all()
            ):
                raise ValueError("Expected nonempty int64 sequence of indices 0..19")
            source = None
            if "source_ff_id" in archive:
                value = int(archive["source_ff_id"].item())
                if not 0 <= value <= 4:
                    raise ValueError("Unknown source")
                source = torch.tensor(value, device=device)
            labels = torch.as_tensor(archive[task]).float()
        plm_feat = None
        if plm_cache is not None and getattr(model.cfg, "plm_dim", 0) > 0:
            from .plm import load_plm_features

            plm_feat = load_plm_features(
                plm_cache, seq, None, device, model.cfg.plm_dim
            )
        empty = torch.zeros(0, len(seq), 3, device=device)
        obs = features(
            empty,
            seq.new_empty(0, len(seq), dtype=torch.bool),
            empty.new_empty(0),
            "none",
        )
        digest = hashlib.sha256(seq.cpu().numpy().tobytes()).digest()
        with (
            torch.no_grad(),
            torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
        ):
            torch.manual_seed((seed + int.from_bytes(digest[:8], "little")) % (2**63))
            inputs = noise_like(empty.new_zeros(slots, len(seq), 3), model.cfg.prior)
            kw = {"plm_feat": plm_feat} if plm_feat is not None else {}
            embedding = model(
                seq, source, obs, inputs, inputs.new_tensor(0.0), return_features=True, **kw
            ).cpu()
        if task == "albatross":
            embedding = embedding.mean(0, keepdim=True)
            labels = labels.reshape(1, -1)
            if row["split"] == "test":
                test_groups.append(row.get("group", str(row["path"])))
        else:
            labels = labels.reshape(-1, 1)
            if not ((labels == -1) | (labels == 0) | (labels == 1)).all():
                raise ValueError("Expected {-1,0,1} PU labels")
        if labels.shape[0] != len(embedding):
            raise ValueError("Probe label alignment")
        sets.setdefault(row["split"], []).append((embedding, labels))

    return fit_linear_probe(sets, test_groups, task, prior, epochs, seed, patience)
