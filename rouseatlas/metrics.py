"""Structural diagnostics in Angstroms and empirical ranking scores."""

import torch


def rank_metrics(score, label):
    """ROC area and non-interpolated average precision, grouped by tied score."""
    valid = label >= 0
    truth = label[valid].float()
    if not valid.any() or not (truth == 1).any() or not (truth == 0).any():
        return None, None
    x, idx = score[valid].sort(descending=True)
    truth = truth[idx]
    end = torch.ones_like(truth, dtype=torch.bool)
    end[:-1] = x[:-1] != x[1:]
    tp = truth.cumsum(0)[end]
    fp = (1 - truth).cumsum(0)[end]
    recall = torch.cat((tp.new_zeros(1), tp / tp[-1]))
    fpr = torch.cat((fp.new_zeros(1), fp / fp[-1]))
    return float(torch.trapezoid(recall, fpr)), float(
        (recall.diff() * tp / (tp + fp)).sum()
    )


def block_covariance(frames, weights):
    # At most eight contiguous residue blocks keep the covariance comparable
    # across sequence lengths and bound the number of covariance entries.
    blocks = torch.tensor_split(frames.float(), min(8, frames.size(1)), dim=1)
    centers = torch.stack([b.mean(1) for b in blocks], 1)
    i, j = torch.triu_indices(len(blocks), len(blocks), offset=1, device=frames.device)
    distances = (centers[:, i] - centers[:, j]).norm(dim=-1)
    w = weights.float() / weights.sum()
    centered = distances - (w[:, None] * distances).sum(0)
    cov = (centered.T * w) @ centered
    i, j = torch.triu_indices(len(i), len(i), offset=1, device=frames.device)
    return cov[i, j]


def structural_metrics(pred, target, w):
    pred = pred.float()
    bonds = pred.diff(dim=1).norm(dim=-1)
    n = pred.size(1)
    i, j = torch.triu_indices(n, n, offset=3, device=pred.device)
    clashes = sum(((x[i] - x[j]).norm(dim=-1) < 3.6).sum() for x in pred)
    a = block_covariance(pred, pred.new_ones(len(pred)))
    b = block_covariance(target, w)
    a, b = a - a.mean(), b - b.mean()
    scale = a.norm() * b.norm()
    return {
        "bond_violation_rate": float(((bonds < 3.5) | (bonds > 4.1)).float().mean()),
        "nonbonded_ca_clash_rate": float(clashes / (len(pred) * len(i)))
        if len(i)
        else None,
        "block_distance_covariance_r": float((a @ b / scale).clamp(-1, 1))
        if scale > 1e-12
        else None,
    }


def backbone_metrics(bb_pred, bb_true, w):
    """Evaluate 4-atom peptide geometry and ensemble H-bond / helical order fidelity."""
    from .context import backbone_features

    mask_p = torch.ones(bb_pred.shape[:2], dtype=torch.bool, device=bb_pred.device)
    mask_t = torch.ones(bb_true.shape[:2], dtype=torch.bool, device=bb_true.device)
    node_p, pair_p = backbone_features(bb_pred, mask_p, bb_pred.new_ones(len(bb_pred)))
    node_t, pair_t = backbone_features(bb_true, mask_t, w)
    # Peptide bond C(i) - N(i+1) closure around ~1.33 Angstrom.
    peptide = (bb_pred[:, :-1, 2] - bb_pred[:, 1:, 0]).norm(dim=-1)
    return {
        "torsion_order_mae": float((node_p[:, :4] - node_t[:, :4]).abs().mean()),
        "backbone_hbond_mae": float((pair_p - pair_t).abs().mean()),
        "peptide_bond_mae": float((peptide - 1.33).abs().mean()),
    }
