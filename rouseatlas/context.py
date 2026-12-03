"""Isolated benchmark-side preprocessing for domain-conditioned protocol cells."""

import torch


def canonical(points):
    # Sign resolution by the ordered atom with largest projection.
    x = points.float() - points.float().mean(0)
    _, values, axes = torch.linalg.svd(x, full_matrices=False)
    if (
        len(values) < 3
        or (values[:-1] - values[1:]).abs().min() < 1e-5
        or values[1] < 1e-5
    ):
        raise ValueError("Domain frame is ambiguous; supply a validated reference")
    v = axes.T[:, :2]
    coords = x @ v
    signed = v * coords[coords.abs().argmax(0), torch.arange(2, device=x.device)].sign()
    frame = torch.column_stack((signed, torch.linalg.cross(signed[:, 0], signed[:, 1])))
    return points.float().mean(0), frame


def domain_templates(ca, region, pose_clamped):
    out = torch.zeros_like(ca, dtype=torch.float32)
    ids = region[region > 0].unique(sorted=True)
    if not len(ids):
        return out
    common = canonical(ca[region == ids[0]])
    for i in ids:
        mask = region == i
        origin, frame = common if pose_clamped else canonical(ca[mask])
        out[mask] = (ca[mask] - origin) @ frame
    return out


def observed_backbone(coords, source_ff_id, has_real_bb, backmapped):
    if has_real_bb and source_ff_id in (2, 3) and not backmapped:
        return coords.float()
    return torch.zeros_like(coords, dtype=torch.float32)
