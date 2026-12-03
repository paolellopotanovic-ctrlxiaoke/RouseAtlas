"""Domain canonicalization, context ablations, rigid poses, and 4-atom backbones."""

import hashlib
import math

import torch


# Ideal planar peptide heavy-atom coordinates (N, CA, C, O) in local CA frame (Angstrom).
IDEAL_BACKBONE = (
    (-1.458, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    (0.552, 1.426, 0.0),
    (0.552, 2.050, 1.061),
)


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
    if has_real_bb and int(source_ff_id) in (2, 3) and not backmapped:
        return coords.float()
    return torch.zeros_like(coords, dtype=torch.float32)


def align_target_frames(ca, region, template, frame_mask, bb=None):
    """Express labeled frames in the frame of the independently supplied first domain."""
    first = region == region[region > 0].min()
    out = ca.clone()
    out_bb = None if bb is None else bb.clone()
    for i in range(len(ca)):
        keep = first & frame_mask[i]
        if keep.sum() < 3:
            # Partial observation frames are consumed only through invariant IDR distances.
            continue
        a = ca[i, keep]
        b = template[keep]
        u, _, vh = torch.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        sign = torch.eye(3, device=ca.device)
        sign[-1, -1] = torch.linalg.det(u @ vh).sign()
        rot = u @ sign @ vh
        out[i] = (ca[i] - a.mean(0)) @ rot + b.mean(0)
        if out_bb is not None:
            out_bb[i] = (bb[i] - a.mean(0)) @ rot + b.mean(0)
    return (out, out_bb) if out_bb is not None else out


def _dihedral_unit(p0, p1, p2, p3):
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2
    u = torch.linalg.cross(b0, b1)
    v = torch.linalg.cross(b1, b2)
    denom = (
        (u.square().sum(-1) + 1e-4).sqrt() * (v.square().sum(-1) + 1e-4).sqrt()
    )[..., None]
    b1_hat = b1 / (b1.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    sine = (torch.linalg.cross(u, v) * b1_hat).sum(-1)
    return torch.stack(((u * v).sum(-1), sine), -1) / denom


def backbone_features(bb, mask, weights):
    """Extract (phi, psi) circular moments [L, 5] and backbone H-bond map [L, L, 1]."""
    k, n = bb.shape[:2]
    dtype = {"device": bb.device, "dtype": torch.float32}
    node = torch.zeros(n, 5, **dtype)
    pair = torch.zeros(n, n, 1, **dtype)
    if k == 0 or bb.abs().max().item() == 0.0:
        return node, pair
    w = weights.float() / weights.sum().clamp_min(1e-12)
    phi_mass = torch.zeros(n, **dtype)
    psi_mass = torch.zeros(n, **dtype)
    sec = torch.zeros(n, **dtype)
    hb_mass = torch.zeros(n, n, **dtype)
    sep = (torch.arange(n, device=bb.device)[:, None] - torch.arange(n, device=bb.device)).abs() >= 3
    for frame, valid, weight in zip(bb.float(), mask, w):
        n_xyz, ca_xyz, c_xyz, o_xyz = frame.unbind(-2)
        if n >= 2:
            v_phi = valid[1:] & valid[:-1]
            phi = _dihedral_unit(c_xyz[:-1], n_xyz[1:], ca_xyz[1:], c_xyz[1:])
            mw = weight * v_phi
            phi_mass[1:] += mw
            node[1:, :2] += mw[:, None] * phi
            sec[1:] += mw * phi.square().sum(-1)
            v_psi = valid[:-1] & valid[1:]
            psi = _dihedral_unit(n_xyz[:-1], ca_xyz[:-1], c_xyz[:-1], n_xyz[1:])
            mw_psi = weight * v_psi
            psi_mass[:-1] += mw_psi
            node[:-1, 2:4] += mw_psi[:, None] * psi
            sec[:-1] += mw_psi * psi.square().sum(-1)
        d_on = torch.cdist(o_xyz, n_xyz, compute_mode="donot_use_mm_for_euclid_dist")
        vw = weight * (valid[:, None] & valid) * sep
        hb = 0.5 * (1.0 + torch.cos(math.pi * (d_on.clamp(2.5, 5.0) - 2.5) / 2.5)) * (d_on < 5.0)
        pair[:, :, 0] += vw * hb
        hb_mass += vw
    node[:, :2] /= phi_mass.clamp_min(1e-12)[:, None]
    node[:, 2:4] /= psi_mass.clamp_min(1e-12)[:, None]
    tot_mass = (phi_mass + psi_mass).clamp_min(1e-12)
    mean_sq = 0.5 * (node[:, :2].square().sum(-1) + node[:, 2:4].square().sum(-1))
    node[:, 4] = (sec / tot_mass - mean_sq).clamp_min(0.0)
    pair[:, :, 0] /= hb_mass.clamp_min(1e-12)
    return node, pair


def reconstruct_backbone(ca, quat_raw):
    """Place rigid ideal (N, CA, C, O) atoms around CA using unit quaternions."""
    with torch.autocast(ca.device.type, enabled=False):
        q = quat_raw.float() + quat_raw.new_tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        local = ca.new_tensor(IDEAL_BACKBONE, dtype=torch.float32)
        axis = q[..., None, 1:].expand(*ca.shape[:-1], 4, 3)
        ref = local.expand_as(axis)
        twice = 2.0 * torch.linalg.cross(axis, ref)
        rotated = ref + q[..., None, :1] * twice + torch.linalg.cross(axis, twice)
        return ca.float()[..., None, :] + rotated


def mismatched_template(template, region, seed_key):
    """Deterministic wrong-geometry domain control preserving residue counts."""
    out = torch.zeros_like(template)
    ids = region[region > 0].unique(sorted=True)
    digest = hashlib.sha256(str(seed_key).encode()).digest()
    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little"))
    for idx, dom_id in enumerate(ids):
        mask = region == dom_id
        pts = template[mask].cpu().clone()
        perm = torch.roll(torch.arange(len(pts)), shifts=max(1, len(pts) // 3))
        q = torch.nn.functional.normalize(torch.randn(4, generator=gen), dim=-1)
        w, x, y, z = q.unbind(-1)
        rot = torch.tensor(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=torch.float32,
        )
        warped = (pts[perm] * torch.tensor([1.35, 0.72, -1.15])) @ rot
        if idx > 0:
            warped = warped + torch.tensor([12.0 * idx, -8.0, 6.0])
        out[mask] = (warped - warped.mean(0)).to(template.device)
    return out


def prepare_domain_context(s, context_mode, kobs):
    """Build masked sequence/domain views for Task 3's 6 context ablation levels."""
    region = s["region_id"]
    n = len(region)
    device = region.device
    idr = region == 0
    endpoints = torch.zeros(n, 3, device=device, dtype=torch.float32)
    # Residue i > 0 is an attachment endpoint if it is in a domain adjacent to IDR.
    adj_right = torch.zeros(n, dtype=torch.bool, device=device)
    adj_left = torch.zeros(n, dtype=torch.bool, device=device)
    adj_right[:-1] = (region[:-1] > 0) & idr[1:]
    adj_left[1:] = (region[1:] > 0) & idr[:-1]
    endpoints[adj_right, 0] = 1.0
    endpoints[adj_left, 1] = 1.0
    endpoints[idr, 2] = 1.0
    if context_mode == "endpoints":
        dom = {
            "template": endpoints,
            "region_id": torch.zeros_like(region),
            "pose_clamped": torch.tensor(False, device=device),
        }
        return False, dom, 0
    if context_mode == "domain_sequence":
        return True, None, 0
    base_dom = {
        "template": s["template"],
        "region_id": region,
        "pose_clamped": s["pose_clamped"],
    }
    if context_mode == "domain_ca":
        return True, base_dom, kobs
    if context_mode == "domain_surface":
        if "dom_surf_feat" in s and "has_surf_mask" in s:
            base_dom = {
                **base_dom,
                "dom_surf_feat": s["dom_surf_feat"],
                "has_surf_mask": s["has_surf_mask"],
            }
        return True, base_dom, kobs
    if context_mode == "mismatched_pose":
        wrong = (
            s["mismatched_template"]
            if "mismatched_template" in s
            else mismatched_template(s["template"], region, int(s["seq_target"].sum().item()) + n)
        )
        return True, {**base_dom, "template": wrong}, kobs
    if context_mode == "sparse_hint":
        dom = dict(base_dom)
        if "dom_surf_feat" in s and "has_surf_mask" in s:
            dom["dom_surf_feat"] = s["dom_surf_feat"]
            dom["has_surf_mask"] = s["has_surf_mask"]
        obs_idx = torch.where(s["role"] == 0)[0]
        if obs_idx.numel() > 0:
            ca_obs = s["ca"][obs_idx]
            rg_val = (ca_obs - ca_obs.mean(1, keepdim=True)).square().sum(-1).mean(-1).sqrt().mean()
            d_mean = torch.cdist(ca_obs, ca_obs).mean(0)
            anchor_mask = adj_right | adj_left
            hint = torch.zeros(n, n, 2, device=device, dtype=torch.float32)
            pair_keep = (anchor_mask[:, None] & idr[None, :]) | (idr[:, None] & anchor_mask[None, :]) | (anchor_mask[:, None] & anchor_mask[None, :])
            hint[..., 0] = torch.where(pair_keep, d_mean / 20.0, 0.0)
            hint[..., 1] = rg_val / (3.8 * math.sqrt(max(1, n)))
            dom["sparse_hint"] = hint
        return True, dom, kobs
    raise ValueError(f"Unknown context mode {context_mode}")


class RigidDomains(torch.nn.Module):
    """Per-slot poses in a fixed first-domain reference frame."""

    def __init__(self, width):
        super().__init__()
        self.pose = torch.nn.Linear(width + 9, 7)

    def forward(self, coords, hidden, template, region, clamped):
        ids = region[region > 0].unique(sorted=True)
        if not len(ids):
            return coords.float() - coords.float().mean(1, keepdim=True)
        with torch.autocast(coords.device.type, enabled=False):
            x = coords.float() - coords[:, region == ids[0]].float().mean(
                1, keepdim=True
            )
            result = x.clone()
            for index, label in enumerate(ids):
                mask = region == label
                ref = template[mask].float()
                if index == 0 or clamped:
                    result[:, mask] = ref
                    continue
                points = x[:, mask]
                shift = points.mean(1, keepdim=True)
                cross = ref.T @ (points - shift) / len(ref)
                inputs = torch.cat(
                    (hidden[:, mask].float().mean(1), cross.flatten(1)), 1
                )
                params = self.pose(inputs)
                q = params[:, :4] + params.new_tensor([1, 0, 0, 0])
                norm = q.norm(dim=-1, keepdim=True)
                q = torch.where(
                    norm > 1e-6, q / norm.clamp_min(1e-6), q.new_tensor([1, 0, 0, 0])
                )
                # Quaternion rotation of each template vector.
                axis = q[:, None, 1:].expand(-1, len(ref), -1)
                twice = 2 * torch.linalg.cross(axis, ref.expand_as(axis))
                rotated = ref + q[:, None, :1] * twice + torch.linalg.cross(axis, twice)
                result[:, mask] = rotated + shift + params[:, None, 4:]
            return result - result.mean(1, keepdim=True)
