"""Unified sequence-ensemble posterior supporting fixed, BFN, MDLM, AR, and 4-atom backbones."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .context import RigidDomains, reconstruct_backbone
from .geometry import center

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


@dataclass(frozen=True)
class Config:
    width: int = 64
    core: int = 2
    loops: int = 2
    mixer: str = "rope"
    prior: str = "screened"
    level: str = "cov"
    communicate: bool = False
    physics: bool = True
    surface_dim: int = 0
    sequence: str = "fixed"
    backbone: bool = False
    plm_dim: int = 0


class Attention(nn.Module):
    def __init__(self, width, rotary):
        super().__init__()
        self.rotary = rotary
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, bias=None):
        n, d = x.shape
        q, k, v = self.qkv(x).reshape(n, 3, 4, d // 4).permute(1, 2, 0, 3).unbind()
        if self.rotary:
            freq = 10000 ** (
                -torch.arange(0, d // 4, 2, device=x.device).float() / (d // 4)
            )
            phase = torch.arange(n, device=x.device)[:, None] * freq
            cs, sn = phase.cos().to(q.dtype), phase.sin().to(q.dtype)

            def rotate(z):
                a, b = z[..., ::2], z[..., 1::2]
                return torch.stack((a * cs - b * sn, b * cs + a * sn), -1).flatten(-2)

            q, k = rotate(q), rotate(k)
        out = F.scaled_dot_product_attention(
            q[None],
            k[None],
            v[None],
            attn_mask=None if bias is None else bias[None].to(q.dtype),
        )
        return self.out(out[0].transpose(0, 1).reshape(n, d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.kind = cfg.mixer
        if self.kind == "rope":
            self.contour = Attention(d, True)
        elif self.kind == "conv":
            self.contour = nn.Conv1d(d, d, 5, padding=4, dilation=2)
        elif self.kind == "mamba2":
            from mamba_ssm import Mamba2

            self.contour = Mamba2(d_model=d, headdim=32)
            self.backward_contour = Mamba2(d_model=d, headdim=32)
        else:
            raise ValueError(cfg.mixer)
        self.norm = nn.ModuleList(nn.RMSNorm(d) for _ in range(3))
        self.attn = Attention(d, False)
        self.bias = nn.Linear(d, 4)
        self.glu = nn.Linear(d, 4 * d)
        self.down = nn.Linear(2 * d, d)
        self.outer = nn.Linear(d, 2 * d)
        self.pair = nn.Linear(d, d)
        self.scale = nn.Linear(3, 4)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, h, z, clock):
        a = self.scale(clock).unbind()
        x = self.norm[0](h)
        if self.kind == "rope":
            y = self.contour(x)
        elif self.kind == "conv":
            y = self.contour(x.T.unsqueeze(0))[0].T
        else:
            y = (
                self.contour(x[None])[0]
                + self.backward_contour(x.flip([0])[None])[0].flip([0])
            ) / 2
        h = h + a[0] * y
        h = h + a[1] * self.attn(self.norm[1](h), self.bias(z).permute(2, 0, 1))
        g, v = self.glu(self.norm[2](h)).chunk(2, -1)
        h = h + a[2] * self.down(F.silu(g) * v)
        u, v = self.outer(h).chunk(2, -1)
        return h, z + a[3] * self.pair(u[:, None] * v[None, :])


class CausalARDecoder(nn.Module):
    """Transitive-leak-free causal sequence decoder over trunk context h."""

    def __init__(self, width):
        super().__init__()
        self.tok = nn.Embedding(21, width)
        self.ctx_proj = nn.Linear(width, width)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.norm1 = nn.RMSNorm(width)
        self.norm2 = nn.RMSNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.head = nn.Linear(width, 20)

    def forward(self, h_ctx, tokens, known_mask):
        n, d = h_ctx.shape
        # Topological generation order: known domain tokens have rank 0; unknown IDR tokens have 1..K.
        ranks = torch.zeros(n, dtype=torch.long, device=h_ctx.device)
        unk = ~known_mask
        ranks[unk] = torch.arange(1, int(unk.sum().item()) + 1, device=h_ctx.device)
        # Strict DAG mask: rank-0 sees only rank-0; rank r > 0 sees strictly rank < r.
        allow = torch.where(
            ranks[:, None] == 0,
            ranks[None, :] == 0,
            ranks[None, :] < ranks[:, None],
        )
        # Queries use only target-blind trunk context h_ctx; keys/values carry token identities.
        q_in = self.norm1(self.ctx_proj(h_ctx))
        kv_in = self.norm1(h_ctx + self.tok(tokens.clamp(0, 20)))
        q = self.q(q_in).reshape(1, n, 4, d // 4).transpose(1, 2)
        k, v = self.kv(kv_in).reshape(1, n, 2, 4, d // 4).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        # Ensure every row has at least one valid key via a learned BOS key/value at slot 0.
        bos_kv = self.tok.weight[20].reshape(1, 1, 4, d // 4).transpose(1, 2).to(q.dtype)
        k = torch.cat((bos_kv, k), dim=2)
        v = torch.cat((bos_kv, v), dim=2)
        mask = torch.cat(( torch.ones(n, 1, dtype=torch.bool, device=q.device), allow ), dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        x = q_in + attn[0].transpose(0, 1).reshape(n, d)
        x = x + self.ffn(self.norm2(x))
        return self.head(x)


# q, CALVADOS2 lambda, sigma (nm), from KULL-Centre/_2024_Cao_CALVADOSCOM,
# src/residues_pub.csv. Keep its published values, including the Arg parameter.
RESIDUE_PARAMETERS = (
    (0.0, 0.274329796904035, 0.504),  # A
    (0.0, 0.561543509914178, 0.548),  # C
    (-1.0, 0.0416040480605567, 0.558),  # D
    (-1.0, 0.0006935460962935, 0.592),  # E
    (0.0, 0.867235898206298, 0.636),  # F
    (0.0, 0.70588437336664, 0.45),  # G
    (0.0, 0.466366729055799, 0.608),  # H
    (0.0, 0.542362361067189, 0.618),  # I
    (1.0, 0.179021173899058, 0.636),  # K
    (0.0, 0.644000500778223, 0.618),  # L
    (0.0, 0.53084811343375, 0.618),  # M
    (0.0, 0.425585900978771, 0.568),  # N
    (0.0, 0.359312657636464, 0.556),  # P
    (0.0, 0.393431855105604, 0.602),  # Q
    (1.0, 0.730762476751717, 0.656),  # R
    (0.0, 0.462541681161154, 0.518),  # S
    (0.0, 0.371316297627396, 0.562),  # T
    (0.0, 0.208376960817448, 0.586),  # V
    (0.0, 0.989376474037164, 0.678),  # W
    (0.0, 0.977461144934346, 0.646),  # Y
)


def physical_field(probabilities, props):
    with torch.autocast(probabilities.device.type, enabled=False):
        charge, stickiness, size = (probabilities.float() @ props.float()).unbind(-1)
        pos = torch.arange(len(charge), device=charge.device)
        ell = 3.8 * (pos[:, None] - pos).abs().clamp_min(1).float().sqrt()
        return torch.stack(
            (
                charge[:, None] * charge / ell,
                (stickiness[:, None] + stickiness) / ell,
                size[:, None] + size,
            ),
            -1,
        )


def polymer_descriptors(probabilities, props):
    """Exact off-diagonal expected SCD and SHD descriptors on (Delta^19)^L."""
    with torch.autocast(probabilities.device.type, enabled=False):
        charge, stickiness, _ = (probabilities.float() @ props.float()).unbind(-1)
        n = len(charge)
        if n < 2:
            return charge.new_zeros(2)
        i, j = torch.triu_indices(n, n, offset=1, device=charge.device)
        sep = (j - i).float()
        scd = (charge[i] * charge[j] * sep.sqrt()).sum() / n
        shd = ((stickiness[i] + stickiness[j]) / sep).sum() / n
        return torch.stack((scd, shd))


class EnsemblePosterior(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % 8 or min(cfg.core, cfg.loops) < 1:
            raise ValueError("Invalid width or recycling depth")
        if cfg.sequence not in {"fixed", "BFN", "MDLM", "AR"}:
            raise ValueError(f"Unsupported sequence mode {cfg.sequence}")
        self.cfg = cfg
        # Runtime execution policy, not an architecture or checkpoint parameter.
        self.activation_checkpoint_threshold = 640
        self.domain_activation_checkpoint_threshold = 384
        d = cfg.width
        self.seq = nn.Linear(20, d, bias=False)
        self.source = nn.Embedding(4, d)
        self.obs = nn.Linear(6, d)
        self.pairs = nn.Linear(60, d)
        self.sep = nn.Linear(1, d)
        self.phys = nn.Linear(3, d, bias=False)
        self.register_buffer("props", torch.tensor(RESIDUE_PARAMETERS))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.core))
        self.domain_node = nn.Linear(3, d, bias=False)
        self.hint_pair = nn.Linear(2, d, bias=False)
        self.rigid = RigidDomains(d)
        self.surface = (
            nn.Linear(cfg.surface_dim, d, bias=False) if cfg.surface_dim else None
        )
        self.plm_norm = nn.RMSNorm(cfg.plm_dim) if cfg.plm_dim > 0 else None
        self.plm_proj = nn.Linear(cfg.plm_dim, d) if cfg.plm_dim > 0 else None
        if self.plm_proj is not None:
            nn.init.zeros_(self.plm_proj.weight)
            nn.init.zeros_(self.plm_proj.bias)
        if cfg.sequence != "fixed":
            self.seq_meta = nn.Linear(2, d)
            if cfg.sequence == "AR":
                self.ar_decoder = CausalARDecoder(d)
            else:
                self.seq_head = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 20))
        if cfg.backbone:
            self.bb_obs_node = nn.Linear(5, d, bias=False)
            self.bb_obs_pair = nn.Linear(1, d, bias=False)
            self.bb_quat = nn.Linear(d, 4)
        self.local = nn.Linear(17, d)
        self.micro_conv = nn.Conv1d(d, d, 3, padding=1)
        self.clock = nn.Linear(3, 2 * d)
        self.back = nn.Linear(2 * d, d)
        self.back_pair = nn.Linear(d, d)
        self.pair_edge = nn.Linear(d, 3)
        self.node_edge = nn.Linear(d, 2)
        self.prior_precision = nn.Parameter(torch.tensor(1.0))
        self.anchor_strength = nn.Parameter(torch.tensor(0.0))
        self.disp_scale = nn.Parameter(torch.tensor(4.0))
        self.stats = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2), nn.Softplus())

    def use_fullchain_checkpoint(self, length, has_domain):
        threshold = (self.domain_activation_checkpoint_threshold if has_domain
                     else self.activation_checkpoint_threshold)
        return self.training and torch.is_grad_enabled() and length > threshold

    def anchor_gate(self, node, pair):
        mass = pair[..., 59].float()
        concentration = torch.maximum(node[:, 5, None], node[:, 5]).clamp_min(1e-8)
        prior = F.softplus(self.prior_precision)
        return (
            0.5 * self.anchor_strength.sigmoid() * mass / (mass + prior * concentration)
        )[..., None]

    def displacements(self, current, micro, z):
        # Direct pair reads, tile the query axis. No contact threshold on noisy frames.
        edges = self.pair_edge(z).float()
        send, receive = self.node_edge(micro).float().unbind(-1)

        def aggregate(query, all_xyz, edge, query_signal, key_signal):
            delta = all_xyz[:, None] - query[:, :, None]
            length = delta.square().sum(-1).clamp_min(1e-8).sqrt()
            bias, radial, signed = edge.unbind(-1)
            logits = bias + radial * length.log1p() + key_signal[:, None, :]
            force = signed + query_signal[:, :, None] + key_signal[:, None, :]
            coeff = logits.softmax(-1) * force / (1 + length)
            return (coeff[..., None] * delta).sum(-2)

        pieces = []
        with torch.autocast(current.device.type, enabled=False):
            for start in range(0, current.size(1), 32):
                sl = slice(start, start + 32)
                args = (current[:, sl], current, edges[sl], send[:, sl], receive)
                if self.training and torch.is_grad_enabled():
                    pieces.append(checkpoint(aggregate, *args, use_reentrant=False))
                else:
                    pieces.append(aggregate(*args))
        return torch.cat(pieces, 1)

    def forward(
        self,
        seq,
        source,
        observation,
        xt,
        t,
        return_features=False,
        domain=None,
        seq_state=None,
        bb_obs=None,
        return_aux=False,
        plm_feat=None,
        memory_has_domain=None,
    ):
        node, pair = observation
        if seq_state is None:
            p = F.one_hot(seq, 20).float() if seq.ndim == 1 else seq.float()
            known_mask = torch.ones(len(p), dtype=torch.bool, device=p.device)
            prec = torch.ones(len(p), dtype=torch.float32, device=p.device)
            masked_flag = torch.zeros_like(prec)
        else:
            p = seq_state["p_in"].float()
            known_mask = seq_state["known_mask"]
            prec = seq_state["precision"].float()
            masked_flag = seq_state["is_masked"].float()
        h = self.seq(p)
        if self.plm_proj is not None and plm_feat is not None:
            h = (
                h
                + self.plm_proj(self.plm_norm(plm_feat.to(p.dtype)))
                * known_mask[:, None]
            )
        if self.cfg.sequence != "fixed":
            h = h + self.seq_meta(torch.stack((prec, masked_flag), -1))
        if source is not None:
            h = h + self.source(source.clamp(max=3)) * (source != 4)
        if domain is not None:
            h = h + self.domain_node(domain["template"])
            if self.surface is not None and "dom_surf_feat" in domain:
                h = (
                    h
                    + self.surface(domain["dom_surf_feat"])
                    * domain["has_surf_mask"][:, None]
                )
        n = len(p)
        pos = torch.arange(n, device=p.device)
        h = h + self.obs(node) * (node[:, 4:5] > 0)
        z_base = self.sep((pos[:, None] - pos).abs().float().log1p()[..., None])
        if domain is not None and "sparse_hint" in domain:
            z_base = z_base + self.hint_pair(domain["sparse_hint"])
        zanchor = self.pairs(pair)
        if self.cfg.backbone and bb_obs is not None:
            bb_node, bb_pair = bb_obs
            h = h + self.bb_obs_node(bb_node)
            zanchor = zanchor + self.bb_obs_pair(bb_pair)
        z = z_base
        if self.cfg.physics and (seq_state is None or self.cfg.sequence == "fixed"):
            z = z + self.phys(physical_field(p, self.props))
        elif self.cfg.physics and self.cfg.sequence == "AR":
            omega = (prec[:, None] * prec[None, :]).sqrt()[..., None]
            z = z + self.phys(physical_field(p, self.props) * omega)
        gate = self.anchor_gate(node, pair)
        clock = torch.stack((t, t.sin(), t.cos()))
        ix = pos[:, None] + torch.arange(-8, 9, device=p.device)
        valid = (ix >= 0) & (ix < n)
        ix = ix.clamp(0, n - 1)
        base = center(xt.float())
        curr = base
        micro = None
        outputs = []
        aux_outputs = []
        p_curr = p
        phys_prev = torch.zeros_like(z)
        def recycle(h, z, curr, micro, p_curr, phys_prev):
            with torch.autocast(curr.device.type, enabled=False):
                delta = (curr[:, ix] - curr[:, :, None]) * valid[None, :, :, None]
                length = delta.square().sum(-1).clamp_min(1e-8).sqrt()
            local = self.local(length.log1p())
            if self.cfg.communicate:
                slot_feat = local if micro is None else micro
                with torch.autocast(curr.device.type, enabled=False):
                    pool = torch.cat(
                        (
                            slot_feat.float().mean(0),
                            slot_feat.float().var(0, unbiased=False),
                        ),
                        -1,
                    )
                feedback = self.back(pool)
                h = h + feedback
                z = z + self.back_pair(feedback[:, None] * feedback[None, :])
            if self.cfg.physics and seq_state is not None and self.cfg.sequence in {"BFN", "MDLM"}:
                omega = (prec[:, None] * prec[None, :]).sqrt()[..., None]
                phys_now = self.phys(physical_field(p_curr, self.props) * omega)
                z = z + (phys_now - phys_prev)
                phys_prev = phys_now
            z = z + gate * (zanchor - z)
            for block in self.blocks:
                if self.training and torch.is_grad_enabled() and n >= 320:
                    h, z = checkpoint(block, h, z, clock, use_reentrant=False)
                else:
                    h, z = block(h, z, clock)
            seq_logits = None
            if self.cfg.sequence in {"BFN", "MDLM"}:
                seq_logits = self.seq_head(h).float()
                p_curr = torch.where(known_mask[:, None], p, seq_logits.softmax(-1))
            elif self.cfg.sequence == "AR" and seq_state is not None and "ar_tokens" in seq_state:
                seq_logits = self.ar_decoder(h, seq_state["ar_tokens"], known_mask).float()
            scale, shift = self.clock(clock).chunk(2, -1)
            micro = F.silu((local + h) * (1 + scale) + shift)
            micro = micro + self.micro_conv(micro.transpose(1, 2)).transpose(1, 2)
            direction = self.displacements(curr, micro, z)
            with torch.autocast(curr.device.type, enabled=False):
                angle = t.float() * (math.pi / 2)
                c_cos = ((1.0 - t.float()) * (math.pi / 2)).sin()
                c_out = (
                    c_cos if domain is not None else 2.0 * angle.sin() * c_cos
                ) * F.softplus(self.disp_scale.float())
                curr = center(angle.sin() * base + c_out * direction)
            if domain is not None:
                curr = self.rigid(
                    curr,
                    micro,
                    domain["template"],
                    domain["region_id"],
                    bool(domain["pose_clamped"]),
                )
            bb_pred = reconstruct_backbone(curr, self.bb_quat(micro)) if self.cfg.backbone else None
            return h, z, curr, micro, p_curr, phys_prev, self.stats(z).float(), seq_logits, bb_pred

        has_domain = (domain is not None and bool((domain["region_id"] > 0).any())
                      if memory_has_domain is None else memory_has_domain)
        memory_saving = self.use_fullchain_checkpoint(n, has_domain)
        for _ in range(self.cfg.loops):
            if memory_saving:
                # Save only recycle boundary tensors on host; recompute operations
                # inside each recycle during backward. Full chain and graph retained.
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    values = checkpoint(recycle, h, z, curr, micro, p_curr, phys_prev,
                                        use_reentrant=False)
            else:
                values = recycle(h, z, curr, micro, p_curr, phys_prev)
            h, z, curr, micro, p_curr, phys_prev, stats, seq_logits, bb_pred = values
            outputs.append((curr, stats))
            aux_outputs.append({"seq_logits": seq_logits, "bb_coords": bb_pred, "h": h})
        if return_features:
            with torch.autocast(curr.device.type, enabled=False):
                return torch.cat((h.float(), micro.float().var(0, unbiased=False)), -1)
        if return_aux:
            return outputs, aux_outputs
        return outputs
