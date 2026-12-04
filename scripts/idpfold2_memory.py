"""Exact row chunking for the official IDPFold2 inference pair representation.

All keys/values and all residues remain visible to attention. No truncation,
autocast, weight changes or altered sampling schedule are introduced.
"""
import types
import torch
from torch.nn import functional as F
from src.utils.idx_emb_utils import get_time_embedding


def pair_features(factory, batch, start, stop):
    x, mask = batch['x_t'], batch['mask']
    b, n = x.shape[:2]
    pieces = []
    for creator in factory.feat_creators:
        name = type(creator).__name__
        if name == 'XtPairwiseDistancesPairFeat':
            d = torch.linalg.vector_norm(x[:, start:stop, None] - x[:, None, :], dim=-1)
            limits = torch.linspace(creator.min_dist, creator.max_dist, creator.dim-1, device=x.device)
            f = F.one_hot(torch.bucketize(d, limits), creator.dim) * 1.
        elif name == 'RelativePositionPairFeat':
            chains = batch.get('chains', torch.ones(b, n, dtype=torch.long, device=x.device))
            idx = batch.get('residue_pdb_idx')
            if idx is None:
                idx = torch.arange(1, n+1, dtype=torch.float32, device=x.device)[None].expand(b, -1)
            same = (chains[:, start:stop, None] == chains[:, None, :]).long()
            d = (idx[:, start:stop, None]-idx[:, None, :]+creator.r_max).clamp(0, 2*creator.r_max)
            d = d * same + (1-same)*(2*creator.r_max+1)
            f = torch.cat((F.one_hot(d.long(), 2*(creator.r_max+1)), F.one_hot(same, 2)), -1)
            pad = batch.get('mask_dict', {}).get('residue_type', mask)
            f = f * (pad[:, start:stop, None] * pad[:, None, :])[..., None]
        elif name == 'TimeEmbeddingPairFeat':
            f = get_time_embedding(batch['t'], edim=creator.dim)[:, None, None].expand(b, stop-start, n, -1)
        else:
            raise ValueError('Unsupported pair feature for exact chunking: '+name)
        pieces.append(f)
    pair_mask = (mask[:, start:stop, None] * mask[:, None, :])[..., None]
    raw = torch.cat(pieces, -1) * pair_mask
    return factory.ln_out(factory.linear_out(raw)) * pair_mask


def enable_pair_chunking(model, chunk_size=64):
    """Bind execution wrappers to one model; its state_dict remains unchanged."""
    builder = model.pair_repr_builder

    def build(self, batch):
        mask = batch['mask']
        b, n = mask.shape
        result = None
        for start in range(0, n, chunk_size):
            stop = min(n, start+chunk_size)
            part = pair_features(self.init_repr_factory, batch, start, stop)
            if self.cond_factory is not None:
                cond = pair_features(self.cond_factory, batch, start, stop)
                part = self.adaln(part, cond, mask[:, start:stop, None]*mask[:, None, :])
            if result is None:
                result = part.new_empty(b, n, n, part.shape[-1])
            result[:, start:stop] = part
        return result

    builder.forward = types.MethodType(build, builder)
    for layer in model.transformer_layers:
        attention = layer.mhba.mha

        def forward(self, node_feats, pair_feats, mask):
            nodes = self.node_norm(node_feats)
            q, k, v = self.to_qkv(nodes).chunk(3, -1)
            q, k = self.q_layer_norm(q), self.k_layer_norm(k)
            b, n, _ = q.shape
            def heads(x):
                return x.reshape(b, n, self.heads, -1).permute(0, 2, 1, 3)
            q, k, v, g = map(heads, (q, k, v, self.to_g(nodes)))
            result = nodes.new_empty(b, n, self.heads*v.shape[-1])
            for start in range(0, n, chunk_size):
                stop = min(n, start+chunk_size)
                part = self.pair_norm(pair_feats[:, start:stop])
                bias = self.to_bias(part).permute(0, 3, 1, 2)
                logits = torch.einsum('bhid,bhjd->bhij', q[:, :, start:stop], k) * self.scale
                if mask is not None:
                    logits = logits.masked_fill(~mask[:, None, start:stop], torch.finfo(logits.dtype).min)
                weights = torch.softmax(logits+bias, -1)
                update = torch.einsum('bhij,bhjd->bhid', weights, v) * torch.sigmoid(g[:, :, start:stop])
                update = update.permute(0, 2, 1, 3).reshape(b, stop-start, -1)
                result[:, start:stop] = self.to_out_node(update)
            return result

        attention.forward = types.MethodType(forward, attention)
    return model


def set_pair_chunking(model, enabled):
    """Switch wrappers between targets; originals are bound instance methods."""
    modules = [model.pair_repr_builder] + [layer.mhba.mha for layer in model.transformer_layers]
    if not hasattr(model, '_pair_execution_methods'):
        original = [m.forward for m in modules]
        enable_pair_chunking(model)
        chunked = [m.forward for m in modules]
        model._pair_execution_methods = (original, chunked)
    methods = model._pair_execution_methods[int(enabled)]
    for module, method in zip(modules, methods):
        module.forward = method
