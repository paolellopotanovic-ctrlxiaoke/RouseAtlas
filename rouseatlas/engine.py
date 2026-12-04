"""Unified forward, inverse (BFN/MDLM/AR), and domain-conditioned training & sampling."""

import math
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from .context import backbone_features, prepare_domain_context
from .data import block_weights, draw
from .geometry import center, energy, noise_like, rg, rotations
from .metrics import backbone_metrics, structural_metrics
from .model import ALPHABET, polymer_descriptors
from .observations import features

GAMMA_MAX = 12.0


def predict(
    model,
    s,
    obs,
    xt,
    t,
    domain=False,
    seq_state=None,
    bb_obs=None,
    return_aux=False,
    seq_override=None,
    plm_feat=None,
):
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if xt.is_cuda else nullcontext()
    seq = s["seq_target"] if seq_override is None else seq_override
    dom = (s if "template" in s else None) if domain is False else domain
    memory_args = {}
    if hasattr(model, "use_fullchain_checkpoint") and "region_id" in s:
        memory_args["memory_has_domain"] = bool((s["region_id"] > 0).any())
    with ctx:
        return model(
            seq,
            s["source_ff_id"],
            obs,
            xt,
            t,
            domain=dom,
            seq_state=seq_state,
            bb_obs=bb_obs,
            return_aux=return_aux,
            plm_feat=plm_feat,
            **memory_args,
        )


def observe(s, ids, level, restrict_idr=None):
    weights, concentration = (
        block_weights(s, ids) if ids.numel() else (s["weights"][:0], 0.0)
    )
    mask = s["ca_mask"][ids]
    use_idr_only = ("template" in s) if restrict_idr is None else restrict_idr
    if use_idr_only:
        mask = mask & (s["region_id"] == 0)
    return features(s["ca"][ids], mask, weights, level, concentration)


def observe_bb(s, ids, enabled, restrict_idr=None):
    if not enabled:
        return None
    n = s["seq_target"].numel()
    device = s["ca"].device
    if ids.numel() == 0 or "bb_ncaco" not in s or not bool(s.get("has_valid_bb", False)):
        return (
            torch.zeros(n, 5, device=device, dtype=torch.float32),
            torch.zeros(n, n, 1, device=device, dtype=torch.float32),
        )
    weights, _ = block_weights(s, ids)
    mask = s["ca_mask"][ids]
    use_idr_only = ("template" in s) if restrict_idr is None else restrict_idr
    if use_idr_only:
        mask = mask & (s["region_id"] == 0)
    return backbone_features(s["bb_ncaco"][ids], mask, weights)


def resolve_context(s, context_mode, kobs):
    """Resolve input sequence mask, evaluation target mask, domain dict, and effective kobs."""
    eval_unk = ~s["seq_known_mask"]
    if context_mode == "free":
        dom = s if "template" in s else None
        return s["seq_known_mask"], eval_unk, dom, kobs
    dom_seq_ok, dom, eff_kobs = prepare_domain_context(s, context_mode, kobs)
    input_known = (
        s["seq_known_mask"]
        if dom_seq_ok
        else torch.zeros_like(s["seq_known_mask"], dtype=torch.bool)
    )
    return input_known, eval_unk, dom, eff_kobs


def sample_seq_state(seq_target, input_known, eval_unk, mode, rng):
    """Construct noisy/masked sequence input state and loss weights for BFN / MDLM / AR."""
    if mode == "fixed":
        return None, None, 0.0
    device = seq_target.device
    n = seq_target.numel()
    onehot = F.one_hot(seq_target, 20).float()
    uniform = torch.full((n, 20), 1.0 / 20.0, device=device, dtype=torch.float32)
    if mode == "AR":
        p_in = torch.where(input_known[:, None], onehot, uniform)
        state = {
            "p_in": p_in,
            "known_mask": input_known,
            "precision": input_known.float(),
            "is_masked": (~input_known).float(),
            "ar_tokens": seq_target,
        }
        return state, eval_unk, 0.0
    s_prog = float(torch.rand((), generator=rng).item())
    if mode == "BFN":
        gamma = GAMMA_MAX * (s_prog**2)
        eps = torch.randn((n, 20), generator=rng, dtype=torch.float32).to(device)
        y = gamma * onehot + math.sqrt(gamma) * eps
        p_in = torch.where(input_known[:, None], onehot, y.softmax(-1))
        prec_val = gamma / (gamma + 1.0)
        prec = torch.where(
            input_known,
            torch.ones(n, device=device),
            torch.full((n,), prec_val, device=device),
        )
        state = {
            "p_in": p_in,
            "known_mask": input_known,
            "precision": prec,
            "is_masked": (~input_known).float() * (1.0 - prec_val),
        }
        return state, eval_unk, prec_val
    if mode == "MDLM":
        unk_idx = torch.where(~input_known)[0]
        masked = torch.zeros(n, dtype=torch.bool, device=device)
        if unk_idx.numel() > 0:
            draw_m = (
                torch.rand(unk_idx.numel(), generator=rng).to(device) >= s_prog
            )
            if not draw_m.any():
                pick = int(torch.randint(unk_idx.numel(), (1,), generator=rng).item())
                draw_m[pick] = True
            masked[unk_idx] = draw_m
        revealed = ~masked
        p_in = torch.where(revealed[:, None], onehot, uniform)
        state = {
            "p_in": p_in,
            "known_mask": revealed,
            "precision": revealed.float(),
            "is_masked": masked.float(),
        }
        loss_mask = eval_unk & masked
        if not loss_mask.any():
            loss_mask = eval_unk
        return state, loss_mask, s_prog
    raise ValueError(mode)


def targets(s, ids):
    w, lam = block_weights(s, ids)

    # Two streaming passes avoid [frames,L,L] storage and catastrophic cancellation.
    def distances(i):
        x = s["ca"][i]
        return torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")

    mean = sum(a * distances(i) for a, i in zip(w, ids))
    variance = sum(a * (distances(i) - mean).square() for a, i in zip(w, ids))
    return mean, variance / (1 - lam).clamp_min(1e-7), bool(1 - lam > 1e-6)


def loss(
    model,
    s,
    kobs,
    slots,
    seed,
    context_mode="free",
    backbone_stage0=False,
    omni=False,
    plm_cache=None,
):
    rng = torch.Generator().manual_seed(seed)
    eff_ctx = context_mode
    if omni:
        has_dom = (s["region_id"] > 0).any()
        eff_ctx = (
            ("domain_surface" if "dom_surf_feat" in s else "domain_ca")
            if has_dom
            else "free"
        )
    input_known, eval_unk, dom, eff_kobs = resolve_context(s, eff_ctx, kobs)
    if omni and float(torch.rand((), generator=rng).item()) < 0.5:
        # 50% forward known-sequence view (Task 1), 50% inverse/domain unknown-IDR view (Task 2/3).
        input_known = torch.ones_like(s["seq_known_mask"], dtype=torch.bool)
        eval_unk = torch.zeros_like(s["seq_known_mask"], dtype=torch.bool)
    plm_feat = None
    if plm_cache is not None and model.cfg.plm_dim > 0:
        from .plm import load_plm_features

        plm_feat = load_plm_features(
            plm_cache, s["seq_target"], input_known, s["ca"].device, model.cfg.plm_dim
        )
    req_kobs = (
        0
        if (model.cfg.level == "none" or eff_kobs == 0)
        else (1 if model.cfg.level == "repeat64" else eff_kobs)
    )
    if omni or bool(s.get("variable_kobs", False)):
        req_kobs = min(req_kobs, int((s["role"] == 0).sum().item()))
    ids, selected, held = draw(s, req_kobs, slots, rng)
    restrict_idr = eff_ctx != "free" or ("template" in s)
    obs = observe(s, ids, "none" if eff_kobs == 0 else model.cfg.level, restrict_idr)
    bb_obs = observe_bb(s, ids, model.cfg.backbone, restrict_idr)
    seq_state, seq_loss_mask, omega_pat = sample_seq_state(
        s["seq_target"], input_known, eval_unk, model.cfg.sequence, rng
    )
    x = center(s["ca"][selected])
    has_rigid_frame = dom is not None and (dom["region_id"] > 0).any()
    rot = None
    if not has_rigid_frame:
        rot = rotations(len(x), x.device)
        x = x @ rot
    bb_true = None
    if model.cfg.backbone:
        bb_src = None
        if "bb_ncaco" in s and bool(s.get("has_valid_bb", False)):
            bb_src = s["bb_ncaco"]
        elif backbone_stage0 and "bb_stage0" in s:
            bb_src = s["bb_stage0"]
        if bb_src is not None:
            bb_sel = (
                bb_src[selected]
                - s["ca"][selected].mean(1, keepdim=True)[:, :, None, :]
            )
            bb_true = bb_sel @ rot[:, None, :, :] if rot is not None else bb_sel
    t = torch.rand((), device=x.device)
    angle = t * math.pi / 2
    xt = angle.sin() * x + angle.cos() * noise_like(x, model.cfg.prior)
    outputs, aux_list = predict(
        model,
        s,
        obs,
        xt,
        t,
        domain=dom,
        seq_state=seq_state,
        bb_obs=bb_obs,
        return_aux=True,
        plm_feat=plm_feat,
    )
    mean, var, valid = targets(s, held)
    pair = torch.triu(torch.ones_like(mean, dtype=torch.bool), diagonal=1)
    onehot_true = F.one_hot(s["seq_target"], 20).float()
    pat_true = (
        polymer_descriptors(onehot_true, model.props)
        if model.cfg.sequence in {"BFN", "MDLM"} and model.cfg.physics
        else None
    )
    terms = []
    for (pred, stats), aux in zip(outputs, aux_list):
        coord = energy(pred - x, model.cfg.prior)
        distance = coord.new_zeros(())
        if t > 0.5:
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
        step_loss = coord + 0.1 * distance + 0.1 * macro
        if bb_true is not None and aux["bb_coords"] is not None:
            rel_pred = aux["bb_coords"] - pred[..., None, :]
            rel_true = bb_true - x[..., None, :]
            step_loss = step_loss + 0.2 * F.mse_loss(rel_pred, rel_true)
        logits = aux["seq_logits"]
        if logits is not None and seq_loss_mask is not None and seq_loss_mask.any():
            ce = F.cross_entropy(logits[seq_loss_mask], s["seq_target"][seq_loss_mask])
            probs = logits.softmax(-1)
            if model.cfg.sequence == "BFN":
                brier = (
                    (probs[seq_loss_mask] - onehot_true[seq_loss_mask])
                    .square()
                    .sum(-1)
                    .mean()
                )
                seq_term = ce + 0.5 * brier
            else:
                seq_term = ce
            if pat_true is not None and omega_pat > 0.0:
                p_est = torch.where(eval_unk[:, None], probs, onehot_true)
                pat_est = polymer_descriptors(p_est, model.props)
                seq_term = seq_term + 0.1 * omega_pat * F.smooth_l1_loss(pat_est, pat_true)
            step_loss = step_loss + seq_term
        terms.append(step_loss)
    return torch.stack(terms).mean()


@torch.no_grad()
def sample_sequence(
    model,
    s,
    obs,
    bb_obs,
    dom,
    input_known,
    eval_unk,
    slots,
    steps,
    seed,
    plm_feat=None,
):
    """Sample a single coherent sequence and full [L, 20] posterior via BFN / MDLM / AR."""
    device = s["ca"].device
    seq_true = s["seq_target"]
    n = seq_true.numel()
    onehot_known = F.one_hot(seq_true, 20).float()
    uniform = torch.full((n, 20), 1.0 / 20.0, device=device, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    xt_neutral = noise_like(s["ca"].new_zeros(slots, n, 3), model.cfg.prior)
    t_zero = xt_neutral.new_tensor(0.0)
    mode = model.cfg.sequence

    if mode == "AR":
        tokens = torch.where(input_known, seq_true, torch.zeros_like(seq_true))
        posterior = torch.where(input_known[:, None], onehot_known, uniform)
        state = {
            "p_in": torch.where(input_known[:, None], onehot_known, uniform),
            "known_mask": input_known,
            "precision": input_known.float(),
            "is_masked": (~input_known).float(),
            "ar_tokens": tokens,
        }
        # Extract target-blind trunk context once, then roll out causal AR steps.
        _, aux = predict(
            model,
            s,
            obs,
            xt_neutral,
            t_zero,
            domain=dom,
            seq_state=state,
            bb_obs=bb_obs,
            return_aux=True,
            plm_feat=plm_feat,
        )
        h_ctx = aux[-1]["h"].float()
        unk_positions = torch.where(~input_known)[0].tolist()
        for idx in unk_positions:
            logits = model.ar_decoder(h_ctx.to(next(model.parameters()).dtype), tokens, input_known).float()
            prob_i = logits[idx].softmax(-1)
            posterior[idx] = prob_i
            pick = torch.multinomial(prob_i.cpu(), 1, generator=gen).to(device)[0]
            tokens[idx] = pick
        sampled = torch.where(eval_unk, tokens, seq_true)
        return sampled, posterior

    if mode == "BFN":
        y = torch.zeros((n, 20), device=device, dtype=torch.float32)
        s_grid = torch.linspace(0.0, 1.0, steps + 1, device=device)
        gammas = GAMMA_MAX * s_grid.square()
        posterior = torch.where(input_known[:, None], onehot_known, uniform)
        for j in range(steps):
            g_cur = float(gammas[j].item())
            p_in = torch.where(input_known[:, None], onehot_known, y.softmax(-1))
            prec_val = g_cur / (g_cur + 1.0)
            prec = torch.where(
                input_known,
                torch.ones(n, device=device),
                torch.full((n,), prec_val, device=device),
            )
            state = {
                "p_in": p_in,
                "known_mask": input_known,
                "precision": prec,
                "is_masked": (~input_known).float() * (1.0 - prec_val),
            }
            _, aux = predict(
                model,
                s,
                obs,
                xt_neutral,
                xt_neutral.new_tensor(float(s_grid[j])),
                domain=dom,
                seq_state=state,
                bb_obs=bb_obs,
                return_aux=True,
                plm_feat=plm_feat,
            )
            probs = aux[-1]["seq_logits"].softmax(-1)
            posterior = torch.where(input_known[:, None], onehot_known, probs)
            dg = float((gammas[j + 1] - gammas[j]).item())
            eps = torch.randn((n, 20), generator=gen, dtype=torch.float32).to(device)
            y = y + dg * posterior + math.sqrt(max(dg, 0.0)) * eps
        picks = torch.multinomial(posterior.cpu(), 1, generator=gen).squeeze(-1).to(device)
        sampled = torch.where(eval_unk, picks, seq_true)
        return sampled, posterior

    if mode == "MDLM":
        masked = ~input_known.clone()
        tokens = seq_true.clone()
        posterior = torch.where(input_known[:, None], onehot_known, uniform)
        total_unk = int(masked.sum().item())
        for j in range(steps):
            revealed = ~masked
            p_in = torch.where(revealed[:, None], F.one_hot(tokens, 20).float(), uniform)
            state = {
                "p_in": p_in,
                "known_mask": revealed,
                "precision": revealed.float(),
                "is_masked": masked.float(),
            }
            _, aux = predict(
                model,
                s,
                obs,
                xt_neutral,
                xt_neutral.new_tensor(j / max(1, steps)),
                domain=dom,
                seq_state=state,
                bb_obs=bb_obs,
                return_aux=True,
                plm_feat=plm_feat,
            )
            probs = aux[-1]["seq_logits"].softmax(-1)
            if j == 0:
                posterior = torch.where(input_known[:, None], onehot_known, probs)
            rem_idx = torch.where(masked)[0]
            if rem_idx.numel() == 0:
                break
            target_rem = round(total_unk * (1.0 - (j + 1) / steps))
            n_reveal = max(1, rem_idx.numel() - target_rem) if j + 1 < steps else rem_idx.numel()
            conf = probs[rem_idx].max(-1).values
            chosen_local = conf.topk(min(n_reveal, rem_idx.numel())).indices
            reveal_pos = rem_idx[chosen_local]
            sampled_toks = (
                torch.multinomial(probs[reveal_pos].cpu(), 1, generator=gen)
                .squeeze(-1)
                .to(device)
            )
            tokens[reveal_pos] = sampled_toks
            posterior[reveal_pos] = probs[reveal_pos]
            masked[reveal_pos] = False
        sampled = torch.where(eval_unk, tokens, seq_true)
        return sampled, posterior

    raise ValueError(mode)


@torch.no_grad()
def sample(
    model,
    s,
    obs,
    slots,
    steps,
    tau_max=64.0,
    domain=False,
    seq_state=None,
    bb_obs=None,
    seq_override=None,
    return_bb=False,
    plm_feat=None,
):
    if steps < 2 or slots < 1 or tau_max <= 0:
        raise ValueError(
            "steps >= 2, slots >= 1 and positive finite precision required"
        )
    shape = s["ca"].new_zeros(slots, len(s["seq_target"]), 3)
    y = torch.zeros_like(shape)
    angle = torch.linspace(0, math.atan(math.sqrt(tau_max)), steps, device=shape.device)
    tau = angle.tan().square()
    bb_pred = None
    for j, precision in enumerate(tau):
        xt = (
            noise_like(shape, model.cfg.prior)
            if j == 0
            else y / (precision * (1 + precision)).sqrt()
        )
        outputs, aux = predict(
            model,
            s,
            obs,
            xt,
            2 * angle[j] / math.pi,
            domain=domain,
            seq_state=seq_state,
            bb_obs=bb_obs,
            return_aux=True,
            seq_override=seq_override,
            plm_feat=plm_feat,
        )
        pred, macro = outputs[-1]
        bb_pred = aux[-1]["bb_coords"]
        if j + 1 < steps:
            delta = tau[j + 1] - precision
            y = center(
                y + delta * pred + delta.sqrt() * noise_like(shape, model.cfg.prior)
            )
    if return_bb:
        return pred, macro, bb_pred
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
def evaluate(
    model,
    s,
    kobs,
    slots,
    steps,
    seed,
    context_mode="free",
    topology="C",
    dump_archive=None,
    cell_id="",
    plm_cache=None,
):
    input_known, eval_unk, dom, eff_kobs = resolve_context(s, context_mode, kobs)
    plm_feat = None
    if plm_cache is not None and getattr(model.cfg, "plm_dim", 0) > 0:
        from .plm import load_plm_features

        plm_feat = load_plm_features(
            plm_cache, s["seq_target"], input_known, s["ca"].device, model.cfg.plm_dim
        )
    req_kobs = (
        0
        if (model.cfg.level == "none" or eff_kobs == 0)
        else (1 if model.cfg.level == "repeat64" else eff_kobs)
    )
    if bool(s.get("variable_kobs", False)):
        req_kobs = min(req_kobs, int((s["role"] == 0).sum().item()))
    ids, _, held = draw(
        s,
        req_kobs,
        slots,
        torch.Generator().manual_seed(seed),
    )
    restrict_idr = context_mode != "free" or ("template" in s)
    obs = observe(s, ids, "none" if eff_kobs == 0 else model.cfg.level, restrict_idr)
    bb_obs = observe_bb(s, ids, model.cfg.backbone, restrict_idr)

    seq_metrics = {}
    seq_override = None
    seq_state_for_3d = None
    if model.cfg.sequence != "fixed":
        sampled_seq, posterior = sample_sequence(
            model,
            s,
            obs,
            bb_obs,
            dom,
            input_known,
            eval_unk,
            slots,
            steps,
            seed,
            plm_feat=plm_feat,
        )
        if topology == "B":
            # Sequence-free / marginal conformer sampling (slots do not share a locked discrete sequence).
            onehot_known = F.one_hot(s["seq_target"], 20).float()
            p_marg = torch.where(input_known[:, None], onehot_known, posterior)
            seq_state_for_3d = {
                "p_in": p_marg,
                "known_mask": input_known,
                "precision": input_known.float(),
                "is_masked": (~input_known).float(),
            }
        else:
            # Coherent single-sequence conditioning across all conformer slots (A, B+, C).
            seq_override = sampled_seq
            onehot_locked = F.one_hot(sampled_seq, 20).float()
            seq_state_for_3d = {
                "p_in": onehot_locked,
                "known_mask": torch.ones_like(input_known),
                "precision": torch.ones(len(sampled_seq), device=s["ca"].device),
                "is_masked": torch.zeros(len(sampled_seq), device=s["ca"].device),
            }
        if eval_unk.any():
            p_u = posterior[eval_unk].clamp_min(1e-30)
            y_u = s["seq_target"][eval_unk]
            eye = F.one_hot(y_u, 20).float()
            pat_gen = polymer_descriptors(F.one_hot(sampled_seq, 20).float(), model.props)
            pat_ref = polymer_descriptors(F.one_hot(s["seq_target"], 20).float(), model.props)
            seq_metrics = {
                "unknown_residues": int(eval_unk.sum().item()),
                "seq_nll": float(-p_u[torch.arange(len(y_u), device=y_u.device), y_u].log().mean()),
                "seq_brier": float((posterior[eval_unk] - eye).square().sum(-1).mean()),
                "seq_recovery": float((posterior[eval_unk].argmax(-1) == y_u).float().mean()),
                "scd_mae": float((pat_gen[0] - pat_ref[0]).abs()),
                "shd_mae": float((pat_gen[1] - pat_ref[1]).abs()),
                "sampled_sequence": "".join(ALPHABET[int(i)] for i in sampled_seq.tolist()),
            }

    pred, macro, bb_pred = sample(
        model,
        s,
        obs,
        slots,
        steps,
        domain=dom,
        seq_state=seq_state_for_3d,
        bb_obs=bb_obs,
        seq_override=seq_override,
        return_bb=True,
        plm_feat=plm_feat,
    )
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
    bb_eval = {}
    if model.cfg.backbone and bb_pred is not None and "bb_ncaco" in s and bool(s.get("has_valid_bb", False)):
        bb_eval = backbone_metrics(bb_pred, s["bb_ncaco"][held], w)
    if dump_archive is not None:
        payload = {
            "cell_id": np.array(str(cell_id)),
            "seq_target": s["seq_target"].detach().cpu().numpy(),
            "seq_known_mask": s["seq_known_mask"].detach().cpu().numpy(),
            "region_id": s["region_id"].detach().cpu().numpy(),
            "ca_pred": pred.detach().cpu().numpy(),
        }
        if model.cfg.sequence != "fixed":
            payload["sequence_posterior"] = posterior.detach().cpu().numpy()
            payload["sampled_seq_tokens"] = sampled_seq.detach().cpu().numpy()
        else:
            payload["sequence_posterior"] = (
                F.one_hot(s["seq_target"], 20).float().detach().cpu().numpy()
            )
        if bb_pred is not None:
            payload["bb_pred"] = bb_pred.detach().cpu().numpy()
        np.savez(dump_archive, **payload)
    return {
        **structural_metrics(pred, true, w),
        **bb_eval,
        **seq_metrics,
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
