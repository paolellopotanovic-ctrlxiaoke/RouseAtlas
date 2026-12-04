"""Opt-in contiguous training views; originals and full-chain evaluation stay intact."""

import random
import torch

# Explicit axes avoid confusing trajectory-frame axes with residue axes when T == L.
RESIDUE_AXES = {
    'seq_target': 0, 'region_id': 0, 'seq_known_mask': 0,
    'template': 0, 'mismatched_template': 0,
    'dom_surf_feat': 0, 'has_surf_mask': 0,
    'ca': 1, 'ca_mask': 1, 'bb_ncaco': 1, 'bb_stage0': 1,
}


def window_starts(length, size, overlap):
    if size < 4 or not 0 <= overlap < size:
        raise ValueError('Require window size >= 4 and 0 <= overlap < size')
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def training_window(sample, size, overlap, seed, task=0, start=None):
    """Crop all residues synchronously, with frame roles/weights/IDs unchanged.

    Domain reference fragments remain independent of trajectory targets. Each retained
    domain needs >= 3 residues; Task 3 also needs an IDR and a domain. A partial domain
    is a rigid reference fragment, not a claim to have retained the entire domain.
    No window is exported as an independent homology group or benchmark sample.
    """
    n = len(sample['seq_target'])
    starts = window_starts(n, size, overlap)
    if n <= size:
        return sample
    region = sample['region_id']
    def eligible(offset):
        reg = region[offset:offset + size]
        labels, counts = reg[reg > 0].unique(return_counts=True)
        if len(labels) and (counts < 3).any():
            return False
        return task != 3 or bool((reg == 0).any() and (reg > 0).any())
    # Keep safe tiled candidates, supplement for IDRs near domain boundaries.
    candidates = [i for i in starts if eligible(i)]
    if task == 3:
        boundary = torch.where(region[1:] != region[:-1])[0].tolist()
        candidates = sorted(set(candidates + [i for j in boundary
            for i in [max(0, min(n - size, j + 1 - size // 2))] if eligible(i)]))
    if start is None:
        if not candidates:
            raise ValueError('No valid training window with the required domain/IDR context')
        start = random.Random(seed).choice(candidates)
    elif not 0 <= start <= n - size or not eligible(start):
        raise ValueError('Invalid training window start')
    end = start + size
    result = dict(sample)
    for key, axis in RESIDUE_AXES.items():
        if key in sample:
            result[key] = sample[key].narrow(axis, start, size).clone()
    device = region.device
    result['window_start'] = torch.tensor(start, device=device)
    result['window_parent_length'] = torch.tensor(n, device=device)
    result['residue_index'] = torch.arange(start, end, device=device)
    cropped_region = result['region_id']
    partial = torch.zeros(size, dtype=torch.bool, device=device)
    for label in cropped_region[cropped_region > 0].unique():
        if (cropped_region == label).sum() != (region == label).sum():
            partial |= cropped_region == label
    result['partial_domain_mask'] = partial
    if (cropped_region > 0).any():
        from .context import domain_templates, align_target_frames
        result['template'] = domain_templates(result['template'], cropped_region,
                                               bool(result['pose_clamped']))
        if 'mismatched_template' in result:
            result['mismatched_template'] = domain_templates(
                result['mismatched_template'], cropped_region, bool(result['pose_clamped']))
        # Same rotation for CA and both genuine and stage-0 backbone coordinates.
        original_ca = result['ca']
        for key in ('bb_ncaco', 'bb_stage0'):
            if key in result:
                _, result[key] = align_target_frames(original_ca, cropped_region,
                    result['template'], result['ca_mask'], bb=result[key])
        result['ca'] = align_target_frames(original_ca, cropped_region,
                                           result['template'], result['ca_mask'])
    else:
        # Domain-free windows use the free-chain path in omni training.
        for key in ('template', 'mismatched_template', 'pose_clamped',
                    'dom_surf_feat', 'has_surf_mask'):
            result.pop(key, None)
    return result
