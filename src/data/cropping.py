"""On-the-fly crops; indices always return in chain/sequence order."""

import math

import torch

CROP_POLICY = 'interface_sequential_v2'


def sequential_crop(chain_index, size, generator, min_residues=32):
    """Pack chains/contiguous observed segments; leave a short remainder for padding.

    Randomize chain order. Keep a whole chain when it fits, otherwise take one
    contiguous segment. Never start another fragment just to spend a remainder
    smaller than min_residues. An initially short native chain or a deliberately
    tiny crop budget is still supported. Output length can be below size.
    """
    if size < 1 or min_residues < 1:
        raise ValueError('Sequential crop size and minimum fragment length must be positive')
    chains = torch.unique(chain_index, sorted=True)
    order = torch.randperm(len(chains), generator=generator)
    remaining = size
    indices = []
    for chain in chains[order]:
        if remaining == 0 or (indices and remaining < min_residues):
            break
        available = torch.where(chain_index == chain)[0]
        count = min(len(available), remaining)
        start = int(torch.randint(len(available) - count + 1, (), generator=generator))
        indices.append(available[start:start + count])
        remaining -= count
    return torch.cat(indices).sort().values


def interface_seed(coords, chain_index, cutoff_angstrom=8.0, chunk_size=256):
    """Densest inter-chain Cα site and its nearest opposite-chain partner.

    Deterministic ties follow source residue order. Chunk distances to avoid a
    persistent full-assembly N×N allocation in every data-loader worker.
    """
    if not math.isfinite(cutoff_angstrom) or cutoff_angstrom <= 0 or chunk_size < 1:
        raise ValueError('Interface cutoff and distance chunk size must be positive')
    if chain_index.unique().numel() < 2:
        return None
    scores = torch.zeros(len(coords), dtype=torch.long, device=coords.device)
    for start in range(0, len(coords), chunk_size):
        stop = min(start + chunk_size, len(coords))
        distance = torch.cdist(coords[start:stop], coords, compute_mode='donot_use_mm_for_euclid_dist')
        cross = chain_index[start:stop, None] != chain_index[None, :]
        scores[start:stop] = ((distance < cutoff_angstrom) & cross).sum(-1)
    anchor = int(scores.argmax())
    if int(scores[anchor]) == 0:
        return None
    distance2 = (coords - coords[anchor]).square().sum(-1)
    distance2 = distance2.masked_fill(chain_index == chain_index[anchor], float('inf'))
    partner = int(distance2.argmin())
    return torch.tensor([anchor, partner], dtype=torch.long, device=coords.device)


def spatial_crop(coords, size, generator, center_jitter=0.5, chain_index=None,
                 interface_cutoff_angstrom=8.0):
    """Existing nearest-residue crop, centered deterministically at an interface.

    Interface crops use the contact-pair midpoint, with no center jitter, and
    retain the seed pair when the budget permits. Monomers and structures without
    an observed interface retain the original random-center/jitter fallback.
    """
    size = min(size, len(coords))
    seed = interface_seed(coords, chain_index, interface_cutoff_angstrom) if chain_index is not None else None
    if seed is not None:
        center = coords[seed].mean(0)
        distance2 = (coords - center).square().sum(-1)
        selected = seed[:size]
        distance2[selected] = float('inf')
        extra = torch.argsort(distance2, stable=True)[:size - len(selected)]
        return torch.cat([selected, extra]).sort().values
    anchor = int(torch.randint(len(coords), (), generator=generator))
    distances = (coords - coords[anchor]).square().sum(-1)
    radius = distances.kthvalue(size).values.sqrt()
    direction = torch.randn(3, generator=generator)
    direction = direction / direction.norm().clamp_min(1e-8)
    displacement = torch.rand((), generator=generator) * radius * center_jitter
    center = coords[anchor] + direction * displacement
    return (coords - center).square().sum(-1).topk(size, largest=False).indices.sort().values


def crop_indices(coords, chain_index, size, spatial_probability, center_jitter, generator,
                 sequential_min_residues=32, interface_cutoff_angstrom=8.0):
    if size is None or size <= 0 or len(coords) <= size:
        return torch.arange(len(coords))
    if torch.rand((), generator=generator) < spatial_probability:
        return spatial_crop(coords, size, generator, center_jitter, chain_index, interface_cutoff_angstrom)
    return sequential_crop(chain_index, size, generator, sequential_min_residues)


def complete_chain_indices(coords, chain_index, sequence_lengths, max_residues):
    """Select whole chains within a full-sequence token budget, preferring neighbors.

    Keep the complete assembly when it fits. Otherwise seed with the longest
    eligible chain and greedily add the closest chain that still fits. Spatial
    proximity is a preference, not a connectivity requirement. No chain is cut;
    return an empty selection when even one complete chain cannot fit.
    """
    if max_residues < 1:
        raise ValueError('Validation generation residue budget must be positive')
    chains = chain_index.unique(sorted=True).tolist()
    if sum(sequence_lengths[c] for c in chains) <= max_residues:
        return torch.arange(len(coords))
    candidates = [c for c in chains if 0 < sequence_lengths[c] <= max_residues]
    if not candidates:
        return torch.empty(0, dtype=torch.long)
    first = max(candidates, key=lambda c: (sequence_lengths[c], -c))
    selected, remaining = [first], max_residues - sequence_lengths[first]
    candidates.remove(first)
    while True:
        fitting = [c for c in candidates if sequence_lengths[c] <= remaining]
        if not fitting:
            break
        selected_coords = coords[torch.isin(chain_index, torch.tensor(selected))]

        def distance(c):
            points = coords[chain_index == c]
            closest = float('inf')
            for start in range(0, len(points), 256):
                closest = min(closest, float(torch.cdist(points[start:start + 256], selected_coords,
                                     compute_mode='donot_use_mm_for_euclid_dist').min()))
            return closest, -sequence_lengths[c], c

        chosen = min(fitting, key=distance)
        selected.append(chosen)
        remaining -= sequence_lengths[chosen]
        candidates.remove(chosen)
    return torch.where(torch.isin(chain_index, torch.tensor(selected)))[0]
