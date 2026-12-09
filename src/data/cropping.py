"""On-the-fly crops; indices always return in chain/sequence order."""

import torch


def sequential_crop(chain_index, size, generator):
    """One contiguous segment per selected chain, with a random residue budget.

    When the budget permits, every chain contributes at least one residue.
    The remaining budget is allocated in proportion to remaining chain lengths.
    """
    chains, counts = torch.unique(chain_index, sorted=True, return_counts=True)
    if len(chains) > size:
        chosen = torch.randperm(len(chains), generator=generator)[:size].sort().values
        chains, counts = chains[chosen], counts[chosen]
    allocation = torch.ones(len(chains), dtype=torch.long)
    remaining = torch.repeat_interleave(torch.arange(len(chains)), counts - 1)
    extra = torch.randperm(len(remaining), generator=generator)[:size - len(chains)]
    allocation += torch.bincount(remaining[extra], minlength=len(chains))
    indices = []
    for chain, count in zip(chains, allocation):
        available = torch.where(chain_index == chain)[0]
        start = int(torch.randint(len(available) - int(count) + 1, (), generator=generator))
        indices.append(available[start:start + int(count)])
    return torch.cat(indices).sort().values


def spatial_crop(coords, size, generator, center_jitter=0.5):
    """Nearest residues to a displaced, uniformly selected residue; no contact labels."""
    anchor = int(torch.randint(len(coords), (), generator=generator))
    distances = (coords - coords[anchor]).square().sum(-1)
    radius = distances.kthvalue(size).values.sqrt()
    direction = torch.randn(3, generator=generator)
    direction = direction / direction.norm().clamp_min(1e-8)
    displacement = torch.rand((), generator=generator) * radius * center_jitter
    center = coords[anchor] + direction * displacement
    return (coords - center).square().sum(-1).topk(size, largest=False).indices.sort().values


def crop_indices(coords, chain_index, size, spatial_probability, center_jitter, generator):
    if size is None or size <= 0 or len(coords) <= size:
        return torch.arange(len(coords))
    if torch.rand((), generator=generator) < spatial_probability:
        return spatial_crop(coords, size, generator, center_jitter)
    return sequential_crop(chain_index, size, generator)
