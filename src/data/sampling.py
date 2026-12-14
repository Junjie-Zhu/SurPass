"""Optional source-balanced draws, shared across DDP ranks and reproducible by epoch."""

import math
from collections import Counter

import torch
from torch.utils.data import Sampler


class SourceSampler(Sampler):
    def __init__(self, dataset, source_weights, seed=42, rank=0, world_size=1):
        kinds = [part.records[row].get('source_kind', 'structure' if part.records[row].get('path') else 'sequence')
                 for part, row in dataset.rows]
        counts = Counter(kinds)
        unknown = set(source_weights) - counts.keys()
        if unknown:
            raise ValueError(f'Sampling weights name absent sources: {sorted(unknown)}')
        masses = {kind: float(source_weights.get(kind, 1)) for kind in counts}
        if any(not math.isfinite(value) or value < 0 for value in masses.values()) or not sum(masses.values()):
            raise ValueError('Source sampling weights must be finite, nonnegative, with positive total')
        self.weights = torch.tensor([masses[k] / counts[k] for k in kinds], dtype=torch.double)
        self.seed, self.rank, self.world_size, self.epoch = seed, rank, world_size, 0
        self.size = math.ceil(len(dataset) / world_size)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.size * self.world_size, replacement=True, generator=generator)
        return iter(indices[self.rank::self.world_size].tolist())
