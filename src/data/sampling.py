"""Cluster-first or source-balanced draws, reproducible by epoch and DDP rank."""

import math
from collections import Counter

import torch
from torch.utils.data import Sampler

from src.data.clustering import pdb_id


def dataset_records(dataset):
    if hasattr(dataset, 'rows'):
        return [part.records[row] for part, row in dataset.rows]
    return dataset.records


def source_kind(record):
    return record.get('source_kind', 'structure' if record.get('path') else 'sequence')


class ClusterSampler(Sampler):
    """One draw per chain cluster: choose an entry, then a full model/assembly.

    Repeated chains within a complex have no extra sampling mass. Entries with
    many conformers have the same entry probability as entries with one model.
    A multimer can be selected by each of its distinct chain clusters.
    """
    def __init__(self, dataset, source_weights=None, seed=42, rank=0, world_size=1):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError('Require world_size >= 1 and 0 <= rank < world_size')
        self.seed, self.rank, self.world_size, self.epoch = seed, rank, world_size, 0
        groups = {}
        balanced = bool(source_weights)
        for index, record in enumerate(dataset_records(dataset)):
            centers = record.get('chain_clusters')
            if not centers:
                raise ValueError(f"{record['id']}: missing chain_clusters; rerun scripts.split_dataset")
            entry = pdb_id(record) or record.get('source') or record['id']
            for center in sorted(set(centers)):
                key = (source_kind(record) if balanced else '', center)
                groups.setdefault(key, {}).setdefault(entry, []).append(index)
        if not groups:
            raise ValueError('No chain clusters to sample')
        self.cluster_ids = sorted(groups)
        self.clusters = [[groups[key][entry] for entry in sorted(groups[key])] for key in self.cluster_ids]
        self.num_clusters = len(self.clusters)
        self.size = math.ceil(self.num_clusters / world_size)
        self.weights = None
        if balanced:
            kinds = [kind for kind, _ in self.cluster_ids]
            self.weights = source_probabilities(kinds, source_weights)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.weights is None:
            order = torch.randperm(self.num_clusters, generator=generator).tolist()
        else:
            order = torch.multinomial(self.weights, self.num_clusters, replacement=True,
                                      generator=generator).tolist()
        indices = []
        for cluster in order:
            entries = self.clusters[cluster]
            models = entries[torch.randint(len(entries), (), generator=generator).item()]
            indices.append(models[torch.randint(len(models), (), generator=generator).item()])
        # Match DDP step counts. Only the tail is padded; ordinary epochs visit
        # every center once, rather than drawing centers with replacement.
        total = self.size * self.world_size
        indices = (indices * math.ceil(total / len(indices)))[:total]
        return iter(indices[self.rank::self.world_size])


def source_probabilities(kinds, source_weights):
    counts = Counter(kinds)
    unknown = set(source_weights) - counts.keys()
    if unknown:
        raise ValueError(f'Sampling weights name absent sources: {sorted(unknown)}')
    masses = {kind: float(source_weights.get(kind, 1)) for kind in counts}
    if any(not math.isfinite(value) or value < 0 for value in masses.values()) or not sum(masses.values()):
        raise ValueError('Source sampling weights must be finite, nonnegative, with positive total')
    return torch.tensor([masses[k] / counts[k] for k in kinds], dtype=torch.double)


def make_train_sampler(dataset, mode='auto', source_weights=None, seed=42, rank=0, world_size=1):
    if mode not in {'auto', 'cluster', 'record'}:
        raise ValueError('data.sampling must be auto, cluster or record')
    annotated = [bool(r.get('chain_clusters')) for r in dataset_records(dataset)]
    if mode == 'cluster' or (mode == 'auto' and any(annotated)):
        return ClusterSampler(dataset, source_weights, seed, rank, world_size)
    if source_weights:
        return SourceSampler(dataset, source_weights, seed, rank, world_size)
    if world_size > 1:
        from torch.utils.data import DistributedSampler
        return DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    return None


class SourceSampler(Sampler):
    def __init__(self, dataset, source_weights, seed=42, rank=0, world_size=1):
        self.weights = source_probabilities([source_kind(r) for r in dataset_records(dataset)], source_weights)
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
