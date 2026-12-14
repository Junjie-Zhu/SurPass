"""Pad residue tensors only. Metadata remains a list; mask is True for real residues."""

import torch


def collate_samples(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    keys = set(samples[0])
    if any(set(sample) != keys for sample in samples):
        raise ValueError("All samples must provide the same feature keys")
    length = max(len(sample["mask"]) for sample in samples)
    batch = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if not isinstance(values[0], torch.Tensor):
            batch[key] = values
            continue
        if values[0].ndim == 0:
            batch[key] = torch.stack(values)
            continue
        axis_length = max(len(v) for v in values) if key.startswith('interaction_') else length
        fill = float('nan') if key in {'idr_labels', 'interface_labels'} else 0
        padded = values[0].new_full((len(values), axis_length, *values[0].shape[1:]), fill)
        for i, value in enumerate(values):
            padded[i, :len(value)] = value
        batch[key] = padded
    return batch
