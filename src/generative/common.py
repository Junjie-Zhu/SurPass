import torch


def center(coords, mask):
    coords = coords * mask[..., None]
    mean = coords.sum(-2, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)[..., None]
    return (coords - mean) * mask[..., None]


def gaussian_like(coords, mask, scale_angstrom=10.0, generator=None):
    noise = torch.randn(coords.shape, dtype=coords.dtype, device=coords.device, generator=generator)
    return center(noise * scale_angstrom, mask)


from src.losses.coordinates import masked_mse, weighted_mean


def cache_sequence(model, features):
    if hasattr(model, 'encode'):
        return {**features, '_sequence_encoding': model.encode(features)}
    return features
