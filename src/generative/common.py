import torch


def center(coords, mask):
    coords = coords * mask[..., None]
    mean = coords.sum(-2, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)[..., None]
    return (coords - mean) * mask[..., None]


def gaussian_like(coords, mask, scale=1.0, generator=None):
    noise = torch.randn(coords.shape, dtype=coords.dtype, device=coords.device, generator=generator)
    return center(noise * scale, mask)


def masked_mse(prediction, target, mask):
    error = ((prediction.float() - target.float()).square() * mask[..., None]).sum((-1, -2))
    return error / (3 * mask.sum(-1)).clamp_min(1)


def adaptive_loss(prediction, target, mask, power, epsilon):
    """Per-coordinate normalization makes variable crop lengths comparable."""
    error = masked_mse(prediction, target, mask)
    weight = (error.detach() + epsilon).pow(-power)
    return (error * weight).mean()
