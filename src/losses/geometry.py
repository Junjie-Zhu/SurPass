"""Whole-complex SO(3) augmentation and stopped, proper Kabsch label alignment."""

import torch


def centered_random_rotation(coords, generator=None):
    """One uniform proper rotation for the entire [N,3] complex, never per chain."""
    coords = coords - coords.mean(0, keepdim=True)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator, device=coords.device, dtype=coords.dtype))
    signs = torch.where(torch.diagonal(r) < 0, -1., 1.)
    q = q * signs[None]
    q[:, -1] *= torch.linalg.det(q).sign()
    return coords @ q


@torch.no_grad()
def rigid_align(mobile, target, mask):
    """Align mobile to target using one det(R)=+1 transform per complex.

    Stop the fit, including the target, so no SVD/JVP/higher-order gradients are
    introduced. Gradients of a prediction-vs-aligned-label loss flow to prediction.
    Rank-deficient/short crops are valid: SVD is only used without differentiation.
    """
    mobile, target = mobile.detach().float(), target.detach().float()
    weight = mask[..., None].float()
    count = weight.sum(-2, keepdim=True).clamp_min(1)
    mean_m = (mobile * weight).sum(-2, keepdim=True) / count
    mean_t = (target * weight).sum(-2, keepdim=True) / count
    a, b = (mobile - mean_m) * weight, (target - mean_t) * weight
    # Disable autocast: Kabsch/SVD always runs in fp32, including FM bfloat16 training.
    with torch.autocast(mobile.device.type, enabled=False):
        u, _, vh = torch.linalg.svd(a.transpose(-1, -2) @ b)
        det = torch.linalg.det(u @ vh)
        correction = torch.ones((*det.shape, 3), device=mobile.device)
        correction[..., -1] = torch.where(det < 0, -1., 1.)
        rotation = (u * correction[..., None, :]) @ vh
        return ((mobile - mean_m) @ rotation + mean_t) * weight
