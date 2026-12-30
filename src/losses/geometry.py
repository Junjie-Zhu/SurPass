"""Whole-complex pose operations: augmentation, Kabsch fit and tangent projection."""

import torch


@torch.no_grad()
def split_rigid_motion(coords, tangent, mask):
    """Split [B,N,3] output tangents into global rigid motion and shape change.

    Fit min_(a,omega) sum_i mask_i ||u_i-a-omega×(p_i-mean(p))||².
    The angular normal equation is A*omega=sum_i r_i×(u_i-mean(u)),
    A=sum_i (||r_i||² I-r_i*r_i^T). One fit covers the entire complex.

    The pseudoinverse handles collapsed/collinear/short crops. Translation and
    rotation are removed; scale, internal and relative-chain motions remain.
    Use only inside the stopped BM target: no derivatives through this solve.
    This is the 3D angular-vector form of the rotational vertical projection in
    Nava-Yazdani et al. (2020), Sec. 2.1, Lemma 1, doi:10.1007/s10851-020-00945-w.
    We do not apply Kendall shape-space scale normalization.
    """
    if coords.ndim != 3 or coords.shape[-1] != 3 or tangent.shape != coords.shape or mask.shape != coords.shape[:-1]:
        raise ValueError('Expected coordinates/tangent [B,N,3] and mask [B,N]')
    dtype = torch.float64 if torch.float64 in (coords.dtype, tangent.dtype) else torch.float32
    with torch.autocast(coords.device.type, enabled=False):
        valid = mask[..., None].bool()
        # Ignore padded values even if a caller supplied nonfinite padding.
        p = torch.where(valid, coords.to(dtype), 0.)
        u = torch.where(valid, tangent.to(dtype), 0.)
        weight = valid.to(dtype)
        count = weight.sum(1, keepdim=True).clamp_min(1)
        r = (p - p.sum(1, keepdim=True) / count) * weight
        translation = u.sum(1, keepdim=True) / count
        w = (u - translation) * weight
        identity = torch.eye(3, dtype=dtype, device=coords.device)[None]
        inertia = (r.square().sum((1, 2))[:, None, None] * identity
                   - r.transpose(1, 2) @ r)
        torque = torch.cross(r, w, dim=-1).sum(1)
        omega = (torch.linalg.pinv(inertia, hermitian=True, rtol=1e-6) @ torque[..., None]).squeeze(-1)
        rotation = torch.cross(omega[:, None].expand_as(r), r, dim=-1)
        rigid = (translation + rotation) * weight
        return rigid, (u - rigid) * weight


def centered_random_rotation(coords, generator=None):
    """One uniform proper rotation for the entire [N,3] complex, never per chain."""
    coords = coords - coords.mean(0, keepdim=True)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator, device=coords.device, dtype=coords.dtype))
    signs = torch.where(torch.diagonal(r) < 0, -1., 1.)
    q = q * signs[None]
    q[:, -1] *= torch.linalg.det(q).sign()
    return coords @ q


@torch.no_grad()
def rigid_align(mobile, target, mask, *, output_mask=None):
    """Align mobile to target using one det(R)=+1 transform per complex.

    Stop the fit, including the target, so no SVD/JVP/higher-order gradients are
    introduced. Gradients of a prediction-vs-aligned-label loss flow to prediction.
    Rank-deficient/short crops are valid: SVD is only used without differentiation.
    output_mask optionally retains unresolved generated positions while fitting
    only observed reference atoms. By default the fit mask also masks the output.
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
        output_weight = weight if output_mask is None else output_mask[..., None].float()
        return ((mobile - mean_m) @ rotation + mean_t) * output_weight
