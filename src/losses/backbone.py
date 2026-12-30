"""Local geometry of consecutive, observed Cα atoms, in angstroms."""

import torch
import torch.nn.functional as F

from src.losses.coordinates import weighted_mean


def signed_chirality(edges):
    """Normalized signed volume for each sliding window of three bond vectors."""
    # Bound gradients for collapsed predictions far below normal Cα spacing.
    unit = F.normalize(edges, dim=-1, eps=0.5)
    normal = torch.linalg.cross(unit[:, :-2], unit[:, 1:-1])
    return (normal * unit[:, 2:]).sum(-1)


def backbone_losses(prediction, clean, mask, batch, weights=None):
    """Average each term per structure, excluding structures with no valid windows."""
    observed = mask.bool()
    if 'observed_mask' in batch:
        observed = observed & batch['observed_mask'].bool()
    valid = observed[:, :-1] & observed[:, 1:]
    valid &= batch['chain_index'].diff(dim=1) == 0
    valid &= batch['residue_index'].diff(dim=1) == 1
    if 'sequence_index' in batch:
        valid &= batch['sequence_index'].diff(dim=1) == 1
    if 'chain_break' in batch:
        valid &= ~batch['chain_break'][:, 1:].bool()

    def mean(error, select):
        count = select.sum(1)
        per_structure = (error * select).sum(1) / count.clamp_min(1)
        present = count > 0
        return weighted_mean(per_structure, present if weights is None else weights * present)

    pred = prediction.float().diff(dim=1).masked_fill(~valid[..., None], 0.)
    ref = clean.detach().float().diff(dim=1).masked_fill(~valid[..., None], 0.)
    distance_error = F.smooth_l1_loss(pred.norm(dim=-1), ref.norm(dim=-1), beta=0.5, reduction='none')
    windows = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    chirality_error = (signed_chirality(pred) - signed_chirality(ref)).square()
    return mean(distance_error, valid), mean(chirality_error, windows)
