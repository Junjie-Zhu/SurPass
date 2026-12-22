"""Optional sequence/contact/quality supervision; disabled for the PDB trial."""

import torch
from torch import nn
from torch.nn import functional as F

from src.generative.beckmann import BeckmannMap
from src.generative.common import gaussian_like, weighted_mean
from src.model.heads import pair_mask


def masked_bce(logits, targets, weights):
    valid = torch.isfinite(targets) & (weights > 0)
    safe = torch.where(valid, targets, torch.zeros_like(targets))
    loss = F.binary_cross_entropy_with_logits(logits.float(), safe.float(), reduction='none')
    return weighted_mean(loss.flatten(), (weights * valid).flatten())


def ca_lddt(candidate, reference, features, cutoff_angstrom=15.0):
    """Rotation-invariant Cα lDDT target; Å, excluding self and unobserved residues."""
    with torch.no_grad():
        true = torch.cdist(reference.float(), reference.float())
        predicted = torch.cdist(candidate.float(), candidate.float())
        valid = pair_mask(features) & (true < cutoff_angstrom) & (true > 1e-6)
        delta = (predicted - true).abs()
        thresholds = delta.new_tensor([.5, 1., 2., 4.])
        scores = (delta[..., None] < thresholds).float().mean(-1)
        counts = valid.sum(-1)
        target = (scores * valid).sum(-1) / counts.clamp_min(1)
        return target, counts > 0


class AnnotatedObjective(nn.Module):
    def __init__(self, network, method, auxiliary=None):
        super().__init__()
        self.network, self.method = network, method
        self.weights = dict(auxiliary or {})
        for key, value in self.weights.items():
            if key not in {'contact', 'interaction', 'idr', 'interface', 'quality'} or value < 0:
                raise ValueError(f'Invalid auxiliary loss weight {key}: {value}')

    def forward(self, batch):
        structural = batch.get('structure_weight', torch.ones(len(batch['mask']), device=batch['mask'].device)) > 0
        subset = {k: v[structural] for k, v in batch.items() if isinstance(v, torch.Tensor)}
        total, terms = None, {}
        if structural.any():
            total, terms = self.method.loss(self.network, subset)
        if not any(self.weights.values()):
            if total is None:
                raise ValueError('Sequence-only batch has no enabled auxiliary objective')
            return total, terms
        candidate = None
        if self.weights.get('quality', 0) and structural.any():
            # Train quality on detached predictions from the current generator, not on
            # the input structure scored against itself. Full rollout calibration is future work.
            with torch.no_grad():
                clean, mask = subset['coords'], subset['mask']
                noise = gaussian_like(clean, mask, self.method.noise_scale_angstrom)
                t = .2 + .75 * torch.rand(len(clean), device=clean.device)
                xt = (1 - t[:, None, None]) * noise + t[:, None, None] * clean
                condition = torch.full_like(t, self.method.read_anchor) if isinstance(self.method, BeckmannMap) else t
                pred = self.network(subset, xt, condition)
                estimate = pred if isinstance(self.method, BeckmannMap) or self.method.prediction == 'coordinates' else xt + (1 - t[:, None, None]) * pred
                candidate = torch.zeros_like(batch['coords'])
                candidate[structural] = estimate.to(candidate.dtype)
        output = self.network(batch, mode='auxiliary', candidate_coords=candidate)
        # A graph-connected zero supports ranks with no labels for a particular task.
        if total is None:
            total = output['contact_logits'].sum() * 0
        sample_weight = batch.get('structure_weight', structural.float())
        if self.weights.get('contact', 0):
            valid = pair_mask(batch) & (batch['chain_index'][:, :, None] != batch['chain_index'][:, None, :])
            valid = valid & structural[:, None, None]
            distance = torch.cdist(batch['coords'].float(), batch['coords'].float())
            target = distance < 8.0
            logits = output['contact_logits'].float()
            # Equal contribution from present/absent contacts, separately per example.
            value = torch.zeros(len(logits), device=logits.device)
            classes = torch.zeros_like(value)
            for label in (True, False):
                select = valid & (target == label)
                count = select.sum((-1, -2))
                error = F.softplus(-logits if label else logits)
                value = value + (error * select).sum((-1, -2)) / count.clamp_min(1)
                classes = classes + (count > 0)
            loss = weighted_mean(value / classes.clamp_min(1), sample_weight * (classes > 0))
            total = total + self.weights['contact'] * loss
            terms['contact'] = loss.detach()
        if self.weights.get('interaction', 0):
            pairs = batch['interaction_pairs']
            weights = batch['interaction_weights']
            # Masked cropped-away chain IDs can exceed the locally present chain count.
            if pairs.numel():
                valid = (pairs < output['interaction_logits'].shape[-1]).all(-1)
                pairs = pairs.clamp(0, output['interaction_logits'].shape[-1] - 1)
                rows = torch.arange(len(pairs), device=pairs.device)[:, None]
                logits = output['interaction_logits'][rows, pairs[..., 0], pairs[..., 1]]
                loss = masked_bce(logits, batch['interaction_targets'], weights * valid)
            else:
                loss = output['interaction_logits'].sum() * 0
            total = total + self.weights['interaction'] * loss
            terms['interaction'] = loss.detach()
            terms['labels_interaction'] = (weights > 0).sum().detach()
        for task in ('idr', 'interface'):
            if not self.weights.get(task, 0):
                continue
            weights = batch['mask'].float()
            if task == 'interface':
                cross = pair_mask(batch) & (batch['chain_index'][:, :, None] != batch['chain_index'][:, None, :])
                weights = weights * cross.any(-1)
            loss = masked_bce(output[f'{task}_logits'], batch[f'{task}_labels'], weights)
            total = total + self.weights[task] * loss
            terms[task] = loss.detach()
            terms[f'labels_{task}'] = (torch.isfinite(batch[f'{task}_labels']) & (weights > 0)).sum().detach()
        if candidate is not None:
            target, valid = ca_lddt(candidate, batch['coords'], batch)
            loss = masked_bce(output['quality_logits'], target, valid * sample_weight[:, None])
            total = total + self.weights['quality'] * loss
            terms['quality'] = loss.detach()
            terms['labels_quality'] = (valid & (sample_weight[:, None] > 0)).sum().detach()
        return total, terms
