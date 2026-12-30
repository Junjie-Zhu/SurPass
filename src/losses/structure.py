"""Named BM/FM structure losses; paper weighting is explicitly opt-in.

BM = coordinate_mse_weight * (transport MSE + aligned endpoint MSE) + weighted lDDT and local geometry.
All coordinates are Å; raw MSE is Å². MSE is normalized by 3 * number of observed residues.
"""

import math

import torch
import torch.distributed as dist

from src.losses.backbone import backbone_losses
from src.losses.coordinates import masked_mse, weighted_mean
from src.losses.geometry import rigid_align


class StructureLoss:
    def __init__(self, rigid_alignment=True, smooth_lddt_weight=1., lddt_cutoff_angstrom=15.0,
                 lddt_temperature_angstrom=1.0, bm_transport_weight=1., bm_endpoint_weight=1.,
                 bm_normalize_transport=False, bm_transport_epsilon_angstrom2=1.0, bm_balance_gradients=False,
                 coordinate_mse_weight=.01, bond_weight=0., chirality_weight=0.):
        for name, value in (('bond_weight', bond_weight), ('chirality_weight', chirality_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        self.bond_weight = bond_weight
        self.chirality_weight = chirality_weight
        if not math.isfinite(smooth_lddt_weight) or smooth_lddt_weight < 0:
            raise ValueError('smooth_lddt_weight must be finite and nonnegative')
        if min(lddt_cutoff_angstrom, lddt_temperature_angstrom) <= 0:
            raise ValueError('lDDT cutoff and temperature must be positive')
        if not math.isfinite(coordinate_mse_weight) or coordinate_mse_weight <= 0:
            raise ValueError("coordinate_mse_weight must be finite and positive (Å^-2)")
        self.coordinate_mse_weight = coordinate_mse_weight
        self.rigid_alignment = rigid_alignment
        self.smooth_lddt_weight = smooth_lddt_weight
        self.lddt_cutoff_angstrom, self.lddt_temperature_angstrom = lddt_cutoff_angstrom, lddt_temperature_angstrom
        if any(not math.isfinite(w) or w <= 0 for w in (bm_transport_weight, bm_endpoint_weight, bm_transport_epsilon_angstrom2)):
            raise ValueError('BM weights and transport epsilon must be finite and positive')
        self.bm_transport_weight, self.bm_endpoint_weight = bm_transport_weight, bm_endpoint_weight
        self.bm_normalize_transport, self.bm_transport_epsilon_angstrom2 = bm_normalize_transport, bm_transport_epsilon_angstrom2
        self.bm_balance_gradients = bm_balance_gradients

    def coordinate_error(self, prediction, label, mask):
        label = rigid_align(label, prediction, mask) if self.rigid_alignment else label.detach()
        return masked_mse(prediction, label, mask)

    def smooth_lddt(self, prediction, label, mask):
        """Per-example AF3-style soft distance preservation; exclude self/padding.

        1 - mean_pairs mean_thresholds sigmoid((threshold - |d_pred-d_gt|)/tau),
        thresholds=(0.5,1.0,2.0,4.0) Å, d_gt < 15 Å. A crop with no valid
        pairs contributes zero. As with the plain sigmoid form, perfect geometry
        has a nonzero constant floor; this is a loss, not a calibrated lDDT score.
        """
        prediction, label = prediction.float(), label.detach().float()
        distance = torch.cdist(prediction, prediction)
        reference = torch.cdist(label, label)
        valid = mask[:, :, None] & mask[:, None, :]
        valid = valid & ~torch.eye(mask.shape[-1], dtype=torch.bool, device=mask.device)[None]
        valid = valid & (reference < self.lddt_cutoff_angstrom)
        difference = (distance - reference).abs()
        thresholds = difference.new_tensor([.5, 1., 2., 4.])
        score = ((thresholds - difference[..., None]) / self.lddt_temperature_angstrom).sigmoid().mean(-1)
        count = valid.sum((-1, -2))
        loss = ((1 - score) * valid).sum((-1, -2)) / count.clamp_min(1)
        return loss

    def _local_geometry(self, prediction, clean, mask, weights, batch, terms):
        if not (self.bond_weight or self.chirality_weight):
            return 0.
        if batch is None:
            raise ValueError('Backbone losses require a batch with chain and residue indices')
        bond, chirality = backbone_losses(prediction, clean, mask, batch, weights)
        terms.update(endpoint_bond=bond.detach(), endpoint_chirality=chirality.detach())
        return self.bond_weight * bond + self.chirality_weight * chirality

    @torch.no_grad()
    def _balance(self, transport_error, endpoint_error, mask, weights, normalization, head_features,
                 output_scale, synchronize):
        """Exact gradients of the two MSE terms w.r.t. the final linear weight.

        The head is a bias-free linear map, followed by unit conversion, masking,
        and centering. Both targets (including the Kabsch fit) are stopped. Thus
        dL/dW is a masked, centered residual/hidden-state outer product. This
        works in no-grad validation and avoids autograd.grad through DDP/JVP.
        lDDT and local geometry are kept outside this two-term balance.
        """
        if head_features is None:
            raise ValueError('BM gradient balancing requires final-layer features')
        from src.generative.common import center
        weights = torch.ones_like(normalization) if weights is None else weights.to(normalization)
        sample_scale = weights / weights.sum().clamp_min(1e-8)
        sample_scale = 2 * sample_scale / (3 * mask.sum(-1)).clamp_min(1)
        gradients = []
        for error, features, factor in zip(
                (transport_error, endpoint_error), head_features.chunk(2, 0),
                (normalization * self.bm_transport_weight * (1. if self.bm_normalize_transport else self.coordinate_mse_weight),
                 torch.ones_like(normalization) * self.bm_endpoint_weight * self.coordinate_mse_weight)):
            grad = error.float() * mask[..., None] * (sample_scale * factor)[:, None, None]
            grad = center(grad, mask) * output_scale
            gradient = torch.einsum('bnc,bnd->cd', grad, features.float())
            if synchronize and dist.is_available() and dist.is_initialized():
                dist.all_reduce(gradient)
                gradient /= dist.get_world_size()
            gradients.append(gradient.norm())
        norms = torch.stack(gradients)
        # A truly zero gradient cannot be rescued by multiplying its loss.
        factors = torch.where(norms > 1e-12, norms.max() / norms.clamp_min(1e-12), torch.ones_like(norms))
        return factors, norms

    def beckmann(self, transport_prediction, stopped_target, endpoint_prediction, clean, mask, weights=None,
                 head_features=None, output_scale=1., synchronize_balance=False, batch=None):
        # BM supplies sg(prediction + raw/projected JVP) in the prediction frame.
        # No additional Kabsch fit of that target, or reuse of the endpoint fit.
        stopped_target = stopped_target.detach()
        endpoint_target = rigid_align(clean, endpoint_prediction, mask) if self.rigid_alignment else clean.detach()
        transport_mse = masked_mse(transport_prediction, stopped_target, mask)
        normalization = (transport_mse.detach() + self.bm_transport_epsilon_angstrom2).reciprocal() if self.bm_normalize_transport else torch.ones_like(transport_mse)
        transport_raw = weighted_mean(transport_mse, weights)
        transport = weighted_mean(transport_mse * normalization, weights)
        endpoint = weighted_mean(masked_mse(endpoint_prediction, endpoint_target, mask), weights)
        smooth = weighted_mean(self.smooth_lddt(endpoint_prediction, clean, mask), weights) if self.smooth_lddt_weight else endpoint * 0
        factors = transport.new_ones(2)
        terms = {'bm_transport_mse': transport_raw.detach(), 'bm_endpoint_aligned_mse': endpoint.detach(),
                 'endpoint_smooth_lddt': smooth.detach()}
        if self.bm_normalize_transport:
            terms['bm_transport_normalized'] = transport.detach()
        if self.bm_balance_gradients:
            factors, norms = self._balance(transport_prediction - stopped_target, endpoint_prediction - endpoint_target,
                                          mask, weights, normalization, head_features, output_scale, synchronize_balance)
            terms.update(bm_transport_gradient_norm=norms[0], bm_endpoint_gradient_norm=norms[1],
                         bm_transport_balance=factors[0], bm_endpoint_balance=factors[1])
        transport_scale = 1. if self.bm_normalize_transport else self.coordinate_mse_weight
        total = (factors[0] * self.bm_transport_weight * transport_scale * transport
                 + factors[1] * self.bm_endpoint_weight * self.coordinate_mse_weight * endpoint + self.smooth_lddt_weight * smooth)
        local = self._local_geometry(endpoint_prediction, clean, mask, weights, batch, terms)
        return total + local, terms

    def flow_matching(self, raw_prediction, prediction_type, xt, noise, clean, time, mask, weights=None, batch=None):
        estimate = xt + (1 - time[:, None, None]) * raw_prediction if prediction_type == 'velocity' else raw_prediction
        if not self.rigid_alignment and prediction_type == 'velocity':
            mse = masked_mse(raw_prediction, clean - noise, mask)
        else:
            mse = self.coordinate_error(estimate, clean, mask) / ((1 - time).square() + 1e-5)
        flow = weighted_mean(mse, weights)
        smooth = weighted_mean(self.smooth_lddt(estimate, clean, mask), weights) if self.smooth_lddt_weight else flow * 0
        terms = {'fm_time_weighted_mse': flow.detach(), 'endpoint_smooth_lddt': smooth.detach()}
        local = self._local_geometry(estimate, clean, mask, weights, batch, terms)
        return self.coordinate_mse_weight * flow + self.smooth_lddt_weight * smooth + local, terms
