"""Symmetric sequence contacts, chain-pair interaction evidence and Cα quality.

These are distinct statistical outputs. Attention gates/chemical channels are
inspectable model components, not measurements of physical energies or kinetics.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def chemical_features():
    # Kyte-Doolittle hydropathy / 4.5, approximate charge, polar, aromatic, Gly, Pro.
    amino = 'ACDEFGHIKLMNPQRSTVWYX'
    hydro = [1.8, 2.5, -3.5, -3.5, 2.8, -.4, -3.2, 4.5, -3.9, 3.8,
             1.9, -3.5, -1.6, -3.5, -4.5, -.8, -.7, 4.2, -.9, -1.3, 0.]
    return torch.tensor([[hydro[i] / 4.5, float(a in 'KR') - float(a in 'DE'),
                          float(a in 'STNQDEKRH'), float(a in 'FWY'),
                          float(a == 'G'), float(a == 'P')] for i, a in enumerate(amino)])


def pair_mask(features):
    mask = features['mask']
    return mask[:, :, None] & mask[:, None, :]


class ContactReadout(nn.Module):
    def __init__(self, dimension, rank=32):
        super().__init__()
        self.left = nn.Linear(dimension, rank, bias=False)
        self.right = nn.Linear(dimension, rank, bias=False)
        self.offset = nn.Parameter(torch.tensor(-2.))
        self.chemical_weights = nn.Parameter(torch.zeros(3))
        self.register_buffer('chemistry', chemical_features())

    def forward(self, tokens, features):
        left, right = self.left(tokens), self.right(tokens)
        latent = left @ right.transpose(-1, -2) / math.sqrt(left.shape[-1])
        latent = (latent + latent.transpose(-1, -2)) / 2
        chem = self.chemistry[features['aatype']]
        # Symmetric channels: hydrophobic association, charge complementarity, aromaticity.
        channels = torch.stack([chem[..., 0, None] * chem[:, None, :, 0],
                                -chem[..., 1, None] * chem[:, None, :, 1],
                                chem[..., 3, None] * chem[:, None, :, 3]], -1)
        return latent + (channels * self.chemical_weights).sum(-1) + self.offset


class AnnotationHeads(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.SiLU(), nn.Linear(dimension, 1))
        self.idr = nn.Linear(dimension, 1)
        self.quality = nn.Sequential(nn.Linear(3 * dimension + 4, dimension), nn.SiLU(), nn.Linear(dimension, 1))

    def forward(self, tokens, contacts, features, candidate_coords=None):
        mask, chain = features['mask'], features['chain_index']
        valid = pair_mask(features)
        cross = (chain[:, :, None] != chain[:, None, :]) & valid
        # Number of chains is independent of geometry, used only in the auxiliary path.
        count = int(chain[mask].max().item()) + 1
        membership = F.one_hot(chain, count).to(tokens.dtype) * mask[..., None]
        lengths = membership.sum(1).clamp_min(1)
        pooled = torch.einsum('bnc,bnd->bcd', membership, tokens) / lengths[..., None]
        a, b = pooled[:, :, None], pooled[:, None, :]
        pair_features = torch.cat([(a + b).expand(-1, count, count, -1), (a - b).abs()], -1)
        interaction = self.pair(pair_features).squeeze(-1)
        # Log-mean-exp multiple-instance evidence ties chain labels to residue contacts.
        evidence = []
        for i in range(count):
            rows = []
            for j in range(count):
                select = (chain[:, :, None] == i) & (chain[:, None, :] == j) & valid
                size = select.sum((-1, -2))
                value = contacts.masked_fill(~select, -1e4).flatten(1).logsumexp(-1) - size.clamp_min(1).log()
                rows.append(torch.where(size > 0, value, torch.zeros_like(value)))
            evidence.append(torch.stack(rows, -1))
        interaction = interaction + torch.stack(evidence, 1)
        interface = contacts.masked_fill(~cross, -1e4).logsumexp(-1) - cross.sum(-1).clamp_min(1).log()
        output = {'contact_logits': contacts, 'interaction_logits': interaction,
                  'interaction_mask': (membership.sum(1) > 0)[:, :, None] & (membership.sum(1) > 0)[:, None, :]
                                      & ~torch.eye(count, dtype=torch.bool, device=chain.device)[None],
                  'interface_logits': interface, 'idr_logits': self.idr(tokens).squeeze(-1)}
        if candidate_coords is not None:
            # Detached candidates stop quality supervision moving the generator's coordinates.
            coords = candidate_coords.detach().float()
            distance2 = (coords[:, :, None] - coords[:, None, :]).square().sum(-1)
            no_self = valid & ~torch.eye(len(chain[0]), dtype=torch.bool, device=chain.device)[None]
            intra = no_self & ~cross
            pools, summaries = [], []
            quality_scale_angstrom = 10.0
            for select in (intra, cross):
                weight = torch.exp(-distance2 / (2 * quality_scale_angstrom**2)) * select
                pools.append(weight.to(tokens.dtype) @ tokens / weight.sum(-1, keepdim=True).clamp_min(1e-6))
                summaries.extend([weight.sum(-1).log1p(),
                                  (distance2 / quality_scale_angstrom**2 * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)])
            quality_input = torch.cat([tokens, *pools, torch.stack(summaries, -1).to(tokens.dtype)], -1)
            output['quality_logits'] = self.quality(quality_input).squeeze(-1)
        return output
