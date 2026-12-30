"""Conservative memory planning from the current model's saved tensor shapes."""

import math

import torch

from src.model.attention import exact_attention
from src.model.surpass import SurPass


def synthetic_batch(config, batch_size, device):
    """All residues present at the full crop budget, with cached PLM features."""
    n = config.data.crop_size
    if not n or n < 2:
        raise ValueError('Memory planning requires data.crop_size >= 2')
    shape = (batch_size, n)
    batch = {'mask': torch.ones(shape, dtype=torch.bool, device=device),
             'aatype': torch.zeros(shape, dtype=torch.long, device=device),
             'chain_break': torch.zeros(shape, dtype=torch.long, device=device),
             'chain_index': (torch.arange(n, device=device) // max(n // 2, 1)).expand(shape),
             'residue_index': torch.arange(n, device=device).expand(shape),
             'coords': torch.randn(*shape, 3, device=device) * 10.0}
    batch['coords'] = batch['coords'] - batch['coords'].mean(1, keepdim=True)
    if config.model.plm_dim:
        batch['plm_embedding'] = torch.randn(*shape, config.model.plm_dim, device=device)
    return batch


def estimate_memory(config, memory_gb=40., utilization=.85, activation_factor=1.3):
    """Shape accounting, not a measured CUDA maximum. GB means 10^9 bytes.

    Count unique saved nonparameter storages for a full fp32 explicit forward.
    BM predictions have batch 2B. Add 30% for loss/JVP/backward workspace and
    15% whole-device headroom. 24 bytes/parameter covers parameters, gradients,
    Adam moments, EMA, plus an optimizer-sized temporary. Cached E1 is an input,
    not a resident language model. FM's fp32 explicit estimate is conservative.
    """
    if memory_gb <= 0 or not 0 < utilization < 1 or activation_factor < 1:
        raise ValueError('Invalid memory budget or safety factors')
    if any(config.get('auxiliary', {}).values()):
        raise ValueError('This estimator covers structure-only training; disable auxiliary losses')
    paired = config.generative.name == 'beckmann'
    with torch.device('meta'):
        model = SurPass(**dict(config.model))
        batch = synthetic_batch(config, 2 if paired else 1, 'meta')
        time = torch.ones(len(batch['mask']))
    parameter_storages = {t.untyped_storage()._cdata for t in list(model.parameters()) + list(model.buffers())}
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage._cdata not in parameter_storages:
            saved[storage._cdata] = storage
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor), exact_attention():
        model(batch, batch['coords'], time)
    parameters = sum(p.numel() for p in model.parameters())
    fixed = 24 * parameters
    activations = sum(storage.nbytes() for storage in saved.values())
    per_sample = math.ceil(activations * activation_factor)
    limit = memory_gb * 10**9 * utilization
    maximum = max(0, math.floor((limit - fixed) / per_sample))
    return {'kind': 'estimate_not_cuda_measurement', 'parameters': parameters, 'memory_budget_gb': memory_gb,
            'validation_generation_max_residues': config.train.get('validation_max_residues', 512),
            'budget_utilization': utilization, 'crop_residues': config.data.crop_size,
            'method': config.generative.name, 'prediction_batch_multiplier': 2 if paired else 1,
            'fixed_bytes': fixed, 'saved_activation_bytes_per_sample': activations,
            'activation_workspace_factor': activation_factor, 'planned_bytes_per_sample': per_sample,
            'estimated_max_batch_size': maximum,
            'suggested_batch_size': 2 ** (maximum.bit_length() - 1) if maximum else 0,
            'configured_batch_size': config.train.batch_size,
            'configured_batch_estimated_gb': (fixed + config.train.batch_size * per_sample) / 10**9,
            'assumptions': 'Single GPU, full crop, fp32 explicit attention, AdamW + EMA; no activation checkpointing. '
                           'CUDA allocator/workspaces/JVP are approximated; validate with --probe.'}
