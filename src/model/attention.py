"""Attention kernels with identical learned biases/masks and an exact AD path.

Flex compiles only the attention operation, keeping model/optimizer execution
in eager PyTorch. Its isolated compile cache is not shared with the E1 embedder.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import importlib.util
import math
import re
import warnings

import torch
from torch.nn import functional as F

_BACKENDS = {'auto', 'explicit', 'sdpa', 'flex'}
_EXACT = ContextVar('surpass_exact_attention', default=False)
_FLEX = None
_FLEX_OPTIONS = None
_FLEX_RESOURCE_FAILURES = {}


def validate_backend(backend):
    if backend not in _BACKENDS:
        raise ValueError(f'Unknown attention backend {backend!r}; choose from {sorted(_BACKENDS)}')
    return backend


@contextmanager
def exact_attention():
    """Use the same explicit arithmetic for a BM target and its trainable prediction."""
    token = _EXACT.set(True)
    try:
        yield
    finally:
        _EXACT.reset(token)


def _torch_version():
    match = re.match(r'(\d+)\.(\d+)', torch.__version__)
    return tuple(map(int, match.groups())) if match else (0, 0)


def flex_unavailable_reason(query):
    # >=2.6 is needed for gradients of captured learned score_mod biases.
    if query.device.type != 'cuda':
        return 'FlexAttention is enabled only on CUDA in SurPass'
    if _torch_version() < (2, 6):
        return 'learned FlexAttention bias gradients require PyTorch >=2.6 (2.8+ recommended)'
    if torch.cuda.get_device_capability(query.device)[0] < 8:
        return 'SurPass FlexAttention requires an Ampere-or-newer CUDA GPU (SM80+)'
    if query.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        return f'unsupported FlexAttention dtype: {query.dtype}'
    dimension = query.shape[-1]
    if dimension < 16 or dimension > 256 or dimension & (dimension - 1):
        return 'FlexAttention head dimension must be a power of two between 16 and 256'
    if importlib.util.find_spec('triton') is None:
        return 'Triton is not installed in this CUDA environment'
    return None


def resolve_backend(requested, query):
    validate_backend(requested)
    # functorch transforms can wrap even inputs independent of the JVP direction.
    # Route the entire transformed function, including its encoder, to explicit AD.
    transformed = torch._C._are_functorch_transforms_active()
    if _EXACT.get() or transformed or requested == 'explicit':
        return 'explicit'
    if requested == 'sdpa':
        return 'sdpa'
    if requested == 'auto':
        if query.device.type != 'cuda':
            return 'explicit'
        return 'sdpa' if flex_unavailable_reason(query) else 'flex'
    reason = flex_unavailable_reason(query)
    if reason:
        raise RuntimeError(f'{reason}. Use attention_backend=auto, sdpa or explicit.')
    return 'flex'


def explicit_attention(query, key, value, bias, selection, logits=None):
    if logits is None:
        logits = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1]) + bias
    logits = logits.masked_fill(~selection[:, None], -torch.finfo(logits.dtype).max)
    weights = logits.float().softmax(-1).to(value.dtype) * selection[:, None]
    return weights @ value


def _flex_attention_kernel(query, key, value, bias, selection, row_has_keys):
    from torch.nn.attention.flex_attention import flex_attention

    def score_mod(score, batch, head, q_index, k_index):
        # Dummy key for an empty row avoids undefined all-masked-row derivatives.
        # The whole row is zeroed after attention, so this key carries no signal.
        allowed = selection[batch, q_index, k_index] | (~row_has_keys[batch, q_index] & (k_index == 0))
        return torch.where(allowed, score + bias[batch, head, q_index, k_index], -float('inf'))

    return flex_attention(query, key, value, score_mod=score_mod, kernel_options=_FLEX_OPTIONS)


def _get_flex_attention():
    global _FLEX, _FLEX_OPTIONS
    if _FLEX is None:
        module = importlib.import_module('torch.nn.attention.flex_attention')
        options = getattr(getattr(module, 'FlexKernelOptions', None), '__annotations__', {})
        # Recent releases also expose FA4; its captured-bias backward is not supported.
        # Older releases only have the Triton implementation and do not accept BACKEND.
        _FLEX_OPTIONS = {'BACKEND': 'TRITON'} if 'BACKEND' in options else None
        _FLEX = torch.compile(_flex_attention_kernel, fullgraph=True, dynamic=True)
    return _FLEX


def _flex_resource_key(query):
    # A failed tile configuration need not be retried in every encoder/decoder
    # block. Retain SDPA for this device, dtype, head layout and grad mode even
    # when subsequent calls have a different batch or sequence length.
    return (query.device, query.dtype, query.shape[1], query.shape[-1], torch.is_grad_enabled())


def _is_flex_resource_error(error):
    # Inductor wraps Triton's resource errors. Match their specific diagnostic,
    # not a generic compiler error or CUDA allocator exhaustion: those must
    # propagate, including to the batch planner's CUDA-OOM handler.
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return False
    message = str(error).lower()
    return 'out of resource' in message and ('hardware limit' in message or 'shared memory' in message)


def flex_resource_fallbacks():
    """JSON-compatible diagnostics for the training-capacity report."""
    return [{'device': str(device), 'dtype': str(dtype), 'heads': heads, 'head_dimension': dimension,
             'grad_enabled': grad, 'reason': reason}
            for (device, dtype, heads, dimension, grad), reason in _FLEX_RESOURCE_FAILURES.items()]


def _sdpa_attention(query, key, value, bias, selection):
    mask = bias.float().masked_fill(~selection[:, None], -float('inf'))
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.)


def attention(query, key, value, bias, selection, backend='auto'):
    """[B,H,N,D] Q/K/V, broadcastable [B,H,N,N] bias, [B,N,N] True=allowed.

    Empty rows return zero with zero derivatives. Bias is never detached: contact,
    distance and low-rank pair parameters remain trainable with every backend.
    """
    selected = resolve_backend(backend, query)
    if selected == 'explicit':
        return explicit_attention(query, key, value, bias, selection)
    resource_key = _flex_resource_key(query)
    if selected == 'sdpa' or (backend == 'auto' and resource_key in _FLEX_RESOURCE_FAILURES):
        return _sdpa_attention(query, key, value, bias, selection)
    row_has_keys = selection.any(-1)
    expanded_bias = bias.expand(query.shape[0], query.shape[1], query.shape[-2], key.shape[-2])
    try:
        output = _get_flex_attention()(query.contiguous(), key.contiguous(), value.contiguous(),
                                       expanded_bias, selection, row_has_keys)
    except Exception as error:
        if backend != 'auto' or not _is_flex_resource_error(error):
            raise
        _FLEX_RESOURCE_FAILURES[resource_key] = str(error).splitlines()[0]
        warnings.warn(f'FlexAttention exceeded kernel resources on {query.device}; auto is using SDPA '
                      'for this dtype/head layout and grad mode. Set model.attention_backend=sdpa '
                      'to skip Flex compilation.', RuntimeWarning, stacklevel=2)
        return _sdpa_attention(query, key, value, bias, selection)
    return output * row_has_keys[:, None, :, None]
