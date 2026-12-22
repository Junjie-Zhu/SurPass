import copy

import pytest
import torch

from src.generative.beckmann import BeckmannMap
from src.model.attention import attention, exact_attention, flex_unavailable_reason, resolve_backend
from src.model.layers import ChainGatedAttention, GatedAttention
from src.model.surpass import SurPass


@pytest.mark.parametrize('kind', [GatedAttention, ChainGatedAttention])
def test_sdpa_matches_explicit_outputs_and_learned_bias_gradients(kind):
    reference = kind(64, 4, 'explicit')
    fused = copy.deepcopy(reference)
    fused.attention_backend = 'sdpa'
    mask = torch.tensor([[True] * 9, [True] * 5 + [False] * 4, [False] * 9])
    chain = torch.tensor([[0] * 9, [0, 0, 1, 1, 2, 0, 0, 0, 0], [0] * 9])
    cross = chain[:, :, None] != chain[:, None, :]
    tokens = torch.randn(3, 9, 64, requires_grad=True)
    bias = torch.randn(3, 4, 9, 9, requires_grad=True)
    other_tokens = tokens.detach().clone().requires_grad_()
    other_bias = bias.detach().clone().requires_grad_()
    actual = fused(other_tokens, other_bias, mask, cross)
    wanted = reference(tokens, bias, mask, cross)
    torch.testing.assert_close(actual, wanted, atol=3e-6, rtol=3e-5)
    projection = torch.randn_like(actual)
    (actual * projection).sum().backward()
    (wanted * projection).sum().backward()
    torch.testing.assert_close(other_bias.grad, bias.grad, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(other_tokens.grad, tokens.grad, atol=4e-6, rtol=5e-5)
    assert other_bias.grad.abs().sum() > 0
    assert torch.isfinite(other_bias.grad).all()
    assert actual[2].count_nonzero() == 0
    for p, q in zip(fused.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=5e-6, rtol=5e-5)


def test_backend_selection_cpu_strict_flex_and_exact_context_restoration():
    q = torch.randn(1, 2, 5, 16)
    assert resolve_backend('auto', q) == 'explicit'
    assert resolve_backend('sdpa', q) == 'sdpa'
    with pytest.raises(RuntimeError, match='CUDA'):
        resolve_backend('flex', q)
    with pytest.raises(ValueError, match='backend'):
        resolve_backend('invalid', q)
    with pytest.raises(ValueError, match='sentinel'):
        with exact_attention():
            assert resolve_backend('flex', q) == 'explicit'
            raise ValueError('sentinel')
    assert resolve_backend('sdpa', q) == 'sdpa'


def test_jvp_overrides_even_a_strict_flex_request():
    q = torch.randn(1, 2, 5, 16)
    bias = torch.randn(1, 2, 5, 5)
    allowed = torch.ones(1, 5, 5, dtype=torch.bool)
    allowed[:, 0] = False
    def fn(x):
        return attention(x, q, q, bias, allowed, 'flex')
    actual, derivative = torch.func.jvp(fn, (q,), (torch.ones_like(q),))
    wanted, expected_derivative = torch.func.jvp(
        lambda x: attention(x, q, q, bias, allowed, 'explicit'), (q,), (torch.ones_like(q),))
    torch.testing.assert_close(actual, wanted)
    torch.testing.assert_close(derivative, expected_derivative)
    assert derivative[:, :, 0].count_nonzero() == 0


def test_bm_loss_uses_explicit_for_both_target_and_prediction(batch):
    reference = SurPass(token_dim=32, num_layers=3, encoder_layers=1, num_heads=4, condition_dim=16,
                        time_dim=8, index_dim=8, plm_dim=0, pair_update_every=2, attention_backend='explicit')
    candidate = SurPass(token_dim=32, num_layers=3, encoder_layers=1, num_heads=4, condition_dim=16,
                        time_dim=8, index_dim=8, plm_dim=0, pair_update_every=2, attention_backend='flex')
    candidate.load_state_dict(reference.state_dict(), strict=True)
    method = BeckmannMap()
    torch.manual_seed(123)
    loss, _ = method.loss(candidate, batch)
    loss.backward()
    torch.manual_seed(123)
    expected, _ = method.loss(reference, batch)
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    for p, q in zip(candidate.parameters(), reference.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for the compiled FlexAttention kernel')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_cuda_flex_forward_backward_and_changed_masks(dtype):
    q = torch.randn(2, 2, 129, 32, device='cuda', dtype=dtype)
    reason = flex_unavailable_reason(q)
    if reason:
        pytest.skip(reason)
    tensors = [q, torch.randn_like(q), torch.randn_like(q), torch.randn(2, 2, 129, 129, device='cuda')]
    masks = torch.rand(2, 129, 129, device='cuda') > .3
    masks[:, 0] = False  # Exercise fully masked rows and a non-tile-aligned length.
    for allowed in (masks, ~masks):
        actual_inputs = [x.detach().clone().requires_grad_() for x in tensors]
        ref_inputs = [x.detach().clone().requires_grad_() for x in tensors]
        actual = attention(*actual_inputs, allowed, 'flex')
        reference = attention(*ref_inputs, allowed, 'explicit')
        tolerance = .025 if dtype == torch.bfloat16 else 5e-4
        torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
        projection = torch.randn_like(actual)
        (actual * projection).sum().backward()
        (reference * projection).sum().backward()
        for p, q in zip(actual_inputs, ref_inputs):
            assert torch.isfinite(p.grad).all()
            torch.testing.assert_close(p.grad, q.grad, atol=tolerance, rtol=tolerance)
        assert actual_inputs[-1].grad.abs().sum() > 0  # Captured bias must remain trainable.


def test_old_v2_resume_recipe_missing_attention_backend_is_compatible():
    from omegaconf import OmegaConf
    from src.train import _check_resume
    from src.utils.config import load_config
    config = OmegaConf.to_container(load_config('train', []), resolve=True)
    old = copy.deepcopy(config)
    old['model'].pop('attention_backend')
    _check_resume(config, old)
    _check_resume(old, config)
    changed = copy.deepcopy(config)
    changed['model']['attention_backend'] = 'sdpa'
    with pytest.raises(ValueError, match='model'):
        _check_resume(changed, config)


def test_cuda_selection_checks_old_torch_hardware_and_head_shape_without_a_gpu(monkeypatch):
    import importlib
    from types import SimpleNamespace
    kernels = importlib.import_module('src.model.attention')
    query = SimpleNamespace(device=torch.device('cuda'), dtype=torch.float32, shape=(1, 2, 5, 64))
    monkeypatch.setattr(kernels, '_torch_version', lambda: (2, 5))
    assert resolve_backend('auto', query) == 'sdpa'

    with pytest.raises(RuntimeError, match='>=2.6'):
        resolve_backend('flex', query)
    monkeypatch.setattr(kernels, '_torch_version', lambda: (2, 8))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 0))
    monkeypatch.setattr(kernels.importlib.util, 'find_spec', lambda name: object())
    assert resolve_backend('auto', query) == 'flex'
    assert resolve_backend('flex', query) == 'flex'
    query.shape = (1, 2, 5, 48)
    assert resolve_backend('auto', query) == 'sdpa'
    query.shape = (1, 2, 5, 64)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (7, 5))
    assert resolve_backend('auto', query) == 'sdpa'


@pytest.mark.parametrize('kind', [GatedAttention, ChainGatedAttention])
@pytest.mark.parametrize('grad_enabled', [False, True])
def test_auto_flex_resource_failure_falls_back_with_correct_outputs_and_gradients(kind, grad_enabled, monkeypatch):
    import importlib
    kernels = importlib.import_module('src.model.attention')
    layers = importlib.import_module('src.model.layers')
    original_resolve = kernels.resolve_backend
    calls = []

    # Exercise the CUDA dispatch branch using real CPU tensors; no CUDA compiler
    # is available locally. Only the compiled kernel is replaced with the exact
    # resource failure reported by the cluster's Inductor/Triton stack.
    def eligible(requested, query):
        return 'flex' if requested in {'auto', 'flex'} else original_resolve(requested, query)

    def fail(*args):
        calls.append(1)
        raise RuntimeError('No valid triton configs. OutOfMemoryError: out of resource: '
                           'triton_tem_fused_2 Required: 114944 Hardware limit:101376')

    monkeypatch.setattr(kernels, 'resolve_backend', eligible)
    monkeypatch.setattr(layers, 'resolve_backend', eligible)
    monkeypatch.setattr(kernels, '_get_flex_attention', lambda: fail)
    monkeypatch.setattr(kernels, '_FLEX_RESOURCE_FAILURES', {})
    reference = kind(64, 4, 'sdpa')
    candidate = copy.deepcopy(reference)
    candidate.attention_backend = 'auto'
    mask = torch.tensor([[True] * 5, [True, True, True, False, False], [False] * 5])
    chain = torch.tensor([[0, 0, 1, 1, 1]] * 3)
    cross = chain[:, :, None] != chain[:, None, :]
    tokens = torch.randn(3, 5, 64, requires_grad=True)
    bias = torch.randn(3, 4, 5, 5, requires_grad=True)
    other_tokens = tokens.detach().clone().requires_grad_()
    other_bias = bias.detach().clone().requires_grad_()
    def forward(model, inputs, pair_bias):
        with torch.set_grad_enabled(grad_enabled):
            return model(inputs, pair_bias, mask, cross)

    with pytest.warns(RuntimeWarning, match='auto is using SDPA') as warnings_seen:
        actual = forward(candidate, other_tokens, other_bias)
    assert len(warnings_seen) == 1 and len(calls) == 1
    expected = forward(reference, tokens, bias)
    torch.testing.assert_close(actual, expected)
    assert actual[2].count_nonzero() == 0
    if grad_enabled:
        projection = torch.randn_like(actual)
        (actual * projection).sum().backward()
        (expected * projection).sum().backward()
        torch.testing.assert_close(other_bias.grad, bias.grad)
        torch.testing.assert_close(other_tokens.grad, tokens.grad)
        assert other_bias.grad.abs().sum() > 0
        for wanted, got in zip(reference.parameters(), candidate.parameters()):
            torch.testing.assert_close(wanted.grad, got.grad)
    # Repeated calls and the second chain branch do not retry failed compilation.
    forward(candidate, other_tokens, other_bias)
    assert len(calls) == 1
    assert kernels.flex_resource_fallbacks()[0]['head_dimension'] == 16
    assert kernels.flex_resource_fallbacks()[0]['grad_enabled'] is grad_enabled
    # The strict backend remains strict even after auto has recorded a failure.
    candidate.attention_backend = 'flex'
    with pytest.raises(RuntimeError, match='Hardware limit'):
        forward(candidate, other_tokens, other_bias)


@pytest.mark.parametrize('error', [RuntimeError('compiler programming error'),
                                 torch.cuda.OutOfMemoryError('CUDA out of memory')])
def test_auto_does_not_hide_unrelated_compile_errors_or_cuda_oom(error, monkeypatch):
    import importlib
    kernels = importlib.import_module('src.model.attention')
    monkeypatch.setattr(kernels, 'resolve_backend', lambda requested, query: 'flex')
    monkeypatch.setattr(kernels, '_FLEX_RESOURCE_FAILURES', {})
    def fail(*args):
        raise error
    monkeypatch.setattr(kernels, '_get_flex_attention', lambda: fail)
    q = torch.randn(1, 2, 5, 16)
    bias = torch.randn(1, 2, 5, 5)
    allowed = torch.ones(1, 5, 5, dtype=torch.bool)
    with pytest.raises(type(error)) as raised:
        attention(q, q, q, bias, allowed, 'auto')
    assert raised.value is error
    assert not kernels.flex_resource_fallbacks()
