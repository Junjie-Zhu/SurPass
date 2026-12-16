"""Physical invariants of the opt-in whole-complex output-tangent projection."""

import copy

import pytest
import torch
from omegaconf import OmegaConf

from src.generative import build_generative
from src.generative.beckmann import BeckmannMap
from src.generative.common import center
from src.losses.geometry import split_rigid_motion
from src.train import _check_resume
from src.utils.config import load_config


def geometry():
    mask = torch.tensor([[True] * 8 + [False] * 4, [True] * 12])
    return center(torch.randn(2, 12, 3, dtype=torch.float64), mask), mask


def test_projection_removes_translation_and_rotation_and_ignores_padding():
    p, mask = geometry()
    omega, translation = torch.randn(2, 3, dtype=p.dtype), torch.randn(2, 1, 3, dtype=p.dtype)
    for u in (translation.expand_as(p), torch.cross(omega[:, None].expand_as(p), p, dim=-1),
              translation + torch.cross(omega[:, None].expand_as(p), p, dim=-1)):
        padded_p, padded_u = p.clone(), u.clone()
        padded_p[~mask], padded_u[~mask] = float('nan'), float('nan')
        rigid, shape = split_rigid_motion(padded_p, padded_u, mask)
        torch.testing.assert_close(rigid[mask], u[mask], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(shape, torch.zeros_like(shape), atol=1e-12, rtol=0)
        assert torch.isfinite(rigid).all() and rigid[~mask].count_nonzero() == 0


def test_projection_preserves_scale_and_is_orthogonal_and_stopped():
    p, mask = geometry()
    _, scale = split_rigid_motion(p, .3 * p, mask)
    torch.testing.assert_close(scale, .3 * p)
    p.requires_grad_()
    u = torch.randn_like(p, requires_grad=True)
    rigid, shape = split_rigid_motion(p, u, mask)
    assert not rigid.requires_grad and not shape.requires_grad
    torch.testing.assert_close(shape.sum(1), torch.zeros(2, 3, dtype=p.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.cross(p, shape, dim=-1).sum(1), torch.zeros(2, 3, dtype=p.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close((rigid * shape).sum((1, 2)), torch.zeros(2, dtype=p.dtype), atol=1e-12, rtol=0)
    second_rigid, second_shape = split_rigid_motion(p, shape, mask)
    torch.testing.assert_close(second_shape, shape, atol=1e-12, rtol=0)
    torch.testing.assert_close(second_rigid, torch.zeros_like(second_rigid), atol=1e-12, rtol=0)


def test_one_global_fit_preserves_relative_chain_translation():
    # Two rigid octahedra approaching each other: each chain's motion is rigid,
    # but their relative separation changes and must remain a shape change.
    octahedron = torch.cat([torch.eye(3), -torch.eye(3)]).double()
    shift = torch.tensor([3., 0, 0], dtype=torch.float64)
    p = torch.cat([octahedron - shift, octahedron + shift])[None]
    u = torch.zeros_like(p)
    u[:, :6, 0], u[:, 6:, 0] = 1, -1
    rigid, shape = split_rigid_motion(p, u, torch.ones(1, 12, dtype=torch.bool))
    torch.testing.assert_close(rigid, torch.zeros_like(rigid), atol=1e-12, rtol=0)
    torch.testing.assert_close(shape, u)


@pytest.mark.parametrize('kind', ['collapsed', 'collinear', 'single', 'empty'])
def test_projection_is_finite_for_degenerate_crops(kind):
    p = torch.zeros(1, 6, 3)
    mask = torch.ones(1, 6, dtype=torch.bool)
    if kind == 'collinear':
        p[0, :, 0] = torch.arange(6.)
    elif kind == 'single':
        mask[:, 1:] = False
    elif kind == 'empty':
        mask[:] = False
    u = torch.randn_like(p)
    rigid, shape = split_rigid_motion(p, u, mask)
    assert rigid.isfinite().all() and shape.isfinite().all()
    torch.testing.assert_close((rigid + shape)[mask], u[mask])
    assert shape[~mask].count_nonzero() == 0


def test_stopped_loss_and_gradient_ignore_input_dependent_output_pose():
    p, mask = geometry()
    tangent = center(torch.randn_like(p), mask)
    def rotate_z(a):
        c, s, zero, one = a.cos(), a.sin(), a * 0, a * 0 + 1
        return torch.stack([c, -s, zero, s, c, zero, zero, zero, one]).reshape(3, 3)
    def evaluate(changed_pose):
        theta = torch.tensor(.2, dtype=p.dtype, requires_grad=True)
        def predictor(t):
            out = (1 + theta) * p + t * tangent
            if changed_pose:
                # The arbitrary pose depends on both input t and parameter theta.
                out = out @ rotate_z(2.3 * theta + 1.9 * t) + 3.1 * theta + t
            return out * mask[..., None]
        value, u = torch.func.jvp(predictor, (torch.tensor(0., dtype=p.dtype),), (torch.tensor(1., dtype=p.dtype),))
        _, shape = split_rigid_motion(value, u, mask)
        target = (value.detach() + shape).detach()
        loss = (((value - target).square() * mask[..., None]).sum((1, 2)) / (3 * mask.sum(1))).mean()
        gradient, = torch.autograd.grad(loss, theta)
        return loss.detach(), gradient
    reference, reference_grad = evaluate(False)
    reposed, reposed_grad = evaluate(True)
    torch.testing.assert_close(reposed, reference, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(reposed_grad, reference_grad, atol=1e-12, rtol=1e-12)


def test_default_and_explicit_off_have_identical_loss_and_gradients(tiny_model, batch, monkeypatch):
    import src.generative.beckmann as bm
    monkeypatch.setattr(bm, 'split_rigid_motion', lambda *args: pytest.fail('projection ran while disabled'))
    other = copy.deepcopy(tiny_model)
    losses, terms = [], []
    for model, method in ((tiny_model, BeckmannMap()), (other, BeckmannMap(remove_transport_rigid_motion=False))):
        torch.manual_seed(123)
        loss, components = method.loss(model, batch)
        loss.backward()
        losses.append(loss.detach())
        terms.append(components)
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    assert terms[0].keys() == terms[1].keys()
    assert 'bm_transport_unprojected_mse' not in terms[0]
    for a, b in zip(tiny_model.parameters(), other.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_enabled_projection_reports_raw_and_removed_components(tiny_model, batch):
    method = BeckmannMap(remove_transport_rigid_motion=True)
    loss, terms = method.loss(tiny_model, batch)
    loss.backward()
    assert loss.isfinite() and tiny_model.output.weight.grad.isfinite().all()
    torch.testing.assert_close(terms['bm_transport_unprojected_mse'],
                               terms['bm_transport_mse'] + terms['bm_transport_removed_rigid_mse'],
                               atol=2e-6, rtol=2e-5)


def test_configuration_is_opt_in_and_old_baseline_checkpoints_can_resume():
    current = load_config('train', [])
    assert current.generative.remove_transport_rigid_motion is False
    assert current.losses.rigid_alignment is True  # Independent endpoint-MSE setting.
    assert not build_generative(current.generative).remove_transport_rigid_motion
    enabled = load_config('train', ['generative.remove_transport_rigid_motion=true'])
    assert build_generative(enabled.generative).remove_transport_rigid_motion
    config = OmegaConf.to_container(current, resolve=True)
    saved = copy.deepcopy(config)
    saved['generative'].pop('remove_transport_rigid_motion')
    _check_resume(config, saved)
    changed = OmegaConf.to_container(enabled, resolve=True)
    with pytest.raises(ValueError, match='generative'):
        _check_resume(changed, saved)
