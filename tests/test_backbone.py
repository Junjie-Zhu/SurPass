import pytest
import torch

from src.losses.backbone import backbone_losses
from src.losses.structure import StructureLoss


def example(n=4):
    xyz = torch.tensor([[[0., 0., 0.], [4., 0., 0.], [4., 4., 0.], [4., 4., 4.]]])[:, :n]
    mask = torch.ones(1, n, dtype=torch.bool)
    return xyz, mask, dict(chain_index=torch.zeros_like(mask).long(), residue_index=torch.arange(n)[None])


def test_handedness_and_bond_scale():
    x, mask, batch = example()
    rotated = x[..., [1, 2, 0]] + 12.
    assert backbone_losses(rotated, x, mask, batch) == (0., 0.)
    assert backbone_losses(x * torch.tensor([-1., 1., 1.]), x, mask, batch) == (0., 4.)
    assert backbone_losses(1.25 * x, x, mask, batch) == (.75, 0.)


@pytest.mark.parametrize('gap', ['chain_index', 'residue_index', 'sequence_index', 'chain_break',
                                 'observed_mask', 'mask'])
def test_discontinuities(gap):
    x, mask, batch = example()
    pred = x.clone()
    pred[:, 2:] += 10
    batch['sequence_index'] = batch['residue_index'].clone()
    if gap == 'mask':
        mask[:, 2] = False
    elif gap == 'observed_mask':
        batch[gap] = torch.tensor([[True, True, False, True]])
    elif gap == 'chain_break':
        batch[gap] = torch.tensor([[True, False, True, False]])
    else:
        batch[gap][:, 2:] += 1
    assert backbone_losses(pred, x, mask, batch) == (0., 0.)


@pytest.mark.parametrize('n', [1, 2, 3, 4])
def test_short_and_collapsed_are_finite(n):
    x, mask, batch = example(n)
    pred = torch.zeros_like(x, requires_grad=True)
    bond, chirality = backbone_losses(pred, x, mask, batch)
    (bond + chirality).backward()
    assert torch.isfinite(pred.grad).all()
    if n < 4:
        assert chirality == 0.
    if n == 1:
        assert bond == 0.


def test_weighted_per_structure_reduction():
    x, mask, batch = example()
    pred = torch.cat([x, x * 1.25, -x, -x])
    mask = mask.repeat(4, 1)
    mask[-1, 1:] = False
    batch = {key: value.repeat(4, 1) for key, value in batch.items()}
    bond, chiral = backbone_losses(pred, x.repeat(4, 1, 1), mask, batch, torch.tensor([1., 3., 0., 8.]))
    assert bond == .75 * .75
    assert chiral == 0.


@pytest.mark.parametrize('method', ['bm', 'bm_normalized', 'velocity', 'coordinates'])
def test_local_terms_are_separate_from_coordinate_scaling(method):
    x, mask, batch = example()
    pred = (-1.25 * x).requires_grad_()
    def loss(bond, chirality):
        settings = StructureLoss(bond_weight=bond, chirality_weight=chirality,
                                 coordinate_mse_weight=.03, bm_normalize_transport=method=='bm_normalized')
        if method.startswith('bm'):
            return settings.beckmann(x, x, pred, x, mask, batch=batch)
        raw = 2 * pred if method == 'velocity' else pred
        return settings.flow_matching(raw, method, x*0, x*0, x, torch.tensor([.5]), mask, batch=batch)
    baseline, _ = loss(0., 0.)
    total, terms = loss(.1, .2)
    assert terms['endpoint_bond'] == .75
    assert terms['endpoint_chirality'] == 4.
    torch.testing.assert_close(total - baseline, torch.tensor(.875))
    (total - baseline).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.norm() > 0
