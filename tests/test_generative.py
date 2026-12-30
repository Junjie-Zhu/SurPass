import copy

import pytest
import torch

from src.data.collate import collate_samples
from src.data.dataset import inference_features
from src.generative.beckmann import BeckmannMap
from src.generative.common import center, gaussian_like, masked_mse
from src.generative.flow_matching import FlowMatching
from src.model.surpass import SurPass
from src.losses.geometry import rigid_align
from src.losses.structure import StructureLoss


@pytest.mark.parametrize("method", [FlowMatching(), FlowMatching(prediction="coordinates"), BeckmannMap()])
def test_objective_backward_and_sampling(tiny_model, batch, method):
    loss, terms = method.loss(tiny_model, batch)
    assert loss.isfinite() and terms
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in tiny_model.parameters())
    assert tiny_model.coordinate_input.weight.grad.abs().sum() > 0
    steps = 1 if isinstance(method, BeckmannMap) else 4
    coords = method.sample(tiny_model.eval(), batch, steps=steps, generator=torch.Generator().manual_seed(5))
    assert coords.shape == batch["coords"].shape and coords.isfinite().all()
    assert torch.equal(coords[~batch["mask"]], torch.zeros_like(coords[~batch["mask"]]))
    torch.testing.assert_close(coords.sum(1), torch.zeros(len(coords), 3), atol=2e-6, rtol=0)


def test_padding_does_not_change_prediction(tiny_model, batch):
    tiny_model.eval()
    coords = torch.randn_like(batch["coords"])
    time = torch.full((2,), .3)
    together = tiny_model(batch, coords, time)
    length = int(batch["mask"][0].sum())
    alone = {k: v[:1, :length] for k, v in batch.items() if isinstance(v, torch.Tensor)}
    prediction = tiny_model(alone, coords[:1, :length], time[:1])
    torch.testing.assert_close(together[:1, :length], prediction, atol=3e-6, rtol=2e-5)


def test_chain_permutation_equivariance(tiny_model):
    first = collate_samples([inference_features("first", ["ACD", "EFGH", "IK"])])
    second = collate_samples([inference_features("second", ["IK", "ACD", "EFGH"])])
    permutation = torch.tensor([7, 8, 0, 1, 2, 3, 4, 5, 6])
    coords = torch.randn(1, 9, 3)
    time = torch.tensor([.4])
    torch.testing.assert_close(tiny_model(first, coords, time)[:, permutation],
                               tiny_model(second, coords[:, permutation], time), atol=3e-6, rtol=2e-5)


def test_full_coordinate_jvp_matches_finite_difference(tiny_model, batch):
    coords = batch["coords"].clone()
    direction = center(torch.randn_like(coords) * 10.0, batch["mask"])
    time = torch.tensor([.8, .9])
    _, tangent = torch.func.jvp(lambda x: tiny_model(batch, x, time), (coords,), (direction,))
    epsilon = 1e-3
    difference = (tiny_model(batch, coords + epsilon * direction, time)
                  - tiny_model(batch, coords - epsilon * direction, time)) / (2 * epsilon)
    torch.testing.assert_close(tangent, difference, atol=2e-3, rtol=.01)


@pytest.mark.parametrize('remove_rigid', [False, True])
def test_beckmann_stopped_gradient_matches_reference(tiny_model, batch, remove_rigid):
    reference = copy.deepcopy(tiny_model)
    method = BeckmannMap(remove_transport_rigid_motion=remove_rigid)
    torch.manual_seed(123)
    loss, _ = method.loss(tiny_model, batch)
    loss.backward()
    torch.manual_seed(123)
    clean, mask = batch["coords"], batch["mask"]
    z = gaussian_like(clean, mask)
    omega = .8 + .2 * torch.rand(len(clean))
    early = (torch.randn(len(clean)) - 1.2).sigmoid()
    late = .3 + (omega - .3) * torch.rand_like(omega)
    t = torch.where(torch.rand_like(omega) < .5, late, early)
    end = omega + (1 - omega) * torch.rand_like(omega)
    end = torch.where(torch.rand_like(omega) < .5, omega, end)
    it = (1 - t[:, None, None]) * z + t[:, None, None] * clean
    ie = (1 - end[:, None, None]) * z + end[:, None, None] * clean
    prediction, jvp = torch.func.jvp(lambda x: reference(batch, x, omega), (it,), (clean - z,))
    if remove_rigid:
        # Independent reference: fit all six rigid modes directly with a 3N×6
        # least-squares system, rather than the implementation's inertia solve.
        shape = torch.zeros_like(jvp)
        with torch.no_grad():
            for b, valid in enumerate(mask):
                p = prediction[b, valid].double()
                u = jvp[b, valid].double()
                eye = torch.eye(3, dtype=p.dtype)
                rotations = torch.stack([torch.cross(axis.expand_as(p), p, dim=-1) for axis in eye], -1)
                design = torch.cat([eye.expand(len(p), -1, -1), rotations], -1).reshape(-1, 6)
                fitted = design @ torch.linalg.lstsq(design, u.reshape(-1, 1)).solution
                shape[b, valid] = (u - fitted.reshape(-1, 3)).float()
        jvp = shape
    target = prediction.detach() + jvp.detach()
    expected = .01 * masked_mse(prediction, target, mask).mean()
    endpoint_prediction = reference(batch, ie, omega)
    expected = expected + .01 * masked_mse(endpoint_prediction, rigid_align(clean, endpoint_prediction, mask), mask).mean()
    expected = expected + StructureLoss().smooth_lddt(endpoint_prediction, clean, mask).mean()
    expected.backward()
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=2e-5)
    for actual, wanted in zip(tiny_model.parameters(), reference.parameters()):
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, wanted.grad, atol=3e-6, rtol=2e-4)


def test_beckmann_sampling_one_call_and_no_integration(tiny_model, batch):
    calls = []
    hook = tiny_model.register_forward_hook(lambda *args: calls.append(1))
    BeckmannMap().sample(tiny_model, batch)
    hook.remove()
    assert len(calls) == 1
    with pytest.raises(ValueError, match="positive integer"):
        BeckmannMap().sample(tiny_model, batch, steps=0)


@pytest.mark.parametrize("steps", [2, 4])
def test_beckmann_refinement_reuses_prediction(batch, steps):
    calls = []

    def model(features, coords, anchor):
        calls.append(coords)
        torch.testing.assert_close(anchor, torch.full_like(anchor, .9))
        return coords / 2

    prediction = BeckmannMap().sample(model, batch, steps=steps)
    assert len(calls) == steps
    torch.testing.assert_close(prediction, calls[0] / 2**steps)


def test_plm_condition_is_required_and_learned(batch):
    model = SurPass(token_dim=32, num_layers=1, num_heads=4, condition_dim=16,
                    time_dim=8, index_dim=8, plm_dim=5, num_registers=0, distance_bins=8)
    with pytest.raises(KeyError, match="plm_embedding"):
        model(batch, batch["coords"], torch.ones(2))
    batch["plm_embedding"] = torch.randn(2, 9, 5)
    FlowMatching().loss(model, batch)[0].backward()
    assert model.plm.weight.grad.abs().sum() > 0
