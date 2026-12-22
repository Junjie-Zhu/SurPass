"""Physical unit boundaries and the unguided Algorithm 2 recipe."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from src.generative.beckmann import BeckmannMap
from src.generative.common import center, masked_mse
from src.losses.geometry import rigid_align
from src.losses.structure import StructureLoss


def test_cartesian_network_channels_are_angstrom_over_16(tiny_model, batch):
    inputs, outputs = [], []
    first = tiny_model.coordinate_input.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    last = tiny_model.output.register_forward_hook(lambda module, args, output: outputs.append(output))
    try:
        prediction = tiny_model(batch, batch['coords'], torch.tensor([.8, .9]))
    finally:
        first.remove()
        last.remove()
    mask = batch['mask']
    torch.testing.assert_close(inputs[0], batch['coords'] * mask[..., None] / 16)
    torch.testing.assert_close(prediction, center(outputs[0] * 16, mask), atol=3e-6, rtol=2e-6)


def test_algorithm2_time_distributions():
    method = BeckmannMap()
    time, anchor, boundary = method.sample_times(100000, torch.device('cpu'))
    assert ((anchor >= .8) & (anchor <= 1)).all()
    assert ((time > 0) & (time < 1)).all()
    assert ((boundary >= anchor) & (boundary <= 1)).all()
    assert abs(float((boundary == anchor).float().mean()) - .5) < .01
    continuous = boundary != anchor
    torch.testing.assert_close(((boundary - anchor) / (1 - anchor))[continuous].mean(), torch.tensor(.5), atol=.01, rtol=0)
    # U[.3,γ] cannot contribute below .3; the other half is LogitNormal(-1.2,1).
    cdf = torch.distributions.Normal(-1.2, 1).cdf(torch.logit(torch.tensor(.3)))
    torch.testing.assert_close((time < .3).float().mean(), .5 * cdf, atol=.008, rtol=0)
    # Test the uniform arm alone, including its dependence on each example's anchor.
    time, anchor, boundary = BeckmannMap(late_time_probability=1, boundary_diagonal_probability=1).sample_times(50000, 'cpu')
    assert ((time >= .3) & (time <= anchor)).all()
    torch.testing.assert_close(((time - .3) / (anchor - .3)).mean(), torch.tensor(.5), atol=.01, rtol=0)
    torch.testing.assert_close(boundary, anchor)
    with pytest.raises(ValueError, match='late_time_min'):
        BeckmannMap(anchor_min=.2)


@pytest.mark.parametrize('normalize', [False, True])
def test_final_layer_balance_matches_actual_autograd(normalize):
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    hidden = torch.randn(4, 5, 7)
    weight = torch.randn(3, 7, requires_grad=True)
    prediction = center(torch.nn.functional.linear(hidden, weight) * 1.6, mask.repeat(2, 1))
    transport_pred, endpoint_pred = prediction.chunk(2)
    target, clean = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    weights = torch.tensor([.2, .8])
    settings = StructureLoss(smooth_lddt_weight=0, bm_normalize_transport=normalize,
                             bm_balance_gradients=True, bm_transport_weight=2, bm_endpoint_weight=3)
    loss, terms = settings.beckmann(transport_pred, target, endpoint_pred, clean, mask, weights,
                                   head_features=hidden, output_scale=1.6)
    raw = masked_mse(transport_pred, target, mask)
    tr = 2 * (weights * (raw / (raw.detach() + 1.0) if normalize else .01 * raw)).sum()
    ep = .01 * 3 * (weights * masked_mse(endpoint_pred, rigid_align(clean, endpoint_pred, mask), mask)).sum()
    gtr, = torch.autograd.grad(tr, weight, retain_graph=True)
    gep, = torch.autograd.grad(ep, weight, retain_graph=True)
    torch.testing.assert_close(terms['bm_transport_gradient_norm'], gtr.norm())
    torch.testing.assert_close(terms['bm_endpoint_gradient_norm'], gep.norm())
    torch.testing.assert_close(terms['bm_transport_balance'] * gtr.norm(), terms['bm_endpoint_balance'] * gep.norm())
    expected = terms['bm_transport_balance'] * tr + terms['bm_endpoint_balance'] * ep
    torch.testing.assert_close(loss, expected)
    assert weight.grad is None
    loss.backward()
    assert weight.grad.isfinite().all()
    # Validation needs no autograd graph or mutable balancer state.
    with torch.no_grad():
        val, _ = settings.beckmann(transport_pred, target, endpoint_pred, clean, mask, weights,
                                  head_features=hidden, output_scale=1.6)
    torch.testing.assert_close(loss, val)


@pytest.mark.parametrize('remove_rigid', [False, True])
def test_algorithm2_optional_weighting_supports_jvp_backward_and_validation(tiny_model, batch, remove_rigid):
    method = BeckmannMap(remove_transport_rigid_motion=remove_rigid,
                         loss_config={'bm_normalize_transport': True, 'bm_balance_gradients': True})
    loss, terms = method.loss(tiny_model, batch)
    loss.backward()
    assert tiny_model.output.weight.grad.isfinite().all()
    assert terms['bm_transport_balance'] >= 1 and terms['bm_endpoint_balance'] >= 1
    assert not tiny_model.output._forward_pre_hooks
    with torch.no_grad():
        validation, _ = method.loss(tiny_model.eval(), batch)
    assert validation.isfinite()


def test_single_sequence_e1_ignores_msa_and_caches_recipe(tmp_path, monkeypatch):
    from scripts import prepare_e1_embeddings as prep
    from src.data.sequence import sequence_key
    import json
    fasta = tmp_path / 'query.fasta'
    fasta.write_text('>query\nACDEFGHI\n')
    calls = []
    def load(*args):
        def encode(query, context):
            calls.append((query, context))
            return np.ones((len(query), 5), dtype=np.float32)
        return encode
    monkeypatch.setattr(prep, 'load_e1', load)
    args = ['--fasta', str(fasta), '--output', str(tmp_path / 'single'), '--msa-mode', 'single',
            '--msa-dir', str(tmp_path / 'nonexistent'), '--window', '5', '--overlap', '2', '--max-tokens', '16',
            '--min-sequence-length', '1']
    prep.main(args)
    assert calls and all(context == [] for _, context in calls)
    info = json.loads((tmp_path / 'single' / (sequence_key('ACDEFGHI') + '.json')).read_text())
    assert info['source']['msa_sha256'] is None and info['available_homologs'] == 0
    assert np.load(tmp_path / 'single' / (sequence_key('ACDEFGHI') + '.npy')).shape == (8, 5)
    previous = len(calls)
    prep.main(args)
    assert len(calls) == previous


def test_trial_wrapper_uses_same_single_sequence_cache_for_embed_and_train():
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_pdb_trial.sh'
    env = {**os.environ, 'PYTHON': '/bin/echo', 'MSA_MODE': 'single', 'DATA_ROOT': '/tmp/trial_example'}
    env.pop('EMBEDDING_DIR', None)
    for stage in ('embed', 'train'):
        output = subprocess.run(['bash', str(script), stage], env=env, check=True, capture_output=True, text=True).stdout
        assert '/tmp/trial_example/embeddings_e1_single' in output
        assert '--msa-dir' not in output


def test_resume_cannot_silently_change_old_bm_time_sampling(tmp_path):
    import copy
    from omegaconf import OmegaConf
    from src.train import _check_resume
    from tests.test_runtime import tiny_config
    current = OmegaConf.to_container(tiny_config(tmp_path, 'beckmann'), resolve=True)
    saved = copy.deepcopy(current)
    saved['generative'].pop('boundary_diagonal_probability')
    with pytest.raises(ValueError, match='predates Algorithm 2'):
        _check_resume(current, saved)
