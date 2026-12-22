"""Physical-unit preservation, trial isolation, logging and memory planning."""

import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.data.dataset import StructureDataset
from src.generative.common import center
from src.losses.structure import StructureLoss
from src.train import _check_resume
from src.utils.config import load_config
from src.utils.experiment_logging import WandbLogger
from src.utils.memory import estimate_memory
from src.utils.training import prepare_output_dir


def test_cache_reader_keeps_angstrom_distances(tmp_path):
    coords = np.array([[0, 0, 0], [3.8, 0, 0], [7.6, 0, 0]], dtype=np.float32)
    np.savez(tmp_path / 'ca.npz', coords=coords, aatype=np.array([0, 1, 2]),
             chain_index=np.zeros(3, dtype=int), residue_index=np.arange(3), sequence_index=np.arange(3),
             sequences=np.array(['ACD']))
    (tmp_path / 'manifest.jsonl').write_text(json.dumps({'id': 'ca', 'path': 'ca.npz'}) + '\n')
    sample = StructureDataset(tmp_path / 'manifest.jsonl', augment=False)[0]
    torch.testing.assert_close(sample['coords'], torch.tensor(coords) - torch.tensor(coords).mean(0))
    assert (sample['coords'][1] - sample['coords'][0]).norm().item() == pytest.approx(3.8)


@pytest.mark.parametrize('normalize', [False, True])
def test_angstrom_loss_and_gradients_preserve_previous_unit_balance(normalize):
    # Independent old-unit formulas, using the same globally aligned targets.
    from src.losses.coordinates import masked_mse
    from src.losses.geometry import rigid_align
    mask = torch.ones(2, 6, dtype=torch.bool)
    prediction = center(torch.randn(2, 6, 3) * 10, mask).requires_grad_()
    target, clean = torch.randn_like(prediction) * 10, torch.randn_like(prediction) * 10
    settings = StructureLoss(bm_normalize_transport=normalize)
    actual, terms = settings.beckmann(prediction, target, prediction, clean, mask)
    p, t, c = prediction / 10, target / 10, clean / 10
    raw = masked_mse(p, t, mask)
    transport = raw / (raw.detach() + .01) if normalize else raw
    expected = transport.mean() + masked_mse(p, rigid_align(c, p, mask), mask).mean()
    expected = expected + settings.smooth_lddt(prediction, clean, mask).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, prediction, retain_graph=True)[0],
                               torch.autograd.grad(expected, prediction)[0], atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(terms['bm_transport_mse'], raw.mean() * 100)


def test_timestamp_trials_are_distinct_and_resume_reuses_directory(tmp_path):
    config = OmegaConf.create(dict(output_dir=str(tmp_path / 'run'), timestamp_output=True, resume=None))
    first = prepare_output_dir(config)
    config.output_dir = str(tmp_path / 'run')
    second = prepare_output_dir(config)
    assert first != second and first.name.startswith('run_') and first.name.endswith('Z')
    config.resume = str(first / 'last.pt')
    assert prepare_output_dir(config) == first
    assert config.output_dir == str(first)


def test_legacy_nm_checkpoint_cannot_be_silently_resumed():
    current = OmegaConf.to_container(load_config('train', []), resolve=True)
    saved = copy.deepcopy(current)
    saved.pop('coordinate_units')
    with pytest.raises(ValueError, match='angstrom v3'):
        _check_resume(current, saved)


def test_wandb_logs_steps_resumes_online_and_finishes(tmp_path, monkeypatch):
    calls, metrics, finished = [], [], []
    run = SimpleNamespace(id='saved-id', summary={}, define_metric=lambda *a, **k: None,
                          log=lambda row: metrics.append(row), finish=lambda **kw: finished.append(kw))
    def init(**kwargs):
        calls.append(kwargs)
        return run
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=init))
    config = load_config('train', ['wandb.log_every_steps=1'])
    tracker = WandbLogger()
    tracker.start(config, tmp_path, saved_id='saved-id')
    tracker.log({'train/loss': 1.2}, 12)
    assert tracker.run_id == 'saved-id'
    assert calls[0]['resume'] == 'must' and calls[0]['id'] == 'saved-id'
    assert calls[0]['config']['coordinate_units'] == 'angstrom'
    assert metrics == [{'optimizer_step': 12, 'train/loss': 1.2}]
    tracker.finish(exit_code=1)
    tracker.finish()
    assert finished == [{'exit_code': 1}]
    config.wandb.mode = 'offline'
    tracker.start(config, tmp_path, saved_id='saved-id')
    assert 'resume' not in calls[-1] and 'id' not in calls[-1]
    assert run.summary['resumed_from_wandb_run_id'] == 'saved-id'
    tracker.finish()


def test_memory_planner_counts_dense_model_and_quadratic_crop_cost():
    config = load_config('train', [])
    small = estimate_memory(config)
    assert small['parameters'] == 98_217_849
    assert small['estimated_max_batch_size'] >= small['suggested_batch_size'] >= 1
    config.data.crop_size = 512
    large = estimate_memory(config)
    assert large['parameters'] == small['parameters']
    assert large['saved_activation_bytes_per_sample'] > 2 * small['saved_activation_bytes_per_sample']
    assert large['estimated_max_batch_size'] < small['estimated_max_batch_size']


def test_probe_worker_passes_indexed_cuda_device_to_allocator(monkeypatch):
    from scripts import plan_training
    from torch._utils import _get_device_index

    config = OmegaConf.to_container(load_config('train', []), resolve=True)
    allocator_calls = []
    monkeypatch.setattr(plan_training, 'seed_everything', lambda seed: None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 2)

    def device_properties(device):
        assert _get_device_index(device) == 2
        return SimpleNamespace(total_memory=48_000_000_000)

    def memory_info(device):
        assert _get_device_index(device) == 2
        return 40_000_000_000, 48_000_000_000

    def set_fraction(fraction, device):
        # Use PyTorch's actual strict resolver: unindexed 'cuda' raises here.
        allocator_calls.append((fraction, _get_device_index(device)))

    def allocate(device):
        assert _get_device_index(device) == 2
        raise torch.cuda.OutOfMemoryError('Synthetic allocation failure')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', device_properties)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory_info)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', set_fraction)
    monkeypatch.setattr(plan_training, 'SurPass', lambda **kwargs: SimpleNamespace(to=allocate))
    result = plan_training.probe_worker({'config': config, 'budget_bytes': 34_000_000_000,
                                         'batch_size': 1, 'repeats': 3})
    assert allocator_calls == [(pytest.approx(34 / 48), 2)]
    assert result == {'fits': False, 'reason': 'CUDA out of memory'}
