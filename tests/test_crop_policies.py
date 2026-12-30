"""Interface spatial selection, bounded sequential fragments, whole-chain previews."""

import json

import numpy as np
import pytest
import torch

from src.data.cache import save_structure
from src.data.collate import collate_samples
from src.data.cropping import complete_chain_indices, interface_seed, sequential_crop, spatial_crop
from src.data.dataset import StructureDataset, inference_features
from src.data.sequence import AA_TO_INDEX, sequence_key
from src.data.structure import read_structure
from src.utils.training import rng_state
from src.utils.validation_samples import save_validation_samples


def write_cache(root, name, sequences, observed, centers=None, cache_format='npz'):
    coords, chains, positions, types = [], [], [], []
    centers = centers or [c * 20. for c in range(len(sequences))]
    for c, (sequence, selected) in enumerate(zip(sequences, observed)):
        for p in selected:
            coords.append([centers[c] + p * 1.5, (p % 3) * 2., (p % 2) * 3.])
            chains.append(c)
            positions.append(p)
            types.append(AA_TO_INDEX[sequence[p]])
    arrays = dict(coords=np.asarray(coords, dtype=np.float32), aatype=np.asarray(types, dtype=np.uint8),
                  chain_index=np.asarray(chains, dtype=np.int32), sequence_index=np.asarray(positions, dtype=np.int32),
                  residue_index=np.asarray(positions, dtype=np.int32), sequences=np.asarray(sequences),
                  chain_ids=np.asarray([f'original_{c}' for c in range(len(sequences))]))
    path = root / f'{name}.{cache_format}'
    metadata = save_structure(path, arrays, cache_format)
    return {'id': name, 'path': path.name, **metadata}


def dataset(root, records, **kwargs):
    path = root / 'manifest.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    return StructureDataset(path, **kwargs)


def test_spatial_center_is_deterministic_interface_and_uses_bounded_distance_blocks(monkeypatch):
    import src.data.cropping as cropping
    interface = torch.tensor([[-2., 0, 0], [0., 0, 0], [2., 0, 0], [-1., 3., 0], [1., 3., 0]])
    remote = torch.stack([1000 + torch.arange(900.), torch.zeros(900), torch.zeros(900)], -1)
    coords = torch.cat([interface, remote])
    chain = torch.tensor([0, 0, 0, 1, 1] + [2] * 900)
    calls = []
    actual_cdist = torch.cdist
    def cdist(a, b, **kwargs):
        calls.append((len(a), len(b)))
        return actual_cdist(a, b, **kwargs)
    monkeypatch.setattr(cropping.torch, 'cdist', cdist)
    assert interface_seed(coords, chain, 4.).tolist() == [1, 3]
    assert max(n for n, _ in calls) <= 256
    assert len(calls) > 1
    first = spatial_crop(coords, 4, torch.Generator().manual_seed(1), 0., chain, 4.)
    second = spatial_crop(coords, 4, torch.Generator().manual_seed(999), 100., chain, 4.)
    assert first.tolist() == second.tolist() == [0, 1, 3, 4]
    assert chain[first].unique().tolist() == [0, 1]
    # Even a tiny interface crop keeps both sides when two residues fit.
    assert spatial_crop(coords, 2, torch.Generator(), 0., chain, 4.).tolist() == [1, 3]


def test_missing_interface_falls_back_without_inventing_a_contact():
    coords = torch.stack([torch.arange(20.), torch.zeros(20), torch.zeros(20)], -1)
    coords[10:, 0] += 1000
    chain = torch.tensor([0] * 10 + [1] * 10)
    assert interface_seed(coords, chain) is None
    selected = spatial_crop(coords, 4, torch.Generator().manual_seed(3), 0., chain)
    assert len(selected) == 4 and len(chain[selected].unique()) == 1


def test_sequential_pads_short_remainder_instead_of_starting_sixteen_residue_fragment():
    chain = torch.tensor([0] * 240 + [1] * 80)
    selected = sequential_crop(chain, 256, torch.Generator().manual_seed(0), min_residues=32)
    assert selected.tolist() == list(range(240))
    short = inference_features('short', ['A' * 240])
    full = inference_features('full', ['A' * 256])
    batch = collate_samples([short, full])
    assert batch['mask'].shape == (2, 256)
    assert not batch['mask'][0, 240:].any()
    assert batch['mask'].sum(1).tolist() == [240, 256]


def test_sequential_does_not_spread_budget_across_every_chain():
    chain = torch.repeat_interleave(torch.arange(20), 40)
    selected = sequential_crop(chain, 256, torch.Generator().manual_seed(7), min_residues=32)
    present, counts = chain[selected].unique(return_counts=True)
    assert len(selected) == 240 and len(present) == 6
    assert counts.tolist() == [40] * 6
    long = sequential_crop(torch.zeros(600, dtype=torch.long), 256, torch.Generator().manual_seed(7))
    assert len(long) == 256 and torch.equal(long[1:], long[:-1] + 1)


def test_whole_chain_selection_prefers_nearby_but_allows_distant_chains():
    coords = torch.tensor([[0., 0, 0], [1., 0, 0], [100., 0, 0], [101., 0, 0], [2., 0, 0], [3., 0, 0]])
    chain = torch.tensor([0, 0, 1, 1, 2, 2])
    lengths = [4, 3, 3]  # Budget full sequences, not the two observed atoms per chain.
    assert complete_chain_indices(coords, chain, lengths, 7).tolist() == [0, 1, 4, 5]
    distant = complete_chain_indices(coords[:4], chain[:4], lengths[:2], 7)
    assert distant.tolist() == [0, 1, 2, 3]
    assert complete_chain_indices(coords, chain, lengths, 10).tolist() == list(range(6))
    assert not len(complete_chain_indices(coords, chain, lengths, 2))


@pytest.mark.parametrize('cache_format', ['npz', 'npy'])
def test_generation_uses_complete_sequences_missing_reference_mask_and_cached_embeddings(tmp_path, cache_format):
    sequences = ['ACDEFG', 'HIKL']
    record = write_cache(tmp_path, 'structure', sequences, [[0, 2, 5], [0, 1, 2, 3]], cache_format=cache_format)
    emb = tmp_path / 'emb'
    emb.mkdir()
    for sequence in sequences:
        np.save(emb / (sequence_key(sequence) + '.npy'), np.arange(len(sequence) * 3).reshape(-1, 3))
    data = dataset(tmp_path, [record], crop_size=1, plm_dim=3, embedding_dir=emb, augment=True)
    sample = data.generation_sample(0, max_residues=8)
    assert len(sample['mask']) == 6  # A residue-only budget would incorrectly keep both chains.
    assert sample['sequence_index'].tolist() == list(range(6))
    assert sample['observed_mask'].tolist() == [True, False, True, False, False, True]
    assert sample['generation_metadata']['selected_source_chain_indices'] == [0]
    assert not sample['generation_metadata']['complete_assembly']
    torch.testing.assert_close(sample['plm_embedding'], torch.arange(18.).reshape(6, 3))
    assert sample['coords'][~sample['observed_mask']].count_nonzero() == 0
    complete = data.generation_sample(0, max_residues=10)
    assert len(complete['mask']) == 10 and complete['generation_metadata']['complete_assembly']
    assert data.generation_sample(0, max_residues=3) is None


def test_preview_skips_oversize_chain_generates_unresolved_residues_and_never_uses_gt_inputs(tmp_path):
    large = write_cache(tmp_path, 'large', ['A' * 12], [[0, 2, 5, 9]])
    fitting = write_cache(tmp_path, 'fitting', ['ACDEFG'], [[0, 2, 3, 5]])
    data = dataset(tmp_path, [large, fitting], crop_size=1, plm_dim=0, augment=False)
    generated = []
    class Sampler:
        def sample(self, model, batch, steps, generator):
            assert 'coords' not in batch and 'observed_mask' not in batch
            assert batch['mask'].shape == (1, 6)
            coords = torch.randn(1, 6, 3, generator=generator)
            coords[:, 1] = torch.tensor([100., 200., 300.])
            generated.append(coords)
            return coords
    model = torch.nn.Linear(1, 1)
    before = rng_state()
    rows = save_validation_samples(model, Sampler(), data, tmp_path, 1, torch.device('cpu'),
                                   count=1, max_residues=8)
    assert torch.equal(torch.get_rng_state(), before['torch']) and model.training
    assert len(rows) == 1 and rows[0]['validation_index'] == 1
    folder = tmp_path / 'validation_samples/epoch_0001'
    selection = json.loads((folder / 'selection.json').read_text())
    assert len(selection['skipped']) == 1
    gt = read_structure(folder / '01_gt.cif')[0][1]
    pred = read_structure(folder / '01_pred.cif')[0][1]
    assert gt['sequences'].tolist() == pred['sequences'].tolist() == ['ACDEFG']
    assert gt['sequence_index'].tolist() == [0, 2, 3, 5]
    assert pred['sequence_index'].tolist() == list(range(6))
    # The display transform applies to every generated residue, not just GT atoms.
    actual = torch.tensor(pred['coords'])[None]
    torch.testing.assert_close(torch.cdist(actual, actual), torch.cdist(generated[0], generated[0]), atol=.003, rtol=2e-5)
    assert actual[0, 1].norm() > 100


def test_legacy_recipe_cannot_silently_resume_with_new_crop_semantics():
    from src.train import run
    from src.utils.config import load_config
    config = load_config('train', ['device=cpu', 'wandb.enabled=false'])
    del config.data.crop_policy
    with pytest.raises(ValueError, match='predates the new crops'):
        run(config)


def test_capacity_probe_uses_full_generation_budget(monkeypatch):
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from scripts import plan_training
    from src.utils.config import load_config
    config = load_config('train', ['data.crop_size=8', 'model.plm_dim=0', 'train.validation_max_residues=96'])
    seen = []
    class CpuModel(torch.nn.Linear):
        def __init__(self):
            super().__init__(3, 3)
        def to(self, device):
            return self
    class Method:
        def loss(self, model, batch):
            return model(batch['coords']).square().mean(), {}
        def sample(self, model, batch, steps):
            seen.append(batch['mask'].shape)
            return batch['coords']
    batch_factory = plan_training.synthetic_batch
    monkeypatch.setattr(plan_training, 'synthetic_batch', lambda cfg, b, d: batch_factory(cfg, b, 'cpu'))
    monkeypatch.setattr(plan_training, 'SurPass', lambda **kwargs: CpuModel())
    monkeypatch.setattr(plan_training, 'build_generative', lambda *args: Method())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: SimpleNamespace(total_memory=48_000_000_000))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (40_000_000_000, 48_000_000_000))
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda d: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda d: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda d: 1024)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda d: 512)
    result = plan_training.probe_worker({'config': OmegaConf.to_container(config, resolve=True),
        'budget_bytes': 34_000_000_000, 'batch_size': 2, 'repeats': 2})
    assert result['fits']
    assert seen == [torch.Size([1, 96])]
