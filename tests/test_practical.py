import json
import sys
import types

import numpy as np
import pytest
import torch

from scripts.prepare_e1_embeddings import encode_with_context
from scripts.split_dataset import main as split
from src.data.atomworks import pack_atom_array
from src.data.collate import collate_samples
from src.data.dataset import inference_features
from src.data.mixed import MixedDataset
from src.data.msa import read_a3m
from src.data.validation import check_disjoint
from src.generative.beckmann import BeckmannMap
from src.generative.flow_matching import FlowMatching
from src.model.surpass import SurPass
from src.objective import TrainingObjective, ca_lddt
from src.utils.structure_io import write_ca
from scripts.prepare_dataset import main as prepare


def manifest(tmp_path, rows, name='labels.jsonl'):
    path = tmp_path / name
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def sequence_rows():
    return [dict(id='positive', sequences=['ACDE', 'GHIK'], interactions=[dict(chains=[0, 1], label=1)],
                 idr_labels=[[None, 1, 0, None], None]),
            dict(id='artificial_negative', sequences=['LMNP', 'QRST'],
                 interactions=[dict(chains=[0, 1], label=0, weight=.2)])]


@pytest.mark.parametrize('method', [FlowMatching(), BeckmannMap()])
def test_sequence_only_training_does_not_invent_coordinates(tmp_path, tiny_model, method):
    data = MixedDataset(manifest(tmp_path, sequence_rows()), crop_size=2, plm_dim=0)
    batch = collate_samples([data[0], data[1]])
    assert batch['structure_weight'].tolist() == [0, 0]
    assert batch['mask'].sum(-1).tolist() == [8, 8]  # No silent PPI cropping.
    objective = TrainingObjective(tiny_model, method, dict(interaction=1., idr=.1, quality=.1, contact=.1))
    loss, terms = objective(batch)
    assert not {'flow', 'transport', 'endpoint', 'quality'} & terms.keys()
    assert terms['labels_interaction'] == 2
    loss.backward()
    assert tiny_model.encoder[0].transition.input.weight.grad.abs().sum() > 0
    assert tiny_model.contact_head.left.weight.grad.abs().sum() > 0
    assert tiny_model.coordinate_input.weight.grad is None
    assert tiny_model.output.weight.grad is None


def test_monomer_has_no_implicit_negative_and_partial_labels_are_masked(tmp_path):
    row = dict(id='mono', sequences=['ACDE'], idr_labels=[[1, None, 0, None]])
    data = MixedDataset(manifest(tmp_path, [row]), plm_dim=0)
    sample = data[0]
    assert len(sample['interaction_targets']) == 0
    assert torch.isnan(sample['idr_labels']).sum() == 2
    with pytest.raises(ValueError, match='exceeds'):
        MixedDataset(data.parts[0].manifest, sequence_max_length=2)[0]


def test_structure_crop_masks_whole_pair_labels_and_negative_coordinates(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    write_ca(raw / 'dimer.cif', ['ACDE', 'GHIK'], np.arange(24).reshape(8, 3))
    prepare(['--input', str(raw), '--output', str(tmp_path / 'data'), '--workers', '1',
             '--structure-backend', 'legacy', '--min-sequence-length', '1'])
    path = tmp_path / 'data' / 'manifest.jsonl'
    record = json.loads(path.read_text())
    record['interactions'] = [dict(chains=[0, 1], label=1)]
    path.write_text(json.dumps(record) + '\n')
    cropped = MixedDataset(path, crop_size=4, augment=False)[0]
    assert cropped['interaction_weights'].item() == 0
    record['interactions'][0]['label'] = 0
    path.write_text(json.dumps(record) + '\n')
    full = MixedDataset(path, crop_size=16, augment=False)[0]
    assert full['structure_weight'] == 0
    assert full['interaction_weights'] == 1


def test_auxiliary_symmetry_geometry_invariance_and_lddt(tiny_model):
    features = collate_samples([inference_features('multi', ['ACD', 'EFGH'])])
    coords = torch.randn(1, 7, 3)
    first = tiny_model(features, mode='auxiliary', candidate_coords=coords)
    torch.testing.assert_close(first['contact_logits'], first['contact_logits'].transpose(-1, -2))
    torch.testing.assert_close(first['interaction_logits'], first['interaction_logits'].transpose(-1, -2))
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    second = tiny_model(features, mode='auxiliary', candidate_coords=coords @ rotation + 5)
    torch.testing.assert_close(first['quality_logits'], second['quality_logits'])
    target, valid = ca_lddt(coords @ rotation + 5, coords, features)
    torch.testing.assert_close(target[valid], torch.ones_like(target[valid]))
    distorted, _ = ca_lddt(coords * 4, coords, features)
    assert (distorted[valid] < 1).any()


def test_pair_bias_updates_support_coordinate_jvp_and_gradients(batch):
    model = SurPass(token_dim=32, num_layers=5, encoder_layers=1, num_heads=4, condition_dim=16,
                    time_dim=8, index_dim=8, plm_dim=0, pair_update_every=2, pair_rank=8)
    assert len(model.pair_updates) == 2
    coords, direction, time = batch['coords'], torch.randn_like(batch['coords']) * 10.0, torch.tensor([.8, .9])
    _, jvp = torch.func.jvp(lambda x: model(batch, x, time), (coords,), (direction,))
    eps = 1e-3
    fd = (model(batch, coords + eps * direction, time) - model(batch, coords - eps * direction, time)) / (2 * eps)
    torch.testing.assert_close(jvp, fd, atol=3e-3, rtol=.02)
    FlowMatching().loss(model, batch)[0].backward()
    assert model.pair_updates[0].projection.weight.grad.abs().sum() > 0


def test_a3m_and_windowed_e1_context_preserve_alignment_and_budget(tmp_path):
    path = tmp_path / 'test.a3m'
    path.write_text('>query\nACDEFGHI\n>hom1\nACaD-FGHI\n>hom2\nGCDEFG-I\n')
    homologs = read_a3m(path, 'ACDEFGHI')
    assert homologs == ['ACD-FGHI', 'GCDEFG-I']
    calls = []
    def encode(query, context):
        calls.append((query, context))
        assert len(query) + 2 + sum(len(s) + 2 for s in context) <= 16
        return np.array([[ord(a), len(context)] for a in query], dtype=np.float32)
    embedding = encode_with_context('ACDEFGHI', homologs, encode, window=5, overlap=2,
                                    max_homologs=2, max_tokens=16)
    assert embedding.shape == (8, 2)
    np.testing.assert_array_equal(embedding[:, 0], [ord(a) for a in 'ACDEFGHI'])
    assert any(context for _, context in calls)
    path.write_text('>query\nACDEF\n')
    with pytest.raises(ValueError, match='query'):
        read_a3m(path, 'ACDEFGHI')


def test_atomworks_adapter_uses_full_sequences_missing_residues_and_assembly_copies(monkeypatch):
    # Contract test only: the real optional AtomWorks package is not needed here.
    package, enums = types.ModuleType('atomworks'), types.ModuleType('atomworks.enums')
    class ChainType:
        @staticmethod
        def as_enum(value):
            return types.SimpleNamespace(is_protein=lambda: value == 'protein')
    enums.ChainType = ChainType
    monkeypatch.setitem(sys.modules, 'atomworks', package)
    monkeypatch.setitem(sys.modules, 'atomworks.enums', enums)
    class Atoms:
        chain_id = np.array(['A', 'A', 'A', 'A', 'R'])
        transformation_id = np.array(['1', '1', '2', '2', '1'])
        atom_name = np.array(['CA'] * 5)
        coord = np.arange(15).reshape(5, 3).astype(float)
        occupancy = np.ones(5)
        res_id = np.array([1, 3, 1, 3, 1])
        res_name = np.array(['ALA', 'ASP', 'ALA', 'ASP', 'A'])
        def __len__(self):
            return 5
        def get_annotation_categories(self):
            return ['transformation_id', 'occupancy']
    result = pack_atom_array(Atoms(), {
        'A': dict(chain_type='protein', processed_entity_canonical_sequence='ACD', res_id=[1, 2, 3]),
        'R': dict(chain_type='rna')})
    assert result['sequences'].tolist() == ['ACD', 'ACD']
    assert result['sequence_index'].tolist() == [0, 2, 0, 2]
    assert result['chain_index'].tolist() == [0, 0, 1, 1]


def test_sources_are_split_together_and_leakage_is_detected(tmp_path):
    rows = sequence_rows() + [dict(id='copy', sequences=['ACDE']), dict(id='independent', sequences=['WWWW'])]
    path = manifest(tmp_path, rows)
    split(['--manifest', str(path), '--val-fraction', '.25'])
    train, val = MixedDataset(tmp_path / 'train.jsonl'), MixedDataset(tmp_path / 'val.jsonl')
    check_disjoint(train, val)
    with pytest.raises(ValueError, match='overlap'):
        check_disjoint(train, train)


def test_source_sampler_balances_groups_and_reproduces_distributed_draws(tmp_path):
    from src.data.sampling import SourceSampler
    from src.utils.config import load_config
    rows = [dict(id=str(i), source_kind='large', sequences=['ACDE']) for i in range(90)]
    rows += [dict(id=str(i + 90), source_kind='small', sequences=['GHIK']) for i in range(10)]
    data = MixedDataset(manifest(tmp_path, rows))
    draws = list(SourceSampler(data, {'large': 1, 'small': 1}, seed=7))
    assert 30 < sum(i >= 90 for i in draws) < 70
    assert draws == list(SourceSampler(data, {'large': 1, 'small': 1}, seed=7))
    rank0 = list(SourceSampler(data, {'large': 1}, seed=7, rank=0, world_size=2))
    rank1 = list(SourceSampler(data, {'large': 1}, seed=7, rank=1, world_size=2))
    assert [x for pair in zip(rank0, rank1) for x in pair] == draws
    config = load_config('train', ['data.source_weights.large=2.0'])
    assert config.data.source_weights.large == 2


@pytest.mark.parametrize('method', ['flow_matching', 'beckmann'])
def test_sequence_only_end_to_end_checkpoint_records_real_labels(tmp_path, method):
    from src.train import run
    from tests.test_runtime import tiny_config
    path = manifest(tmp_path, sequence_rows())
    config = tiny_config(tmp_path, method)
    config.data.train_manifest = str(path)
    config.data.val_manifest = None
    config.data.dataset = 'mixed'
    config.auxiliary = {'interaction': 1., 'idr': .1}
    run(config)
    checkpoint = torch.load(tmp_path / 'run' / 'last.pt', weights_only=False)
    assert checkpoint['supervision']['interaction_labels'] == 2
    assert checkpoint['supervision']['idr_labels'] == 2
    assert checkpoint['supervision']['quality_labels'] == 0
    assert checkpoint['format'] == 'surpass_ca_v3'


def test_e1_cache_rejects_changed_msa_without_loading_weights(tmp_path, monkeypatch):
    from scripts import prepare_e1_embeddings as prep
    from src.data.sequence import sequence_key
    fasta = tmp_path / 'query.fasta'
    fasta.write_text('>query\nACDEFGHI\n')
    msa = tmp_path / 'msa'
    msa.mkdir()
    a3m = msa / (sequence_key('ACDEFGHI') + '.a3m')
    a3m.write_text('>query\nACDEFGHI\n>homolog\nGCDEFG-I\n')
    calls = []
    def load(*args):
        calls.append(1)
        return lambda query, context: np.ones((len(query), 5), dtype=np.float32)
    monkeypatch.setattr(prep, 'load_e1', load)
    args = ['--fasta', str(fasta), '--output', str(tmp_path / 'emb'), '--msa-dir', str(msa),
            '--device', 'cpu', '--window', '5', '--overlap', '2', '--max-tokens', '16', '--min-sequence-length', '1']
    prep.main(args)
    prep.main(args)
    assert len(calls) == 1
    a3m.write_text('>query\nACDEFGHI\n>homolog\nWCDEFG-I\n')
    with pytest.raises(ValueError, match='stale'):
        prep.main(args)
    assert len(calls) == 1
