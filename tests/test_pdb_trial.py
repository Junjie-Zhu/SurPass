import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.prepare_dataset import main as prepare
from scripts.split_dataset import main as split
from src.data.cache import load_structure
from src.data.collate import collate_samples
from src.data.dataset import StructureDataset, inference_features
from src.generative.beckmann import BeckmannMap
from src.losses.geometry import centered_random_rotation, rigid_align
from src.losses.structure import StructureLoss
from src.model.layers import ChainGatedAttention, GatedAttention
from src.model.surpass import SurPass
from src.utils.structure_io import write_ca
from src.utils.training import rng_state
from src.utils.validation_samples import save_validation_samples


def test_centered_rotation_and_rigid_alignment_preserve_whole_complex():
    label = torch.randn(1, 12, 3) + 10
    mask = torch.ones(1, 12, dtype=torch.bool)
    transformed = centered_random_rotation(label[0], torch.Generator().manual_seed(7))[None] + 4
    torch.testing.assert_close(torch.cdist(transformed, transformed), torch.cdist(label, label), atol=3e-6, rtol=2e-5)
    aligned = rigid_align(label, transformed, mask)
    torch.testing.assert_close(aligned, transformed, atol=3e-6, rtol=2e-5)
    # Moving one chain relative to the other cannot be removed by one global fit.
    shifted = transformed.clone()
    shifted[:, 6:] += 10
    fit = rigid_align(label, shifted, mask)
    assert (fit - shifted).square().mean() > 1
    # A mirror is not an allowed rigid rotation.
    mirror = transformed.clone()
    mirror[..., 0] *= -1
    assert (rigid_align(transformed, mirror, mask) - mirror).square().mean() > 1e-3


def test_alignment_has_stopped_fit_and_loss_has_finite_gradients():
    target = torch.randn(2, 8, 3)
    prediction = torch.randn_like(target, requires_grad=True)
    mask = torch.tensor([[True] * 8, [True, True] + [False] * 6])
    settings = StructureLoss()
    aligned = rigid_align(target, prediction, mask)
    assert not aligned.requires_grad
    loss = settings.coordinate_error(prediction, target, mask).mean() + settings.smooth_lddt(prediction, target, mask).mean()
    loss.backward()
    assert prediction.grad.isfinite().all() and prediction.grad.abs().sum() > 0
    assert prediction.grad[1, 2:].count_nonzero() == 0


def test_smooth_lddt_matches_sigmoid_formula_and_empty_pairs():
    gt = torch.tensor([[[0., 0, 0], [3.8, 0, 0], [10., 0, 0], [50., 0, 0]]])
    pred = gt.clone()
    pred[:, 1, 1] = 2.0
    mask = torch.ones(1, 4, dtype=torch.bool)
    expected = []
    for i in range(4):
        for j in range(4):
            reference = (gt[0, i] - gt[0, j]).norm()
            if i != j and reference < 15.0:
                delta = ((pred[0, i] - pred[0, j]).norm() - reference).abs()
                expected.append(1 - ((torch.tensor([.5, 1., 2., 4.]) - delta) / 1.0).sigmoid().mean())
    torch.testing.assert_close(StructureLoss().smooth_lddt(pred, gt, mask)[0], torch.stack(expected).mean())
    assert StructureLoss().smooth_lddt(pred[:, :1], gt[:, :1], mask[:, :1]).item() == 0


def test_npy_cache_prepare_split_reuse_and_train_rotation(tmp_path, monkeypatch):
    raw, output = tmp_path / 'raw', tmp_path / 'prepared'
    raw.mkdir()
    for i, sequence in enumerate(['ACDEFG', 'GHIKLM', 'NPQRST', 'VWYACD', 'EFGHIK', 'LMNPQR', 'STVWYA', 'CDEFGH']):
        write_ca(raw / f'{i}.cif', [sequence], np.random.default_rng(i).normal(size=(6, 3)))
    args = ['--input', str(raw), '--output', str(output), '--cache-format', 'npy', '--workers', '1',
            '--structure-backend', 'legacy', '--min-sequence-length', '1']
    prepare(args)
    first_record = json.loads((output / 'manifest.jsonl').read_text().splitlines()[0])
    arrays = load_structure(first_record, output)
    assert isinstance(arrays['coords'], np.memmap)
    # Repeated preparation reuses unchanged cache files without reparsing structures.
    import scripts.prepare_dataset as prep
    monkeypatch.setattr(prep, 'read_structure', lambda *args: (_ for _ in ()).throw(AssertionError('reparsed')))
    prepare(args)
    assert len((output / 'manifest.jsonl').read_text().splitlines()) == 8
    split(['--manifest', str(output / 'manifest.jsonl'), '--min-val', '5'])
    assert len((output / 'val.jsonl').read_text().splitlines()) == 5
    data = StructureDataset(output / 'manifest.jsonl', crop_size=8)
    first = data[0]['coords']
    data.set_epoch(1)
    second = data[0]['coords']
    assert not torch.allclose(first, second)
    torch.testing.assert_close(first.mean(0), torch.zeros(3), atol=1e-7, rtol=0)
    torch.testing.assert_close(torch.cdist(first, first), torch.cdist(second, second), atol=1e-7, rtol=1e-5)

    # Full local PDB-cache -> BM training -> checkpoint -> five generated pairs.
    from src.train import run
    from tests.test_runtime import tiny_config
    config = tiny_config(tmp_path, 'beckmann')
    config.data.train_manifest = str(output / 'train.jsonl')
    config.data.val_manifest = str(output / 'val.jsonl')
    run(config)
    checkpoint = torch.load(tmp_path / 'run' / 'last.pt', weights_only=False)
    assert 'best' not in checkpoint and not (tmp_path / 'run' / 'best.pt').exists()
    assert len(list((tmp_path / 'run' / 'validation_samples' / 'epoch_0001').glob('*.cif'))) == 10
    metrics = json.loads((tmp_path / 'run' / 'metrics.jsonl').read_text())
    assert set(metrics['train_terms']) == {'bm_transport_mse', 'bm_endpoint_aligned_mse', 'endpoint_smooth_lddt',
                                          'endpoint_bond', 'endpoint_chirality'}


def test_gated_self_attention_accepts_many_chains():
    model = SurPass(token_dim=32, num_layers=1, encoder_layers=1, num_heads=4, condition_dim=16,
                    time_dim=8, index_dim=8, plm_dim=0, num_registers=0)
    assert isinstance(model.encoder[0].attention, GatedAttention)
    assert not isinstance(model.encoder[0].attention, ChainGatedAttention)
    features = collate_samples([inference_features('many', ['A'] * 75)])
    output = model(features, torch.randn(1, 75, 3), torch.tensor([.5]))
    assert output.shape == (1, 75, 3) and output.isfinite().all()


def test_export_five_generated_pairs_restores_rng_and_uses_noise(tmp_path, tiny_model):
    samples = []
    for i in range(5):
        features = inference_features(f'item_{i}', ['ACD', 'GHIK'])
        features['coords'] = torch.randn(7, 3)
        samples.append(features)
    state = rng_state()
    pairs = save_validation_samples(tiny_model, BeckmannMap(), samples, tmp_path, 1, torch.device('cpu'))
    torch.testing.assert_close(torch.get_rng_state(), state['torch'], rtol=0, atol=0)
    folder = tmp_path / 'validation_samples' / 'epoch_0001'
    assert len(pairs) == 5 and len(list(folder.glob('*.cif'))) == 10
    assert all(row['input'] == 'centered_gaussian_noise' for row in pairs)
    # Exact same seeds/export results on repeated calls; labels are never sampling inputs.
    save_validation_samples(tiny_model, BeckmannMap(), samples, tmp_path, 2, torch.device('cpu'))
    assert (folder / '01_pred.cif').read_text() == (tmp_path / 'validation_samples' / 'epoch_0002' / '01_pred.cif').read_text()


def test_downloader_validates_gzip_and_resumes_without_network(tmp_path):
    from scripts.download_pdb import download_one, normalize_id
    assert normalize_id('1abc') == '1ABC'
    with pytest.raises(ValueError):
        normalize_id('../bad')
    compressed = gzip.compress(b'data_fake\n#\n')
    class Client:
        retries = 0
        calls = 0
        def request(self, url):
            self.calls += 1
            return io.BytesIO(compressed)
    client = Client()
    first = download_one('1ABC', tmp_path, client)
    second = download_one('1ABC', tmp_path, client, first)
    assert client.calls == 1 and second['status'] == 'reused'
    assert first['sha256'] and not list(tmp_path.rglob('*.part'))
    # Corrupted/truncated file is repaired, never reused as a successful download.
    destination = tmp_path / first['path']
    destination.write_bytes(b'broken')
    download_one('1ABC', tmp_path, client, first)
    assert client.calls == 2


def test_rcsb_query_has_no_chain_count_filter():
    from scripts.download_pdb import search_ids
    payloads = []
    class Client:
        def request(self, url, data):
            payloads.append(json.loads(data))
            return io.StringIO(json.dumps({'total_count': 2, 'result_set': [{'identifier': '1ABC'}, {'identifier': '2DEF'}]}))
    assert search_ids(Client(), 2) == ['1ABC', '2DEF']
    query = payloads[0]['query']
    assert query['logical_operator'] == 'and'
    terms = [node['parameters'] for node in query['nodes']]
    assert {'attribute': 'rcsb_entry_info.polymer_entity_count_protein', 'operator': 'greater', 'value': 0} in terms
    assert {'attribute': 'exptl.method', 'operator': 'in', 'value': ['X-RAY DIFFRACTION', 'ELECTRON MICROSCOPY']} in terms
    assert {'attribute': 'rcsb_entry_info.resolution_combined', 'operator': 'less', 'value': 5.0} in terms
    assert {'attribute': 'rcsb_entry_info.resolution_combined', 'operator': 'greater', 'value': 0.0} in terms
    assert not any('chain' in term['attribute'] for term in terms)
    assert payloads[0]['request_options']['results_content_type'] == ['experimental']


def test_explicit_download_ids_are_filtered_before_limit_and_preserve_order():
    from scripts.download_pdb import search_ids
    payloads = []
    class Client:
        def request(self, url, data):
            payload = json.loads(data)
            payloads.append(payload)
            assert payload['query']['nodes'][-1]['parameters'] == {
                'attribute': 'rcsb_id', 'operator': 'in', 'value': ['1ABC', '2DEF', '3GHI']}
            # First requested entry is ineligible; API order differs from file order.
            return io.StringIO(json.dumps({'total_count': 2, 'result_set': [{'identifier': '3GHI'}, {'identifier': '2DEF'}]}))
    assert search_ids(Client(), 1, ['1ABC', '2DEF', '3GHI']) == ['2DEF']
    assert payloads[0]['query']['nodes'][:-1]  # The restrictions accompany the ID clause.
    assert search_ids(Client(), 0, []) == []


def test_download_selection_records_filters_and_rejects_old_snapshot(tmp_path, monkeypatch):
    from scripts import download_pdb as download
    calls = []
    def search(*args):
        calls.append(1)
        return ['1ABC']
    monkeypatch.setattr(download, 'search_ids', search)
    monkeypatch.setattr(download, 'download_one', lambda identifier, *args: {'id': identifier, 'status': 'downloaded'})
    args = ['--output', str(tmp_path), '--workers', '1']
    download.main(args)
    snapshot = tmp_path / 'selection.json'
    selection = json.loads(snapshot.read_text())
    assert selection['filters'] == download.SELECTION_FILTERS
    download.main(args)
    assert len(calls) == 1
    selection.pop('filters')
    snapshot.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match='filters changed'):
        download.main(args)
    assert len(calls) == 1
    download.main([*args, '--refresh-selection'])
    assert len(calls) == 2
    assert json.loads(snapshot.read_text())['filters'] == download.SELECTION_FILTERS


def test_preparation_uses_only_current_download_selection(tmp_path):
    from scripts.download_pdb import SELECTION_FILTERS
    root = tmp_path / 'raw'
    selected = root / 'ab' / '1abc.cif.gz'
    selected.parent.mkdir(parents=True)
    source = tmp_path / 'source.cif'
    write_ca(source, ['ACDE'], np.arange(12).reshape(4, 3))
    selected.write_bytes(gzip.compress(source.read_bytes()))
    # A previous unfiltered download remains on disk after selection refresh.
    stale = root / 'de' / '2def.cif.gz'
    stale.parent.mkdir()
    stale.write_bytes(gzip.compress(source.read_bytes()))
    (root / 'selection.json').write_text(json.dumps({'ids': ['1ABC'], 'filters': SELECTION_FILTERS}))
    prepare(['--input', str(root), '--output', str(tmp_path / 'prepared'), '--workers', '1',
             '--structure-backend', 'legacy', '--min-sequence-length', '1'])
    rows = [json.loads(line) for line in (tmp_path / 'prepared' / 'manifest.jsonl').read_text().splitlines()]
    assert rows and {row['source'] for row in rows} == {'ab/1abc.cif.gz'}
    assert stale.exists()  # Refresh/preparation never deletes previous downloads.
