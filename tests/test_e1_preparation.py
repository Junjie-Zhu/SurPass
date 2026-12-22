import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from scripts import prepare_dataset as structures
from scripts import prepare_e1_embeddings as embeddings
from src.data.sequence import sequence_key
from src.utils.structure_io import write_ca


def prepared_input(tmp_path, cache_format='npz', sequence='A' * 20):
    root = tmp_path / 'prepared'
    (root / 'structures').mkdir(parents=True)
    source = tmp_path / 'source.cif'
    write_ca(source, [sequence], np.arange(len(sequence) * 3).reshape(-1, 3))
    limits = dict(max_entry_residues=10000, max_entry_atoms=100000, max_file_mb=64,
                  min_sequence_length=20, max_sequence_length=2048)
    rows, seqs, error, _ = structures.prepare_one((str(source), source.name, str(root), False,
        'legacy', 'first', cache_format, False, [], limits))
    assert rows and seqs and error is None
    manifest = root / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    fasta = root / 'sequences.fasta'
    fasta.write_text(f'>{sequence_key(sequence)}\n{sequence}\n')
    args = ['--fasta', str(fasta), '--manifest', str(manifest), '--output', str(tmp_path / 'embeddings'),
            '--msa-mode', 'single', '--device', 'cpu', '--workers', '4']
    return rows, root, manifest, args


@pytest.mark.parametrize('cache_format', ['npz', 'npy'])
def test_prepared_manifest_extracts_without_reopening_coordinate_caches(tmp_path, monkeypatch, capsys, cache_format):
    _, _, _, args = prepared_input(tmp_path, cache_format)
    monkeypatch.setattr(embeddings, 'load_structure', lambda *args: pytest.fail('reopened prepared coordinates'))
    calls = []
    def load(*args):
        calls.append(1)
        return lambda sequence, homologs: np.ones((len(sequence), 3), dtype=np.float32)
    monkeypatch.setattr(embeddings, 'load_e1', load)
    embeddings.main(args)
    output = tmp_path / 'embeddings'
    result = np.load(output / f'{sequence_key("A" * 20)}.npy')
    assert result.shape == (20, 3) and result.dtype == np.float16
    summary = json.loads((output / 'embedding_preparation_shard_0000.json').read_text())
    assert summary['manifest_models'] == {'metadata_models': 1, 'coordinate_models': 0}
    assert calls == [1]
    progress = capsys.readouterr().err
    assert 'Validating structure manifest' in progress
    assert 'Scanning embedding cache' in progress
    assert 'Checking E1 cache' in progress


def test_full_audit_catches_coordinate_damage_after_preparation(tmp_path, monkeypatch):
    rows, root, _, args = prepared_input(tmp_path)
    path = root / rows[0]['path']
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    data['coords'][:] = 0
    np.savez_compressed(path, **data)
    monkeypatch.setattr(embeddings, 'load_e1', lambda *args: pytest.fail('loaded model before validation'))
    with pytest.raises(ValueError, match='invalid/empty structure target'):
        embeddings.main([*args, '--manifest-validation', 'full'])


def test_old_manifest_uses_concurrent_coordinate_validation(tmp_path, monkeypatch):
    rows, _, manifest, _ = prepared_input(tmp_path)
    old = {'id': 'old', 'path': rows[0]['path']}
    manifest.write_text(''.join(json.dumps({**old, 'id': f'old_{i}'}) + '\n' for i in range(8)))
    load = embeddings.load_structure
    lock = threading.Lock()
    active = maximum = 0
    def tracked(*args):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(.02)
            return load(*args)
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(embeddings, 'load_structure', tracked)
    allowed, counts = embeddings.manifest_sequence_keys(manifest, 20, 2048, workers=3)
    assert allowed == {sequence_key('A' * 20)}
    assert counts == {'metadata_models': 0, 'coordinate_models': 8}
    assert 1 < maximum <= 3


def test_tighter_filters_fall_back_to_coordinates_and_reject_long_target(tmp_path, monkeypatch):
    _, _, _, args = prepared_input(tmp_path, sequence='A' * 30)
    monkeypatch.setattr(embeddings, 'load_e1', lambda *args: pytest.fail('loaded model before validation'))
    with pytest.raises(ValueError, match='invalid/empty structure target'):
        embeddings.main([*args, '--max-sequence-length', '20'])


def test_resume_scans_directory_without_per_sequence_exists_calls(tmp_path, monkeypatch):
    _, _, _, args = prepared_input(tmp_path)
    monkeypatch.setattr(embeddings, 'load_e1', lambda *args:
                        lambda sequence, homologs: np.ones((len(sequence), 3), dtype=np.float32))
    embeddings.main(args)
    exists = Path.exists
    def checked_exists(path):
        if path.stem == sequence_key('A' * 20):
            pytest.fail('per-sequence metadata stat during cache planning')
        return exists(path)
    monkeypatch.setattr(Path, 'exists', checked_exists)
    monkeypatch.setattr(embeddings, 'load_e1', lambda *args: pytest.fail('loaded E1 for completed cache'))
    embeddings.main(args)
    summary = json.loads((tmp_path / 'embeddings' / 'embedding_preparation_shard_0000.json').read_text())
    assert summary['cached_sequences'] == 1 and summary['pending_sequences'] == 0


def test_unversioned_embedding_cache_still_fails_before_model_load(tmp_path, monkeypatch):
    _, _, _, args = prepared_input(tmp_path)
    output = tmp_path / 'embeddings'
    output.mkdir()
    np.save(output / f'{sequence_key("A" * 20)}.npy', np.ones((20, 3)))
    monkeypatch.setattr(embeddings, 'load_e1', lambda *args: pytest.fail('loaded model for stale cache'))
    with pytest.raises(ValueError, match='stale or unversioned'):
        embeddings.main(args)
