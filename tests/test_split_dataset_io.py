import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from scripts import split_dataset as splitter
from src.data.clustering import record_sequences


def write_manifest(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'manifest.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def test_split_does_not_resolve_each_structure_or_repeated_output(tmp_path, monkeypatch, capsys):
    rows = [dict(id=str(i), path=f'structures/{i}.npy', sequences=['A' * (i + 1)]) for i in range(40)]
    manifest = write_manifest(tmp_path / 'input', rows)
    output = tmp_path / 'output'
    resolve = Path.resolve
    calls = []

    def tracked(path, *args, **kwargs):
        calls.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', tracked)
    # Inline sequences must not trigger cache reads, even for absent targets.
    monkeypatch.setattr('src.data.clustering.np.load', lambda *args, **kwargs: pytest.fail('opened cache'))
    splitter.main(['--manifest', str(manifest), '--output', str(output)])
    assert calls == [manifest.parent, output]
    exported = [json.loads(line) for name in ['train', 'val', 'test']
                for line in (output / f'{name}.jsonl').read_text().splitlines()]
    assert len(exported) == len(rows)
    for row in exported:
        assert output / row['path'] == output / '..' / 'input' / 'structures' / f"{row['id']}.npy"
    progress = capsys.readouterr().err
    for stage in ['Reading chain sequences', 'Annotating chain clusters', 'Connecting split groups', 'Writing train']:
        assert stage in progress


@pytest.mark.parametrize('workers', [1, 3])
def test_npz_sequences_read_once_without_other_arrays_across_manifests(tmp_path, monkeypatch, workers):
    manifests = []
    for name, sequences in [('one', ['ACDE', 'GHIK']), ('two', ['LMNP', 'QRST'])]:
        root = tmp_path / name
        root.mkdir()
        rows = []
        for i, sequence in enumerate(sequences):
            path = root / f'{i}.npz'
            # Coordinate member is intentionally unreadable without pickle.
            np.savez_compressed(path, sequences=[sequence], coords=np.array([object()]))
            rows.append(dict(id=f'{name}{i}', path=path.name))
        manifests.append(write_manifest(root, rows))
    archive_type = np.lib.npyio.NpzFile
    getitem = archive_type.__getitem__
    members = []

    def tracked(archive, key):
        members.append(key)
        return getitem(archive, key)

    monkeypatch.setattr(archive_type, '__getitem__', tracked)
    output = tmp_path / 'split'
    splitter.main(['--manifest', str(manifests[0]), '--additional-manifest', str(manifests[1]),
                   '--output', str(output), '--workers', str(workers)])
    assert members == ['sequences'] * 4
    exported = [json.loads(line) for name in ['train', 'val', 'test']
                for line in (output / f'{name}.jsonl').read_text().splitlines()]
    assert {row['id'] for row in exported} == {'one0', 'one1', 'two0', 'two1'}
    for row in exported:
        assert record_sequences(row, output) == row['sequences']
        assert (output / row['path']).is_file()
    assert members == ['sequences'] * 4


def test_sequence_reads_are_bounded_concurrent_and_keep_deterministic_splits(tmp_path, monkeypatch):
    rows = [dict(id=str(i), path=f'{i}.npz') for i in range(12)]
    manifest = write_manifest(tmp_path / 'input', rows)
    lock = threading.Lock()
    active = maximum = 0

    def tracked(record, root):
        nonlocal active, maximum
        if record.get('sequences'):
            return record['sequences']
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(.01)
            return ['A' * (int(record['id']) + 1)]
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(splitter, 'record_sequences', tracked)
    for workers in [1, 3]:
        splitter.main(['--manifest', str(manifest), '--output', str(tmp_path / str(workers)),
                       '--workers', str(workers)])
    assert 1 < maximum <= 3
    for name in ['train.jsonl', 'val.jsonl', 'test.jsonl', 'test.fasta', 'sequences.fasta', 'chain_map.jsonl', 'split_summary.json']:
        assert (tmp_path / '1' / name).read_bytes() == (tmp_path / '3' / name).read_bytes()


@pytest.mark.parametrize('absolute', [False, True])
def test_rebasing_preserves_symlink_dotdot_targets(tmp_path, absolute):
    root = tmp_path / 'input'
    nested = tmp_path / 'actual' / 'nested'
    root.mkdir()
    nested.mkdir(parents=True)
    (root / 'alias').symlink_to(nested, target_is_directory=True)
    np.savez(tmp_path / 'actual' / 'a.npz', sequences=['ACDE'])
    path = Path('alias/../a.npz')
    rows = [dict(id='a', path=str(root / path if absolute else path)), dict(id='b', sequences=['GHIK']), dict(id='c', sequences=['LMNP'])]
    manifest = write_manifest(root, rows)
    output = tmp_path / 'output'
    splitter.main(['--manifest', str(manifest), '--output', str(output)])
    exported = [json.loads(line) for name in ['train', 'val', 'test']
                for line in (output / f'{name}.jsonl').read_text().splitlines()]
    row = next(row for row in exported if row['id'] == 'a')
    assert (output / row['path']).samefile(tmp_path / 'actual' / 'a.npz')
    del row['sequences']
    assert record_sequences(row, output) == ['ACDE']


def test_manifest_errors_include_source_line_and_duplicate_ids(tmp_path):
    manifest = write_manifest(tmp_path, [dict(id='a', sequences=['ACDE'])])
    with manifest.open('a') as handle:
        handle.write('\ninvalid JSON\n')
    with pytest.raises(ValueError, match=r'manifest.jsonl:3: invalid JSON'):
        splitter.main(['--manifest', str(manifest)])
    write_manifest(tmp_path, [dict(id='a', sequences=['ACDE'])] * 2)
    with pytest.raises(ValueError, match='IDs must be unique'):
        splitter.main(['--manifest', str(manifest)])


def test_workers_must_be_positive(tmp_path):
    with pytest.raises(SystemExit) as error:
        splitter.main(['--manifest', str(tmp_path / 'missing'), '--workers', '0'])
    assert error.value.code == 2
