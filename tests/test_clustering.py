import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.split_dataset import main as split, split_records
from src.data.cache import save_structure
from src.data.clustering import pdb_id, read_clusters
from src.data.dataset import StructureDataset
from src.data.mixed import MixedDataset
from src.data.sampling import ClusterSampler, make_train_sampler
from src.data.sequence import sequence_features, sequence_key
from src.data.validation import check_disjoint


def manifest(tmp_path, rows, name='manifest.jsonl'):
    path = tmp_path / name
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def clustered_row(name, clusters, **kwargs):
    return dict(id=name, chain_clusters=clusters, **kwargs)


@pytest.mark.parametrize('source,expected', [
    ('ab/1ABC.cif.gz', '1abc'), ('ab/pdb1abc.ent.gz', '1abc'),
    ('1abc-assembly1.cif.gz', '1abc'),
    ('pdb_00001ABC.cif', '1abc'), ('pdb_00011ABC.cif', 'pdb_00011abc'),
    ('custom_complex.pdb', None),
])
def test_pdb_mirror_mapping(source, expected):
    assert pdb_id(dict(source=source)) == expected
    assert pdb_id(dict(pdb_id='PDB_00001ABC', source=source)) == '1abc'


def test_multimers_join_all_chain_clusters_and_pdb_assemblies(tmp_path):
    sequences = ['ACDE', 'ACDF', 'GHIK', 'GHIL', 'LMNP', 'QRST', 'VWYA', 'WWWW']
    keys = [sequence_key(s) for s in sequences]
    clusters = dict(zip(keys, [keys[0], keys[0], keys[2], keys[2], keys[4], keys[5], keys[6], keys[7]]))
    rows = [dict(id='ab', source='mirror/1abc.cif', sequences=[sequences[0], sequences[2]]),
            dict(id='bc', source='2bcd.cif', sequences=[sequences[3], sequences[4]]),
            dict(id='a', source='3cde.cif', sequences=[sequences[1]]),
            # Another assembly with no shared retained sequence still has the same PDB ID.
            dict(id='assembly', source='other/1ABC.pdb', sequences=[sequences[5]]),
            dict(id='independent', sequences=[sequences[6]]),
            dict(id='independent2', sequences=[sequences[7]])]
    train, val, test, groups = split_records(rows, tmp_path, .25, clusters=clusters)
    assert groups == 3
    assignments = {r['id']: side for side, part in [('train', train), ('val', val), ('test', test)] for r in part}
    assert len({assignments[key] for key in ['ab', 'bc', 'a', 'assembly']}) == 1
    assert not {c for r in train for c in r['chain_clusters']} & {c for r in val for c in r['chain_clusters']}
    assert next(r for r in train + val + test if r['id'] == 'assembly')['pdb_id'] == '1abc'


def test_external_table_exports_chain_mapping_and_preserves_structures(tmp_path):
    a, b, c, d = map(sequence_key, ['ACDE', 'ACDF', 'GHIK', 'LMNP'])
    rows = [dict(id='multi', sequences=['ACDE', 'ACDE'], source='1abc.cif'),
            dict(id='homolog', sequences=['ACDF'], source='2bcd.cif'),
            dict(id='independent', sequences=['GHIK'], source='3cde.cif'), dict(id='extra', sequences=['LMNP'])]
    path = manifest(tmp_path, rows)
    table = tmp_path / 'clusters.tsv'
    table.write_text(f'{a}\t{a}\n{a}\t{b}\n{c}\t{c}\n{d}\t{d}\n')
    output = tmp_path / 'split'
    split(['--manifest', str(path), '--clusters', str(table), '--output', str(output)])
    train = [json.loads(s) for s in (output / 'train.jsonl').read_text().splitlines()]
    val = [json.loads(s) for s in (output / 'val.jsonl').read_text().splitlines()]
    test = [json.loads(s) for s in (output / 'test.jsonl').read_text().splitlines()]
    assert len(train + val + test) == 4  # Keep conformations/assemblies for within-cluster draws.
    assert next(r for r in train + val + test if r['id'] == 'multi')['chain_clusters'] == [a, a]
    assert (output / 'sequences.fasta').read_text().count('>') == 4
    mapping = [json.loads(s) for s in (output / 'chain_map.jsonl').read_text().splitlines()]
    assert len(mapping) == 5
    assert {r['split'] for r in mapping} == {'train', 'val', 'test'}
    assert {r['chain_index'] for r in mapping if r['structure_id'] == 'multi'} == {0, 1}
    assert all(r['pdb_id'] == '1abc' for r in mapping if r['structure_id'] == 'multi')
    check_disjoint(StructureDataset(output / 'train.jsonl'), StructureDataset(output / 'val.jsonl'))


def test_identity_split_runs_mmseqs_on_unique_single_chains(tmp_path, monkeypatch):
    rows = [dict(id='a', sequences=['ACDE', 'ACDE']), dict(id='b', sequences=['ACDF']),
            dict(id='c', sequences=['GHIK']), dict(id='d', sequences=['LMNP'])]
    path = manifest(tmp_path, rows)
    calls = []

    def run(command, check):
        calls.append(command)
        assert check
        fasta = Path(command[2]).read_text()
        assert fasta.count('>') == 4 and ':' not in fasta
        a, b, c, d = map(sequence_key, ['ACDE', 'ACDF', 'GHIK', 'LMNP'])
        Path(command[3] + '_cluster.tsv').write_text(f'{a}\t{a}\n{a}\t{b}\n{c}\t{c}\n{d}\t{d}\n')

    monkeypatch.setattr('scripts.split_dataset.subprocess.run', run)
    split(['--manifest', str(path), '--sequence-identity', '.3', '--coverage', '.8', '--threads', '2'])
    command = calls[0]
    for flag, value in [('--min-seq-id', '0.3'), ('-c', '0.8'), ('--cov-mode', '0'),
                        ('--alignment-mode', '3'), ('--seq-id-mode', '0'), ('--cluster-mode', '1'),
                        ('--single-step-clustering', '1'), ('--threads', '2')]:
        assert command[command.index(flag) + 1] == value
    summary = json.loads((tmp_path / 'split_summary.json').read_text())
    assert summary['grouping'] == 'mmseqs_identity'
    assert summary['train_clusters'] == summary['val_clusters'] == summary['test_clusters'] == 1
    assert summary['clustering']['sequence_identity'] == .3
    assert summary['clustering']['coverage'] == .8
    assert (tmp_path / 'sequence_clusters.tsv').exists()


def test_missing_mmseqs_and_incomplete_table_fail_clearly(tmp_path):
    path = manifest(tmp_path, [dict(id='a', sequences=['ACDE']), dict(id='b', sequences=['GHIK'])])
    with pytest.raises(ValueError, match='MMseqs2 is required'):
        split(['--manifest', str(path), '--sequence-identity', '.3', '--mmseqs', str(tmp_path / 'missing')])
    table = tmp_path / 'clusters.tsv'
    table.write_text(f'{sequence_key("ACDE")}\t{sequence_key("ACDE")}\n')
    with pytest.raises(ValueError, match='missing 1 sequences'):
        split(['--manifest', str(path), '--clusters', str(table)])


def test_conflicting_cluster_representatives_are_rejected(tmp_path):
    table = tmp_path / 'clusters.tsv'
    table.write_text('a\ta\na\tb\nc\tb\n')
    with pytest.raises(ValueError, match='Conflicting'):
        read_clusters(table)
    table.write_text('a\tb\nc\ta\n')
    with pytest.raises(ValueError, match='representative'):
        read_clusters(table)


def test_each_cluster_is_visited_once_despite_large_size_and_homomers(tmp_path):
    rows = [clustered_row(f'large{i}', ['large'] * 4, source=f'large{i}') for i in range(100)]
    rows += [clustered_row('small', ['small'])]
    dataset = StructureDataset(manifest(tmp_path, rows))
    sampler = ClusterSampler(dataset, seed=7)
    assert len(sampler) == sampler.num_clusters == 2
    seen = set()
    for epoch in range(50):
        sampler.set_epoch(epoch)
        draws = list(sampler)
        assert len(draws) == 2 and draws.count(100) == 1
        seen.update(draws)
    assert len(seen) > 20  # The large cluster isn't frozen at its center/first record.
    assert draws == list(sampler)
    assert isinstance(make_train_sampler(dataset), ClusterSampler)
    assert isinstance(make_train_sampler(MixedDataset(dataset.manifest)), ClusterSampler)


def test_entry_is_uniform_before_model_selection(tmp_path):
    rows = [clustered_row(f'a{i}', ['center'], source=f'copy{i}/1abc.cif') for i in range(50)]
    rows += [clustered_row('b', ['center'], source='2bcd.cif')]
    sampler = ClusterSampler(StructureDataset(manifest(tmp_path, rows)), seed=19)
    single_model = 0
    seen = set()
    for epoch in range(1000):
        sampler.set_epoch(epoch)
        draw, = sampler
        single_model += draw == 50
        seen.add(draw)
    assert 400 < single_model < 600  # Not 1/51: model count must not set entry probability.
    assert len(seen) > 40


@pytest.mark.parametrize('count,world_size', [(6, 2), (5, 2), (2, 4)])
def test_cluster_ddp_shards_reproduce_one_global_epoch_with_tail_padding(tmp_path, count, world_size):
    rows = [clustered_row(str(i), [f'c{i}']) for i in range(count)]
    dataset = StructureDataset(manifest(tmp_path, rows))
    global_sampler = ClusterSampler(dataset, seed=7)
    global_sampler.set_epoch(5)
    expected = list(global_sampler)
    ranks = []
    for rank in range(world_size):
        sampler = ClusterSampler(dataset, seed=7, rank=rank, world_size=world_size)
        sampler.set_epoch(5)
        draws = list(sampler)
        assert len(draws) == len(sampler)
        ranks.append(draws)
    actual = [draw for step in zip(*ranks) for draw in step]
    assert actual[:count] == expected
    assert actual[count:] == (expected * world_size)[:len(actual) - count]


def test_cluster_source_weights_and_partial_metadata(tmp_path):
    rows = [clustered_row(str(i), [str(i)], source_kind='large') for i in range(90)]
    rows += [clustered_row(str(i + 90), [str(i + 90)], source_kind='small') for i in range(10)]
    dataset = StructureDataset(manifest(tmp_path, rows))
    draws = list(ClusterSampler(dataset, {'large': 1, 'small': 1}, seed=7))
    assert 30 < sum(i >= 90 for i in draws) < 70
    assert all(i >= 90 for i in ClusterSampler(dataset, {'large': 0, 'small': 1}))
    with pytest.raises(ValueError, match='absent sources'):
        ClusterSampler(dataset, {'unknown': 1})
    partial = StructureDataset(manifest(tmp_path, rows + [dict(id='unannotated')]))
    with pytest.raises(ValueError, match='rerun scripts.split_dataset'):
        make_train_sampler(partial)
    assert make_train_sampler(partial, mode='record') is None
    legacy = StructureDataset(manifest(tmp_path, [dict(id='legacy')]))
    assert make_train_sampler(legacy) is None
    with pytest.raises(ValueError, match='missing chain_clusters'):
        make_train_sampler(legacy, mode='cluster')


def test_cluster_selection_loads_entire_multimer(tmp_path):
    sequences = ['ACDE', 'GHIK', 'LMNP']
    features = sequence_features(sequences)
    arrays = {key: features[key].numpy() for key in ['aatype', 'chain_index', 'residue_index', 'sequence_index']}
    arrays.update(coords=np.arange(36, dtype=np.float32).reshape(12, 3),
                  sequences=np.array(sequences), chain_ids=np.array(['A', 'B', 'C']))
    metadata = save_structure(tmp_path / 'multimer.npy', arrays, 'npy')
    row = clustered_row('multimer', ['c1', 'c2', 'c3'], path='multimer.npy', source='1abc.cif', **metadata)
    dataset = StructureDataset(manifest(tmp_path, [row]), crop_size=0, augment=False)
    sampler = ClusterSampler(dataset)
    assert list(sampler) == [0, 0, 0]
    for index in sampler:
        sample = dataset[index]
        assert sample['id'] == 'multimer'
        assert sample['mask'].sum() == 12
        assert set(sample['chain_index'].tolist()) == {0, 1, 2}


@pytest.mark.parametrize('overlap', ['cluster', 'pdb'])
def test_training_rejects_cluster_and_pdb_entry_leakage(tmp_path, overlap):
    a = dict(id='a', sequences=['ACDE'], chain_clusters=['a'], pdb_id='1abc')
    b = dict(id='b', sequences=['ACDF'], chain_clusters=['a' if overlap == 'cluster' else 'b'],
             pdb_id='2bcd' if overlap == 'cluster' else '1abc')
    train = StructureDataset(manifest(tmp_path, [a], 'train.jsonl'))
    val = StructureDataset(manifest(tmp_path, [b], 'val.jsonl'))
    with pytest.raises(ValueError, match='clusters overlap' if overlap == 'cluster' else 'PDB entries overlap'):
        check_disjoint(train, val)


def test_training_rejects_incomplete_cluster_metadata_across_splits(tmp_path):
    train = StructureDataset(manifest(tmp_path, [dict(id='a', sequences=['ACDE'], chain_clusters=['a'])],
                                      'train.jsonl'))
    val = StructureDataset(manifest(tmp_path, [dict(id='b', sequences=['GHIK'])], 'val.jsonl'))
    with pytest.raises(ValueError, match='missing chain_clusters'):
        check_disjoint(train, val)


def test_trial_wrapper_defaults_to_identity_clustering_and_strict_cluster_sampling():
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_pdb_trial.sh'
    env = {**os.environ, 'PYTHON': '/bin/echo', 'SEQUENCE_IDENTITY': '0.3', 'CLUSTER_COVERAGE': '0.8'}
    env.pop('CLUSTERS', None)
    output = subprocess.run(['bash', str(script), 'split'], env=env, check=True, capture_output=True, text=True).stdout
    assert '--sequence-identity 0.3 --coverage 0.8' in output
    env['CLUSTERS'] = '/tmp/chain_clusters.tsv'
    output = subprocess.run(['bash', str(script), 'split'], env=env, check=True, capture_output=True, text=True).stdout
    assert '--clusters /tmp/chain_clusters.tsv' in output and '--sequence-identity' not in output
    output = subprocess.run(['bash', str(script), 'train'], env=env, check=True, capture_output=True, text=True).stdout
    assert 'data.sampling=cluster' in output
