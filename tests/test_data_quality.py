import gzip
import json

import numpy as np
import pytest

from scripts import prepare_dataset as prep
from scripts import prepare_e1_embeddings as e1
from src.data.quality import check_entry_size, filter_structure, operation_count
from src.data.sequence import AA_TO_INDEX, sequence_key
from src.utils.structure_io import write_ca


def arrays_for(sequences, observed=None):
    observed = [len(s) for s in sequences] if observed is None else observed
    coords, chains, positions, types = [], [], [], []
    for chain, (sequence, count) in enumerate(zip(sequences, observed)):
        coords.extend([[i, i % 3, 0] for i in range(count)])
        chains.extend([chain] * count)
        positions.extend(range(count))
        types.extend(AA_TO_INDEX[a] for a in sequence[:count])
    return {'coords': np.asarray(coords, dtype=np.float32).reshape(-1, 3), 'chain_index': np.asarray(chains, dtype=np.int32),
            'sequence_index': np.asarray(positions, dtype=np.int32), 'residue_index': np.asarray(positions, dtype=np.int32),
            'aatype': np.asarray(types, dtype=np.uint8), 'sequences': np.asarray(sequences),
            'chain_ids': np.asarray([f'C{i}' for i in range(len(sequences))])}


def test_sequence_length_and_observed_ca_limits_are_inclusive_and_reindex_chains():
    data = arrays_for(['A' * 19, 'C' * 20, 'D' * 2048, 'E' * 2049, 'F' * 100, 'G' * 30],
                      [19, 20, 20, 20, 0, 19])
    good, dropped = filter_structure(data)
    assert good['sequences'].tolist() == ['C' * 20, 'D' * 2048]
    assert good['chain_ids'].tolist() == ['C1', 'C2']
    assert good['chain_index'].tolist() == [0] * 20 + [1] * 20
    assert len(dropped) == 4
    assert {r['reason'] for r in dropped} == {'sequence_length_out_of_range', 'no_observed_ca', 'too_few_observed_ca'}


@pytest.mark.parametrize('defect', ['empty', 'nan', 'collapsed', 'bad_mapping', 'bad_letters', 'unknown'])
def test_unusable_structure_targets_are_rejected(defect):
    data = arrays_for(['A' * 20])
    if defect == 'empty':
        data = arrays_for(['A' * 20], [0])
    elif defect == 'nan':
        data['coords'][:] = np.nan
    elif defect == 'collapsed':
        data['coords'][:] = 0
    elif defect == 'bad_mapping':
        data['sequence_index'][-1] = 20
    elif defect == 'bad_letters':
        data['aatype'][0] = AA_TO_INDEX['C']
    else:
        data = arrays_for(['X' * 20])
    good, dropped = filter_structure(data)
    assert good is None and dropped


def test_assembly_preflight_prevents_parser_expansion(tmp_path, monkeypatch):
    assert operation_count('(1-60)(61-88)') == 1680
    assert operation_count('(1,3-5)') == 4
    path = tmp_path / 'large.cif'
    write_ca(path, ['A' * 20], np.arange(60).reshape(20, 3))
    path.write_text(path.read_text() + "\nloop_\n_pdbx_struct_assembly_gen.assembly_id\n"
                    "_pdbx_struct_assembly_gen.oper_expression\n_pdbx_struct_assembly_gen.asym_id_list\n"
                    "1 '(1-1000)(1-1000)' C1\n#\n")
    monkeypatch.setattr(prep, 'read_atomworks', lambda *args: pytest.fail('oversized assembly reached parser'))
    limits = dict(max_entry_residues=10000, max_entry_atoms=100000, max_file_mb=64,
                  min_sequence_length=20, max_sequence_length=2048)
    rows, seqs, error, dropped = prep.prepare_one((str(path), path.name, str(tmp_path), False, 'atomworks',
                                            'first', 'npy', False, [], limits))
    assert rows == [] and seqs == {} and error is None and dropped[0]['reason'] == 'assembly_too_large'
    # Asymmetric-unit mode does not expand the huge assembly.
    check_entry_size(path, assembly='asym')


def test_entry_atom_and_decompressed_file_caps(tmp_path):
    path = tmp_path / 'small.cif'
    write_ca(path, ['A' * 20], np.arange(60).reshape(20, 3))
    with pytest.raises(ValueError, match='too_many_atoms'):
        check_entry_size(path, max_entry_atoms=19)
    compressed = tmp_path / 'bomb.cif.gz'
    compressed.write_bytes(gzip.compress(b'data_test\n#' + b' ' * 20000))
    with pytest.raises(ValueError, match='decompressed'):
        check_entry_size(compressed, max_file_mb=.001)


def test_reprepare_removes_rejected_entries_and_invalidates_old_splits(tmp_path):
    raw, output = tmp_path / 'raw', tmp_path / 'prepared'
    raw.mkdir()
    write_ca(raw / 'short.cif', ['A' * 19], np.arange(57).reshape(19, 3))
    args = ['--input', str(raw), '--output', str(output), '--workers', '1', '--structure-backend', 'legacy']
    prep.main([*args, '--min-sequence-length', '1'])
    assert (output / 'manifest.jsonl').read_text()
    (output / 'train.jsonl').write_text('stale\n')
    with pytest.raises(SystemExit, match='No usable'):
        prep.main(args)
    assert (output / 'manifest.jsonl').read_text() == ''
    assert (output / 'sequences.fasta').read_text() == ''
    assert not (output / 'train.jsonl').exists()
    assert 'sequence_length_out_of_range' in (output / 'rejected.jsonl').read_text()


def test_e1_filters_fasta_before_loading_model_including_empty_records(tmp_path, monkeypatch):
    fasta = tmp_path / 'queries.fasta'
    fasta.write_text('>empty\n>short\n' + 'A' * 19 + '\n>minimum\n' + 'C' * 20 +
                     '\n>maximum\n' + 'D' * 2048 + '\n>long\n' + 'E' * 2049 + '\n>unknown\n' + 'X' * 20 + '\n')
    calls = []
    def load(*args):
        def encode(query, context):
            calls.append(query)
            return np.ones((len(query), 5), dtype=np.float32)
        return encode
    monkeypatch.setattr(e1, 'load_e1', load)
    output = tmp_path / 'embeddings'
    e1.main(['--fasta', str(fasta), '--output', str(output), '--msa-mode', 'single'])
    assert sorted(map(len, calls)) == [20, 2048]
    assert len(list(output.glob('*.npy'))) == 2
    rejected = [json.loads(line) for line in (output / 'rejected_sequences_shard_0000.jsonl').read_text().splitlines()]
    assert {r['id'] for r in rejected} == {'empty', 'short', 'long', 'unknown'}
    assert np.load(output / f'{sequence_key("D" * 2048)}.npy').shape == (2048, 5)


def test_e1_all_trash_does_not_load_model(tmp_path, monkeypatch):
    fasta = tmp_path / 'bad.fasta'
    fasta.write_text('>empty\n>short\nAAA\n')
    monkeypatch.setattr(e1, 'load_e1', lambda *args: pytest.fail('E1 loaded for empty input'))
    with pytest.raises(SystemExit, match='No usable E1'):
        e1.main(['--fasta', str(fasta), '--output', str(tmp_path / 'emb'), '--msa-mode', 'single'])


def test_embedding_manifest_blocks_sequence_only_empty_target(tmp_path, monkeypatch):
    from src.data.cache import save_structure
    data = arrays_for(['A' * 100], [0])
    target = tmp_path / 'empty.npz'
    save_structure(target, data, 'npz')
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({'id': 'empty', 'path': target.name}) + '\n')
    fasta = tmp_path / 'sequences.fasta'
    fasta.write_text('>sequence_only\n' + 'A' * 100 + '\n')
    monkeypatch.setattr(e1, 'load_e1', lambda *args: pytest.fail('E1 loaded for empty structure'))
    with pytest.raises(ValueError, match='invalid/empty structure'):
        e1.main(['--fasta', str(fasta), '--manifest', str(manifest), '--output', str(tmp_path / 'emb'), '--msa-mode', 'single'])


def test_download_query_includes_deposited_and_assembly_size_caps():
    from scripts.download_pdb import selection_query
    query = selection_query(4000, 50000)
    terms = {node['parameters']['attribute']: node['parameters'] for node in query['nodes']}
    for field in ('rcsb_entry_info.deposited_polymer_monomer_count', 'rcsb_assembly_info.polymer_monomer_count'):
        assert terms[field]['operator'] == 'less_or_equal' and terms[field]['value'] == 4000
    for field in ('rcsb_entry_info.deposited_atom_count', 'rcsb_assembly_info.atom_count'):
        assert terms[field]['operator'] == 'less_or_equal' and terms[field]['value'] == 50000
