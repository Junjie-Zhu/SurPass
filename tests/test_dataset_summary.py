import json

import torch

from src.data.dataset import StructureDataset
from src.data.mixed import MixedDataset
from src.data.sequence import sequence_key
from src.utils.dataset_summary import summarize_dataset


def manifest(tmp_path, rows):
    path = tmp_path / 'manifest.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def test_summary_counts_conformers_chain_instances_and_crop_without_sampling(tmp_path, monkeypatch):
    seqs = ['A' * 20, 'C' * 30]
    rows = [dict(id='a1', path='absent_a1.npy', source='a.cif', num_residues=45, num_chains=2, sequences=seqs),
            dict(id='a2', path='absent_a2.npy', source='a.cif', num_residues=40, num_chains=2, sequences=seqs),
            dict(id='b', path='absent_b.npy', source='b.cif', num_residues=30, num_chains=1, sequences=['D' * 35])]
    dataset = StructureDataset(manifest(tmp_path, rows))
    monkeypatch.setattr(StructureDataset, '__getitem__', lambda *args: (_ for _ in ()).throw(AssertionError('sampled data')))
    state = torch.get_rng_state().clone()
    summary = summarize_dataset(dataset, 32)
    assert torch.equal(state, torch.get_rng_state())
    assert summary['records'] == summary['coordinate_target_records'] == 3
    assert summary['unique_structure_sources'] == 2
    assert summary['monomers'] == 1 and summary['dimers'] == 2
    assert summary['chain_instances'] == 5 and summary['unique_chain_sequences'] == 3
    assert summary['coordinate_targets_above_crop_budget'] == 2
    assert summary['observed_ca_per_structure']['median'] == 40
    assert summary['chain_sequence_lengths']['min'] == 20 and summary['chain_sequence_lengths']['max'] == 35


def test_summary_uses_fasta_for_npz_lengths_without_opening_structure_cache(tmp_path):
    sequence = 'A' * 20
    path = manifest(tmp_path, [dict(id='old', path='absent.npz', sequence_keys=[sequence_key(sequence)],
                                     num_chains=1, num_residues=20)])
    (tmp_path / 'sequences.fasta').write_text(f'>{sequence_key(sequence)}\n{sequence}\n')
    summary = summarize_dataset(StructureDataset(path), 256)
    assert summary['chain_sequence_lengths']['median'] == 20
    assert summary['cache_formats'] == {'npz': 1}
    (tmp_path / 'sequences.fasta').unlink()
    summary = summarize_dataset(StructureDataset(path), 256)
    assert summary['chain_sequence_lengths'] is None
    assert summary['records_with_sequence_lengths'] == 0


def test_summary_distinguishes_sequence_only_and_negative_structure_records(tmp_path):
    rows = [dict(id='structure', path='absent.npz', num_chains=1, num_residues=30, sequences=['A' * 30]),
            dict(id='negative', path='negative.npz', sequences=['C' * 20, 'D' * 20],
                 interactions=[dict(chains=[0, 1], label=0)]),
            dict(id='sequence', sequences=['E' * 20])]
    summary = summarize_dataset(MixedDataset(manifest(tmp_path, rows)), 16)
    assert summary['structure_records'] == 2
    assert summary['coordinate_target_records'] == 1
    assert summary['sequence_only_records'] == 1
    assert summary['coordinate_targets_above_crop_budget'] == 1
    assert summary['structures_without_observed_count_metadata'] == 1
