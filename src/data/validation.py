"""Check sequence, cluster and PDB-entry leakage across supervision sources."""

from src.data.sequence import clean_sequence, sequence_key
from src.data.cache import load_structure
from src.data.clustering import pdb_id


def sequence_keys(dataset):
    keys = set()
    for part in getattr(dataset, 'parts', [dataset]):
        for record in part.records:
            if record.get('sequence_keys'):
                keys.update(record['sequence_keys'])
                continue
            if record.get('path'):
                sequences = record.get('sequences') or load_structure(record, part.manifest.parent)['sequences'].tolist()
            else:
                sequences = [clean_sequence(s) for s in record['sequences']]
            keys.update(sequence_key(s) for s in sequences)
    return keys


def check_disjoint(train, validation):
    overlap = sequence_keys(train) & sequence_keys(validation)
    if overlap:
        raise ValueError(f'{len(overlap)} exact chain sequences overlap training and validation. '
                         'Split all structure, DDI and sequence manifests together with scripts.split_dataset.')
    def metadata(dataset):
        clusters, entries, missing = set(), set(), 0
        for part in getattr(dataset, 'parts', [dataset]):
            for record in part.records:
                clusters.update(record.get('chain_clusters', []))
                missing += not bool(record.get('chain_clusters'))
                if identifier := pdb_id(record):
                    entries.add(identifier)
        return clusters, entries, missing
    train_clusters, train_entries, train_missing = metadata(train)
    val_clusters, val_entries, val_missing = metadata(validation)
    if (train_clusters or val_clusters) and (train_missing or val_missing):
        raise ValueError('Some records are missing chain_clusters; split all training/validation sources '
                         'together with scripts.split_dataset before checking cluster overlap')
    if overlap := train_clusters & val_clusters:
        raise ValueError(f'{len(overlap)} chain sequence clusters overlap training and validation; '
                         'split all sources together with the same cluster table')
    if overlap := train_entries & val_entries:
        raise ValueError(f'{len(overlap)} PDB entries overlap training and validation')
