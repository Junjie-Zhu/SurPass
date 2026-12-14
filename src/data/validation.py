"""Check exact-sequence leakage across every configured supervision source."""

import numpy as np

from src.data.sequence import clean_sequence, sequence_key


def sequence_keys(dataset):
    keys = set()
    for part in dataset.parts:
        for record in part.records:
            if record.get('sequence_keys'):
                keys.update(record['sequence_keys'])
                continue
            if record.get('path'):
                with np.load(part.manifest.parent / record['path'], allow_pickle=False) as archive:
                    sequences = archive['sequences'].tolist()
            else:
                sequences = [clean_sequence(s) for s in record['sequences']]
            keys.update(sequence_key(s) for s in sequences)
    return keys


def check_disjoint(train, validation):
    overlap = sequence_keys(train) & sequence_keys(validation)
    if overlap:
        raise ValueError(f'{len(overlap)} exact chain sequences overlap training and validation. '
                         'Split all structure, DDI and sequence manifests together with scripts.split_dataset.')
