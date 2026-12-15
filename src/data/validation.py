"""Check exact-sequence leakage across every configured supervision source."""

import numpy as np

from src.data.sequence import clean_sequence, sequence_key
from src.data.cache import load_structure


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
