"""Legacy NPZ caches and zero-decompression, memory-mappable structured NPY caches."""

from pathlib import Path

import numpy as np

FIELDS = ('coords', 'aatype', 'chain_index', 'residue_index', 'sequence_index')
DTYPE = np.dtype([('coords', '<f4', (3,)), ('aatype', 'u1'), ('chain_index', '<i4'),
                  ('residue_index', '<i4'), ('sequence_index', '<i4')])


def load_structure(record, root):
    path = Path(root) / record['path']
    if path.suffix == '.npy':
        rows = np.load(path, mmap_mode='r', allow_pickle=False)
        if rows.dtype != DTYPE:
            raise ValueError(f'{path}: unexpected structure cache schema')
        return {**{field: rows[field] for field in FIELDS},
                'sequences': np.asarray(record['sequences']), 'chain_ids': np.asarray(record['chain_ids'])}
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save_structure(path, arrays, cache_format):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        if cache_format == 'npy':
            rows = np.empty(len(arrays['coords']), dtype=DTYPE)
            for field in FIELDS:
                rows[field] = arrays[field]
            np.save(handle, rows, allow_pickle=False)
        else:
            np.savez_compressed(handle, **arrays)
    temporary.replace(path)
    return {'sequences': arrays['sequences'].tolist(), 'chain_ids': arrays['chain_ids'].tolist()} if cache_format == 'npy' else {}
