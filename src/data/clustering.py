"""Single-chain cluster metadata and its mapping back to full structure records."""

from pathlib import Path
import re

import numpy as np

from src.data.sequence import clean_sequence, sequence_key


def record_sequences(record, root):
    sequences = record.get('sequences')
    if not sequences and record.get('path'):
        path = Path(root) / record['path']
        if path.suffix == '.npy':
            raise ValueError(f'{path}: NPY structure records must include sequences')
        # NPZ members are lazy: splitting needs no coordinate decompression.
        with np.load(path, allow_pickle=False) as archive:
            sequences = archive['sequences'].tolist()
    return [clean_sequence(s) for s in (sequences or [])]


def pdb_id(record):
    """Use explicit IDs or standard PDB mirror filenames; never guess custom IDs."""
    if record.get('pdb_id'):
        value = str(record['pdb_id']).lower()
    else:
        value = Path(record.get('source') or '').name.lower()
        value = re.sub(r'\.(?:cif|mmcif|pdb|ent)(?:\.gz)?$', '', value)
        value = re.sub(r'-assembly[0-9]+$', '', value)
        if re.fullmatch(r'pdb[0-9][a-z0-9]{3}', value):
            value = value[3:]
    if re.fullmatch(r'[0-9][a-z0-9]{3}', value):
        return value
    if re.fullmatch(r'pdb_[a-z0-9]{8}', value):
        # Expanded forms of legacy IDs share the same entry identity.
        return value[8:] if re.fullmatch(r'pdb_0000[0-9][a-z0-9]{3}', value) else value
    if record.get('pdb_id'):
        raise ValueError(f"Invalid PDB entry ID: {record['pdb_id']!r}")
    return None


def read_clusters(path):
    """MMseqs representative<TAB>member table using sequence-hash identifiers."""
    clusters = {}
    with Path(path).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            representative, member = line.split()
            if member in clusters and clusters[member] != representative:
                raise ValueError(f'Conflicting clusters for {member}')
            clusters[member] = representative
    for representative in set(clusters.values()):
        if representative in clusters and clusters[representative] != representative:
            raise ValueError(f'Cluster representative is also a member of another cluster: {representative}')
        clusters[representative] = representative
    return clusters


def annotate_record(record, root, clusters=None):
    keys = [sequence_key(s) for s in record_sequences(record, root)]
    if not keys:
        raise ValueError(f"No chain sequences in {record['id']}")
    if clusters is not None and (missing := set(keys) - clusters.keys()):
        raise ValueError(f"Cluster table is missing {len(missing)} sequences in {record['id']}")
    row = {**record, 'sequence_keys': keys,
           'chain_clusters': [clusters[key] if clusters is not None else key for key in keys]}
    identifier = pdb_id(record)
    if identifier:
        row['pdb_id'] = identifier
    return row
