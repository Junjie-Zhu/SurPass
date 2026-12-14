"""Local, unpaired A3M context for E1; no network search or inferred paired MSA."""

import gzip
import hashlib
from pathlib import Path

from src.data.sequence import clean_sequence


def read_a3m(path, query):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows, current = [], []
    with opener(path, 'rt') as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('>'):
                if current:
                    rows.append(''.join(current))
                current = []
            else:
                current.append(line)
    if current:
        rows.append(''.join(current))
    # A3M lowercase residues are insertions relative to query alignment columns.
    aligned = [''.join(c for c in row if not c.islower() and c != '.') for row in rows]
    if not aligned or clean_sequence(aligned[0].replace('-', '')) != query or len(aligned[0]) != len(query):
        raise ValueError(f'{path}: first A3M row must be the full, ungapped query sequence')
    if any(len(row) != len(query) for row in aligned):
        raise ValueError(f'{path}: A3M rows do not align to the query')
    homologs, seen = [], {query}
    for row in aligned[1:]:
        ungapped = row.replace('-', '')
        if ungapped and ungapped not in seen:
            clean_sequence(ungapped)  # Reject corrupt/concatenated nonprotein inputs.
            homologs.append(row)
            seen.add(ungapped)
    return homologs


def msa_path(directory, key, mode):
    if mode == 'single':
        return None
    if directory:
        for suffix in ('.a3m', '.a3m.gz'):
            path = Path(directory) / (key + suffix)
            if path.exists():
                return path
    if mode == 'provided':
        raise FileNotFoundError(f'Missing MSA for {key}; supply --msa-dir with <SHA256(sequence)>.a3m[.gz]')
    return None


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
