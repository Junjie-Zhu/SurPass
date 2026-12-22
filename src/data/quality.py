"""Bound structure parsing/assembly expansion and validate sequence-coordinate targets."""

from collections import Counter, defaultdict
import gzip
import math
from pathlib import Path
import re

import numpy as np

from src.data.sequence import AA_TO_INDEX, clean_sequence
from src.data.structure import _cif_tokens_lines

DEFAULT_MAX_ENTRY_RESIDUES = 10000
DEFAULT_MAX_ENTRY_ATOMS = 100000
DEFAULT_MAX_FILE_MB = 64
DEFAULT_MIN_SEQUENCE_LENGTH = 20
DEFAULT_MAX_SEQUENCE_LENGTH = 2048


class EntryTooLarge(ValueError):
    """An expected size exclusion, distinct from a structure parsing failure."""


def operation_count(expression):
    """Count assembly operators without constructing matrices or expanding chains."""
    expression = ''.join(expression.split())
    groups = re.findall(r'\(([^()]*)\)', expression)
    if groups:
        if ''.join(f'({group})' for group in groups) != expression:
            raise ValueError(f'Unsupported assembly operator expression: {expression}')
    else:
        groups = [expression]
    counts = []
    for group in groups:
        count = 0
        for item in group.split(','):
            interval = re.fullmatch(r'(\d+)-(\d+)', item)
            if interval:
                first, last = map(int, interval.groups())
                if last < first:
                    raise ValueError(f'Invalid assembly operator interval: {item}')
                count += last - first + 1
            elif re.fullmatch(r'[A-Za-z0-9_.]+', item):
                count += 1
            else:
                raise ValueError(f'Unsupported assembly operator: {item}')
        counts.append(count)
    return math.prod(counts)


def _bounded_lines(path, max_file_mb):
    limit = int(max_file_mb * 1024 ** 2)
    if Path(path).stat().st_size > limit:
        raise EntryTooLarge(f'entry_file_too_large: file exceeds {max_file_mb:g} MiB')
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    size = 0
    with opener(path, 'rt') as handle:
        # Bound each read as well as cumulative decompressed size.
        while line := handle.readline(limit - size + 1):
            size += len(line.encode())
            if size > limit:
                raise EntryTooLarge(f'entry_file_too_large: decompressed text exceeds {max_file_mb:g} MiB')
            yield line


def _cif_size_metadata(lines, max_atoms, max_residues):
    """Stream CIF syntax; retain only polymer/assembly metadata, count atom rows."""
    tokens = iter(_cif_tokens_lines(lines))
    table, atoms, residues = {}, Counter(), defaultdict(set)
    total_atoms = 0
    total_polymer_positions = 0
    categories = ('_entity_poly_seq.', '_struct_asym.', '_pdbx_struct_assembly_gen.')
    current = next(tokens, None)

    def control(token):
        value, quoted = token
        return not quoted and (value.startswith('_') or value.lower() in {'loop_', 'stop_'}
                               or value.lower().startswith(('data_', 'save_')))

    def atom_row(row):
        nonlocal total_atoms
        cid = row.get('_atom_site.label_asym_id', '?')
        atoms[cid] += 1
        total_atoms += 1
        if total_atoms > max_atoms:
            raise EntryTooLarge(f'entry_too_many_atoms: deposited coordinates exceed {max_atoms}')
        position = row.get('_atom_site.label_seq_id', '?')
        if position not in {'.', '?'}:
            residues[cid].add(position)

    while current is not None:
        value, quoted = current
        if not quoted and value.lower() == 'loop_':
            tags = []
            current = next(tokens, None)
            while current is not None and not current[1] and current[0].startswith('_'):
                tags.append(current[0].lower())
                current = next(tokens, None)
            if not tags:
                raise ValueError('mmCIF loop has no columns')
            wanted = {i: tag for i, tag in enumerate(tags) if tag.startswith(categories)}
            atom_columns = {i: tag for i, tag in enumerate(tags)
                            if tag in {'_atom_site.label_asym_id', '_atom_site.label_seq_id'}}
            is_atom = tags[0].startswith('_atom_site.')
            row, count = {}, 0
            while current is not None and not control(current):
                column = count % len(tags)
                if column in wanted:
                    table.setdefault(wanted[column], []).append(current[0])
                    if wanted[column] == '_entity_poly_seq.num':
                        total_polymer_positions += 1
                        if total_polymer_positions > max_residues:
                            raise EntryTooLarge(f'entry_too_many_residues: polymer sequence table exceeds {max_residues}')
                if column in atom_columns:
                    row[atom_columns[column]] = current[0]
                count += 1
                if is_atom and count % len(tags) == 0:
                    atom_row(row)
                    row = {}
                current = next(tokens, None)
            if count % len(tags):
                raise ValueError(f'Incomplete mmCIF loop: {tags[0]}')
        elif not quoted and value.startswith('_'):
            tag = value.lower()
            item = next(tokens, None)
            if item is None or control(item):
                raise ValueError(f'Missing mmCIF value for {tag}')
            if tag.startswith(categories):
                table[tag] = [item[0]]
            current = next(tokens, None)
        else:
            current = next(tokens, None)
    return table, atoms, residues


def check_entry_size(path, assembly='first', max_entry_residues=DEFAULT_MAX_ENTRY_RESIDUES,
                     max_entry_atoms=DEFAULT_MAX_ENTRY_ATOMS, max_file_mb=DEFAULT_MAX_FILE_MB):
    """Run before the expensive structure parser, especially before assembly expansion.

    Counts all polymer types and assembly copies, before sequence filtering. CIF
    coordinates are streamed, never loaded as an all-atom array by this check.
    """
    lines = _bounded_lines(path, max_file_mb)
    suffix = Path(str(path).lower().removesuffix('.gz')).suffix
    if suffix not in {'.cif', '.mmcif'}:
        atoms, residues, operators = 0, set(), 0
        for line in lines:
            if line.startswith(('ATOM  ', 'HETATM')):
                atoms += 1
                residues.add((line[21:22], line[22:27]))
                if atoms > max_entry_atoms or len(residues) > max_entry_residues:
                    raise EntryTooLarge('entry_too_large: deposited PDB atom/residue cap exceeded')
            if line.startswith('REMARK 350') and 'BIOMT1' in line:
                operators += 1
        # Conservative PDB guard; the normal trial downloads mmCIF with exact operators.
        copies = max(1, operators) if assembly != 'asym' else 1
        if atoms * copies > max_entry_atoms or len(residues) * copies > max_entry_residues:
            raise EntryTooLarge('assembly_too_large: conservative PDB expansion estimate exceeds cap')
        return {'atoms': max(atoms, atoms * copies), 'residues': max(len(residues), len(residues) * copies)}
    table, atoms, modeled = _cif_size_metadata(lines, max_entry_atoms, max_entry_residues)
    entity_positions = defaultdict(set)
    for entity, position in zip(table.get('_entity_poly_seq.entity_id', []), table.get('_entity_poly_seq.num', [])):
        entity_positions[entity].add(position)
    lengths = {cid: max(len(entity_positions[entity]), len(modeled[cid]))
               for cid, entity in zip(table.get('_struct_asym.id', []), table.get('_struct_asym.entity_id', []))}
    for cid, positions in modeled.items():
        lengths.setdefault(cid, len(positions))
    if sum(lengths.values()) > max_entry_residues:
        raise EntryTooLarge(f'entry_too_many_residues: deposited polymers exceed {max_entry_residues}')
    generated = defaultdict(lambda: [0, 0])
    for aid, expression, chain_list in zip(table.get('_pdbx_struct_assembly_gen.assembly_id', []),
                                         table.get('_pdbx_struct_assembly_gen.oper_expression', []),
                                         table.get('_pdbx_struct_assembly_gen.asym_id_list', [])):
        copies = operation_count(expression)
        chains = [cid.strip() for cid in chain_list.split(',')]
        generated[aid][0] += copies * sum(lengths.get(cid, 0) for cid in chains)
        generated[aid][1] += copies * sum(atoms[cid] for cid in chains)
    selected = (list(generated)[:1] if assembly == 'first' else list(generated) if assembly == 'all'
                else [] if assembly == 'asym' else [assembly])
    for aid in selected:
        nres, natoms = generated.get(aid, (0, 0))
        if nres > max_entry_residues or natoms > max_entry_atoms:
            raise EntryTooLarge(f'assembly_too_large: {aid} has estimated {nres} residues/{natoms} atoms; '
                             f'caps {max_entry_residues}/{max_entry_atoms}')
    # AtomWorks can retain the asymmetric unit and every requested assembly at
    # once. Bound their combined expansion too, not just each individual copy.
    nres = max(sum(lengths.values()), sum(generated[aid][0] for aid in selected))
    natoms = max(sum(atoms.values()), sum(generated[aid][1] for aid in selected))
    if nres > max_entry_residues or natoms > max_entry_atoms:
        raise EntryTooLarge(f'assemblies_too_large: selected assemblies total {nres} residues/{natoms} atoms')
    return {'atoms': natoms, 'residues': nres}


def filter_structure(arrays, min_sequence_length=DEFAULT_MIN_SEQUENCE_LENGTH,
                     max_sequence_length=DEFAULT_MAX_SEQUENCE_LENGTH,
                     max_entry_residues=DEFAULT_MAX_ENTRY_RESIDUES):
    """Drop unusable chains and reindex surviving chains without filling missing coordinates."""
    coords = np.asarray(arrays['coords'])
    n = len(coords)
    if coords.shape != (n, 3) or any(np.asarray(arrays[key]).shape != (n,) for key in
                                    ('aatype', 'chain_index', 'residue_index', 'sequence_index')):
        raise ValueError('invalid_coordinate_arrays: inconsistent residue array shapes')
    sequences, chain_ids = arrays['sequences'].tolist(), arrays['chain_ids'].tolist()
    if len(sequences) != len(chain_ids):
        raise ValueError('invalid_chain_metadata: sequence/chain count mismatch')
    if sum(map(len, sequences)) > max_entry_residues or n > max_entry_residues:
        raise EntryTooLarge(f'assembly_too_many_residues: exceeds {max_entry_residues} before chain filtering')
    chains, positions = np.asarray(arrays['chain_index']), np.asarray(arrays['sequence_index'])
    if n and ((chains < 0).any() or (chains >= len(sequences)).any()):
        raise ValueError('invalid_chain_mapping: residue points outside the chain list')
    retained, kept_sequences, kept_ids, rejections = [], [], [], []
    for c, (raw, cid) in enumerate(zip(sequences, chain_ids)):
        indices = np.flatnonzero(chains == c)
        reason = None
        try:
            sequence = clean_sequence(raw)
            if not min_sequence_length <= len(sequence) <= max_sequence_length:
                reason = 'sequence_length_out_of_range'
            elif set(sequence) == {'X'}:
                reason = 'unknown_only_sequence'
            elif not len(indices):
                reason = 'no_observed_ca'
            elif ((positions[indices] < 0).any() or (positions[indices] >= len(sequence)).any()
                  or len(np.unique(positions[indices])) != len(indices)):
                reason = 'invalid_sequence_coordinate_mapping'
            else:
                expected = np.asarray([AA_TO_INDEX[sequence[int(p)]] for p in positions[indices]])
                if not np.array_equal(expected, np.asarray(arrays['aatype'])[indices]):
                    reason = 'sequence_coordinate_mismatch'
                else:
                    indices = indices[np.isfinite(coords[indices]).all(-1)]
                    if len(indices) < max(2, min_sequence_length):
                        reason = 'too_few_observed_ca'
                    elif np.max(np.ptp(coords[indices], axis=0)) < 1e-6:
                        reason = 'degenerate_coordinates'
        except ValueError:
            reason = 'invalid_or_empty_sequence'
        if reason:
            rejections.append({'chain_id': str(cid), 'sequence_length': len(raw),
                               'observed_ca': len(indices), 'reason': reason})
            continue
        retained.append(indices)
        kept_sequences.append(sequence)
        kept_ids.append(cid)
    if not retained:
        return None, rejections
    selected = np.concatenate(retained)
    result = {**arrays, **{key: np.asarray(arrays[key])[selected] for key in
                           ('coords', 'aatype', 'residue_index', 'sequence_index')}}
    result.update(chain_index=np.repeat(np.arange(len(retained), dtype=np.int32), [len(i) for i in retained]),
                  sequences=np.asarray(kept_sequences), chain_ids=np.asarray(kept_ids))
    return result, rejections
