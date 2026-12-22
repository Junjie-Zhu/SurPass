"""AtomWorks parsing/assembly/sequence pipeline, reduced to observed protein Cα.

The legacy text reader is deliberately not a fallback. Missing atoms are never
imputed as training targets. Full polymer sequences come from AtomWorks chain_info.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.data.sequence import AA_TO_INDEX, THREE_TO_ONE, clean_sequence


class NoProteinStructure(ValueError):
    pass


def pack_atom_array(atoms, chain_info):
    """Convert one prepared AtomArray; keep assembly copies as distinct chains."""
    from atomworks.enums import ChainType

    categories = atoms.get_annotation_categories()
    transformations = atoms.transformation_id if 'transformation_id' in categories else np.full(len(atoms), '1')
    instances = OrderedDict()
    for i, key in enumerate(zip(atoms.chain_id, transformations)):
        instances.setdefault(tuple(map(str, key)), []).append(i)
    coords, aatype, chain, residue, seq_index, sequences, chain_ids = [], [], [], [], [], [], []
    for (cid, transform), indices in instances.items():
        info = chain_info.get(cid)
        if info is None:
            raise ValueError(f'AtomWorks chain_info missing chain {cid}')
        if not ChainType.as_enum(info['chain_type']).is_protein():
            continue
        sequence = clean_sequence(info['processed_entity_canonical_sequence'])
        res_ids = list(map(int, info['res_id']))
        if len(res_ids) != len(sequence):
            raise ValueError(f'{cid}: chain_info sequence/residue count mismatch')
        if len(set(res_ids)) != len(res_ids):
            raise ValueError(f'{cid}: ambiguous residue IDs (PDB insertion codes); use a label-numbered mmCIF')
        lookup = {r: i for i, r in enumerate(res_ids)}
        chosen = {}
        for i in indices:
            if atoms.atom_name[i] != 'CA' or not np.isfinite(atoms.coord[i]).all():
                continue
            if 'occupancy' in categories and atoms.occupancy[i] <= 0:
                continue
            pos = lookup.get(int(atoms.res_id[i]))
            if pos is None:
                raise ValueError(f'{cid}: observed Cα has no polymer sequence mapping')
            if pos in chosen:
                raise ValueError(f'{cid}: duplicate Cα after AtomWorks altloc resolution')
            aa = THREE_TO_ONE.get(str(atoms.res_name[i]), 'X')
            if aa != 'X' and sequence[pos] not in {aa, 'X'}:
                raise ValueError(f'{cid}: sequence/structure mismatch at position {pos}')
            chosen[pos] = i
        if not chosen:
            continue
        c = len(sequences)
        sequences.append(sequence)
        chain_ids.append(f'{cid}_{transform}')
        for pos, i in sorted(chosen.items()):
            coords.append(atoms.coord[i])
            aatype.append(AA_TO_INDEX[sequence[pos]])
            chain.append(c)
            # AtomWorks res_ids preserve numbering gaps; embedding positions use the full sequence.
            residue.append(res_ids[pos] - res_ids[0])
            seq_index.append(pos)
    if len(coords) < 2:
        raise NoProteinStructure('Assembly contains fewer than two observed protein Cα atoms')
    return {'coords': np.asarray(coords, dtype=np.float32), 'aatype': np.asarray(aatype, dtype=np.uint8),
            'chain_index': np.asarray(chain, dtype=np.int32), 'residue_index': np.asarray(residue, dtype=np.int32),
            'sequence_index': np.asarray(seq_index, dtype=np.int32), 'sequences': np.asarray(sequences),
            'chain_ids': np.asarray(chain_ids)}


def read_atomworks(path, all_models=False, assembly='first'):
    try:
        from atomworks.io.parser import ParseConfig, parse
    except ImportError as error:
        raise ImportError("AtomWorks preprocessing requires Python >=3.12 and pip install -e '.[structure]'. "
                          'Use --structure-backend legacy only for old caches/smoke tests.') from error
    build = None if assembly == 'asym' else assembly if assembly in {'first', 'all'} else [assembly]
    filename = str(path).lower().removesuffix('.gz')
    file_type = 'pdb' if Path(filename).suffix in {'.pdb', '.ent'} else 'cif'
    config = ParseConfig.from_preset('rcsb', model=None if all_models else 1, build_assembly=build, file_type=file_type,
                                    add_missing_atoms=False, hydrogen_policy='remove', convert_mse_to_met=True)
    parsed = parse(path, config=config)
    results = parsed if isinstance(parsed, list) else [parsed]
    output, model_number = [], 0
    for result in results:
        assemblies = result['assemblies']
        if assembly == 'asym' or not assemblies:
            if assembly not in {'asym', 'first', 'all'}:
                raise ValueError(f'Requested assembly {assembly} is absent')
            selected = {'asym': result['asym_unit']}
        elif assembly == 'first':
            first = next(iter(assemblies))
            selected = {first: assemblies[first]}
        elif assembly == 'all':
            selected = assemblies
        else:
            if assembly not in assemblies:
                raise ValueError(f'Requested assembly {assembly} is absent')
            selected = {assembly: assemblies[assembly]}
        for aid, stack in selected.items():
            # Iterating an AtomArrayStack creates per-model arrays; do not retain
            # copies of every all-atom frame just to extract one Cα model.
            frames = iter(stack) if stack.coord.ndim == 3 else (stack,)
            for i, atoms in enumerate(frames):
                if i and not all_models:
                    break
                model_number += 1
                try:
                    arrays = pack_atom_array(atoms, result['chain_info'])
                except NoProteinStructure:
                    continue
                arrays['assembly_id'] = np.asarray(str(aid))
                output.append((f'a{aid}_m{model_number}', arrays))
    if not output:
        raise ValueError(f'No protein models in {path}')
    return output
