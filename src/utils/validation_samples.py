"""Fixed-seed GT/generated validation pairs, exported without disturbing training RNG."""

import json
from pathlib import Path
import warnings

import torch

from src.data.collate import collate_samples
from src.data.sequence import AMINO_ACIDS, ONE_TO_THREE
from src.losses.geometry import rigid_align
from src.losses.structure import StructureLoss
from src.utils.training import rng_state, restore_rng, to_device


def write_selected_ca(path, features, coords, observed_mask=None):
    """mmCIF of selected residues, retaining original chain IDs and sequence gaps.

    No chain count limit. Only observed/selected atoms are written; absent polymer
    sequence positions are marked UNK, with their original label_seq_id preserved.
    """
    path = Path(path)
    coords = coords.detach().float().cpu()
    chain = features['chain_index'].cpu()
    position = features['sequence_index'].cpu() + 1
    amino = features['aatype'].cpu()
    observed_mask = torch.ones(len(coords), dtype=torch.bool) if observed_mask is None else observed_mask.cpu().bool()
    lines = ['data_surpass_validation\n#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n']
    chains = chain.unique(sorted=True).tolist()
    lines += [f"{c + 1} 'polypeptide(L)'\n" for c in chains]
    lines += ['#\nloop_\n_struct_asym.id\n_struct_asym.entity_id\n']
    lines += [f'C{c + 1} {c + 1}\n' for c in chains]
    lines += ['#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n']
    for c in chains:
        names = {int(p): ONE_TO_THREE[AMINO_ACIDS[int(a)]] for p, a in zip(position[chain == c], amino[chain == c])}
        lines += [f"{c + 1} {p} {names.get(p, 'UNK')}\n" for p in range(1, max(names) + 1)]
    columns = ['group_PDB', 'id', 'type_symbol', 'label_atom_id', 'label_alt_id', 'label_comp_id',
               'label_asym_id', 'label_entity_id', 'label_seq_id', 'Cartn_x', 'Cartn_y', 'Cartn_z',
               'occupancy', 'B_iso_or_equiv', 'auth_seq_id', 'auth_asym_id', 'pdbx_PDB_ins_code', 'pdbx_PDB_model_num']
    lines.append('#\nloop_\n' + ''.join(f'_atom_site.{c}\n' for c in columns))
    for i, (c, p, a, xyz) in enumerate(zip(chain.tolist(), position.tolist(), amino.tolist(), coords.tolist()), 1):
        if not observed_mask[i - 1]:
            continue
        x, y, z = xyz
        author = int(features['residue_index'][i - 1]) + 1
        lines.append(f'ATOM {i} C CA . {ONE_TO_THREE[AMINO_ACIDS[a]]} C{c + 1} {c + 1} {p} '
                     f'{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 {author} C{c + 1} ? 1\n')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(lines) + '#\n')


@torch.no_grad()
def save_validation_samples(model, method, dataset, output, epoch, device, count=5, steps=None, seed=42,
                            max_residues=512):
    if dataset is None or count <= 0:
        return []
    state, was_training = rng_state(), model.training
    if max_residues < 1:
        raise ValueError('Validation generation residue budget must be positive')
    rows, skipped = [], []
    try:
        model.eval()
        # Even any RNG consumed by first-time backend compilation is restored below.
        torch.manual_seed(seed + 200000)
        folder = Path(output) / 'validation_samples' / f'epoch_{epoch:04d}'
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(dataset)):
            if len(rows) >= count:
                break
            sample = dataset.generation_sample(i, max_residues) if hasattr(dataset, 'generation_sample') else dataset[i]
            if sample is None:
                skipped.append({'validation_index': i, 'reason': 'no_complete_chain_target_within_budget'})
                continue
            if 'structure_weight' in sample and not bool(sample['structure_weight'] > 0):
                skipped.append({'validation_index': i, 'reason': 'no_structure_target'})
                continue
            # Only sequence features enter generation. Ground-truth coordinates
            # and observation masks are used afterward for reference metrics.
            features = {k: v for k, v in sample.items() if k not in {'coords', 'observed_mask', 'generation_metadata'}}
            batch = to_device(collate_samples([features]), device)
            generator = torch.Generator(device=device).manual_seed(seed + 200000 + i)
            sample_steps = steps if steps is not None else (1 if method.__class__.__name__ == 'BeckmannMap' else 100)
            predicted = method.sample(model, batch, steps=sample_steps, generator=generator).float()
            if not torch.isfinite(predicted).all():
                raise FloatingPointError(f'Nonfinite validation sample: {sample["id"]}')
            truth = sample['coords'][None].to(device)
            mask = sample.get('observed_mask', sample['mask'])[None].to(device)
            aligned = rigid_align(predicted, truth, mask, output_mask=batch['mask'])
            prefix = f'{len(rows) + 1:02d}'
            write_selected_ca(folder / f'{prefix}_gt.cif', sample, truth[0], mask[0])
            write_selected_ca(folder / f'{prefix}_pred.cif', sample, aligned[0])
            rmsd = (((aligned - truth).square().sum(-1) * mask).sum() / mask.sum()).sqrt()
            rows.append({'id': sample['id'], 'validation_index': i, 'seed': seed + 200000 + i,
                         'gt': f'{prefix}_gt.cif', 'prediction': f'{prefix}_pred.cif',
                         'aligned_ca_rmsd_angstrom': float(rmsd),
                         'smooth_lddt_loss': float(StructureLoss().smooth_lddt(predicted, truth, mask).mean()),
                         'chain_index': sample['chain_index'].tolist(),
                         'residue_index': sample['residue_index'].tolist(),
                         'sequence_index': sample['sequence_index'].tolist(),
                         'observed_mask': mask[0].cpu().tolist(),
                         'generation_selection': sample.get('generation_metadata', {'selection': 'provided_sample'}),
                         'prediction_rigidly_aligned_to_gt_for_display': True,
                         'input': 'centered_gaussian_noise'})
        (folder / 'samples.json').write_text(json.dumps(rows, indent=2) + '\n')
        (folder / 'selection.json').write_text(json.dumps({'requested': count, 'saved': len(rows),
            'max_sequence_residues': max_residues, 'skipped': skipped}, indent=2) + '\n')
        if len(rows) < min(count, len(dataset)):
            warnings.warn(f'Only {len(rows)} validation structures fit the complete-chain budget '
                          f'of {max_residues} residues; see {folder / "selection.json"}', RuntimeWarning)
    finally:
        model.train(was_training)
        restore_rng(state)
    return rows
