"""Fixed-seed GT/generated validation pairs, exported without disturbing training RNG."""

import json
from pathlib import Path

import torch

from src.data.collate import collate_samples
from src.data.sequence import AMINO_ACIDS, ONE_TO_THREE
from src.losses.geometry import rigid_align
from src.losses.structure import StructureLoss
from src.utils.training import rng_state, restore_rng, to_device


def write_selected_ca(path, features, coords):
    """mmCIF of selected residues, retaining original chain IDs and sequence gaps.

    No chain count limit. Only observed/selected atoms are written; absent polymer
    sequence positions are marked UNK, with their original label_seq_id preserved.
    """
    path = Path(path)
    coords = coords.detach().float().cpu()
    chain = features['chain_index'].cpu()
    position = features['sequence_index'].cpu() + 1
    amino = features['aatype'].cpu()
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
        x, y, z = xyz
        author = int(features['residue_index'][i - 1]) + 1
        lines.append(f'ATOM {i} C CA . {ONE_TO_THREE[AMINO_ACIDS[a]]} C{c + 1} {c + 1} {p} '
                     f'{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 {author} C{c + 1} ? 1\n')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(lines) + '#\n')


@torch.no_grad()
def save_validation_samples(model, method, dataset, output, epoch, device, count=5, steps=None, seed=42):
    if dataset is None or count <= 0:
        return []
    state, was_training = rng_state(), model.training
    rows = []
    try:
        model.eval()
        # Even any RNG consumed by first-time backend compilation is restored below.
        torch.manual_seed(seed + 200000)
        folder = Path(output) / 'validation_samples' / f'epoch_{epoch:04d}'
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(min(count, len(dataset))):
            sample = dataset[i]
            batch = to_device(collate_samples([sample]), device)
            if 'structure_weight' in batch and not (batch['structure_weight'] > 0).all():
                continue
            generator = torch.Generator(device=device).manual_seed(seed + 200000 + i)
            sample_steps = steps if steps is not None else (1 if method.__class__.__name__ == 'BeckmannMap' else 100)
            predicted = method.sample(model, batch, steps=sample_steps, generator=generator).float()
            if not torch.isfinite(predicted).all():
                raise FloatingPointError(f'Nonfinite validation sample: {sample["id"]}')
            truth, mask = batch['coords'], batch['mask']
            aligned = rigid_align(predicted, truth, mask)
            prefix = f'{i + 1:02d}'
            write_selected_ca(folder / f'{prefix}_gt.cif', sample, truth[0] * 10)
            write_selected_ca(folder / f'{prefix}_pred.cif', sample, aligned[0] * 10)
            rmsd = (((aligned - truth).square().sum(-1) * mask).sum() / mask.sum()).sqrt()
            rows.append({'id': sample['id'], 'validation_index': i, 'seed': seed + 200000 + i,
                         'gt': f'{prefix}_gt.cif', 'prediction': f'{prefix}_pred.cif',
                         'aligned_ca_rmsd_angstrom': float(rmsd * 10),
                         'smooth_lddt_loss': float(StructureLoss().smooth_lddt(predicted, truth, mask).mean()),
                         'chain_index': sample['chain_index'].tolist(),
                         'residue_index': sample['residue_index'].tolist(),
                         'sequence_index': sample['sequence_index'].tolist(),
                         'prediction_rigidly_aligned_to_gt_for_display': True,
                         'input': 'centered_gaussian_noise'})
        (folder / 'samples.json').write_text(json.dumps(rows, indent=2) + '\n')
    finally:
        model.train(was_training)
        restore_rng(state)
    return rows
