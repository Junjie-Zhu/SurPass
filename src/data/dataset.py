"""One dataset contract for monomers and arbitrary protein multimers."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.cropping import CROP_POLICY, complete_chain_indices, crop_indices
from src.data.cache import load_structure
from src.losses.geometry import centered_random_rotation
from src.data.sequence import chain_breaks, load_embeddings, sequence_features


class StructureDataset(Dataset):
    def __init__(self, manifest, embedding_dir=None, plm_dim=0, crop_size=256,
                 spatial_probability=0.5, center_jitter=0.5, augment=True, seed=42,
                 sequential_min_residues=32, interface_cutoff_angstrom=8.0, crop_policy=CROP_POLICY):
        self.manifest = Path(manifest)
        self.records = [json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()]
        if not self.records:
            raise ValueError(f"Empty dataset: {manifest}")
        if not 0 <= spatial_probability <= 1 or center_jitter < 0:
            raise ValueError("Invalid spatial crop settings")
        if crop_policy != CROP_POLICY:
            raise ValueError(f'Unsupported crop policy; use {CROP_POLICY} for a fresh trial')
        if sequential_min_residues < 1 or not np.isfinite(interface_cutoff_angstrom) or interface_cutoff_angstrom <= 0:
            raise ValueError('Sequential minimum and interface cutoff must be positive')
        if plm_dim > 0 and not embedding_dir:
            raise ValueError("embedding_dir is required when model.plm_dim > 0")
        self.embedding_dir, self.plm_dim = embedding_dir, plm_dim
        self.crop_size, self.spatial_probability = crop_size, spatial_probability
        self.center_jitter, self.augment = center_jitter, augment
        self.seed, self.epoch = seed, 0
        self.sequential_min_residues = sequential_min_residues
        self.interface_cutoff_angstrom = interface_cutoff_angstrom

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        record = self.records[index]
        arrays = load_structure(record, self.manifest.parent)
        generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
        coords = torch.from_numpy(arrays["coords"].copy()).float()
        chain_index = torch.from_numpy(arrays["chain_index"].copy()).long()
        selected = crop_indices(coords, chain_index, self.crop_size, self.spatial_probability,
                                self.center_jitter, generator, self.sequential_min_residues,
                                self.interface_cutoff_angstrom)
        sample = {key: torch.from_numpy(arrays[key][selected.numpy()].copy()).long()
                  for key in ("aatype", "chain_index", "residue_index", "sequence_index")}
        coords = coords[selected]
        coords = coords - coords.mean(0, keepdim=True)
        if self.augment:
            coords = centered_random_rotation(coords, generator)
        sample["coords"] = coords  # Å throughout; only learned Cartesian channels are scaled by Å/16.
        sample["mask"] = torch.ones(len(selected), dtype=torch.bool)
        sample["chain_break"] = chain_breaks(sample["chain_index"], sample["residue_index"])
        sample["id"] = record["id"]
        if self.plm_dim:
            sample["plm_embedding"] = load_embeddings(
                arrays["sequences"], sample["chain_index"].numpy(), sample["sequence_index"].numpy(),
                self.embedding_dir, self.plm_dim)
        return sample

    def generation_sample(self, index, max_residues=512):
        """Full-chain generation features, independent of stochastic training crops.

        Budget full polymer sequences, including unresolved positions. GT has a
        separate observation mask; unavailable coordinates are never imputed as
        experimental targets. Whole-chain source mappings remain in metadata.
        """
        record = self.records[index]
        lengths = record.get('chain_sequence_lengths')
        if record.get('sequences') is not None:
            lengths = list(map(len, record['sequences']))
        if lengths and min(lengths) > max_residues:
            return None
        arrays = load_structure(record, self.manifest.parent)
        sequences = arrays['sequences'].tolist()
        coords = torch.from_numpy(arrays['coords'].copy()).float()
        original_chain = torch.from_numpy(arrays['chain_index'].copy()).long()
        selected = complete_chain_indices(coords, original_chain, list(map(len, sequences)), max_residues)
        if not len(selected):
            return None
        source_chains = original_chain[selected].unique(sorted=True).tolist()
        sample = inference_features(record['id'], [sequences[c] for c in source_chains],
                                    self.embedding_dir, self.plm_dim)
        n = len(sample['mask'])
        sample['coords'] = torch.zeros(n, 3)
        sample['observed_mask'] = torch.zeros(n, dtype=torch.bool)
        offset = 0
        for local_chain, source_chain in enumerate(source_chains):
            rows = torch.where(original_chain == source_chain)[0]
            positions = torch.from_numpy(arrays['sequence_index'][rows.numpy()].copy()).long()
            residue_index = torch.from_numpy(arrays['residue_index'][rows.numpy()].copy()).long()
            sample['coords'][offset + positions] = coords[rows]
            sample['observed_mask'][offset + positions] = True
            sample['aatype'][offset + positions] = torch.from_numpy(arrays['aatype'][rows.numpy()].copy()).long()
            # Retain exact observed numbering. Unresolved author-number offsets
            # are approximated from the first observed position, not GT coordinates.
            length = len(sequences[source_chain])
            sample['residue_index'][offset:offset + length] += residue_index[0] - positions[0]
            sample['residue_index'][offset + positions] = residue_index
            offset += length
        observed = sample['observed_mask']
        sample['coords'][observed] -= sample['coords'][observed].mean(0, keepdim=True)
        sample['chain_break'] = chain_breaks(sample['chain_index'], sample['residue_index'])
        chain_ids = arrays.get('chain_ids', np.asarray([str(i) for i in range(len(sequences))]))
        sample['generation_metadata'] = {
            'selection': 'complete_chains', 'max_residues': max_residues,
            'source_observed_residues': len(coords), 'source_sequence_residues': sum(map(len, sequences)),
            'source_chain_count': len(sequences), 'selected_source_chain_indices': source_chains,
            'selected_source_chain_ids': [str(chain_ids[c]) for c in source_chains],
            'selected_sequence_residues': n, 'selected_observed_residues': int(observed.sum()),
            'unresolved_sequence_residues': n - int(observed.sum()),
            'complete_assembly': len(source_chains) == len(sequences),
            'proximity': 'prefer_nearby_without_requiring_contacts'}
        return sample


def inference_features(name, sequences, embedding_dir=None, plm_dim=0):
    sample = sequence_features(sequences)
    sample["id"] = name
    sample["chain_break"] = chain_breaks(sample["chain_index"], sample["residue_index"])
    if plm_dim:
        if not embedding_dir:
            raise ValueError("An embedding directory is required by this checkpoint")
        sample["plm_embedding"] = load_embeddings(
            sequences, sample["chain_index"].numpy(), sample["sequence_index"].numpy(),
            embedding_dir, plm_dim)
    return sample
