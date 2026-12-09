"""One dataset contract for monomers and arbitrary protein multimers."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.cropping import crop_indices
from src.data.sequence import chain_breaks, load_embeddings, sequence_features


class StructureDataset(Dataset):
    def __init__(self, manifest, embedding_dir=None, plm_dim=0, crop_size=256,
                 spatial_probability=0.5, center_jitter=0.5, augment=True, seed=42):
        self.manifest = Path(manifest)
        self.records = [json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()]
        if not self.records:
            raise ValueError(f"Empty dataset: {manifest}")
        if not 0 <= spatial_probability <= 1 or center_jitter < 0:
            raise ValueError("Invalid spatial crop settings")
        if plm_dim > 0 and not embedding_dir:
            raise ValueError("embedding_dir is required when model.plm_dim > 0")
        self.embedding_dir, self.plm_dim = embedding_dir, plm_dim
        self.crop_size, self.spatial_probability = crop_size, spatial_probability
        self.center_jitter, self.augment = center_jitter, augment
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        record = self.records[index]
        path = self.manifest.parent / record["path"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
        coords = torch.from_numpy(arrays["coords"].copy()).float()
        chain_index = torch.from_numpy(arrays["chain_index"].copy()).long()
        selected = crop_indices(coords, chain_index, self.crop_size, self.spatial_probability,
                                self.center_jitter, generator)
        sample = {key: torch.from_numpy(arrays[key][selected.numpy()].copy()).long()
                  for key in ("aatype", "chain_index", "residue_index", "sequence_index")}
        coords = coords[selected]
        coords = coords - coords.mean(0, keepdim=True)
        if self.augment:
            # QR with sign correction samples SO(3), excluding reflections.
            rotation, triangular = torch.linalg.qr(torch.randn(3, 3, generator=generator))
            rotation = rotation * torch.diagonal(triangular).sign()[None]
            rotation[:, -1] *= torch.linalg.det(rotation).sign()
            coords = coords @ rotation
        sample["coords"] = coords / 10.0  # Cache/output Å; all model computations nm.
        sample["mask"] = torch.ones(len(selected), dtype=torch.bool)
        sample["chain_break"] = chain_breaks(sample["chain_index"], sample["residue_index"])
        sample["id"] = record["id"]
        if self.plm_dim:
            sample["plm_embedding"] = load_embeddings(
                arrays["sequences"], sample["chain_index"].numpy(), sample["sequence_index"].numpy(),
                self.embedding_dir, self.plm_dim)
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
