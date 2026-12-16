"""Sequence conventions shared by preparation, training, and FASTA inference."""

import hashlib
from pathlib import Path

import numpy as np
import torch

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
THREE_TO_ONE = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    AMINO_ACIDS[:20],
))
THREE_TO_ONE.update(MSE="M", SEC="X", PYL="X", ASX="X", GLX="X", UNK="X")
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items() if k not in {"MSE", "SEC", "PYL", "ASX", "GLX"}}


def clean_sequence(sequence: str) -> str:
    sequence = "".join(sequence.split()).upper()
    if not sequence or any(not c.isalpha() or not c.isascii() for c in sequence):
        raise ValueError("A protein sequence must contain amino-acid letters only.")
    return "".join(c if c in AA_TO_INDEX else "X" for c in sequence)


def sequence_key(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def read_fasta(path: str | Path, skip_invalid=False, rejected=None) -> dict[str, list[str]]:
    """One record = one system. Separate chains with ':'; repeated chains stay repeated."""
    records, name, chunks = {}, None, []

    def finish():
        if name is not None:
            if name in records:
                raise ValueError(f"Duplicate FASTA identifier: {name}")
            try:
                records[name] = [clean_sequence(s) for s in "".join(chunks).split(":")]
            except ValueError as error:
                if not skip_invalid:
                    raise
                if rejected is not None:
                    rejected.append({'id': name, 'reason': 'invalid_or_empty_sequence', 'error': str(error)})

    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            finish()
            words = line[1:].split()
            if not words:
                raise ValueError("Empty FASTA identifier")
            name, chunks = words[0], []
        elif name is None:
            raise ValueError("FASTA sequence before the first header")
        else:
            chunks.append(line)
    finish()
    if not records and not skip_invalid:
        raise ValueError(f"No FASTA records in {path}")
    return records


def sequence_features(sequences: list[str]) -> dict[str, torch.Tensor]:
    sequences = [clean_sequence(s) for s in sequences]
    lengths = [len(s) for s in sequences]
    return {
        "aatype": torch.tensor([AA_TO_INDEX[a] for s in sequences for a in s]),
        "chain_index": torch.repeat_interleave(torch.arange(len(sequences)), torch.tensor(lengths)),
        "residue_index": torch.cat([torch.arange(n) for n in lengths]),
        "sequence_index": torch.cat([torch.arange(n) for n in lengths]),
        "mask": torch.ones(sum(lengths), dtype=torch.bool),
    }


def chain_breaks(chain_index: torch.Tensor, residue_index: torch.Tensor) -> torch.Tensor:
    """True at a chain start or a gap, including gaps introduced by spatial cropping."""
    starts = torch.ones_like(chain_index, dtype=torch.bool)
    starts[1:] = (chain_index[1:] != chain_index[:-1]) | (residue_index[1:] != residue_index[:-1] + 1)
    return starts


def load_embeddings(sequences, chain_index, sequence_index, directory, dimension):
    """Memory-map only the selected residue rows; caches never duplicate structure data."""
    result = np.empty((len(chain_index), dimension), dtype=np.float32)
    for chain in np.unique(chain_index):
        sequence = sequences[int(chain)]
        path = Path(directory) / f"{sequence_key(sequence)}.npy"
        embedding = np.load(path, mmap_mode="r", allow_pickle=False)
        if embedding.shape != (len(sequence), dimension):
            raise ValueError(f"{path}: expected {(len(sequence), dimension)}, got {embedding.shape}")
        selected = chain_index == chain
        result[selected] = embedding[sequence_index[selected]]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite PLM embedding")
    return torch.from_numpy(result)


def embedding_recipe(directory, expected_backend='e1'):
    import json
    path = Path(directory) / 'embedding_config.json'
    if not path.exists():
        raise ValueError(f'{path} is missing; prepare versioned embeddings before training/inference')
    recipe = json.loads(path.read_text())
    if recipe.get('backend') != expected_backend:
        raise ValueError(f"Expected {expected_backend} embeddings, found {recipe.get('backend')}")
    return recipe
