import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.prepare_dataset import main as prepare
from scripts.prepare_embeddings import encode_windowed
from scripts.split_dataset import main as split
from src.data.collate import collate_samples
from src.data.cropping import crop_indices
from src.data.dataset import StructureDataset, inference_features
from src.data.sequence import chain_breaks, load_embeddings, read_fasta, sequence_key
from src.data.structure import read_cif_tables, read_structure
from src.utils.structure_io import write_ca


@pytest.mark.parametrize("suffix", ["pdb", "cif"])
def test_ca_roundtrip_protein_multimer(tmp_path, suffix):
    sequences = ["ACDEX", "GHIK", "LMN"]
    coords = np.arange(36).reshape(12, 3) * .3
    path = tmp_path / f"input.{suffix}"
    write_ca(path, sequences, coords)
    model_id, arrays = read_structure(path)[0]
    assert model_id == "1"
    assert arrays["sequences"].tolist() == sequences
    assert len(set(arrays["chain_index"])) == 3
    np.testing.assert_allclose(arrays["coords"], coords, atol=.001)
    np.testing.assert_array_equal(arrays["residue_index"], [0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2])


def test_cif_preserves_full_polymer_sequence_and_missing_ca(tmp_path):
    path = tmp_path / "missing.cif"
    write_ca(path, ["ACDE"], np.arange(12).reshape(4, 3))
    lines = path.read_text().splitlines()
    # Omit residue 2, but retain it in the polymer sequence.
    lines = [line for line in lines if not line.startswith("ATOM 2 ")]
    # A nucleic-acid chain and a calcium ion cannot enter the protein sample.
    text = "\n".join(lines).replace("1 'polypeptide(L)'", "1 'polypeptide(L)'\n2 polyribonucleotide")
    text += "\nATOM 99 C CA . A C2 2 1 1 2 3 1 0 1 C2 ? 1\n"
    path.write_text(text)
    arrays = read_structure(path)[0][1]
    assert arrays["sequences"].tolist() == ["ACDE"]
    assert arrays["sequence_index"].tolist() == [0, 2, 3]
    assert arrays["residue_index"].tolist() == [0, 2, 3]


def test_cif_quoted_and_multiline_values():
    table = read_cif_tables("""data_test
_title
;a multiline
description with ' apostrophes
;
loop_
_test.name
_test.value
'loop_' "_not_a_tag"
C1' 'two words'
#
""")
    assert table["_test.name"] == ["loop_", "C1'"]
    assert table["_test.value"] == ["_not_a_tag", "two words"]
    assert table["_title"][0].startswith("a multiline\ndescription")


def test_pdb_models_altloc_and_numbering(tmp_path):
    path = tmp_path / "original.pdb"
    write_ca(path, ["ACD"], np.zeros((3, 3)))
    atoms = [line for line in path.read_text().splitlines() if line.startswith("ATOM")]
    atoms[1] = atoms[1][:22] + "   5" + atoms[1][26:]
    atoms[2] = atoms[2][:22] + "   5A" + atoms[2][27:]
    alt_a = atoms[0][:16] + "A" + atoms[0][17:30] + f"{10:8.3f}" + atoms[0][38:54] + "  0.60" + atoms[0][60:]
    alt_b = atoms[0][:16] + "B" + atoms[0][17:30] + f"{20:8.3f}" + atoms[0][38:54] + "  0.40" + atoms[0][60:]
    path.write_text("MODEL        1\n" + "\n".join([alt_a, alt_b, *atoms[1:]]) +
                    "\nENDMDL\nMODEL        2\n" + "\n".join(atoms) + "\nENDMDL\n")
    assert len(read_structure(path)) == 1
    models = read_structure(path, all_models=True)
    assert len(models) == 2
    arrays = models[0][1]
    assert arrays["coords"][0, 0] == 10
    assert arrays["residue_index"].tolist() == [0, 4, 5]
    assert arrays["sequence_index"].tolist() == [0, 1, 2]


def test_prepare_split_dataset_and_embeddings(tmp_path):
    source, output, embeddings = tmp_path / "raw", tmp_path / "prepared", tmp_path / "emb"
    source.mkdir()
    embeddings.mkdir()
    for i, sequences in enumerate([["ACDE", "GHIK"], ["ACDE"], ["LMNP"], ["QRST"]]):
        length = sum(map(len, sequences))
        write_ca(source / f"{i}.cif", sequences, np.arange(length * 3).reshape(length, 3))
        for sequence in sequences:
            np.save(embeddings / f"{sequence_key(sequence)}.npy", np.arange(len(sequence) * 5).reshape(len(sequence), 5))
    prepare(["--input", str(source), "--output", str(output), "--workers", "1", "--structure-backend", "legacy", "--min-sequence-length", "1"])
    split(["--manifest", str(output / "manifest.jsonl"), "--val-fraction", "0.25"])
    train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    val = [json.loads(line) for line in (output / "val.jsonl").read_text().splitlines()]
    test = [json.loads(line) for line in (output / "test.jsonl").read_text().splitlines()]
    assert len(train + val + test) == 4
    assignments = {r["source"]: label for label, rows in [("train", train), ("val", val), ("test", test)] for r in rows}
    assert assignments["0.cif"] == assignments["1.cif"]
    dataset = StructureDataset(output / "manifest.jsonl", embeddings, plm_dim=5, crop_size=5, seed=3)
    sample = dataset[0]
    assert len(sample["mask"]) == 5
    assert sample["plm_embedding"].shape == (5, 5)
    torch.testing.assert_close(sample["coords"].mean(0), torch.zeros(3), atol=1e-6, rtol=0)
    assert set(sample) == {"id", "coords", "aatype", "chain_index", "residue_index", "sequence_index",
                           "mask", "chain_break", "plm_embedding"}
    assert not (output / "errors.jsonl").read_text()


@pytest.mark.parametrize("spatial_probability", [0., 1.])
@pytest.mark.parametrize("size", [1, 3, 12, 50])
def test_crops_budget_order_and_chain_segments(spatial_probability, size):
    coords = torch.randn(30, 3)
    chain_index = torch.repeat_interleave(torch.arange(3), 10)
    indices = crop_indices(coords, chain_index, size, spatial_probability, .5, torch.Generator().manual_seed(7))
    expected = 10 if spatial_probability == 0 and size == 12 else min(size, 30)
    assert len(indices) == expected
    assert indices.unique().numel() == len(indices)
    assert (indices[1:] > indices[:-1]).all()
    if spatial_probability == 0 and size >= 3:
        for chain in chain_index[indices].unique():
            selected = indices[chain_index[indices] == chain]
            assert (selected[1:] == selected[:-1] + 1).all()


def test_spatial_center_jitter_changes_selection():
    coords = torch.stack([torch.arange(100), torch.zeros(100), torch.zeros(100)], -1).float()
    chain = torch.zeros(100, dtype=torch.long)
    centered = crop_indices(coords, chain, 20, 1, 0, torch.Generator().manual_seed(8))
    shifted = crop_indices(coords, chain, 20, 1, 2, torch.Generator().manual_seed(8))
    assert not torch.equal(centered, shifted)


def test_embedding_gather_with_missing_positions_and_repeated_sequences(tmp_path):
    sequence = "ACDEF"
    matrix = np.arange(15).reshape(5, 3)
    np.save(tmp_path / f"{sequence_key(sequence)}.npy", matrix)
    result = load_embeddings([sequence, sequence], np.array([0, 0, 1]), np.array([0, 3, 4]), tmp_path, 3)
    np.testing.assert_array_equal(result.numpy(), matrix[[0, 3, 4]])
    with pytest.raises(ValueError, match="expected"):
        load_embeddings([sequence], np.array([0]), np.array([0]), tmp_path, 9)


def test_fasta_multimer_and_padding(tmp_path):
    fasta = tmp_path / "inputs.fasta"
    fasta.write_text(">monomer description\nACDU\n>multimer\nACD:EFG:ACD\n")
    records = read_fasta(fasta)
    assert records == {"monomer": ["ACDX"], "multimer": ["ACD", "EFG", "ACD"]}
    features = [inference_features(name, chains) for name, chains in records.items()]
    batch = collate_samples(features)
    assert batch["mask"].sum(-1).tolist() == [4, 9]
    assert batch["chain_break"][1].tolist() == [True, False, False] * 3
    assert chain_breaks(torch.tensor([0, 0, 0, 1]), torch.tensor([0, 1, 4, 0])).tolist() == [True, False, True, True]


def test_window_embeddings_do_not_truncate():
    sequence = "ACDEFGHIKLMNPQRSTVWY" * 3
    def fake_encoder(fragment):
        return np.array([[ord(aa), 1] for aa in fragment], dtype=np.float32)
    result = encode_windowed(sequence, fake_encoder, window=13, overlap=5)
    np.testing.assert_array_equal(result, fake_encoder(sequence))


def test_invalid_structure_is_recorded(tmp_path):
    bad = tmp_path / "bad.pdb"
    bad.write_text("END\n")
    with pytest.raises(SystemExit, match="No usable"):
        prepare(["--input", str(bad), "--output", str(tmp_path / "out"), "--workers", "1", "--structure-backend", "legacy"])
    assert "No model" in (tmp_path / "out" / "errors.jsonl").read_text()
