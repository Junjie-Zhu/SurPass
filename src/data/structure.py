"""Small PDB/mmCIF readers for protein Cα preparation. No all-atom cache or graph objects.

Read the supplied coordinates as-is: biological assemblies must be expanded upstream.
mmCIF polymer sequences use label_asym_id/label_seq_id; PDB uses observed protein
residues (including residues without CA) and preserves numbering gaps separately.
"""

import gzip
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.data.sequence import AA_TO_INDEX, THREE_TO_ONE


def _text(path):
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rt") as handle:
        return handle.read()


def _cif_tokens(text):
    """CIF 1.1 tokens, retaining whether a value was quoted (reserved words may be values)."""
    yield from _cif_tokens_lines(text.splitlines())


def _cif_tokens_lines(lines):
    """Streaming variant for bounded preprocessing metadata checks."""
    lines = iter(lines)
    for line in lines:
        if line.startswith(";"):
            value = [line[1:]]
            for continuation in lines:
                if continuation.startswith(";"):
                    break
                value.append(continuation)
            else:
                raise ValueError("Unterminated mmCIF multiline value")
            yield "\n".join(value), True
            continue
        pos = 0
        while pos < len(line):
            if line[pos].isspace():
                pos += 1
                continue
            if line[pos] == "#":
                break
            if line[pos] in "\"'":
                quote, start = line[pos], pos + 1
                pos = start
                while pos < len(line):
                    if line[pos] == quote and (pos + 1 == len(line) or line[pos + 1].isspace()):
                        break
                    pos += 1
                if pos == len(line):
                    raise ValueError("Unterminated mmCIF quoted value")
                yield line[start:pos], True
                pos += 1
            else:
                match = re.match(r"\S+", line[pos:])
                value = match.group()
                yield value, False
                pos += len(value)


def read_cif_tables(text):
    """Read scalar tags and loops. Only preprocessing parses text; training reads NPZ."""
    tokens = list(_cif_tokens(text))
    tables, i = {}, 0

    def control(token):
        value, quoted = token
        return not quoted and (value.startswith("_") or value.lower() in {"loop_", "stop_"}
                               or value.lower().startswith(("data_", "save_")))

    while i < len(tokens):
        token, quoted = tokens[i]
        if not quoted and token.lower() == "loop_":
            i += 1
            tags = []
            while i < len(tokens) and not tokens[i][1] and tokens[i][0].startswith("_"):
                tags.append(tokens[i][0].lower())
                i += 1
            if not tags:
                raise ValueError("mmCIF loop has no columns")
            values = []
            while i < len(tokens) and not control(tokens[i]):
                values.append(tokens[i][0])
                i += 1
            if len(values) % len(tags):
                raise ValueError(f"Incomplete mmCIF loop: {tags[0]}")
            for column, tag in enumerate(tags):
                tables[tag] = values[column::len(tags)]
        elif not quoted and token.startswith("_"):
            if i + 1 == len(tokens):
                raise ValueError(f"Missing mmCIF value for {token}")
            tables[token.lower()] = [tokens[i + 1][0]]
            i += 2
        else:
            i += 1
    return tables


def _pdb_models(text):
    models, current, residues = OrderedDict(), "1", OrderedDict()
    for line in text.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            current = str(int(line[10:14].strip() or len(models) + 1))
            residues = models.setdefault(current, OrderedDict())
        elif record in {"ATOM", "HETATM"}:
            resname = line[17:20].strip().upper()
            if resname not in THREE_TO_ONE:
                continue
            # Canonical amino-acid ligands in HETATM are not protein polymers.
            if record == "HETATM" and resname not in {"MSE", "SEC", "PYL"}:
                continue
            chain = line[21:22].strip() or "A"
            number, insertion = int(line[22:26]), line[26:27].strip()
            key = chain, number, insertion
            entry = residues.setdefault(key, {"name": resname, "ca": None, "rank": (-1., -1)})
            if line[12:16].strip() == "CA":
                occupancy = float(line[54:60].strip() or 1)
                altloc = line[16:17].strip()
                rank = (occupancy, 2 if not altloc else 1 if altloc == "A" else 0)
                if rank > entry["rank"]:
                    entry["ca"] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                    entry["rank"] = rank
            models.setdefault(current, residues)
    result = []
    for model, residues in models.items():
        chains = OrderedDict()
        for (chain, number, insertion), residue in residues.items():
            chains.setdefault(chain, []).append((number, insertion, residue))
        packed = []
        for chain, entries in chains.items():
            sequence = "".join(THREE_TO_ONE[r["name"]] for _, _, r in entries)
            positions, previous, ordinal = [], None, -1
            for seq_index, (number, _, residue) in enumerate(entries):
                ordinal += 1 if previous is None else max(1, number - previous)
                previous = number
                if residue["ca"] is not None:
                    positions.append((seq_index, ordinal, residue["ca"]))
            if positions:
                packed.append((chain, sequence, positions))
        result.append((model, packed))
    return result


def _cif_models(text):
    table = read_cif_tables(text)
    sequences = {}
    types = dict(zip(table.get("_entity_poly.entity_id", []), table.get("_entity_poly.type", [])))
    polymer_entities = {k for k, v in types.items() if v.lower().startswith("polypeptide")}
    for entity, number, name in zip(table.get("_entity_poly_seq.entity_id", []),
                                    table.get("_entity_poly_seq.num", []),
                                    table.get("_entity_poly_seq.mon_id", [])):
        if entity in polymer_entities:
            sequences.setdefault(entity, {})[int(number) - 1] = THREE_TO_ONE.get(name.upper(), "X")
    chain_entities = dict(zip(table.get("_struct_asym.id", []), table.get("_struct_asym.entity_id", [])))
    n = len(table.get("_atom_site.label_atom_id", []))

    def column(name, default):
        return table.get("_atom_site." + name.lower(), [default] * n)

    models = OrderedDict()
    columns = [column(name, default) for name, default in [
        ("label_atom_id", ""), ("label_comp_id", ""), ("label_asym_id", "A"),
        ("label_entity_id", ""), ("label_seq_id", "."), ("Cartn_x", "nan"),
        ("Cartn_y", "nan"), ("Cartn_z", "nan"), ("pdbx_PDB_model_num", "1"),
        ("occupancy", "1"), ("label_alt_id", "."),
    ]]
    for atom, name, chain, entity, number, x, y, z, model, occupancy, alt in zip(*columns):
        if atom != "CA" or number in {".", "?"}:
            continue
        model = str(int(model))
        entity = chain_entities.get(chain, entity)
        if polymer_entities and entity not in polymer_entities:
            continue
        if not polymer_entities and name.upper() not in THREE_TO_ONE:
            continue
        index = int(number) - 1
        if index < 0:
            raise ValueError("mmCIF label_seq_id must be positive")
        residues = models.setdefault(model, OrderedDict()).setdefault(chain, {})
        rank = (float(occupancy) if occupancy not in {".", "?"} else 1.,
                2 if alt in {".", "?"} else 1 if alt == "A" else 0)
        if index not in residues or rank > residues[index]["rank"]:
            residues[index] = {"name": name.upper(), "ca": [float(x), float(y), float(z)],
                               "rank": rank, "entity": entity}
    result = []
    for model, chains in models.items():
        packed = []
        for chain, residues in chains.items():
            entity = next(iter(residues.values()))["entity"]
            full = dict(sequences.get(entity, {}))
            for index, residue in residues.items():
                full.setdefault(index, THREE_TO_ONE.get(residue["name"], "X"))
            sequence = "".join(full.get(i, "X") for i in range(max(full) + 1))
            positions = [(i, i, residues[i]["ca"]) for i in sorted(residues)]
            packed.append((chain, sequence, positions))
        result.append((model, packed))
    return result


def read_structure(path, all_models=False):
    """Return (model ID, slim arrays) pairs. Non-protein chains/atoms are discarded."""
    text = _text(path)
    filename = str(path)
    suffix = Path(filename[:-3] if filename.lower().endswith(".gz") else filename).suffix.lower()
    models = _cif_models(text) if suffix in {".cif", ".mmcif"} else _pdb_models(text)
    if not all_models:
        models = models[:1]
    output = []
    for model_id, chains in models:
        coords, aatype, chain_index, residue_index, sequence_index = [], [], [], [], []
        sequences, chain_ids = [], []
        for chain, sequence, positions in chains:
            positions = [p for p in positions if np.isfinite(p[2]).all()]
            if not positions:
                continue
            chain_number = len(sequences)
            sequences.append(sequence)
            chain_ids.append(chain)
            for seq_idx, res_idx, ca in positions:
                coords.append(ca)
                aatype.append(AA_TO_INDEX[sequence[seq_idx]])
                chain_index.append(chain_number)
                residue_index.append(res_idx)
                sequence_index.append(seq_idx)
        if len(coords) < 2:
            continue
        output.append((model_id, {
            "coords": np.asarray(coords, dtype=np.float32),
            "aatype": np.asarray(aatype, dtype=np.uint8),
            "chain_index": np.asarray(chain_index, dtype=np.int32),
            "residue_index": np.asarray(residue_index, dtype=np.int32),
            "sequence_index": np.asarray(sequence_index, dtype=np.int32),
            "sequences": np.asarray(sequences), "chain_ids": np.asarray(chain_ids),
        }))
    if not output:
        raise ValueError(f"No model with at least two protein Cα atoms in {path}")
    return output
