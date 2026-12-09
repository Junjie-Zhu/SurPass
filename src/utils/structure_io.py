"""Write Cα-only samples in Å, with original chain order and residue identities."""

import string
from pathlib import Path

import numpy as np

from src.data.sequence import ONE_TO_THREE


def write_ca(path, sequences, coords):
    path = Path(path)
    coords = np.asarray(coords)
    if coords.shape != (sum(map(len, sequences)), 3) or not np.isfinite(coords).all():
        raise ValueError("Coordinates must be finite and match all FASTA residues")
    serial, offset, lines = 1, 0, []
    if path.suffix == ".pdb":
        alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
        if len(sequences) > len(alphabet) or max(map(len, sequences)) > 9999 or len(coords) + len(sequences) > 99999:
            raise ValueError("PDB field limits exceeded; use output_format=cif")
        if (coords < -999.999).any() or (coords > 9999.999).any():
            raise ValueError("PDB coordinate field limits exceeded; use output_format=cif")
        for chain, sequence in enumerate(sequences):
            for index, aa in enumerate(sequence, 1):
                x, y, z = coords[offset]
                lines.append(f"ATOM  {serial:5d}  CA  {ONE_TO_THREE[aa]:3s} {alphabet[chain]}{index:4d}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
                serial, offset = serial + 1, offset + 1
            lines.append(f"TER   {serial:5d}      {ONE_TO_THREE[sequence[-1]]:3s} {alphabet[chain]}{len(sequence):4d}\n")
            serial += 1
        lines.append("END\n")
    elif path.suffix == ".cif":
        lines = ["data_surpass\n#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n"]
        lines += [f"{i + 1} 'polypeptide(L)'\n" for i in range(len(sequences))]
        lines.append("#\nloop_\n_struct_asym.id\n_struct_asym.entity_id\n")
        lines += [f"C{i + 1} {i + 1}\n" for i in range(len(sequences))]
        lines.append("#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n")
        for chain, sequence in enumerate(sequences, 1):
            lines += [f"{chain} {index} {ONE_TO_THREE[aa]}\n" for index, aa in enumerate(sequence, 1)]
        columns = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
                   "label_asym_id", "label_entity_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z",
                   "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_ins_code", "pdbx_PDB_model_num"]
        lines.append("#\nloop_\n" + "".join(f"_atom_site.{c}\n" for c in columns))
        for chain, sequence in enumerate(sequences, 1):
            for index, aa in enumerate(sequence, 1):
                x, y, z = coords[offset]
                lines.append(f"ATOM {serial} C CA . {ONE_TO_THREE[aa]} C{chain} {chain} {index} "
                             f"{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 {index} C{chain} ? 1\n")
                serial, offset = serial + 1, offset + 1
        lines.append("#\n")
    else:
        raise ValueError("Output format must be .pdb or .cif")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))
