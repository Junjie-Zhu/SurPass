"""python -m scripts.prepare_dataset --input /path/to/structures --output data/proteins"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from src.data.sequence import sequence_key
from src.data.structure import read_structure
from src.data.atomworks import read_atomworks


def prepare_one(task):
    path, relative, output, all_models, backend, assembly = task
    identifier = Path(relative[:-3] if relative.lower().endswith(".gz") else relative).stem
    identifier = "".join(c if c.isalnum() or c in "-_" else "_" for c in identifier)
    identifier += "_" + hashlib.sha256(relative.encode()).hexdigest()[:12]
    records, sequences = [], {}
    try:
        models = read_atomworks(path, all_models, assembly) if backend == 'atomworks' else read_structure(path, all_models)
        for model_id, arrays in models:
            name = identifier + "_m" + str(model_id)
            destination = Path(output) / "structures" / f"{name}.npz"
            np.savez_compressed(destination, **arrays)
            records.append({"id": name, "path": f"structures/{name}.npz", "source": relative,
                            "model_id": str(model_id), "num_residues": len(arrays["coords"]),
                            "num_chains": len(arrays["sequences"]), "source_kind": "structure",
                            "structure_backend": backend, "assembly_id": str(arrays.get('assembly_id', 'as_supplied'))})
            records[-1]['sequence_keys'] = [sequence_key(s) for s in arrays['sequences'].tolist()]
            for sequence in arrays["sequences"].tolist():
                sequences[sequence_key(sequence)] = sequence
        return records, sequences, None
    except Exception as error:
        return [], {}, {"source": relative, "error": f"{type(error).__name__}: {error}"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--all-models", action="store_true", help="Prepare each NMR/ensemble model separately")
    parser.add_argument('--structure-backend', choices=['atomworks', 'legacy'], default='atomworks')
    parser.add_argument('--assembly', default='first', help='first (default), all, asym, or an assembly ID')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.structure_backend == 'atomworks':
        # Fail before launching thousands of jobs when a required dependency is absent.
        try:
            from atomworks.io.parser import ParseConfig
        except ImportError:
            parser.error("Install Python >=3.12 and pip install -e '.[structure]' for AtomWorks preparation")
    elif args.assembly != 'first':
        parser.error('Assembly selection requires AtomWorks; legacy reads supplied coordinates as-is')
    root = args.input.resolve()
    paths = sorted(p for p in (root.rglob("*") if root.is_dir() else [root])
                   if p.is_file() and p.name.lower().endswith((".pdb", ".ent", ".cif", ".mmcif",
                                                               ".pdb.gz", ".ent.gz", ".cif.gz", ".mmcif.gz")))
    if not paths:
        parser.error(f"No PDB/mmCIF files found in {root}")
    output = args.output.resolve()
    (output / "structures").mkdir(parents=True, exist_ok=True)
    tasks = [(str(p), str(p.relative_to(root if root.is_dir() else root.parent)), str(output), args.all_models,
              args.structure_backend, args.assembly)
             for p in paths]
    records, sequences, errors = [], {}, []
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        results = pool.map(prepare_one, tasks) if pool else map(prepare_one, tasks)
        for rows, seqs, error in tqdm(results, total=len(tasks), desc="Preparing protein Cα"):
            records.extend(rows)
            sequences.update(seqs)
            if error:
                errors.append(error)
    finally:
        if pool:
            pool.shutdown()
    (output / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (output / "sequences.fasta").write_text("".join(f">{k}\n{s}\n" for k, s in sorted(sequences.items())))
    (output / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    print(f"Prepared {len(records)} models; {len(sequences)} unique sequences; {len(errors)} failed files.")
    if not records:
        raise SystemExit("No usable structures; see errors.jsonl")


if __name__ == "__main__":
    main()
