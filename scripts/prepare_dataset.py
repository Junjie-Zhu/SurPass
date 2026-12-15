"""python -m scripts.prepare_dataset --input /path/to/structures --output data/proteins"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from src.data.sequence import sequence_key
from src.data.cache import save_structure, load_structure
from src.data.structure import read_structure
from src.data.atomworks import read_atomworks


def prepare_one(task):
    path, relative, output, all_models, backend, assembly, cache_format, force, reusable = task
    identifier = Path(relative[:-3] if relative.lower().endswith(".gz") else relative).stem
    identifier = "".join(c if c.isalnum() or c in "-_" else "_" for c in identifier)
    identifier += "_" + hashlib.sha256(relative.encode()).hexdigest()[:12]
    records, sequences = [], {}
    try:
        stat = Path(path).stat()
        recipe = {'backend': backend, 'assembly': assembly, 'all_models': all_models,
                  'cache_format': cache_format, 'version': 1}
        if not force and reusable and all(r.get('preparation_recipe') == recipe
                and r.get('source_size') == stat.st_size and r.get('source_mtime_ns') == stat.st_mtime_ns
                and (Path(output) / r['path']).exists() for r in reusable):
            for record in reusable:
                for sequence in load_structure(record, output)['sequences'].tolist():
                    sequences[sequence_key(sequence)] = sequence
            return reusable, sequences, None
        models = read_atomworks(path, all_models, assembly) if backend == 'atomworks' else read_structure(path, all_models)
        for model_id, arrays in models:
            name = identifier + "_m" + str(model_id)
            destination = Path(output) / "structures" / f"{name}.{cache_format}"
            metadata = save_structure(destination, arrays, cache_format)
            records.append({"id": name, "path": f"structures/{name}.{cache_format}", **metadata, "source": relative,
                            "model_id": str(model_id), "num_residues": len(arrays["coords"]),
                            "num_chains": len(arrays["sequences"]), "source_kind": "structure",
                            "structure_backend": backend, "assembly_id": str(arrays.get('assembly_id', 'as_supplied'))})
            records[-1].update(source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns, preparation_recipe=recipe)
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
    parser.add_argument('--cache-format', choices=['npz', 'npy'], default='npz', help='npy: memory-mapped cache for fast PDB training')
    parser.add_argument('--force', action='store_true', help='Rebuild existing prepared models')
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
    snapshot = root / 'selection.json'
    if root.is_dir() and snapshot.exists():
        # A refreshed download can leave excluded files on disk. Prepare only its
        # frozen selection, never those older files or unrelated mirror entries.
        from scripts.download_pdb import normalize_id, SELECTION_FILTERS
        selection = json.loads(snapshot.read_text())
        if selection.get('filters') != SELECTION_FILTERS:
            parser.error('Download selection predates the X-ray/EM <5 Å filters; rerun download_pdb with --refresh-selection')
        keys = [normalize_id(key).lower() for key in selection['ids']]
        paths = sorted(root / key[1:3] / f'{key}.cif.gz' for key in keys)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            parser.error(f'{len(missing)} selected downloads are missing; rerun download_pdb before preparation')
    else:
        paths = sorted(p for p in (root.rglob("*") if root.is_dir() else [root])
                       if p.is_file() and p.name.lower().endswith((".pdb", ".ent", ".cif", ".mmcif",
                                                                   ".pdb.gz", ".ent.gz", ".cif.gz", ".mmcif.gz")))
    if not paths:
        parser.error(f"No PDB/mmCIF files found in {root}")
    output = args.output.resolve()
    (output / "structures").mkdir(parents=True, exist_ok=True)
    reusable = {}
    previous_manifest = output / 'manifest.jsonl'
    if previous_manifest.exists():
        for line in previous_manifest.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                reusable.setdefault(row['source'], []).append(row)
    tasks = []
    for path in paths:
        relative = str(path.relative_to(root if root.is_dir() else root.parent))
        tasks.append((str(path), relative, str(output), args.all_models, args.structure_backend,
                      args.assembly, args.cache_format, args.force, reusable.get(relative, [])))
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
    (output / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    if not records:
        raise SystemExit("No usable structures; see errors.jsonl (existing manifest left unchanged)")
    (output / "manifest.jsonl.tmp").write_text("".join(json.dumps(r) + "\n" for r in records))
    (output / "manifest.jsonl.tmp").replace(output / "manifest.jsonl")
    (output / "sequences.fasta").write_text("".join(f">{k}\n{s}\n" for k, s in sorted(sequences.items())))
    (output / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    print(f"Prepared {len(records)} models; {len(sequences)} unique sequences; {len(errors)} failed files.")


if __name__ == "__main__":
    main()
