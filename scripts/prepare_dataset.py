"""python -m scripts.prepare_dataset --input /path/to/structures --output data/proteins"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np
from src.utils.progress import tqdm

from src.data.sequence import sequence_key
from src.data.cache import save_structure, load_structure
from src.data.structure import read_structure
from src.data.atomworks import read_atomworks
from src.data.preparation import (quiet_parser, detect_memory_limits, memory_budget_gb, preparation_results,
                                 missing_selected_files, discover_structure_files)
from src.data.quality import (check_entry_size, filter_structure, EntryTooLarge, DEFAULT_MAX_ENTRY_RESIDUES,
                              DEFAULT_MAX_ENTRY_ATOMS, DEFAULT_MAX_FILE_MB,
                              DEFAULT_MIN_SEQUENCE_LENGTH, DEFAULT_MAX_SEQUENCE_LENGTH)


def prepare_one(task, prechecked=False):
    with quiet_parser():
        return _prepare_one(task, prechecked)


def _prepare_one(task, prechecked=False):
    path, relative, output, all_models, backend, assembly, cache_format, force, reusable, limits = task
    identifier = Path(relative[:-3] if relative.lower().endswith(".gz") else relative).stem
    identifier = "".join(c if c.isalnum() or c in "-_" else "_" for c in identifier)
    identifier += "_" + hashlib.sha256(relative.encode()).hexdigest()[:12]
    records, sequences, rejected = [], {}, []
    try:
        stat = Path(path).stat()
        recipe = {'backend': backend, 'assembly': assembly, 'all_models': all_models,
                  'cache_format': cache_format, 'version': 2, **limits}
        if not force and reusable and all(r.get('preparation_recipe') == recipe
                and r.get('source_size') == stat.st_size and r.get('source_mtime_ns') == stat.st_mtime_ns
                and (Path(output) / r['path']).exists() for r in reusable):
            for record in reusable:
                for sequence in load_structure(record, output)['sequences'].tolist():
                    sequences[sequence_key(sequence)] = sequence
                rejected.extend(record.get('rejected_chains', []))
            return reusable, sequences, None, rejected
        if not prechecked:
            check_entry_size(path, assembly if backend == 'atomworks' else 'asym', limits['max_entry_residues'],
                             limits['max_entry_atoms'], limits['max_file_mb'])
        models = read_atomworks(path, all_models, assembly) if backend == 'atomworks' else read_structure(path, all_models)
        for model_id, arrays in models:
            arrays, dropped = filter_structure(arrays, limits['min_sequence_length'], limits['max_sequence_length'],
                                               limits['max_entry_residues'])
            dropped = [{'source': relative, 'model_id': str(model_id), **row} for row in dropped]
            rejected.extend(dropped)
            if arrays is None:
                rejected.append({'source': relative, 'model_id': str(model_id), 'reason': 'no_usable_chains'})
                continue
            name = identifier + "_m" + str(model_id)
            destination = Path(output) / "structures" / f"{name}.{cache_format}"
            metadata = save_structure(destination, arrays, cache_format)
            records.append({"id": name, "path": f"structures/{name}.{cache_format}", **metadata, "source": relative,
                            "model_id": str(model_id), "num_residues": len(arrays["coords"]),
                            "num_chains": len(arrays["sequences"]), "source_kind": "structure",
                            "structure_backend": backend, "assembly_id": str(arrays.get('assembly_id', 'as_supplied')),
                            'rejected_chains': dropped})
            records[-1].update(source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns, preparation_recipe=recipe)
            records[-1]['sequence_keys'] = [sequence_key(s) for s in arrays['sequences'].tolist()]
            for sequence in arrays["sequences"].tolist():
                sequences[sequence_key(sequence)] = sequence
        return records, sequences, None, rejected
    except EntryTooLarge as error:
        rejected.append({'source': relative, 'reason': str(error).split(':')[0], 'detail': str(error)})
        return [], {}, None, rejected
    except Exception as error:
        return [], {}, {"source": relative, "error": f"{type(error).__name__}: {error}"}, rejected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument('--preprocess-workers', type=int,
                        help='Processes for file discovery/checks; defaults to --workers')
    parser.add_argument('--max-active-atoms', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--max-active-residues', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--memory-budget-gb', type=float,
                        help='Total memory budget in GiB, using cgroup usage when available, otherwise RSS; '
                             'default 75%% of detected job/step allocation')
    parser.add_argument('--worker-memory-gb', type=float, help=argparse.SUPPRESS)
    parser.add_argument("--all-models", action="store_true", help="Prepare each NMR/ensemble model separately")
    parser.add_argument('--structure-backend', choices=['atomworks', 'legacy'], default='atomworks')
    parser.add_argument('--assembly', default='first', help='first (default), all, asym, or an assembly ID')
    parser.add_argument('--cache-format', choices=['npz', 'npy'], default='npz', help='npy: memory-mapped cache for fast PDB training')
    parser.add_argument('--force', action='store_true', help='Rebuild existing prepared models')
    parser.add_argument('--max-entry-residues', type=int, default=DEFAULT_MAX_ENTRY_RESIDUES)
    parser.add_argument('--max-entry-atoms', type=int, default=DEFAULT_MAX_ENTRY_ATOMS)
    parser.add_argument('--max-file-mb', type=float, default=DEFAULT_MAX_FILE_MB, help='Cap compressed and decompressed input size in MiB')
    parser.add_argument('--min-sequence-length', type=int, default=DEFAULT_MIN_SEQUENCE_LENGTH)
    parser.add_argument('--max-sequence-length', type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.preprocess_workers is not None and args.preprocess_workers < 1:
        parser.error('--preprocess-workers must be positive')
    if args.memory_budget_gb is not None and (not np.isfinite(args.memory_budget_gb) or args.memory_budget_gb <= 0):
        parser.error('Total memory budget must be positive and finite')
    memory_limits = detect_memory_limits()
    try:
        budget = memory_budget_gb(args.memory_budget_gb, detected=memory_limits)
    except ValueError as error:
        parser.error(str(error))
    allocated = [row for row in memory_limits if row['source'] not in {'node_ram', 'node_cgroup'}]
    limiting = min(allocated or memory_limits, key=lambda row: row['limit_gb'], default=None)
    if limiting:
        label = 'Detected allocation limit' if allocated else 'Detected system memory ceiling'
        print(f'{label}: {limiting["limit_gb"]:g} GiB ({limiting["source"]}); '
              f'preparation budget: {budget:g} GiB.', flush=True)
    preprocess_workers = args.preprocess_workers or args.workers
    if any(value is not None for value in (args.max_active_atoms, args.max_active_residues, args.worker_memory_gb)):
        print('Legacy --max-active-atoms/--max-active-residues/--worker-memory-gb options are ignored; '
              'worker scheduling uses total observed RSS.')
    if (not 1 <= args.min_sequence_length <= args.max_sequence_length
            or min(args.max_entry_residues, args.max_entry_atoms, args.max_file_mb) <= 0 or not np.isfinite(args.max_file_mb)):
        parser.error('Require positive size caps and 1 <= min-sequence-length <= max-sequence-length')
    limits = {key: getattr(args, key) for key in ('max_entry_residues', 'max_entry_atoms', 'max_file_mb',
                                                'min_sequence_length', 'max_sequence_length')}
    if args.structure_backend == 'atomworks':
        # Fail before launching thousands of jobs when a required dependency is absent.
        try:
            with quiet_parser():
                from atomworks.io.parser import ParseConfig
        except ImportError:
            parser.error("Install Python >=3.12 and pip install -e '.[structure]' for AtomWorks preparation")
    elif args.assembly != 'first':
        parser.error('Assembly selection requires AtomWorks; legacy reads supplied coordinates as-is')
    root = args.input.resolve()
    input_is_dir = root.is_dir()
    print(f'Preprocessing: up to {preprocess_workers} processes for discovery and file checks.', flush=True)
    snapshot = root / 'selection.json'
    if input_is_dir and snapshot.exists():
        # A refreshed download can leave excluded files on disk. Prepare only its
        # frozen selection, never those older files or unrelated mirror entries.
        from scripts.download_pdb import normalize_id, SELECTION_FILTERS
        selection = json.loads(snapshot.read_text())
        if any(selection.get('filters', {}).get(key) != value for key, value in SELECTION_FILTERS.items()
               if key not in {'max_entry_residues', 'max_entry_atoms'}):
            parser.error('Download selection predates the X-ray/EM <5 Å filters; rerun download_pdb with --refresh-selection')
        keys = [normalize_id(key).lower() for key in selection['ids']]
        paths = sorted(root / key[1:3] / f'{key}.cif.gz' for key in keys)
        missing = missing_selected_files(paths, preprocess_workers)
        if missing:
            parser.error(f'{len(missing)} selected downloads are missing; rerun download_pdb before preparation')
    else:
        paths = discover_structure_files(root, preprocess_workers)
    if not paths:
        parser.error(f"No PDB/mmCIF files found in {root}")
    output = args.output.resolve()
    (output / "structures").mkdir(parents=True, exist_ok=True)
    (output / 'memory_limits.json').write_text(json.dumps({
        'budget_gb': budget, 'detected_limits': memory_limits}, indent=2) + '\n')
    reusable = {}
    previous_manifest = output / 'manifest.jsonl'
    if not args.force and previous_manifest.exists():
        with previous_manifest.open() as handle:
            for line in tqdm(handle, desc='Reading existing manifest', unit='models'):
                if line.strip():
                    row = json.loads(line)
                    reusable.setdefault(row['source'], []).append(row)
    def tasks():
        for path in paths:
            relative = str(path.relative_to(root if input_is_dir else root.parent))
            yield (str(path), relative, str(output), args.all_models, args.structure_backend,
                   args.assembly, args.cache_format, args.force, reusable.get(relative, []), limits)
    records, sequences, errors, rejected = [], {}, [], []
    print(f'Preparation: up to {args.workers} reusable workers; '
          f'{budget:g} GiB total memory budget.')
    results = preparation_results(tasks(), args.workers, budget, memory_limits=memory_limits,
                                  diagnostics_path=output / 'preparation_runtime.jsonl')
    peak_mb = total_peak_mb = accounted_peak_mb = 0.
    with closing(results), (output / 'preparation_memory.jsonl').open('w', buffering=65536) as memory_log, tqdm(
            total=len(paths), desc="Preparing protein Cα") as progress:
        for (rows, seqs, error, dropped), metrics in results:
            records.extend(rows)
            sequences.update(seqs)
            rejected.extend(dropped)
            if error:
                errors.append(error)
            peak_mb = max(peak_mb, metrics.get('peak_rss_mb', 0.))
            total_peak_mb = max(total_peak_mb, metrics.get('total_peak_rss_mb', 0.))
            accounted_peak_mb = max(accounted_peak_mb, metrics.get('peak_accounted_memory_mb', 0.))
            memory_log.write(json.dumps(metrics) + '\n')
            current_mb = metrics.get('accounted_memory_mb', metrics.get('total_rss_mb', 0.))
            mode = metrics.get('memory_accounting', 'rss')
            progress.set_postfix_str(f'MEM {current_mb / 1024:.1f}/{budget:g} GiB ({mode})',
                                     refresh=False)
            progress.update()
    # Preserve the parser's model order within each source (and existing splits).
    records.sort(key=lambda row: row['source'])
    rejected.sort(key=lambda row: (row['source'], str(row.get('model_id', '')), str(row.get('chain_id', ''))))
    errors.sort(key=lambda row: row['source'])
    (output / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    manifest_text = ''.join(json.dumps(r) + '\n' for r in records)
    if not previous_manifest.exists() or previous_manifest.read_text() != manifest_text:
        for filename in ('train.jsonl', 'val.jsonl', 'test.jsonl', 'test.fasta', 'chain_map.jsonl', 'split_summary.json'):
            (output / filename).unlink(missing_ok=True)
    (output / "manifest.jsonl.tmp").write_text(manifest_text)
    (output / "manifest.jsonl.tmp").replace(output / "manifest.jsonl")
    (output / "sequences.fasta").write_text("".join(f">{k}\n{s}\n" for k, s in sorted(sequences.items())))
    (output / 'rejected.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rejected))
    (output / 'preparation_summary.json').write_text(json.dumps({**limits, 'input_files': len(paths),
        'retained_models': len(records), 'unique_sequences': len(sequences), 'rejected_records': len(rejected),
        'failed_files': len(errors), 'effective_workers': args.workers,
        'preprocess_workers': preprocess_workers,
        'memory_budget_gb': budget, 'worker_memory_gb': None, 'detected_memory_limits': memory_limits,
        'memory_control': 'cgroup_or_total_rss', 'max_sampled_accounted_memory_mb': accounted_peak_mb,
        'linux_address_space_cap': False, 'max_worker_peak_rss_mb': peak_mb,
        'max_total_sampled_rss_mb': total_peak_mb, 'worker_lifetime_files': None}, indent=2) + '\n')
    print(f"Prepared {len(records)} models; {len(sequences)} unique sequences; {len(errors)} failed files.")
    if errors:
        for message, count in Counter(row['error'] for row in errors).most_common(10):
            print(f'  {count} failed: {message}')
        print(f'Full per-file failures: {output / "errors.jsonl"}')
    if rejected:
        counts = Counter(row['reason'] for row in rejected)
        print('Exclusions: ' + ', '.join(f'{reason}={count}' for reason, count in sorted(counts.items())))
    print(f'Total sampled peak memory: {accounted_peak_mb:.0f} MiB; measurements: preparation_runtime.jsonl')
    if not records:
        raise SystemExit('No usable structures; see errors.jsonl and rejected.jsonl (manifest/FASTA are empty)')


if __name__ == "__main__":
    main()
