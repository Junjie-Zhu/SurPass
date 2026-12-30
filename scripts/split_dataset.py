"""Split connected groups of structures sharing a sequence (or an external sequence cluster)."""

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.utils.progress import tqdm

from src.data.sequence import sequence_key
from src.data.clustering import annotate_record, read_clusters, record_sequences


def read_manifests(manifests):
    records, identifiers = [], set()
    for manifest in manifests:
        # Resolve the shared directory once, not every structure on Lustre.
        root = manifest.parent.resolve()
        with manifest.open() as handle:
            for number, line in enumerate(tqdm(handle, desc=f'Reading {manifest}', unit='records'), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise ValueError(f'{manifest}:{number}: invalid JSON') from error
                if not isinstance(row, dict) or not row.get('id'):
                    raise ValueError(f'{manifest}:{number}: expected a record with an id')
                if row['id'] in identifiers:
                    raise ValueError('Manifest IDs must be unique across sources')
                identifiers.add(row['id'])
                if row.get('path'):
                    # Preserve symlinks and any following '..' components.
                    row['path'] = str(root / row['path'])
                records.append(row)
    return records


def collect_sequences(records, root, workers):
    """Read missing NPZ sequence metadata once, with bounded I/O in flight."""
    sequences, pending = {}, deque()
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(
            total=len(records), desc='Reading chain sequences', unit='records') as progress:
        def store(record, chains):
            if not chains:
                raise ValueError(f"No chain sequences in {record['id']}")
            record['sequences'] = chains
            sequences.update((sequence_key(chain), chain) for chain in chains)
            progress.update()

        def finish():
            record, future = pending.popleft()
            try:
                chains = future.result()
            except Exception as error:
                raise ValueError(f"{record['id']}: {error}") from error
            store(record, chains)

        for record in records:
            if record.get('sequences') or workers == 1:
                store(record, record_sequences(record, root))
            else:
                pending.append((record, pool.submit(record_sequences, record, root)))
                if len(pending) >= 2 * workers:
                    finish()
        while pending:
            finish()
    return sequences


def relative_record_path(path, output):
    """Rebase absolute paths without collapsing symlink/.. components."""
    parts, base = Path(path).parts, output.parts
    shared = 0
    for left, right in zip(parts, base):
        if left != right:
            break
        shared += 1
    return str(Path(*(['..'] * (len(base) - shared)), *parts[shared:]))


def cluster_sequences(fasta, output, identity, coverage=0.8, threads=8, executable='mmseqs'):
    """Cluster deduplicated chain sequences; record the exact input and recipe."""
    with tempfile.TemporaryDirectory(prefix='mmseqs_', dir=output) as temporary:
        prefix = Path(temporary) / 'chains'
        command = [executable, 'easy-cluster', str(fasta.resolve()), str(prefix),
                   str(Path(temporary) / 'tmp'), '--min-seq-id', str(identity),
                   '-c', str(coverage), '--cov-mode', '0', '--alignment-mode', '3',
                   '--seq-id-mode', '0', '--cluster-mode', '1', '--single-step-clustering', '1',
                   '--threads', str(threads)]
        print(f'Clustering single chains at {identity:g} identity / {coverage:g} coverage.', flush=True)
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError as error:
            raise ValueError('MMseqs2 is required for --sequence-identity; install mmseqs2 or supply --clusters') from error
        table = output / 'sequence_clusters.tsv'
        shutil.copyfile(str(prefix) + '_cluster.tsv', table)
    recipe = {'sequence_identity': identity, 'coverage': coverage, 'coverage_mode': 0,
              'alignment_mode': 3, 'sequence_identity_mode': 0, 'cluster_mode': 1,
              'single_step_clustering': True, 'threads': threads, 'executable': executable,
              'fasta_sha256': hashlib.sha256(fasta.read_bytes()).hexdigest()}
    (output / 'sequence_clustering.json').write_text(json.dumps(recipe, indent=2) + '\n')
    return read_clusters(table), recipe


def split_records(records, root, val_fraction=0.01, seed=42, clusters=None, min_val=1, test_fraction=0.01):
    records = [annotate_record(record, root, clusters)
               for record in tqdm(records, desc='Annotating chain clusters', unit='records')]
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, record in enumerate(tqdm(records, desc='Connecting split groups', unit='records')):
        # All NMR models / conformers from one source remain in one split.
        # A multimer joins ALL of its chain clusters. PDB IDs also join separate
        # assembly files or copies of the same entry in different mirror paths.
        keys = ['sequence:' + key for key in record['chain_clusters']]
        keys += ['source:' + (record.get('source') or record['id'])]
        if record.get('pdb_id'):
            keys.append('pdb:' + record['pdb_id'])
        for key in keys:
            if key in owners:
                parents[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    groups = list(groups.values())
    if len(groups) < 3:
        raise ValueError("Train, validation and test require at least three independent connected groups")
    random.Random(seed).shuffle(groups)
    # Reserve one group per remaining split, even if a target is unattainable.
    pending = deque(groups)

    def holdout(target, reserve):
        indices = set()
        while len(indices) < target and len(pending) > reserve:
            indices.update(pending.popleft())
        return indices

    val_indices = holdout(max(min_val, 1, round(len(records) * val_fraction)), 2)
    test_indices = holdout(max(1, round(len(records) * test_fraction)), 1)
    train, val, test = [], [], []
    for i, record in enumerate(records):
        destination = val if i in val_indices else test if i in test_indices else train
        destination.append(record)
    return train, val, test, len(groups)


def write_test_fasta(records, path):
    """Use inference-safe system names and preserve chain order and multiplicity."""
    used = set()
    with path.open('w') as handle:
        for i, record in enumerate(records):
            name = re.sub(r'[^A-Za-z0-9_-]', '_', str(record['id']))
            while name in used:
                name += f'_{i}'
            used.add(name)
            record['fasta_id'] = name
            handle.write(f">{name}\n{':'.join(record['sequences'])}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument('--additional-manifest', type=Path, action='append', default=[],
                        help='Split all structure/DDI/sequence sources together; repeat as needed')
    parser.add_argument("--output", type=Path, help="Default: next to the manifest")
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--test-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    clustering = parser.add_mutually_exclusive_group()
    clustering.add_argument("--clusters", type=Path, help="MMseqs representative<TAB>member table; IDs from sequences.fasta")
    clustering.add_argument('--sequence-identity', type=float,
                            help='Run MMseqs2 at this identity (e.g. 0.3); omission uses exact sequences only')
    parser.add_argument('--coverage', type=float, default=0.8, help='Minimum alignment coverage of both chains')
    parser.add_argument('--threads', type=int, default=8, help='MMseqs2 threads')
    parser.add_argument('--workers', type=int, default=8,
                        help='I/O threads for NPZ sequence reads; use 1 for serial reads (default: 8)')
    parser.add_argument('--mmseqs', default='mmseqs', help='MMseqs2 executable')
    parser.add_argument('--min-val', type=int, default=1, help='Minimum desired validation records, preserving connected groups')
    args = parser.parse_args(argv)
    if not (0 < args.val_fraction and 0 < args.test_fraction and args.val_fraction + args.test_fraction < 1):
        parser.error("--val-fraction and --test-fraction must be positive and sum to less than 1")
    if args.sequence_identity is not None and not 0 < args.sequence_identity <= 1:
        parser.error('--sequence-identity must be in (0, 1]')
    if not 0 < args.coverage <= 1 or min(args.threads, args.workers, args.min_val) < 1:
        parser.error('Require coverage in (0, 1], positive threads/workers and positive min-val')
    records = read_manifests([args.manifest, *args.additional_manifest])
    output = (args.output or args.manifest.parent).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sequences = collect_sequences(records, args.manifest.parent, args.workers)
    fasta = output / 'sequences.fasta'
    fasta.write_text(''.join(f'>{k}\n{s}\n' for k, s in sorted(sequences.items())))
    clusters, recipe = None, None
    if args.sequence_identity is not None:
        clusters, recipe = cluster_sequences(fasta, output, args.sequence_identity, args.coverage,
                                             args.threads, args.mmseqs)
    elif args.clusters:
        clusters = read_clusters(args.clusters)
    train, val, test, groups = split_records(records, args.manifest.parent, args.val_fraction, args.seed,
                                             clusters, args.min_val, args.test_fraction)
    if len(val) < args.min_val:
        raise ValueError(f'Only {len(val)} validation records can be allocated; need {args.min_val}. Use more independent systems.')
    write_test_fasta(test, output / 'test.fasta')
    splits = [('train', train), ('val', val), ('test', test)]
    for name, rows in splits:
        with (output / f"{name}.jsonl").open('w') as handle:
            for row in tqdm(rows, desc=f'Writing {name}', unit='records'):
                normalized = {**row, 'path': relative_record_path(row['path'], output)} if row.get('path') else row
                handle.write(json.dumps(normalized) + '\n')
    with (output / 'chain_map.jsonl').open('w') as handle:
        for name, rows in splits:
            for record in rows:
                for chain, (key, center) in enumerate(zip(record['sequence_keys'], record['chain_clusters'])):
                    handle.write(json.dumps({'structure_id': record['id'], 'pdb_id': record.get('pdb_id'),
                        'source': record.get('source'), 'chain_index': chain,
                        'sequence_key': key, 'cluster_id': center, 'split': name}) + '\n')
    summary = {"train": len(train), "val": len(val), "test": len(test), "groups": groups, "seed": args.seed,
               "grouping": "mmseqs_identity" if recipe else "external_clusters" if clusters is not None else "exact_sequence",
               'clustering': recipe, 'cluster_table': str(args.clusters.resolve()) if args.clusters else
                   str(output / 'sequence_clusters.tsv') if recipe else None,
               'unique_sequences': len(sequences),
               'train_clusters': len({c for r in train for c in r['chain_clusters']}),
               'val_clusters': len({c for r in val for c in r['chain_clusters']}),
               'test_clusters': len({c for r in test for c in r['chain_clusters']}),
               'test_fraction_requested': args.test_fraction,
               "val_fraction_requested": args.val_fraction}
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
