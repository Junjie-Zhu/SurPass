"""Split connected groups of structures sharing a sequence (or an external sequence cluster)."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.sequence import sequence_key, clean_sequence
from src.data.cache import load_structure


def record_sequences(record, root):
    if record.get('path'):
        return record.get('sequences') or load_structure(record, root)['sequences'].tolist()
    return [clean_sequence(s) for s in record['sequences']]


def split_records(records, root, val_fraction=0.01, seed=42, clusters=None, min_val=1):
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, record in enumerate(records):
        keys = [sequence_key(sequence) for sequence in record_sequences(record, root)]
        if clusters is not None:
            missing = set(keys) - clusters.keys()
            if missing:
                raise ValueError(f"Cluster table is missing {len(missing)} sequences in {record['id']}")
            keys = [clusters[key] for key in keys]
        # All NMR models / conformers from one source remain in one split.
        keys = ["sequence:" + key for key in keys] + ["source:" + record.get("source", record["id"])]
        for key in keys:
            if key in owners:
                parents[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    groups = list(groups.values())
    if len(groups) < 2:
        raise ValueError("All structures form one connected sequence group; provide a separate validation dataset")
    random.Random(seed).shuffle(groups)
    target, count, val_indices = max(min_val, 1, round(len(records) * val_fraction)), 0, set()
    for group in groups[:-1]:
        if count >= target:
            break
        val_indices.update(group)
        count += len(group)
    train = [r for i, r in enumerate(records) if i not in val_indices]
    val = [r for i, r in enumerate(records) if i in val_indices]
    return train, val, len(groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument('--additional-manifest', type=Path, action='append', default=[],
                        help='Split all structure/DDI/sequence sources together; repeat as needed')
    parser.add_argument("--output", type=Path, help="Default: next to the manifest")
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clusters", type=Path, help="Optional MMseqs representative<TAB>member table; IDs from sequences.fasta")
    parser.add_argument('--min-val', type=int, default=1, help='Minimum desired validation records, preserving connected groups')
    args = parser.parse_args(argv)
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    records = []
    for manifest in [args.manifest, *args.additional_manifest]:
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('path'):
                row['path'] = str((manifest.parent / row['path']).resolve())
            records.append(row)
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Manifest IDs must be unique across sources')
    clusters = None
    if args.clusters:
        clusters = {}
        for line in args.clusters.read_text().splitlines():
            if line.strip():
                representative, member = line.split()
                if member in clusters and clusters[member] != representative:
                    raise ValueError(f"Conflicting clusters for {member}")
                clusters[member] = representative
                clusters.setdefault(representative, representative)
    train, val, groups = split_records(records, args.manifest.parent, args.val_fraction, args.seed, clusters, args.min_val)
    if len(val) < args.min_val:
        raise ValueError(f'Only {len(val)} validation records can be allocated; need {args.min_val}. Use more independent systems.')
    output = args.output or args.manifest.parent
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val)]:
        normalized = [{**r, 'path': os.path.relpath(r['path'], output.resolve())} if r.get('path') else r for r in rows]
        (output / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in normalized))
    sequences = {sequence_key(s): s for r in records for s in record_sequences(r, args.manifest.parent)}
    (output / 'sequences.fasta').write_text(''.join(f'>{k}\n{s}\n' for k, s in sorted(sequences.items())))
    summary = {"train": len(train), "val": len(val), "groups": groups, "seed": args.seed,
               "grouping": "external_clusters" if clusters else "exact_sequence",
               "val_fraction_requested": args.val_fraction}
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
