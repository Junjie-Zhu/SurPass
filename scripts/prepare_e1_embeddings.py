"""Frozen E1 single-sequence or per-chain MSA-context embeddings, with versioned caches."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from src.utils.progress import tqdm

from src.data.msa import file_digest, msa_path, read_a3m
from src.data.sequence import clean_sequence, read_fasta, sequence_key
from src.data.quality import DEFAULT_MIN_SEQUENCE_LENGTH, DEFAULT_MAX_SEQUENCE_LENGTH, filter_structure
from src.data.cache import load_structure

E1_REVISION = '52d959fb87a609d15cf223a485127b29ed5c382a'
SEQUENCE_KEY_PATTERN = re.compile(r'[0-9a-f]{64}\Z')


def io_results(function, tasks, workers):
    """Bound I/O in flight; no model copies or CUDA work in these threads."""
    if workers == 1:
        yield from map(function, tasks)
        return
    tasks = iter(tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending, exhausted = set(), False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2 * workers:
                try:
                    task = next(tasks)
                except StopIteration:
                    exhausted = True
                else:
                    pending.add(pool.submit(function, task))
            if pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()


def prepared_sequence_keys(row, minimum, maximum):
    """Recognize targets already filtered by the known preparation recipe.

    This trusts preparation metadata, not current coordinate-file contents.
    Unknown recipes or tighter requested filters require a coordinate audit.
    """
    recipe = row.get('preparation_recipe')
    if (row.get('source_kind') != 'structure' or not isinstance(recipe, dict)
            or recipe.get('version') != 2 or recipe.get('backend') not in {'atomworks', 'legacy'}
            or row.get('structure_backend') != recipe['backend']):
        return None
    low, high = recipe.get('min_sequence_length'), recipe.get('max_sequence_length')
    residues, chains = row.get('num_residues'), row.get('num_chains')
    keys = row.get('sequence_keys')
    if (any(type(value) is not int for value in (low, high, residues, chains))
            or not minimum <= low <= high <= maximum or chains < 1
            or residues < chains * max(2, low) or residues > chains * high
            or not isinstance(keys, list) or len(keys) != chains
            or any(not isinstance(key, str) or not SEQUENCE_KEY_PATTERN.fullmatch(key) for key in keys)):
        return None
    # NPY manifests also carry sequences: check their hashes without touching
    # coordinate arrays. NPZ manifests already carry the same sequence hashes.
    if 'sequences' in row:
        sequences = row['sequences']
        if (not isinstance(sequences, list) or len(sequences) != chains
                or any(not isinstance(sequence, str) or not low <= len(sequence) <= high
                       or set(sequence) == {'X'} or sequence_key(sequence) != key
                       for sequence, key in zip(sequences, keys))):
            return None
    return keys


def validate_coordinate_target(row, root, minimum, maximum):
    try:
        arrays = load_structure(row, root)
        filtered, dropped = filter_structure(arrays, minimum, maximum,
                                             max(1, len(arrays['coords']), sum(map(len, arrays['sequences']))))
        if filtered is None or dropped or len(filtered['coords']) != len(arrays['coords']):
            raise ValueError('invalid/empty structure target; rerun preparation before embedding')
        return [sequence_key(sequence) for sequence in filtered['sequences'].tolist()]
    except Exception as error:
        raise ValueError(f'{row.get("id", row.get("path", "unknown"))}: {error}') from error


def manifest_sequence_keys(manifest, minimum, maximum, workers=16, validation='auto'):
    allowed = set()
    counts = {'metadata_models': 0, 'coordinate_models': 0}
    with Path(manifest).open() as handle, tqdm(desc='Validating structure manifest', unit='models') as progress:
        def coordinate_jobs():
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise ValueError(f'{manifest}:{number}: invalid JSON') from error
                if not isinstance(row, dict):
                    raise ValueError(f'{manifest}:{number}: expected a structure record')
                keys = prepared_sequence_keys(row, minimum, maximum) if validation == 'auto' else None
                if keys is None:
                    yield row
                else:
                    allowed.update(keys)
                    counts['metadata_models'] += 1
                    progress.update()
        validate = partial(validate_coordinate_target, root=Path(manifest).parent,
                           minimum=minimum, maximum=maximum)
        for keys in io_results(validate, coordinate_jobs(), workers):
            allowed.update(keys)
            counts['coordinate_models'] += 1
            progress.update()
    if not allowed:
        raise ValueError('Prepared manifest has no usable structure sequences; rerun preparation')
    print(f'Manifest validation: {counts["metadata_models"]} models from preparation metadata; '
          f'{counts["coordinate_models"]} coordinate caches read; {len(allowed)} unique sequences.', flush=True)
    return allowed, counts


def embedding_cache_names(output):
    names = set()
    with os.scandir(output) as entries, tqdm(desc='Scanning embedding cache', unit='entries') as progress:
        for entry in entries:
            stem, suffix = os.path.splitext(entry.name)
            if suffix in {'.npy', '.json'} and SEQUENCE_KEY_PATTERN.fullmatch(stem):
                if not entry.is_file():
                    raise ValueError(f'{entry.path}: expected an embedding cache file')
                names.add(entry.name)
            progress.update()
    return names


def plan_embedding_job(item, msa_dir, msa_mode, recipe_digest, output, cached):
    key, sequence = item
    path = msa_path(msa_dir, key, msa_mode)
    source = {'sequence_sha256': key, 'msa_sha256': file_digest(path), 'recipe_sha256': recipe_digest}
    if f'{key}.npy' in cached:
        if f'{key}.json' not in cached or json.loads((output / f'{key}.json').read_text()).get('source') != source:
            raise ValueError(f'{key}: stale or unversioned E1 cache; use a new output directory')
        return None
    return key, sequence, path, source


def load_e1(model_name, revision, device):
    from E1.batch_preparer import E1BatchPreparer
    from E1.modeling import E1ForMaskedLM

    kwargs = {} if Path(model_name).is_dir() else {'revision': revision}
    model = E1ForMaskedLM.from_pretrained(model_name, **kwargs).to(device).eval()
    model.requires_grad_(False)
    preparer = E1BatchPreparer()

    @torch.no_grad()
    def encode(query, homologs):
        # E1's block-causal context precedes the final query sequence.
        text = ','.join([*homologs, query])
        batch = preparer.get_batch_kwargs([text], device=device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                            enabled=torch.device(device).type == 'cuda'):
            out = model(**{k: batch[k] for k in ('input_ids', 'within_seq_position_ids',
                                                'global_position_ids', 'sequence_ids')},
                        past_key_values=None, use_cache=False, output_attentions=False, output_hidden_states=False)
        selector = batch['sequence_ids'][0] == batch['sequence_ids'][0].max()
        selector = selector & ~preparer.get_boundary_token_mask(batch['input_ids'])[0]
        result = out.embeddings[0, selector].float().cpu().numpy()
        if result.shape != (len(query), model.config.hidden_size):
            raise ValueError('E1 query selector returned the wrong residue count')
        return result
    return encode


def encode_with_context(sequence, homologs, encode, window=4096, overlap=256,
                        max_homologs=32, max_tokens=16384, seed=42, require_context=False):
    if not 0 <= overlap < window or window > 8190 or max_tokens < window + 2 or max_tokens > 65536:
        raise ValueError('Require overlap < window <=8190 and window+2 <= max_tokens <=65536')
    if not 0 <= max_homologs <= 511:
        raise ValueError('max_homologs must be between 0 and 511')
    random = np.random.default_rng(seed + int(sequence_key(sequence)[:8], 16))
    order = random.permutation(len(homologs)).tolist()
    count, result = np.zeros(len(sequence), dtype=np.float32), None
    for start in range(0, len(sequence), window - overlap):
        stop = min(start + window, len(sequence))
        query = sequence[start:stop]
        context, budget = [], max_tokens - len(query) - 2
        for i in order:
            if len(context) >= max_homologs:
                break
            homolog = homologs[i][start:stop].replace('-', '')
            if not homolog:
                continue
            homolog = clean_sequence(homolog)
            if homolog in context or len(homolog) + 2 > budget:
                continue
            context.append(homolog)
            budget -= len(homolog) + 2
        if require_context and not context:
            raise ValueError(f'No MSA context fits query window {start}:{stop}; increase --max-tokens or use auto/single mode')
        output = encode(query, context)
        if output.ndim != 2 or len(output) != len(query) or not np.isfinite(output).all():
            raise ValueError('Invalid E1 embedding shape/values')
        if result is None:
            result = np.zeros((len(sequence), output.shape[-1]), dtype=np.float32)
        result[start:stop] += output
        count[start:stop] += 1
        if stop == len(sequence):
            break
    return result / count[:, None]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fasta', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, help='Validate prepared structure targets and embed only their sequences')
    parser.add_argument('--manifest-validation', choices=['auto', 'full'], default='auto',
                        help='auto: reuse known preparation validation metadata; full: reread every coordinate cache')
    parser.add_argument('--workers', '--preprocess-workers', dest='workers', type=int, default=16,
                        help='I/O threads for validation and cache checks (default 16); GPU inference stays sequential')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='Profluent-Bio/E1-600m')
    parser.add_argument('--revision', default=E1_REVISION)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--msa-dir', type=Path)
    parser.add_argument('--msa-mode', choices=['provided', 'auto', 'single'], default='provided')
    parser.add_argument('--window', type=int, default=2048)
    parser.add_argument('--min-sequence-length', type=int, default=DEFAULT_MIN_SEQUENCE_LENGTH)
    parser.add_argument('--max-sequence-length', type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    parser.add_argument('--overlap', type=int, default=256)
    parser.add_argument('--max-homologs', type=int, default=32)
    parser.add_argument('--max-tokens', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard settings')
    if not 1 <= args.min_sequence_length <= args.max_sequence_length:
        parser.error('Require 1 <= min-sequence-length <= max-sequence-length')
    if not 0 <= args.overlap < args.window or args.window > 8190 or not args.window + 2 <= args.max_tokens <= 65536:
        parser.error('Require overlap < window <=8190 and window+2 <= max-tokens <=65536')
    if not 0 <= args.max_homologs <= 511:
        parser.error('max-homologs must be between 0 and 511')
    if args.msa_mode == 'provided' and not args.msa_dir:
        parser.error('--msa-dir is required in provided mode; use --msa-mode single explicitly for no MSA')
    if args.msa_mode == 'provided' and args.max_homologs < 1:
        parser.error('provided mode requires --max-homologs >=1')
    args.output.mkdir(parents=True, exist_ok=True)
    recipe = {k: getattr(args, k) for k in ('model', 'revision', 'msa_mode', 'window', 'overlap',
                                           'max_homologs', 'max_tokens', 'seed', 'min_sequence_length', 'max_sequence_length')}
    recipe.update(backend='e1', dtype='float16', layer='final', format='surpass_e1_v1')
    recipe_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    with (args.output / 'embedding_config.json').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        existing = handle.read()
        if existing and json.loads(existing) != recipe:
            raise ValueError('Embedding directory contains another recipe; choose a fresh directory')
        if not existing:
            json.dump(recipe, handle, indent=2)
            handle.flush()
    allowed, manifest_counts = None, None
    if args.manifest:
        allowed, manifest_counts = manifest_sequence_keys(args.manifest, args.min_sequence_length,
            args.max_sequence_length, workers=args.workers, validation=args.manifest_validation)
    rejected, sequences = [], {}
    print(f'Reading FASTA: {args.fasta}', flush=True)
    records = read_fasta(args.fasta, skip_invalid=True, rejected=rejected)
    for name, chains in tqdm(records.items(), desc='Selecting E1 sequences', unit='records'):
        for chain, sequence in enumerate(chains):
            key = sequence_key(sequence)
            reason = ('sequence_length_out_of_range' if not args.min_sequence_length <= len(sequence) <= args.max_sequence_length
                      else 'unknown_only_sequence' if set(sequence) == {'X'}
                      else 'not_in_structure_manifest' if allowed is not None and key not in allowed else None)
            if reason:
                rejected.append({'id': name, 'chain': chain, 'sequence_length': len(sequence), 'reason': reason})
            else:
                sequences[key] = sequence
    del records
    report = args.output / f'rejected_sequences_shard_{args.shard:04d}.jsonl'
    report.write_text(''.join(json.dumps(row) + '\n' for row in rejected))
    if allowed is not None and allowed - sequences.keys():
        raise ValueError('FASTA is missing required structure sequences; regenerate it by preparation/splitting')
    if not sequences:
        raise SystemExit(f'No usable E1 sequences after filtering; see {report}')
    print(f'E1 sequence selection: {len(sequences)} unique retained; {len(rejected)} rejected; '
          f'length {args.min_sequence_length}–{args.max_sequence_length} inclusive')
    cached = embedding_cache_names(args.output)
    assigned = sorted(sequences.items())[args.shard::args.num_shards]
    plan = partial(plan_embedding_job, msa_dir=args.msa_dir, msa_mode=args.msa_mode,
                   recipe_digest=recipe_digest, output=args.output, cached=cached)
    jobs = []
    # A fresh single-sequence run has no file I/O to parallelize here.
    plan_workers = 1 if args.msa_mode == 'single' and not any(name.endswith('.npy') for name in cached) else args.workers
    for job in tqdm(io_results(plan, assigned, plan_workers), total=len(assigned),
                    desc='Checking E1 cache', unit='sequences'):
        if job is not None:
            jobs.append(job)
    jobs.sort(key=lambda job: job[0])
    summary = {'manifest_validation': args.manifest_validation, 'manifest_models': manifest_counts,
               'io_workers': args.workers, 'retained_sequences': len(sequences), 'rejected_sequences': len(rejected),
               'assigned_sequences': len(assigned), 'cached_sequences': len(assigned) - len(jobs),
               'pending_sequences': len(jobs)}
    (args.output / f'embedding_preparation_shard_{args.shard:04d}.json').write_text(
        json.dumps(summary, indent=2) + '\n')
    if not jobs:
        print('All assigned E1 sequences already cached')
        return
    print(f'Loading E1 model on {args.device}; {len(jobs)} sequences pending.', flush=True)
    encode = load_e1(args.model, args.revision, args.device)
    dimension = None
    for key, sequence, path, source in tqdm(jobs, desc=f'Profluent-E1 {args.msa_mode} embeddings'):
        homologs = read_a3m(path, sequence) if path else []
        if args.msa_mode == 'provided' and not homologs:
            raise ValueError(f'{path}: provided MSA has no distinct homologs')
        matrix = encode_with_context(sequence, homologs, encode, args.window, args.overlap,
                                     args.max_homologs, args.max_tokens, args.seed, args.msa_mode == 'provided')
        dimension = matrix.shape[-1]
        with np.errstate(over='raise', invalid='raise'):
            matrix = matrix.astype(np.float16)
        temporary = args.output / f'{key}.{args.shard}.tmp'
        with temporary.open('wb') as handle:
            np.save(handle, matrix, allow_pickle=False)
        info = {'source': source, 'shape': list(matrix.shape), 'available_homologs': len(homologs)}
        (args.output / f'{key}.json').write_text(json.dumps(info, indent=2) + '\n')
        temporary.replace(args.output / f'{key}.npy')
    print(f'Cached {len(jobs)} sequences; model.plm_dim={dimension}; final-layer E1 features only')


if __name__ == '__main__':
    main()
