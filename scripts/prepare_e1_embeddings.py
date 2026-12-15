"""Frozen E1 single-sequence or per-chain MSA-context embeddings, with versioned caches."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.data.msa import file_digest, msa_path, read_a3m
from src.data.sequence import clean_sequence, read_fasta, sequence_key

E1_REVISION = '52d959fb87a609d15cf223a485127b29ed5c382a'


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
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='Profluent-Bio/E1-600m')
    parser.add_argument('--revision', default=E1_REVISION)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--msa-dir', type=Path)
    parser.add_argument('--msa-mode', choices=['provided', 'auto', 'single'], default='provided')
    parser.add_argument('--window', type=int, default=4096)
    parser.add_argument('--overlap', type=int, default=256)
    parser.add_argument('--max-homologs', type=int, default=32)
    parser.add_argument('--max-tokens', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard settings')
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
                                           'max_homologs', 'max_tokens', 'seed')}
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
    sequences = {sequence_key(s): s for chains in read_fasta(args.fasta).values() for s in chains}
    jobs = []
    for key, sequence in sorted(sequences.items())[args.shard::args.num_shards]:
        path = msa_path(args.msa_dir, key, args.msa_mode)
        source = {'sequence_sha256': key, 'msa_sha256': file_digest(path), 'recipe_sha256': recipe_digest}
        destination, metadata = args.output / f'{key}.npy', args.output / f'{key}.json'
        if destination.exists():
            if not metadata.exists() or json.loads(metadata.read_text())['source'] != source:
                raise ValueError(f'{key}: stale or unversioned E1 cache; use a new output directory')
            continue
        jobs.append((key, sequence, path, source))
    if not jobs:
        print('All assigned E1 sequences already cached')
        return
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
