"""Startup dataset accounting from manifests/FASTA, without sampling or loading embeddings."""

from collections import Counter
import math
from statistics import median

from src.data.sequence import read_fasta, sequence_key


def _statistics(values):
    if not values:
        return None
    return {'count': len(values), 'min': min(values), 'median': median(values),
            'mean': sum(values) / len(values), 'max': max(values)}


def summarize_dataset(dataset, crop_size):
    if dataset is None:
        return None
    sources, kinds, caches, chain_counts = set(), Counter(), Counter(), []
    sequence_keys, sequence_lengths, observed_lengths = set(), [], []
    targets, structural, sequence_only, crop_count, known_lengths = 0, 0, 0, 0, 0
    missing_observed, unknown_chain_counts = 0, 0
    manifests, recipes = [], {}
    for part in getattr(dataset, 'parts', [dataset]):
        manifests.append(str(part.manifest.resolve()))
        fasta_lengths = None
        for record in part.records:
            has_structure = bool(record.get('path'))
            structural += has_structure
            sequence_only += not has_structure
            kinds[record.get('source_kind', 'structure' if has_structure else 'sequence')] += 1
            negative = any(label.get('label') == 0 for label in record.get('interactions', []))
            weight = float(record.get('structure_weight', float(has_structure and not negative)))
            coordinate_target = has_structure and (weight > 0 if hasattr(dataset, 'parts') else True)
            targets += coordinate_target
            sequences = record.get('sequences')
            keys = record.get('sequence_keys') or ([sequence_key(s) for s in sequences] if sequences else [])
            sequence_keys.update(keys)
            lengths = [len(s) for s in sequences] if sequences else record.get('chain_sequence_lengths')
            if lengths is None and keys:
                # Legacy NPZ manifests keep hashes instead of full sequences.
                # Their preparation/split FASTA provides lengths without opening structure caches.
                if fasta_lengths is None:
                    fasta = part.manifest.parent / 'sequences.fasta'
                    fasta_lengths = ({sequence_key(s): len(s) for chains in read_fasta(fasta).values() for s in chains}
                                     if fasta.exists() else {})
                if all(key in fasta_lengths for key in keys):
                    lengths = [fasta_lengths[key] for key in keys]
            if lengths is not None:
                sequence_lengths.extend(lengths)
                known_lengths += 1
            count = record.get('num_chains', len(lengths) if lengths is not None else None)
            if count is None:
                unknown_chain_counts += 1
            else:
                chain_counts.append(int(count))
            if has_structure:
                sources.add(str((part.manifest.parent / record.get('source', record['path'])).resolve()))
                caches[record.get('cache_format') or record['path'].rsplit('.', 1)[-1]] += 1
                observed = record.get('num_residues')
                if observed is None:
                    missing_observed += 1
                else:
                    observed_lengths.append(int(observed))
                    crop_count += coordinate_target and bool(crop_size and crop_size > 0 and observed > crop_size)
            recipe = record.get('preparation_recipe')
            if recipe is not None:
                key = str(sorted(recipe.items()))
                recipes.setdefault(key, {'recipe': recipe, 'records': 0})['records'] += 1
    return {'records': len(dataset), 'manifests': manifests, 'structure_records': structural,
            'coordinate_target_records': targets, 'sequence_only_records': sequence_only,
            'unique_structure_sources': len(sources), 'source_kinds': dict(sorted(kinds.items())),
            'cache_formats': dict(sorted(caches.items())), 'monomers': sum(n == 1 for n in chain_counts),
            'dimers': sum(n == 2 for n in chain_counts), 'multimers_3plus': sum(n >= 3 for n in chain_counts),
            'records_with_unknown_chain_count': unknown_chain_counts, 'chain_instances': sum(chain_counts),
            'chains_per_record': _statistics(chain_counts), 'unique_chain_sequences': len(sequence_keys),
            'chain_sequence_lengths': _statistics(sequence_lengths), 'records_with_sequence_lengths': known_lengths,
            'observed_ca_per_structure': _statistics(observed_lengths),
            'structures_without_observed_count_metadata': missing_observed,
            'coordinate_targets_above_crop_budget': crop_count, 'preparation_recipes': list(recipes.values())}


def build_dataset_summary(config, train, validation, embedding, world_size, loader):
    accumulate = config.train.accumulate_grad_batches
    sampler = loader.sampler
    sampling = {'configured': config.data.get('sampling', 'auto'), 'sampler': type(sampler).__name__,
                'samples_per_rank': len(sampler)}
    if hasattr(sampler, 'num_clusters'):
        sampling.update(clusters=sampler.num_clusters,
                        draws_per_epoch=sampler.size * world_size,
                        source_balanced=sampler.weights is not None)
    return {'train': summarize_dataset(train, config.data.crop_size),
            'validation': summarize_dataset(validation, config.data.crop_size),
            'crop': {'residues': config.data.crop_size, 'spatial_probability': config.data.spatial_probability,
                     'center_jitter': config.data.center_jitter,
                     'policy': config.data.get('crop_policy', 'legacy'),
                     'sequential_min_residues': config.data.get('sequential_min_residues', 32),
                     'interface_cutoff_angstrom': config.data.get('interface_cutoff_angstrom', 8.0)},
            'generation_validation': {'selection': 'complete_chains',
                                      'max_sequence_residues': config.train.get('validation_max_residues', 512)},
            'embedding': {'enabled': bool(config.model.plm_dim), 'dimension': config.model.plm_dim,
                          'directory': str(config.data.embedding_dir) if config.model.plm_dim else None,
                          'recipe': embedding},
            'batching': {'world_size': world_size, 'per_device_batch_size': config.train.batch_size,
                         'accumulation_steps': accumulate,
                         'nominal_global_batch_size': world_size * config.train.batch_size * accumulate,
                         'train_batches_per_rank': len(loader),
                         'optimizer_steps_per_epoch': math.ceil(len(loader) / accumulate)},
            'source_sampling_weights': dict(config.data.get('source_weights', {})),
            'sampling': sampling,
            'statistics_scope': 'Full dataset records before cropping or distributed/source sampling; '
                                'chain instances include assembly copies and repeated conformers. '
                                'Length statistics use available manifest/FASTA metadata.'}


def print_dataset_summary(summary):
    print('Dataset summary (full records, before cropping/sampling):', flush=True)
    for split in ('train', 'validation'):
        stats = summary[split]
        if stats is None:
            print(f'  {split}: disabled', flush=True)
            continue
        print(f"  {split}: {stats['records']:,} records; {stats['coordinate_target_records']:,} coordinate targets; "
              f"{stats['sequence_only_records']:,} sequence-only; {stats['unique_structure_sources']:,} structure sources", flush=True)
        print(f"    monomer/dimer/3+ chains: {stats['monomers']:,}/{stats['dimers']:,}/{stats['multimers_3plus']:,}; "
              f"{stats['chain_instances']:,} chain instances; {stats['unique_chain_sequences']:,} unique sequences", flush=True)
        for label, key in (('observed CA per structure', 'observed_ca_per_structure'),
                           ('full sequence length per chain', 'chain_sequence_lengths')):
            values = stats[key]
            text = (f"min/median/max={values['min']}/{values['median']:g}/{values['max']} (n={values['count']:,})"
                    if values else 'unavailable in manifest/FASTA metadata')
            print(f'    {label}: {text}', flush=True)
        print(f"    above crop budget: {stats['coordinate_targets_above_crop_budget']:,}; "
              f"sources={stats['source_kinds']}; caches={stats['cache_formats']}", flush=True)
    crop, batching, embedding = summary['crop'], summary['batching'], summary['embedding']
    sampling = summary.get('sampling', {})
    if 'clusters' in sampling:
        print(f"  sampling: {sampling['clusters']:,} chain clusters; "
              f"{sampling['draws_per_epoch']:,} structure draws/epoch; "
              f"source balancing={sampling['source_balanced']}", flush=True)
    print(f"  crop: {crop['residues']} residues; spatial probability={crop['spatial_probability']}; "
          f"center jitter={crop['center_jitter']}", flush=True)
    if embedding['enabled']:
        recipe = embedding['recipe'] or {}
        print(f"  embeddings: {recipe.get('backend', 'unknown')}, {recipe.get('model', 'unknown')}, "
              f"mode={recipe.get('msa_mode', 'unknown')}, dimension={embedding['dimension']}; "
              f"directory={embedding['directory']}", flush=True)
    else:
        print('  embeddings: disabled (plm_dim=0)', flush=True)
    print(f"  batch: {batching['per_device_batch_size']}/device × {batching['world_size']} ranks × "
          f"{batching['accumulation_steps']} accumulation = {batching['nominal_global_batch_size']} nominal global; "
          f"{batching['optimizer_steps_per_epoch']} optimizer steps/epoch", flush=True)
