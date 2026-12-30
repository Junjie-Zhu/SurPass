"""Estimate GPU capacity, or measure a full-step maximum on the target CUDA GPU.

python -m scripts.plan_training --memory-gb 40
python -m scripts.plan_training --memory-gb 40 --probe --output outputs/l40s_capacity.json
Remaining arguments use the same --config and key=value overrides as src.train.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import torch
from omegaconf import OmegaConf

from src.generative import build_generative
from src.model.surpass import SurPass
from src.model.attention import flex_resource_fallbacks
from src.utils.config import load_config
from src.utils.memory import estimate_memory, synthetic_batch
from src.utils.training import EMA, seed_everything


def manifest_stats(path):
    path = Path(path)
    if not path.is_file():
        return {'path': str(path), 'available': False}
    records, maximum = 0, None
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records += 1
                n = row.get('num_residues')
                if n is not None:
                    maximum = max(maximum or 0, n)
    return {'path': str(path), 'available': True, 'records': records, 'max_observed_residues': maximum}


def probe_worker(payload):
    """Each candidate is a fresh process, so OOMs cannot retain graphs or allocator state."""
    config = OmegaConf.create(payload['config'])
    # Allocator APIs require an indexed device (unlike Tensor.to('cuda')).
    device = torch.device('cuda', torch.cuda.current_device())
    seed_everything(config.seed)
    # Apply the budget to the caching allocator too; external CUDA overhead still
    # needs the explicit utilization margin and reserved-byte check below.
    total = torch.cuda.get_device_properties(device).total_memory
    budget = min(payload['budget_bytes'], torch.cuda.mem_get_info(device)[0])
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 1.), device)
    try:
        model = SurPass(**dict(config.model)).to(device)
        ema = EMA(model, config.train.ema_decay)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr,
                                      betas=tuple(config.optimizer.betas), weight_decay=config.optimizer.weight_decay)
        method = build_generative(config.generative, config.losses)
        batch = synthetic_batch(config, payload['batch_size'], device)
        mixed = config.train.precision == 'bfloat16' and config.generative.name != 'beckmann'
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(payload['repeats']):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
                loss, _ = method.loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite probe loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
            method.loss(ema.model, batch)
            # Previews use full chains and can be longer than a training crop.
            if config.train.get('validation_samples', 5) > 0:
                generation_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
                generation_config.data.crop_size = config.train.get('validation_max_residues', 512)
                single = synthetic_batch(generation_config, 1, device)
                method.sample(ema.model, single, steps=1 if config.generative.name == 'beckmann' else 2)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_reserved(device)
        return {'fits': peak <= budget, 'peak_reserved_bytes': peak,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'flex_resource_fallbacks': flex_resource_fallbacks()}
    except torch.cuda.OutOfMemoryError:
        return {'fits': False, 'reason': 'CUDA out of memory'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-gb', type=float, default=40., help='Decimal GB (10^9 bytes), not GiB')
    parser.add_argument('--utilization', type=float, default=.85)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--max-batch-size', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args, overrides = parser.parse_known_args(argv)
    if args.max_batch_size < 1 or args.repeats < 2:
        parser.error('max-batch-size must be positive; repeats must be at least 2')
    config = load_config('train', overrides)
    report = estimate_memory(config, args.memory_gb, args.utilization)
    report['train_manifest'] = manifest_stats(config.data.train_manifest)
    report['val_manifest'] = manifest_stats(config.data.val_manifest) if config.data.val_manifest else None
    count = report['train_manifest'].get('records')
    if count:
        report['uniform_single_gpu_steps_per_epoch'] = math.ceil(
            math.ceil(count / config.train.batch_size) / config.train.accumulate_grad_batches)
        report['step_count_note'] = 'Uniform record sampling only; cluster/source sampling uses loader length in dataset_summary.json.'
    if args.probe:
        if not torch.cuda.is_available():
            parser.error('--probe requires a CUDA GPU; run this command on the L40S node')
        device = torch.device('cuda', torch.cuda.current_device())
        available, total = torch.cuda.mem_get_info(device)
        budget = min(args.memory_gb * 10**9, available) * args.utilization
        report.update(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                      actual_device_bytes=total, probe_budget_bytes=int(budget))
        resolved = OmegaConf.to_container(config, resolve=True)
        trials = []

        def fits(batch_size):
            payload = dict(config=resolved, budget_bytes=int(budget), batch_size=batch_size, repeats=args.repeats)
            code = 'import json,sys; from scripts.plan_training import probe_worker; print(json.dumps(probe_worker(json.load(sys.stdin))))'
            result = subprocess.run([sys.executable, '-c', code], input=json.dumps(payload),
                                    capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
            if result.returncode:
                raise RuntimeError(f'Probe failed (not a handled CUDA OOM): {result.stderr}')
            row = {'batch_size': batch_size, **json.loads(result.stdout.strip().splitlines()[-1])}
            trials.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
            return row['fits']

        low, high = 0, 1
        while fits(high):
            low = high
            if high == args.max_batch_size:
                break
            high = min(2 * high, args.max_batch_size)
        if low != args.max_batch_size:
            while high - low > 1:
                middle = (low + high) // 2
                if fits(middle):
                    low = middle
                else:
                    high = middle
        report.update(probe_max_batch_size=low, probe_hit_search_cap=low == args.max_batch_size,
                      probe_trials=trials,
                      probe_scope='Full synthetic crops: BM JVP, backward, initialized AdamW, EMA, validation. '
                                  'Single GPU; validate real data before a long run.')
    rendered = json.dumps(report, indent=2) + '\n'
    print(rendered, end='')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)


if __name__ == '__main__':
    main()
