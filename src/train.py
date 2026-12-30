"""Train Cα flow matching or a one-step Beckmann map (single device or torchrun)."""

import json
from contextlib import nullcontext

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.data.collate import collate_samples
from src.data.cropping import CROP_POLICY
from src.data.mixed import MixedDataset
from src.data.dataset import StructureDataset
from src.data.validation import check_disjoint
from src.data.sequence import embedding_recipe
from src.data.sampling import make_train_sampler
from src.generative import build_generative
from src.model.surpass import SurPass
from src.objective import TrainingObjective
from src.utils.config import load_config
from src.utils.experiment_logging import WandbLogger
from src.utils.dataset_summary import build_dataset_summary, print_dataset_summary
from src.utils.validation_samples import save_validation_samples
from src.utils.training import EMA, atomic_save, restore_rng, rng_state, seed_everything, setup_device, to_device, prepare_output_dir


def reduce_terms(terms, total_count, world_size, device):
    keys = sorted(terms)
    if world_size > 1:
        all_keys = [None] * world_size
        dist.all_gather_object(all_keys, keys)
        keys = sorted(set(k for group in all_keys for k in group))
    if not keys:
        return {}
    values = torch.stack([torch.as_tensor(terms.get(k, 0.), dtype=torch.float64, device=device) for k in keys])
    if world_size > 1:
        dist.all_reduce(values)
    return {k: float(v / total_count.clamp_min(1)) for k, v in zip(keys, values)}


def make_dataset(config, manifest, augment):
    additional = [config.data.get('ddi_manifest'), config.data.get('sequence_manifest')] if augment else []
    kwargs = dict(embedding_dir=config.data.embedding_dir, plm_dim=config.model.plm_dim,
                  crop_size=config.data.crop_size, spatial_probability=config.data.spatial_probability,
                  center_jitter=config.data.center_jitter, augment=augment, seed=config.seed,
                  crop_policy=config.data.get('crop_policy', 'legacy'),
                  sequential_min_residues=config.data.get('sequential_min_residues', 32),
                  interface_cutoff_angstrom=config.data.get('interface_cutoff_angstrom', 8.0))
    mode = config.data.get('dataset', 'mixed')
    if mode not in {'structure', 'mixed'}:
        raise ValueError('data.dataset must be structure or mixed')
    if mode == 'structure':
        if any(additional):
            raise ValueError('Additional annotation manifests require data.dataset=mixed')
        return StructureDataset(manifest, **kwargs)
    return MixedDataset(manifest, additional_manifests=additional,
                        sequence_max_length=config.data.get('sequence_max_length', 2048), **kwargs)



def _check_resume(config, saved):
    if saved['generative']['name'] == 'beckmann' and 'boundary_diagonal_probability' not in saved['generative']:
        raise ValueError('This BM checkpoint predates Algorithm 2 time sampling; start a fresh run or resume with its original code')
    if saved.get('coordinate_units') != 'angstrom':
        raise ValueError('Resume requires an angstrom v3 checkpoint; start a fresh run for legacy nm recipes')
    # The runtime backend does not change model weights.
    config = {**config, 'model': {**config['model'], 'attention_backend': config['model'].get('attention_backend', 'auto')}}
    saved = {**saved, 'model': {**saved['model'], 'attention_backend': saved['model'].get('attention_backend', 'auto')}}
    for recipe in (config, saved):
        recipe['model'].setdefault('coordinate_scale_angstrom', 16.0)
        # Older recipes implicitly disabled local backbone supervision.
        recipe['losses'] = {'bond_weight': 0., 'chirality_weight': 0., **recipe.get('losses', {})}
        if recipe['generative']['name'] == 'beckmann':
            # Missing in older recipes means the same raw-transport baseline.
            recipe['generative'] = {**recipe['generative']}
            recipe['generative'].setdefault('remove_transport_rigid_motion', False)
    for key in ("model", "generative", "optimizer", "seed", "data", "auxiliary", "losses"):
        if config.get(key) != saved.get(key):
            raise ValueError(f"Resume requires unchanged {key} settings; use the checkpoint's config.yaml")
    for key in ("batch_size", "accumulate_grad_batches", "ema_decay", "precision", "gradient_clip"):
        if config["train"][key] != saved["train"][key]:
            raise ValueError(f"Resume requires unchanged train.{key}")


def _run(config, tracker):
    device, rank, world_size = setup_device(config.device)
    seed_everything(config.seed + rank)
    if config.train.epochs < 1 or config.train.batch_size < 1 or config.train.accumulate_grad_batches < 1:
        raise ValueError("epochs, batch_size, and accumulate_grad_batches must be positive")
    if config.train.precision not in {"float32", "bfloat16"}:
        raise ValueError("precision must be float32 or bfloat16")
    is_beckmann = config.generative.name == "beckmann"
    if (is_beckmann and config.get('losses', {}).get('bm_balance_gradients', False)
            and world_size > 1 and config.data.get('dataset', 'mixed') != 'structure'):
        raise ValueError('Distributed BM gradient balancing requires data.dataset=structure so every rank has structure targets')
    mixed_precision = config.train.precision == "bfloat16" and device.type == "cuda" and not is_beckmann
    if rank == 0 and is_beckmann and config.train.precision != "float32":
        print("Beckmann training uses float32 for the JVP and stopped targets.", flush=True)
    if config.get('coordinate_units') != 'angstrom':
        raise ValueError('coordinate_units must be angstrom')
    if config.data.get('crop_policy') != CROP_POLICY:
        raise ValueError(f'This recipe predates the new crops; start a fresh run with data.crop_policy={CROP_POLICY}')
    output = prepare_output_dir(config, rank, world_size)
    plm_recipe = embedding_recipe(config.data.embedding_dir, config.data.get('embedding_backend', 'e1')) if config.model.plm_dim else None
    train_dataset = make_dataset(config, config.data.train_manifest, augment=True)
    supervision = {f'{task}_labels': 0 for task in ('interaction', 'idr', 'interface', 'quality')}
    train_sampler = make_train_sampler(train_dataset, config.data.get('sampling', 'auto'),
                                       dict(config.data.get('source_weights', {})), config.seed, rank, world_size)
    loader_generator = torch.Generator()
    loader = DataLoader(train_dataset, batch_size=config.train.batch_size, sampler=train_sampler,
                        shuffle=train_sampler is None, num_workers=config.data.num_workers,
                        pin_memory=device.type == "cuda", collate_fn=collate_samples, generator=loader_generator)
    validation, val_dataset = None, None
    if config.data.val_manifest:
        val_dataset = make_dataset(config, config.data.val_manifest, augment=False)
        if config.data.get('check_sequence_overlap', True):
            check_disjoint(train_dataset, val_dataset)
        # No repeated validation examples when the count is not divisible by world size.
        validation = DataLoader(Subset(val_dataset, list(range(rank, len(val_dataset), world_size))),
                                batch_size=config.train.batch_size, num_workers=config.data.num_workers,
                                collate_fn=collate_samples, pin_memory=device.type == "cuda")
    if rank == 0:
        summary = build_dataset_summary(config, train_dataset, val_dataset, plm_recipe, world_size, loader)
        (output / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print_dataset_summary(summary)
    model_options = dict(config.model)
    model_options.setdefault('coordinate_scale_angstrom', 16.0)
    core = SurPass(**model_options).to(device)
    method = build_generative(config.generative, config.get('losses'))
    optimizer = torch.optim.AdamW(core.parameters(), lr=config.optimizer.lr,
                                  betas=tuple(config.optimizer.betas), weight_decay=config.optimizer.weight_decay)

    def schedule(step):
        warmup = config.optimizer.warmup_steps
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        return config.optimizer.decay_factor ** ((step - warmup) // config.optimizer.decay_every)

    if config.optimizer.decay_every < 1:
        raise ValueError("optimizer.decay_every must be positive")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = EMA(core, config.train.ema_decay)
    start_epoch, global_step = 0, 0
    saved_wandb_id = None
    resolved = OmegaConf.to_container(config, resolve=True)
    if config.resume:
        checkpoint = torch.load(config.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "surpass_ca_v3":
            raise ValueError("Expected an angstrom SurPass v3 checkpoint; legacy nm checkpoints require their original code")
        if "optimizer" not in checkpoint:
            raise ValueError("Inference-only checkpoint. Resume training from last.pt")
        _check_resume(resolved, checkpoint["config"])
        if checkpoint.get('embedding_recipe') != plm_recipe:
            raise ValueError('Resume requires the original embedding recipe')
        core.load_state_dict(checkpoint["model"])
        ema.model.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, global_step = checkpoint["epoch"] + 1, checkpoint["global_step"]
        states = checkpoint["rng_states"]
        if len(states) != world_size:
            raise ValueError("Resume requires the original distributed world size")
        restore_rng(states[rank])
        supervision = checkpoint.get('supervision', supervision)
        saved_wandb_id = checkpoint.get('wandb_run_id')
        del checkpoint
    objective = TrainingObjective(core, method, config.get('auxiliary'))
    model = DistributedDataParallel(objective, device_ids=[device.index] if device.type == "cuda" else None,
                                    broadcast_buffers=False, find_unused_parameters=True) if world_size > 1 else objective
    validation_objective = TrainingObjective(ema.model, method, config.get('auxiliary'))
    if rank == 0:
        logging_rng = rng_state()
        try:
            tracker.start(config, output, saved_wandb_id)
        finally:
            restore_rng(logging_rng)
        if tracker.run is not None:
            tracker.run.summary.update({'parameters': sum(p.numel() for p in core.parameters()),
                                        'train_records': len(train_dataset),
                                        'effective_batch_size': config.train.batch_size * world_size * config.train.accumulate_grad_batches})
        OmegaConf.save(config, output / "config.yaml")
        print(f"Run directory: {output}", flush=True)
        print(f"{config.generative.name}: {sum(p.numel() for p in core.parameters()):,} parameters; "
              f"{len(train_dataset)} training models; device={device}; ranks={world_size}; "
              f"attention={core.attention_backend}" +
              (f' (BM loss: explicit; transport rigid-motion removal: {method.remove_transport_rigid_motion})'
               if is_beckmann else ''), flush=True)
    accumulate = config.train.accumulate_grad_batches
    for epoch in range(start_epoch, config.train.epochs):
        train_dataset.set_epoch(epoch)
        loader_generator.manual_seed(config.seed + epoch)
        if train_sampler:
            train_sampler.set_epoch(epoch)
        model.train()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        components, train_terms = {}, {}
        label_counts = torch.zeros(len(supervision), dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{config.train.epochs}", disable=rank != 0)
        for index, batch in enumerate(progress):
            batch = to_device(batch, device)
            update = (index + 1) % accumulate == 0 or index + 1 == len(loader)
            group_size = min(accumulate, len(loader) - (index // accumulate) * accumulate)
            sync_context = model.no_sync() if world_size > 1 and not update else nullcontext()
            with sync_context:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                    loss, components = model(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {index}")
                (loss / group_size).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(core.parameters(), config.train.gradient_clip, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(core)
                global_step += 1
                if rank == 0 and global_step % tracker.log_every == 0:
                    tracker.log({"train_step/loss_rank0": loss.detach().item(),
                                 "lr": scheduler.get_last_lr()[0], "epoch": epoch + 1,
                                 **{f"train_step/{k}_rank0": v.detach().item() for k, v in components.items()
                                    if not k.startswith("labels_")}}, global_step)
            totals[0] += loss.detach().double() * len(batch["mask"])
            totals[1] += len(batch["mask"])
            for key, value in components.items():
                if not key.startswith('labels_'):
                    train_terms[key] = train_terms.get(key, 0) + value.detach().double() * len(batch['mask'])
            for position, key in enumerate(supervision):
                label_counts[position] += components.get('labels_' + key.removesuffix('_labels'), 0)
            if rank == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}", **{k: f"{v.item():.4f}" for k, v in components.items()
                                                                 if not k.startswith('labels_')})
        if world_size > 1:
            dist.all_reduce(totals)
            dist.all_reduce(label_counts)
        for key, count in zip(supervision, label_counts.tolist()):
            supervision[key] += count
        train_loss = (totals[0] / totals[1]).item()
        train_terms = reduce_terms(train_terms, totals[1], world_size, device)
        val_terms = {}
        val_loss = None
        if validation is not None:
            ema.model.eval()
            val_totals = torch.zeros(2, dtype=torch.float64, device=device)
            # Fixed validation noise; restore the training RNG afterward.
            state = rng_state()
            seed_everything(config.seed + 100000 + rank)
            with torch.no_grad():
                for batch in validation:
                    batch = to_device(batch, device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                        loss, components = validation_objective(batch)
                    val_totals[0] += loss.double() * len(batch["mask"])
                    val_totals[1] += len(batch["mask"])
                    for key, value in components.items():
                        if not key.startswith('labels_'):
                            val_terms[key] = val_terms.get(key, 0) + value.detach().double() * len(batch['mask'])
            restore_rng(state)
            if world_size > 1:
                dist.all_reduce(val_totals)
            val_loss = (val_totals[0] / val_totals[1]).item()
            val_terms = reduce_terms(val_terms, val_totals[1], world_size, device)
        checkpoint_round = ((config.train.checkpoint_every > 0 and (epoch + 1) % config.train.checkpoint_every == 0)
                            or epoch + 1 == config.train.epochs)
        if rank == 0 and checkpoint_round:
            pairs = save_validation_samples(ema.model, method, val_dataset, output, epoch + 1, device,
                                             count=config.train.get('validation_samples', 5),
                                             steps=config.train.get('validation_sample_steps'), seed=config.seed,
                                             max_residues=config.train.get('validation_max_residues', 512))
            print(f'Saved {len(pairs)} validation GT/generated pairs for epoch {epoch + 1}', flush=True)
        local_state = rng_state()
        states = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(states, local_state)
        else:
            states[0] = local_state
        if rank == 0:
            metrics = {"epoch": epoch + 1, "step": global_step, "train_loss": train_loss,
                       "val_loss": val_loss, "train_terms": train_terms, "val_terms": val_terms,
                       "lr": scheduler.get_last_lr()[0]}
            with (output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            tracker.log({"epoch": epoch + 1, "train/loss": train_loss,
                         **({"validation/loss": val_loss} if val_loss is not None else {}),
                         **{f"train/{k}": v for k, v in train_terms.items()},
                         **{f"validation/{k}": v for k, v in val_terms.items()},
                         "lr": metrics["lr"],
                         **({"gpu/peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
                            if device.type == "cuda" else {})}, global_step)
            if checkpoint_round:
                payload = {"format": "surpass_ca_v3", "config": resolved, "model": core.state_dict(),
                           "ema": ema.model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "epoch": epoch, "global_step": global_step,
                           "rng_states": states, "supervision": supervision, 'embedding_recipe': plm_recipe,
                           'wandb_run_id': tracker.run_id or saved_wandb_id}
                atomic_save(payload, output / "last.pt")
                snapshot = {key: payload[key] for key in (
                    "format", "config", "ema", "epoch", "global_step", "supervision", "embedding_recipe")}
                atomic_save(snapshot, output / f"epoch_{epoch + 1:04d}.pt")
        if world_size > 1:
            dist.barrier()


def run(config):
    tracker = WandbLogger()
    exit_code = 0
    try:
        return _run(config, tracker)
    except BaseException:
        exit_code = 1
        raise
    finally:
        tracker.finish(exit_code)
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    run(load_config("train", argv))


if __name__ == "__main__":
    main()
