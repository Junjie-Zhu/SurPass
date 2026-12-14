"""Train Cα flow matching or a one-step Beckmann map (single device or torchrun)."""

import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm.auto import tqdm

from src.data.collate import collate_samples
from src.data.mixed import MixedDataset
from src.data.validation import check_disjoint
from src.data.sequence import embedding_recipe
from src.data.sampling import SourceSampler
from src.generative import build_generative
from src.model.surpass import SurPass
from src.objective import TrainingObjective
from src.utils.config import load_config
from src.utils.training import EMA, atomic_save, restore_rng, rng_state, seed_everything, setup_device, to_device


def make_dataset(config, manifest, augment):
    additional = [config.data.get('ddi_manifest'), config.data.get('sequence_manifest')] if augment else []
    return MixedDataset(manifest, additional_manifests=additional,
                            sequence_max_length=config.data.get('sequence_max_length', 2048),
                            embedding_dir=config.data.embedding_dir, plm_dim=config.model.plm_dim,
                            crop_size=config.data.crop_size, spatial_probability=config.data.spatial_probability,
                            center_jitter=config.data.center_jitter, augment=augment, seed=config.seed)


def _check_resume(config, saved):
    # Older v2 checkpoints predate the runtime backend setting; no weights changed.
    config = {**config, 'model': {**config['model'], 'attention_backend': config['model'].get('attention_backend', 'auto')}}
    saved = {**saved, 'model': {**saved['model'], 'attention_backend': saved['model'].get('attention_backend', 'auto')}}
    for key in ("model", "generative", "optimizer", "seed", "data", "auxiliary"):
        if config[key] != saved[key]:
            raise ValueError(f"Resume requires unchanged {key} settings; use the checkpoint's config.yaml")
    for key in ("batch_size", "accumulate_grad_batches", "ema_decay", "precision", "gradient_clip"):
        if config["train"][key] != saved["train"][key]:
            raise ValueError(f"Resume requires unchanged train.{key}")


def run(config):
    device, rank, world_size = setup_device(config.device)
    seed_everything(config.seed + rank)
    if config.train.epochs < 1 or config.train.batch_size < 1 or config.train.accumulate_grad_batches < 1:
        raise ValueError("epochs, batch_size, and accumulate_grad_batches must be positive")
    if config.train.precision not in {"float32", "bfloat16"}:
        raise ValueError("precision must be float32 or bfloat16")
    is_beckmann = config.generative.name == "beckmann"
    mixed_precision = config.train.precision == "bfloat16" and device.type == "cuda" and not is_beckmann
    if rank == 0 and is_beckmann and config.train.precision != "float32":
        print("Beckmann training uses float32 for the JVP and stopped targets.", flush=True)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plm_recipe = embedding_recipe(config.data.embedding_dir, config.data.get('embedding_backend', 'e1')) if config.model.plm_dim else None
    train_dataset = make_dataset(config, config.data.train_manifest, augment=True)
    supervision = {f'{task}_labels': 0 for task in ('interaction', 'idr', 'interface', 'quality')}
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=config.seed) if world_size > 1 else None
    if config.data.get('source_weights'):
        train_sampler = SourceSampler(train_dataset, dict(config.data.source_weights), config.seed, rank, world_size)
    loader_generator = torch.Generator()
    loader = DataLoader(train_dataset, batch_size=config.train.batch_size, sampler=train_sampler,
                        shuffle=train_sampler is None, num_workers=config.data.num_workers,
                        pin_memory=device.type == "cuda", collate_fn=collate_samples, generator=loader_generator)
    validation = None
    if config.data.val_manifest:
        val_dataset = make_dataset(config, config.data.val_manifest, augment=False)
        if config.data.get('check_sequence_overlap', True):
            check_disjoint(train_dataset, val_dataset)
        # No repeated validation examples when the count is not divisible by world size.
        validation = DataLoader(Subset(val_dataset, list(range(rank, len(val_dataset), world_size))),
                                batch_size=config.train.batch_size, num_workers=config.data.num_workers,
                                collate_fn=collate_samples, pin_memory=device.type == "cuda")
    core = SurPass(**config.model).to(device)
    method = build_generative(config.generative)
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
    start_epoch, global_step, best = 0, 0, float("inf")
    resolved = OmegaConf.to_container(config, resolve=True)
    if config.resume:
        checkpoint = torch.load(config.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "surpass_ca_v2":
            raise ValueError("This checkpoint is not from the generative SurPass framework")
        _check_resume(resolved, checkpoint["config"])
        if checkpoint.get('embedding_recipe') != plm_recipe:
            raise ValueError('Resume requires the original embedding recipe')
        core.load_state_dict(checkpoint["model"])
        ema.model.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, global_step, best = checkpoint["epoch"] + 1, checkpoint["global_step"], checkpoint["best"]
        states = checkpoint["rng_states"]
        if len(states) != world_size:
            raise ValueError("Resume requires the original distributed world size")
        restore_rng(states[rank])
        supervision = checkpoint.get('supervision', supervision)
    objective = TrainingObjective(core, method, config.get('auxiliary'))
    model = DistributedDataParallel(objective, device_ids=[device.index] if device.type == "cuda" else None,
                                    broadcast_buffers=False, find_unused_parameters=True) if world_size > 1 else objective
    validation_objective = TrainingObjective(ema.model, method, config.get('auxiliary'))
    if rank == 0:
        OmegaConf.save(config, output / "config.yaml")
        print(f"{config.generative.name}: {sum(p.numel() for p in core.parameters()):,} parameters; "
              f"{len(train_dataset)} training models; device={device}; ranks={world_size}; "
              f"attention={core.attention_backend}" + (' (BM loss: explicit)' if is_beckmann else ''), flush=True)
    accumulate = config.train.accumulate_grad_batches
    for epoch in range(start_epoch, config.train.epochs):
        train_dataset.set_epoch(epoch)
        loader_generator.manual_seed(config.seed + epoch)
        if train_sampler:
            train_sampler.set_epoch(epoch)
        model.train()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        components = {}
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
            totals[0] += loss.detach().double() * len(batch["mask"])
            totals[1] += len(batch["mask"])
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
                        loss, _ = validation_objective(batch)
                    val_totals[0] += loss.double() * len(batch["mask"])
                    val_totals[1] += len(batch["mask"])
            restore_rng(state)
            if world_size > 1:
                dist.all_reduce(val_totals)
            val_loss = (val_totals[0] / val_totals[1]).item()
        metric = train_loss if val_loss is None else val_loss
        improved = math.isfinite(metric) and metric < best
        best = min(best, metric)
        local_state = rng_state()
        states = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(states, local_state)
        else:
            states[0] = local_state
        if rank == 0:
            metrics = {"epoch": epoch + 1, "step": global_step, "train_loss": train_loss,
                       "val_loss": val_loss, "lr": scheduler.get_last_lr()[0]}
            with (output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            payload = {"format": "surpass_ca_v2", "config": resolved, "model": core.state_dict(),
                       "ema": ema.model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "epoch": epoch, "global_step": global_step,
                       "best": best, "rng_states": states, "supervision": supervision, 'embedding_recipe': plm_recipe}
            atomic_save(payload, output / "last.pt")
            if improved:
                atomic_save(payload, output / "best.pt")
            if config.train.checkpoint_every > 0 and (epoch + 1) % config.train.checkpoint_every == 0:
                atomic_save(payload, output / f"epoch_{epoch + 1:04d}.pt")
        if world_size > 1:
            dist.barrier()
    if world_size > 1:
        dist.destroy_process_group()


def main(argv=None):
    run(load_config("train", argv))


if __name__ == "__main__":
    main()
