# Pretraining review: dense 98M PDB trial

## Model size and the supplied study

Quinn and Bent, *Ablating Design Choices for Protein Ensemble Generators Across
Structural Regimes*, arXiv:2611.05055v1, Sec. 3 and Appendix A, use a 35.7M dense
baseline (384 width, 12 layers, 6 heads), excluding the frozen ESM2 encoder.
Their smaller control has 11M parameters; their MoE variant has 117M total and
69M active per token. They report no detectable improvement from the MoE or pair
track in the cells their experiment can resolve. Thus the paper supports trying
modest models first; it does not prescribe a 100M baseline.

The requested approximately 100M SurPass trial keeps the existing dense
encoder/decoder and reduces width from 768 to 640, with 10 heads of dimension 64.
Depths remain 4 encoder and 10 decoder blocks, conditioning width 512, and
rank-32 bias refreshes every 4 decoder blocks. The exact instantiated count is
**98,217,849 parameters** (previously 132,974,531). Frozen E1 weights are excluded
and do not reside on the training GPU because their embeddings are cached.
Some annotation-only heads receive no gradients in the structure-only trial but
are included in the conservative count and memory budget.

This remains a SurPass BM experiment rather than a reproduction of the study's
FM model. In particular, its data, attention features, objective and float32 JVP
are different. The study also finds that loss-side Kabsch alignment worsens SAXS
agreement in its FM setup. The current BM endpoint alignment remains a separate
scientific choice; an alignment ablation can use `losses.rigid_alignment=false`.

## Angstrom contract

Prepared PDB caches already contain Å and need no regeneration. The dataset
reader now retains those units. All interpolants, coordinate JVPs, predictions,
loss geometry, validation exports and inference exports use Å. Time, probabilities
and spatial-crop jitter remain dimensionless. Learned Cartesian features use
`x / coordinate_scale_angstrom`, and the head multiplies by that same scale.

| Setting or quantity | Current convention |
| --- | --- |
| `coordinate_units` | `angstrom`, required for the new recipe |
| `model.coordinate_scale_angstrom` | 16 Å |
| `generative.noise_scale_angstrom` | 10 Å, before whole-complex centering |
| `model.distance_max_angstrom` | 30 Å |
| `losses.lddt_cutoff_angstrom` | 15 Å |
| lDDT error thresholds | 0.5, 1, 2, 4 Å |
| `losses.lddt_temperature_angstrom` | 1 Å |
| Contact cutoff, including inference NPZ metadata | 8 Å, `cutoff_angstrom` |
| Raw coordinate MSE metrics | Å², normalized by 3 × observed residues |
| `losses.bm_transport_epsilon_angstrom2` | 1 Å² |
| `losses.coordinate_mse_weight` | 0.01 Å⁻² |

The MSE coefficient preserves the preceding numerical objective and gradient
scale when length units change: the unnormalized BM terms and FM MSE receive
0.01, while the smooth lDDT coefficient remains 1. Optional normalized BM
transport is already dimensionless and keeps weight 1; its epsilon is 1 Å².
Quality-head spatial kernels use an explicit 10 Å scale for dimensionless
features. New checkpoints use `surpass_ca_v3`, preventing accidental loading of
legacy weights under different unit semantics. Legacy checkpoints require their
original code.

## L40S capacity calculation

The planning budget is **40 decimal GB = 40,000,000,000 bytes**. This honors the
requested available memory even though a full L40S board is nominally 48 GB
([NVIDIA specifications](https://www.nvidia.com/en-us/data-center/l40s/)). No CUDA
GPU or cluster filesystem is available on the local review machine, so these
numbers are estimates rather than a measured supported maximum.

The estimator executes the configured model on PyTorch meta tensors and counts
unique nonparameter storages retained by autograd. BM uses two full prediction
inputs per example, alongside a stopped forward-mode JVP target. At crop 256:

| Allocation | Estimated amount |
| --- | --- |
| Parameters + gradients + two Adam moments + EMA | 20 bytes/parameter = 1.964 GB |
| Additional optimizer-sized temporary allowance | 4 bytes/parameter = 0.393 GB |
| Total fixed allowance | 2.357 GB |
| Saved forward activations per BM example, including the paired predictions | 0.661 GB (630.7 MiB) |
| Activations with 30% JVP/loss/backward workspace allowance | 0.860 GB/example |
| Whole-device budget retained after 15% headroom | 34 GB |

`floor((34e9 - 2,357,228,376) / 859,741,444) = 36` examples/device.
The suggested power-of-two trial is **32**, whose planned footprint is 29.87 GB.
The checked-in default stays at **8** until the target GPU is profiled.

| Maximum crop length | Estimated maximum batch | Suggested power of two |
| --- | --- | --- |
| 128 | 82 | 64 |
| 256 | 36 | 32 |
| 512 | 14 | 8 |

These are single-GPU, fp32 explicit-attention BM estimates with AdamW and EMA,
without activation checkpointing or annotation losses. Workspace factors are
heuristic. The full CUDA probe below tests JVP, backward, initialized optimizer
state, EMA, validation and sampling, and measures allocator peaks. It applies
the 40 GB budget and safety margin even on a larger card. A fresh subprocess per
candidate isolates OOMs and allocator state; binary search finds the largest
tested batch within the budget, up to `--max-batch-size` (default 256). Multiple
steps are required so lazy Adam state allocation is included. Probe steps use
synthetic fully occupied crops and never modify the prepared data or W&B runs.

The total PDB record count does not determine GPU batch capacity: records and E1
embeddings are loaded on demand, and structural inputs are cropped. Manifest
counts determine coverage and steps per epoch. The planner reads counts and
length metadata when run on the cluster; training's `dataset_summary.json`
reports the actual sampler draw count and optimizer steps, including cluster
sampling and accumulation. Cluster counts were not available during this review.

## Cluster launch

The default YAML now uses:

- Train: `/groups/sbinlab/clschf/datasets/PDB/prepared/train.jsonl`
- Validation: `/groups/sbinlab/clschf/datasets/PDB/prepared/val.jsonl`
- E1: `/groups/sbinlab/clschf/datasets/PDB/embedding`

From the SurPass directory on a GPU node:

```bash
pip install -e .
python -m scripts.plan_training --memory-gb 40 --probe --output outputs/l40s_capacity.json
wandb login
# Select a batch no larger than the probe result; 32 is the analytical suggestion.
python -m src.train train.batch_size=32
```

`train.accumulate_grad_batches=4` would make batch 32 an effective batch 128 on
one GPU. Accumulation increases effective batch without increasing per-step
activation memory. For multiple GPUs, effective batch is per-device batch ×
world size × accumulation; DDP adds communication memory beyond this single-GPU
calculation. Re-profile after changing crop, method, model size or precision.
FM bfloat16 may fit more, but its explicit fp32 shape estimate remains conservative;
the CUDA probe uses the selected training precision and attention backend.

If validation sampling reports a Triton shared-memory/resource limit, select
SDPA explicitly for both the probe and the training run:

```bash
python -m scripts.plan_training --memory-gb 40 --probe model.attention_backend=sdpa
python -m src.train model.attention_backend=sdpa train.batch_size=32
```

Use a training batch no larger than the probe result. A per-block shared-memory
limit is separate from the 40 GB device-memory budget. The current `auto` backend
falls back to SDPA with a warning when a Flex forward call exceeds kernel
resources; each successful probe trial records `flex_resource_fallbacks` in its
JSON diagnostics. This fallback preserves learned attention biases and padding.
Explicit `flex` requests, unrelated compiler errors, and CUDA allocator OOMs
retain their original error behavior. BM loss/JVP remains explicit throughout.

To use the existing stage wrapper with these same caches:

```bash
DATA_ROOT=/groups/sbinlab/clschf/datasets/PDB \
EMBEDDING_DIR=/groups/sbinlab/clschf/datasets/PDB/embedding \
BATCH_SIZE=32 bash scripts/run_pdb_trial.sh train
```

The wrapper requires cluster-annotated split manifests. Direct training uses
`data.sampling=auto`, selecting clusters when present and uniform rows otherwise.
Both paths validate train/validation separation and the embedding recipe.

## Logging and trial comparison

W&B defaults to online logging under project `SurPass`, only on rank zero.
Set `wandb.entity=...`, `wandb.name=...`, or `wandb.tags=[...]` as needed.
Authenticate through `wandb login` or `WANDB_API_KEY`; credentials are never
added to the YAML. `wandb.mode=offline` retains local logs for a later
`wandb sync`; `wandb.enabled=false` disables W&B.

Logs include resolved configuration, model and dataset counts, effective batch,
learning rate, rank-zero step loss every 10 optimizer steps, globally reduced
epoch losses and components, and CUDA peak reserved memory. Raw MSE components
are Å²; normalized transport and lDDT are dimensionless. JSONL metrics and all
checkpoints remain in the local trial directory.

Fresh training **and inference** append a UTC microsecond timestamp to
`output_dir`, for example `outputs/beckmann_20261222T123456_123456Z`. The resolved
path is saved in `config.yaml` and the checkpoint and used as the default W&B
name. Distributed ranks share the same timestamp. Prepared data/embedding
directories stay stable so trials share the same inputs.

Resume uses the checkpoint's parent directory, avoiding a new trial folder,
and resumes the saved online W&B run ID. Offline W&B cannot resume a run; it
creates a new syncable segment that records the previous run ID.

```bash
RUN=outputs/beckmann_TIMESTAMP  # Replace with the directory printed at startup.
python -m src.train --config "$RUN/config.yaml" "resume=$RUN/last.pt" train.epochs=300
```

Use the timestamped checkpoint path for inference. `timestamp_output=false` is
an explicit opt-out for fixed-path automation and tests.
