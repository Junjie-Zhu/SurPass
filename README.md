# SurPass

SurPass generates **Cα-only protein structures from sequence and Gaussian noise**.
Monomers and multimers with any number of protein chains use the same model,
features, and training objective.

The first framework provides two independently trained models:

| Method | Network prediction | Training | Generation |
| --- | --- | --- | --- |
| `flow_matching` | Velocity, or optionally clean coordinates | IDPFold2-style linear flow matching | Euler integration from noise to structure |
| `beckmann` | Endpoint coordinates | Stopped-JVP transport loss + endpoint regression | One network evaluation from noise |

Both use a single residue stream: sequence features + noisy coordinates →
time-conditioned transformer blocks → three values per residue. The blocks retain
IDPFold2's adaptive normalization, gated self-attention, dense SwiGLU transitions,
Q/K normalization, and optional register tokens. Relative sequence positions and
smooth noisy-coordinate distances provide attention biases; there is no evolving
pair trunk. The distance bases are smooth so Beckmann's coordinate JVP includes
the dependence of attention on geometry. This is a simplified implementation,
not a checkpoint-compatible port of IDPFold2.

The previous PPI contact/classification model, negative sampling, interface labels,
PPI-specific benchmarks, force-field tables, and associated scripts/tests have
been removed. Old caches and checkpoints must be rebuilt.

## Install

Run commands from this repository's root. Python 3.11+ and PyTorch 2.5+ are required.
Install the PyTorch build appropriate for your cluster before installing SurPass.

```bash
pip install -e '.[test]'
# Optional ESM2 embedding environment:
pip install fair-esm
```

ESMC is also supported through the current `esm` package. `fair-esm` and `esm`
share the import name `esm`, so use separate embedding environments for them.
Training and inference consume NumPy embeddings and do not need either PLM
package. Core preparation uses Python/NumPy, without a graph framework or
all-atom structure dependency.

## Prepare structures

```bash
python -m scripts.prepare_dataset \
  --input /path/to/pdb_or_cif_directory \
  --output data/proteins --workers 16
```

The input is one file or a directory searched recursively for PDB/mmCIF, including
`.ent`, `.mmcif`, and gzip files. Each supplied coordinate model becomes one
training system, with all its protein chains together. Non-protein chains,
ligands, waters, and non-Cα atoms are discarded. The default uses the first model;
`--all-models` prepares each NMR/ensemble model separately. No upper chain-count
limit or PPI annotation is imposed. Supply biological assemblies when that is the
intended training system: this script does not apply assembly operators to an
asymmetric unit.

Files produced:

```text
data/proteins/
  manifest.jsonl       # One line per model: ID, cache path, source, model ID, counts.
  sequences.fasta      # Unique chain sequences, named by SHA256(sequence).
  errors.jsonl         # Failed inputs and their errors.
  structures/*.npz    # Only the slim arrays listed below.
```

Each NPZ contains:

| Array | Shape | Meaning |
| --- | --- | --- |
| `coords` | `[N,3]`, float32 | Observed protein Cα coordinates, Å |
| `aatype` | `[N]`, uint8 | Index in `ACDEFGHIKLMNPQRSTVWYX` |
| `chain_index` | `[N]`, int32 | Zero-based chain identifier |
| `residue_index` | `[N]`, int32 | Sequence position, retaining numbering gaps |
| `sequence_index` | `[N]`, int32 | Position in the cached chain sequence for PLM lookup |
| `sequences` | `[C]`, strings | Chain sequences, including repeated homomer chains |
| `chain_ids` | `[C]`, strings | Source chain labels |

mmCIF uses label chain IDs and full `_entity_poly_seq` polymer sequences when
available. Missing Cα positions have no coordinate row, but sequence positions
and PLM lookup remain aligned. PDB uses the observed protein residue sequence,
including residues that have other atoms but no Cα; it preserves author-numbering
gaps separately and does not infer a full sequence from SEQRES. MSE maps to M;
unsupported polymer residues map to X in mmCIF. PDB recognizes the standard
residues plus MSE/SEC/PYL/ASX/GLX/UNK. Alternate Cα locations are resolved by highest
occupancy, with blank/A preferred on ties. Caches are unpickled NumPy arrays;
training never reparses structures or builds all-atom/pair-label caches.

## Split and embed

```bash
python -m scripts.split_dataset \
  --manifest data/proteins/manifest.jsonl --val-fraction 0.01

python -m scripts.prepare_embeddings \
  --fasta data/proteins/sequences.fasta --output data/embeddings \
  --backend esm2 --model esm2_t33_650M_UR50D --device cuda
```

The split writes `train.jsonl` and `val.jsonl`. Structures sharing **any exact
chain sequence**, and conformers from the same input file, stay in the same
connected group. This prevents exact-sequence leakage; it does not establish a
sequence-identity benchmark. For homology-separated validation, cluster
`sequences.fasta` externally and pass the MMseqs representative/member TSV:

```bash
mmseqs easy-cluster data/proteins/sequences.fasta data/seq_clusters tmp_mmseqs \
  --min-seq-id 0.3 -c 0.8 --cov-mode 0
python -m scripts.split_dataset --manifest data/proteins/manifest.jsonl \
  --clusters data/seq_clusters_cluster.tsv --val-fraction 0.01
```

All sequences must appear in the supplied cluster table. Transitive groups can
make the achieved validation fraction differ from the requested fraction. Inspect
`split_summary.json`. If everything forms one group, provide an independent
validation set or explicitly train with `data.val_manifest=null`.

Embeddings are stored once per unique sequence as
`data/embeddings/<SHA256(sequence)>.npy`, shape `[sequence_length,D]`, float16.
Only cropped residue rows are loaded and converted to float32 during training.
The script handles long sequences with overlapping windows and averages overlaps;
it never silently truncates a chain. Windowed embeddings differ from encoding the
entire chain in one pass. Reuse the same PLM/window recipe at training and inference.
A metadata file prevents mixing different extraction recipes in one directory.
Existing sequence files are skipped on reruns.

ESM2-650M gives `model.plm_dim=1280` (the default). For ESMC:

```bash
# In a separate environment with `pip install esm`:
python -m scripts.prepare_embeddings --fasta data/proteins/sequences.fasta \
  --output data/embeddings_esmc --backend esmc --model biohub/ESMC-6B --device cuda
```

Set `model.plm_dim` to the dimension printed by the embedding script, and point
`data.embedding_dir` to that directory. A missing or mismatched embedding raises
an error. To distribute extraction across GPU jobs, give each job a distinct
`--shard 0` ... `--shard 3` with `--num-shards 4` and the same output directory.

## Train

```bash
# IDPFold2-style flow matching:
python -m src.train

# Beckmann map, same backbone and dataset:
python -m src.train generative=beckmann train.precision=float32

# Multiple GPUs on one node:
torchrun --standalone --nproc_per_node=4 -m src.train generative=beckmann \
  train.precision=float32 train.batch_size=4
```

YAML files under `configs/` supply the complete recipe. Overrides are strict
`key=value` arguments; `--config /path/to/train.yaml` selects another YAML and
`--print-config` prints the resolved settings. Default output directories are
`outputs/flow_matching` and `outputs/beckmann`.

Training supports padding, AdamW, warmup/step decay, gradient accumulation,
gradient clipping, EMA, validation, and distributed data parallelism. CUDA flow
matching can use bfloat16; Beckmann's JVP path uses float32. `train.batch_size` is
per device; the effective batch size multiplies by GPU count and
`train.accumulate_grad_batches`. Validation crops and noise are fixed across
epochs. Validation uses EMA weights and does not duplicate examples across ranks.

```bash
python -m src.train resume=outputs/flow_matching/last.pt train.epochs=500
python -m src.train generative=beckmann resume=outputs/beckmann/last.pt \
  train.precision=float32 train.epochs=500
```

Checkpoints contain raw/EMA weights, model/objective configs, optimizer/scheduler,
epoch, global step, and per-rank RNG states. Resume retains the original model,
objective, optimizer, batch/accumulation settings, precision, and world size.
For a run with custom overrides, load its saved configuration directly:

```bash
python -m src.train --config outputs/beckmann/config.yaml \
  resume=outputs/beckmann/last.pt train.epochs=500
```

`last.pt` is written each epoch, `best.pt` tracks the best validation loss (training
loss if validation is disabled), and periodic checkpoints use
`train.checkpoint_every`. `metrics.jsonl` records epoch losses and learning rate.

### Crops and the batch dictionary

Training selects a sequential or spatial crop with configurable probability.
A sequential crop allocates a random residue budget across chains and selects one
contiguous segment per included chain. Every chain contributes when the residue
budget permits. A spatial crop selects a uniformly random protein residue, shifts
the spatial center by a random fraction of the crop radius, and takes the nearest
residues. It neither finds an interface residue nor forces a contacting residue
into the crop center. `data.center_jitter=0` turns off the displacement. A spatial
crop may contain a subset of chains. Residue order/positions are retained; chain
breaks are recomputed after cropping. Crops are centered over the **entire system**,
then randomly rotated, preserving relative multimer geometry.

The collated dictionary is the model's feature interface:

| Key | Shape | Meaning |
| --- | --- | --- |
| `id` | list of B strings | System identifiers |
| `aatype` | `[B,N]`, long | Residue types |
| `chain_index` | `[B,N]`, long | Chain identity; used for same-chain relations |
| `residue_index` | `[B,N]`, long | Sequence position; gaps are retained |
| `sequence_index` | `[B,N]`, long | Position used to retrieve PLM rows |
| `chain_break` | `[B,N]`, bool | Start of a chain or a sequence/crop gap |
| `mask` | `[B,N]`, bool | True for real residues, False for padding |
| `plm_embedding` | `[B,N,D]`, float32 | PLM features; present when `plm_dim>0` |
| `coords` | `[B,N,3]`, float32 | Clean centered coordinates in **nm**, training only |

The backbone takes `model(features, noisy_coords, time)` and returns `[B,N,3]`.
Its output is interpreted by the selected generative method; FASTA features need
no clean coordinates. Setting `model.plm_dim=0` explicitly selects an
embedding-free experiment. No PLM is loaded inside the model or data workers.

### Generative objectives

Flow matching uses `x_t=(1-t)z+t*x`, centered Gaussian `z`, and the default
IDPFold2 time sampler: 98% Beta(1.9,1), 2% uniform. With velocity prediction, the
loss is masked velocity MSE against `x-z`; with
`generative.prediction=coordinates`, it is clean-coordinate MSE weighted by
`1/((1-t)^2+1e-5)`. Time t is provided to the network. The basic sampler uses Euler
integration from t=0 to t=1.

For Beckmann maps, sequence replaces the reference implementation's class label.
The network's time input is an **anchor omega**, independent of interpolation t.
The map never receives the actual transport time. The two terms are:

```text
I_t = (1-t)z + t*x
transport_target = stop_gradient(T(I_t; omega) + J_T(I_t; omega) @ (x-z))
transport = adaptive_MSE(T(I_t; omega), transport_target)
s ~ Uniform(omega, 1)
endpoint = adaptive_MSE(T((1-s)z+s*x; omega), x)
loss = transport_weight * transport + endpoint_weight * endpoint
```

The exact coordinate JVP is computed using `torch.func.jvp`; its target is detached,
so backward does not differentiate through the JVP. Both loss terms use one
ordinary wrapped model forward, preserving the DDP backward path. At inference,
one evaluation `T(z; read_anchor)` generates the endpoint directly.

The initial protein recipe uses logit-normal interpolation times, anchors in
`[0.8,1]`, read anchor 0.9, fixed loss weights, and per-coordinate MSE with detached
adaptive weights `(MSE+epsilon)^(-power)`. These length-normalized losses and the
recipe are protein adaptations, not the ImageNet hyperparameters or the full SBM
training recipe. The implementation intentionally uses the unguided transport and
endpoint core. Set both `generative.anchor_min=1` and
`generative.read_anchor=1` for clean-boundary BTM. Guidance, teachers, MoE, and
inference refinements are outside this first version.

Reference: [Scalable-Beckmann-Maps](https://github.com/shiyiwang958/Scalable-Beckmann-Maps),
reviewed at commit `31245c6b36ede60b9fbea580e6f4d1224e12ff3b`, especially
[`src/sbm/loss.py`](https://github.com/shiyiwang958/Scalable-Beckmann-Maps/blob/31245c6b36ede60b9fbea580e6f4d1224e12ff3b/src/sbm/loss.py).
The transport target follows that implementation; the code here is independently
written around protein features and masking.

## Generate from FASTA

Each FASTA record describes one system. Separate chains with `:`; identical
chains must be listed repeatedly to specify homomer stoichiometry.

```fasta
>monomer
ACDEFGHIKLMNPQRSTVWY
>heterodimer
ACDEFGHIK:LMNPQRSTVWY
>three_chain_complex
ACDEFGHIK:LMNPQRSTVWY:ACDEFGHIK
```

```bash
# Cache embeddings for new sequences using the training PLM/window recipe:
python -m scripts.prepare_embeddings --fasta input.fasta --output data/embeddings

# The checkpoint supplies all backbone/objective settings:
python -m src.inference checkpoint=outputs/flow_matching/best.pt \
  fasta=input.fasta num_samples=100 batch_size=4

python -m src.inference checkpoint=outputs/beckmann/best.pt \
  fasta=input.fasta output_dir=outputs/beckmann_samples num_samples=100
```

Sampling uses EMA by default (`use_ema=false` selects raw weights). `steps=null`
automatically selects 100 Euler steps for FM and one evaluation for Beckmann.
Override `steps` for FM; Beckmann requires exactly one. Files are written under
`<output_dir>/<FASTA_ID>/sample_0001.cif`, with run metadata in `generation.json`.
`output_format=pdb` writes PDB when its chain/residue/coordinate field limits allow.
Output coordinates are in Å. Inference uses the full sequences without crops.

The network directly embeds Cartesian coordinates and learns rotation behavior
from augmentation, as in the IDPFold2 design; it is not analytically SE(3)
equivariant. This first version provides the training/sampling machinery, not a
pretrained generator or an assessment of structural/ensemble quality.

## Code map and checks

| Location | Responsibility |
| --- | --- |
| `configs/` | Model/data/training/inference settings and method recipes |
| `scripts/prepare_dataset.py` | Raw structures → slim NPZ + manifest + unique FASTA |
| `scripts/split_dataset.py` | Exact-sequence or external-cluster grouped split |
| `scripts/prepare_embeddings.py` | FASTA → deduplicated PLM caches |
| `src/data/` | Structure/sequence conventions, crops, dataset, padding |
| `src/model/` | Dense single-stream Cα transformer |
| `src/generative/` | Independent flow-matching and Beckmann objectives/samplers |
| `src/train.py`, `src/inference.py` | Runtime entry points |
| `src/utils/` | Config, device/checkpoint/EMA, structure output helpers |

```bash
python -m pytest -q
```

Tests cover PDB/mmCIF reading, missing sequence positions, alternate locations,
multimodel files, grouped splits, embedding lookup/windowing, crops, padding,
chain-permutation behavior, coordinate JVP finite differences, the reference
stopped-JVP gradient, both objectives/samplers, and prepare → train → resume →
FASTA inference. Resume is checked against continuous training. Real pretrained
PLM extraction and CUDA/multi-GPU runs require the corresponding environment.
