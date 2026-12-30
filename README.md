# SurPass

SurPass generates **Cα protein conformations** with a sequence encoder and a
coordinate decoder. Monomers and arbitrary protein multimers share the same model.
The implementation uses PyTorch; protein language models run offline during
embedding preparation. There is no ESMC fusion, EDM sampler, MLX backend, or
all-atom output.

| Method | Prediction | Training | Sampling |
| --- | --- | --- | --- |
| `flow_matching` | Velocity, or clean coordinates | Linear flow matching | Euler integration, default 100 steps |
| `beckmann` | Endpoint coordinates | Plain transport MSE + aligned endpoint MSE + smooth lDDT | One network evaluation |

The encoder processes amino-acid, position, chain-break, chemical and frozen
**Profluent-E1-600m final-layer embeddings, single-sequence or with unpaired MSA context**. The decoder
combines its sequence latent with noisy coordinates and time (FM) or anchor (BM).
Default depths are 4 encoder and 10 decoder blocks, width 640, 10 heads (**98,217,849 parameters**, excluding frozen E1). Persistent
latents are one-dimensional residue features. Relative-position/geometry biases
and rank-32 projected attention-bias updates at decoder blocks 4 and 8 provide
pair information without triangle updates or an evolving high-dimensional pair
trunk. These are SurPass adaptations, not pretrained SimpleFold-compatible weights.

The optional annotation framework includes separate intra/inter-chain attention with per-head mixture gates,
symmetric residue-contact scores, explicit chemical contact channels, chain-pair
interaction scores, optional residue IDR/interface scores, and a Cα lDDT quality
head. See [the design report](docs/practical_model.md) for assumptions, limitations,
and the proposed integration of sequence and structure supervision.

## First PDB trial (current defaults)

The default recipe now uses plain BM transport MSE + whole-complex-aligned endpoint
MSE + smooth Cα lDDT. Both BM and FM add adjacent Cα distance and signed
chirality losses on the predicted clean structure. See the [loss formulas](docs/pdb_trial.md#coordinate-scale-and-local-backbone-supervision).
Set `losses.bond_weight=0 losses.chirality_weight=0` for the previous objective.
Ordinary gated self-attention replaces the separate intra/
inter-chain branches for this trial. Annotation/confidence losses are disabled.
The live training bar shows only the current batch loss alongside progress and ETA.
SurPass hides progress bars under Slurm. Epoch summaries and full loss breakdowns
remain available in the job log and `metrics.jsonl`.
Each checkpoint round saves five fixed-seed validation GT/generated pairs and
periodic/latest checkpoints; no loss-selected best model is written.

Output-JVP rigid-motion removal is off by default. For the optional
pose-insensitive transport trial, set `generative.remove_transport_rigid_motion=true`
in a fresh output directory; endpoint MSE retains its separate Kabsch alignment.

See **[the complete PDB trial pipeline and loss equations](docs/pdb_trial.md)**.

```bash
# Download 1000 protein-containing X-ray/EM entries at resolution <5 Å, then prepare/split:
# Install MMseqs2 first (see Install below).
bash scripts/run_pdb_trial.sh download
bash scripts/run_pdb_trial.sh prepare
bash scripts/run_pdb_trial.sh split
# Supply local query-indexed A3Ms for E1, then train:
MSA_DIR=/path/to/hash_indexed_a3m bash scripts/run_pdb_trial.sh embed
bash scripts/run_pdb_trial.sh train
```

For a single-sequence E1 trial, use `MSA_MODE=single` for **both** stages:

```bash
MSA_MODE=single bash scripts/run_pdb_trial.sh embed
MSA_MODE=single bash scripts/run_pdb_trial.sh train
```

The wrapper keeps modes in separate `embeddings_e1_<mode>` directories.
`EMBEDDING_DIR=/path/to/cache` overrides the path, including for existing caches.
Use `PDB_RAW_DIR=/path/to/pdb_mirror` during preparation to reuse existing data.
The guide covers sharding, multi-GPU training, resume, checkpoints and optional FM.
The following sections also document the optional annotation framework; it is
not enabled in the first PDB trial.

Training crops use `data.crop_policy=interface_sequential_v2`. Spatial crops of
interacting multimers center deterministically on the densest Cα interface site;
sequential crops keep whole chains/contiguous segments and leave short remainders
for batch padding (`data.sequential_min_residues=32`). Validation **generation**
uses complete sequences/chains within `train.validation_max_residues=512`,
independently of the 256-residue loss crops. Large assemblies can contribute a
nearby subset of whole chains; spatial contact is a preference, not a requirement.
See [crop and preview policies](docs/cropping.md). Start a fresh trial when moving
from an older crop recipe; the PDB and E1 caches can be reused.

## Pretraining check on L40S

The defaults point to `/groups/sbinlab/clschf/datasets/PDB/prepared/{train,val}.jsonl`
and `/groups/sbinlab/clschf/datasets/PDB/embedding`. W&B is enabled with project
`SurPass`; authenticate with `wandb login` or your cluster's `WANDB_API_KEY`.
Use `wandb.mode=offline` to log locally and sync later.

At crop 256, the fp32 BM shape estimate for a **40 GB budget** is a maximum batch
of **36**, with **32 suggested for profiling**. The default stays at 8 until a
CUDA measurement is available. Dataset row count changes steps per epoch, while
crop length and per-device batch determine GPU activation memory. The planner
reads manifest counts on the cluster and probes full steps, including JVP,
backward, initialized AdamW state, EMA and validation:

```bash
python -m scripts.plan_training --memory-gb 40 --probe --output outputs/l40s_capacity.json
# After checking the probe result:
python -m src.train train.batch_size=32
```

Fresh training and inference outputs append a UTC timestamp, for example
`outputs/beckmann_20261222T123456_123456Z`. Resume uses the checkpoint's directory
and continues its online W&B run. See [the pretraining review](docs/pretraining_check.md)
for the calculation, study comparison, and launch/resume commands.

## Install

Use **Python 3.12+** and install a suitable PyTorch build for your cluster first.
AtomWorks 3.1.2 requires Python 3.12 and supplies its compatible Biotite dependency.
E1 code is pinned to the revision used by the inspected SimpleFold2 implementation;
its default weights revision is pinned separately by the embedding script.

```bash
pip install -e '.[structure,e1,test]'
# Required for the identity-based split stage:
conda install -c conda-forge -c bioconda mmseqs2
```

Only NumPy embeddings are read during training/inference, so those jobs do not
need E1 installed. Frozen E1 extraction may require accepting its model access
terms and authenticating with Hugging Face, or supplying a local model directory.
The previous ESM2/ESMC extractors remain available for explicit ablations in
separate environments, but are not used by the default recipe.

## Prepare structures and embeddings

```bash
python -m scripts.prepare_dataset \
  --input /path/to/pdb_mirror --output data/proteins --workers 16

python -m scripts.split_dataset \
  --manifest data/proteins/manifest.jsonl --val-fraction 0.01 --test-fraction 0.01 \
  --sequence-identity 0.3 --coverage 0.8 --threads 16

python -m scripts.prepare_embeddings \
  --fasta data/proteins/sequences.fasta --output data/embeddings_e1 \
  --msa-dir /path/to/local_a3m --device cuda
```

The splitter targets 98% train, 1% validation and 1% test by record count.
It needs at least three independent groups. Keep `test.jsonl` for reference
structures and use `test.fasta` for final inference. Its headers match the
`fasta_id` in each test row. Only train and validation enter training.
When migrating a two-way split, rerun splitting and train from scratch.
An old model may have already seen the new test examples.

Splitting streams manifests with progress bars and resolves each manifest directory
once, avoiding per-structure symlink/metadata lookups on shared filesystems.
Inline sequences need no cache reads; NPZ inputs read only the sequence array,
once per record, using bounded I/O threads (`--workers 8` by default, `1` for
serial reads). These sequences are retained in the split manifests. `--threads`
controls MMseqs2 separately. The trial wrapper accepts `SPLIT_WORKERS`, defaulting
to `WORKERS`.

Preparation recursively finds PDB/mmCIF files, including `.ent` and gzip files.
Startup uses multiprocessing for directory discovery and selected-download
checks, with a `tqdm` bar before preparation. Selected downloads are checked with
one `scandir` per shard directory, avoiding a separate remote `stat` for every
file. `--preprocess-workers` defaults to `--workers`; the wrapper accepts
`PREPROCESS_WORKERS`. Entry validation happens in the preparation workers without
an additional whole-dataset size pass. `--force` skips loading the old manifest;
otherwise loading it has a progress bar.
**AtomWorks is the default parser/assembly/sequence pipeline.** `--assembly first`
builds the first available biological assembly, falling back to the supplied
asymmetric unit if no assembly is defined. `--assembly all`, `--assembly asym`,
or an explicit ID changes this. Use `asym` for already prepared AFDB/DDI complexes
if their coordinates should be read as supplied. `--all-models` keeps all NMR
models. Missing atoms are not imputed as coordinate targets. Only observed,
finite, positive-occupancy protein Cα coordinates enter the slim NPZ caches;
full polymer sequences and assembly-copy chain identities remain aligned.
PDB insertion-code ambiguities are rejected with an instruction to use mmCIF.

The old parser is an explicit `--structure-backend legacy` option for regression
tests/old data. It does not expand biological assemblies and is never selected
as an automatic fallback. Rebuild caches with AtomWorks for production training.
`errors.jsonl` records per-file preparation failures. Missing parser dependencies
fail before processing starts.

Preparation suppresses AtomWorks prints, logging, warnings and native stderr;
messages followed by a successful parser fallback are not failed files. Only
concrete preparation failures are grouped at the end and saved in `errors.jsonl`.
Workers are **reused across files**, so each process imports AtomWorks once.
`--workers` sets the maximum pool size. There are no per-worker RAM reservations,
address-space limits, or atom/residue limits on concurrent work. Completed files
are consumed immediately and memory logging is buffered.

`--memory-budget-gb` controls **total memory charged to the job/step cgroup**
when available, falling back to summed coordinator/worker RSS. The default is
75% of the tightest detected allocation. Cgroup mounts are resolved through
`/proc/self/mountinfo`, including custom Slurm mounts, namespace roots and parent
limits. Startup prints the limiting source and saves `memory_limits.json`.
Under Slurm, an unreadable job/step cgroup limit requires an explicit budget;
node RAM and job-wide environment values do not establish the step limit.
An explicit budget above a detected allocation is rejected.

Memory is sampled about every 0.2 seconds. Cgroup accounting includes charged
page cache and avoids double-counting shared process pages. The RSS fallback can
count shared resident pages more than once. Under pressure,
idle workers are released to free parser caches. If active work still exceeds the
total budget, the largest resident worker is interrupted and its file is retried
alone after other active work drains. A file that still exceeds the total budget
on its solo retry is reported in `errors.jsonl`. Other worker crashes are also
reported per file. Sampling cannot guarantee catching a sudden allocation spike;
leave headroom below the job memory limit. For a 128 GiB allocation:

```bash
python -m scripts.prepare_dataset --input /path/to/pdb_mirror --output data/proteins \
  --workers 64 --memory-budget-gb 96
```

`preparation_memory.jsonl` records source, reusable worker PID/task number,
elapsed time, current RSS before/after each file, worker lifetime peak RSS,
accounted total memory, summed RSS and memory retries. `preparation_runtime.jsonl`
is flushed once per second with coordinator RSS and each worker's current RSS,
PID and active input path, preserving diagnostic evidence if Slurm kills the job.
The progress bar labels cgroup/RSS accounting. No leak inside AtomWorks has been
established; idle-worker eviction releases retained memory when it becomes costly.
Old `--worker-memory-gb` and `--max-active-atoms/--max-active-residues` arguments
are accepted for command compatibility but ignored.

Entries/assemblies are capped at **10,000 total polymer residues / 100,000 atoms**.
Local input is capped at 64 MiB compressed and decompressed. A streaming metadata
check rejects oversized assembly expansions before AtomWorks runs. Each retained
protein chain needs a full sequence of **20–2048 residues inclusive**, at least
20 valid mapped Cα atoms, and non-collapsed coordinates. Unusable chains are
removed; models with no usable chains are discarded. FASTA is generated only
from retained coordinate-backed chains. `rejected.jsonl` and
`preparation_summary.json` record filtering and limits. A changed preparation
manifest invalidates old train/validation/test splits. The trial wrapper exposes
`MAX_ENTRY_RESIDUES`, `MAX_ENTRY_ATOMS`, `MAX_FILE_MB`, `MIN_SEQUENCE_LENGTH`, and
`MAX_SEQUENCE_LENGTH` for explicit overrides.

Outputs are `manifest.jsonl`, `structures/*.npz`, `sequences.fasta`, and
`errors.jsonl`. All caches, dataset coordinates, noise, geometry, model outputs and exports
use Å; raw coordinate MSE is Å². Learned Cartesian inputs are **Å/16**, and the head outputs are multiplied
by **16 Å** (`model.coordinate_scale_angstrom=16.0`). BM transport times and
boundary times follow the unguided recipe in Algorithm 2 of the supplied SBM
paper. Optional residual normalization and final-layer gradient balancing are
listed explicitly in `configs/train.yaml`; plain loss remains the default.
`sequence_index` maps observed residues to the full chain sequence; `residue_index`
preserves gaps. A missing Cα is absent from coordinate loss, not an IDR label.

Supply local unpaired A3Ms as `<SHA256(sequence)>.a3m` or `.a3m.gz` under
`--msa-dir`. FASTA record IDs in `sequences.fasta` already have these names. The
first row must be the full query. E1 prepends selected homolog sequences and
extracts only final-query residue embeddings using its official batch preparer.
It neither pairs chain MSAs nor searches databases. Existing searches can be
renamed/mapped to these sequence hashes.

Default extraction accepts only full sequences of 20–2048 residues, using windows
of 2048 residues, overlap 256, up to 32 homologs,
and a total budget of 16384 query/context tokens. Context selection is seeded and
overlap embeddings are averaged. `--msa-mode provided` is strict: absent MSAs,
MSAs without distinct homologs, and windows with no fitting context raise errors.
Use `--msa-mode auto` for an explicitly allowed single-sequence fallback, or
`--msa-mode single` for an ablation. More context costs GPU memory; adjust
`--max-tokens`, `--max-homologs`, and `--window` to the available hardware.
Empty/invalid/out-of-range/unknown-only FASTA chains are rejected before E1 loads.
The trial wrapper passes `--manifest` to constrain embedding extraction to
coordinate-backed sequences in the prepared dataset. By default,
`--manifest-validation auto` streams the manifest and reuses validation metadata
from the known preparation recipe, without reopening its coordinate caches.
Older/unknown manifests and tighter requested sequence filters fall back to
coordinate validation with bounded I/O threads. Use `--manifest-validation full`
to audit every cache's current contents, including damage/deletion after
preparation; auto mode trusts the recorded preparation results. Standalone
extraction should also supply `--manifest` when generating training features.

Startup has progress bars for manifest validation, sequence selection, cache
directory scanning and cache checks. A single directory scan replaces per-file
embedding existence checks, and existing cache metadata/MSA fingerprints are
checked in parallel. `--workers 16` (alias `--preprocess-workers`) controls only
these I/O threads; E1 loads once afterward and GPU extraction stays sequential.
The wrapper forwards `PREPROCESS_WORKERS`, falling back to `WORKERS`.
`embedding_preparation_shard_NNNN.json` reports metadata/cache validation counts,
retained, cached and pending sequences. Rejections are recorded in
`rejected_sequences_shard_NNNN.jsonl` inside the embedding directory.

Extraction supports `--shard 0 --num-shards 4` (one distinct shard per GPU).
Caches have shape `[L,1280]`, float16, plus per-sequence MSA fingerprints and a
locked directory-wide extraction recipe. Changed MSA contents cannot silently
reuse existing embeddings. Training/resume/inference check the extraction recipe.
Use a new embedding directory when changing the model or context settings.
Final-layer features avoid storing all 31 E1 hidden states; there is no learned
layer mixture in this version. Overlapping windows differ from full-chain E1.

## Mixed supervision and unset data sources

`data.ddi_manifest` and `data.sequence_manifest` are **null by default**. No
annotation database or DDI location has been selected, downloaded, or inferred.
The manifest interface is ready for later choices. A structure record has a
`path` to its prepared NPZ; a sequence-only record has `sequences` instead.
Labels are optional and have independent masks.

```json
{"id":"pair_1","sequences":["ACDE","GHIK"],"source_kind":"sequence","interactions":[{"chains":[0,1],"label":1,"weight":1.0}],"idr_labels":[[null,1,1,null],null]}
```

| Field | Convention |
| --- | --- |
| `interactions` | Explicit unordered chain pairs, zero-based; label in `[0,1]`, optional nonnegative reliability `weight` |
| `idr_labels`, `interface_labels` | One full-sequence list per chain; `[0,1]` values, `null` for unknown sites or an unknown chain |
| `structure_weight` | Nonnegative coordinate/contact/quality reliability; default 1 for structures, 0 for sequence-only or explicitly negative examples |
| `source_kind` | User-defined sampler group, e.g. `structure`, `ddi_positive`, `ddi_negative`, `sequence` |
| `source` | Optional individual structure/conformer lineage for grouping, not a database-wide name |

An artificial negative complex does **not** become a target unbound conformation.
A monomer has no implied negative PPI label. Labels never enter the generator as
inputs. Sequence-only examples have zero coordinate loss. Full-chain PPI labels
are masked when either chain is cropped or incompletely resolved. Sequence-only
examples retain complete chains and raise above `data.sequence_max_length` (2048
by default); provide explicitly labeled domain sequences rather than silently
reusing whole-protein labels after cropping.

**Split every source together before training**, including artificial negatives:

```bash
python -m scripts.split_dataset \
  --manifest data/proteins/manifest.jsonl \
  --additional-manifest /chosen/ddi_manifest.jsonl \
  --additional-manifest /chosen/sequence_manifest.jsonl \
  --output data/joint --val-fraction 0.01 --test-fraction 0.01 \
  --sequence-identity 0.3 --coverage 0.8
```

This produces combined `train.jsonl`, `val.jsonl`, `test.jsonl`, `test.fasta`, an exactly deduplicated
single-chain `sequences.fasta`, and `chain_map.jsonl` linking chain sequence hashes
and cluster representatives to PDB entries, full structure records and splits.
Train on the combined files with additional source settings left null to avoid
double loading. `--sequence-identity 0.3 --coverage 0.8` runs MMseqs2 on individual
chains at 30% identity with 80% coverage of both chains (`--cov-mode 0`). It uses
alignment-derived identity and connected-component clustering; see the
[MMseqs2 clustering criteria](https://github.com/soedinglab/MMseqs2/wiki#clustering-criteria).
The generated table and recipe are `sequence_clusters.tsv` and
`sequence_clustering.json`. Alternatively supply `--clusters` with a representative/
member TSV covering all sequence hashes. Omitting both options uses exact
sequences only and does not provide homology separation.

Every multimer connects all of its chain clusters. These connected groups, all
conformers of a source, and all recognized copies/assemblies of one PDB entry
stay entirely in one split. Large connected groups can constrain the validation and test
fractions or make a split impossible. Training checks exact sequence, annotated
cluster and PDB-entry overlap. MMseqs2 is a heuristic sequence search: these checks
enforce separation of the supplied clusters, not an exhaustive pairwise identity
guarantee across splits.

With `data.sampling=auto` (default), split manifests use **cluster-first sampling**:
shuffle chain cluster representatives once per epoch, choose a PDB entry uniformly
within each cluster, then choose one full model/assembly uniformly for that entry.
Repeated homomer chains do not add probability; extra conformers do not increase
an entry's probability. A multimer can be selected through each distinct cluster
it contains. All structure records remain available for random sampling; redundancy
is controlled by cluster sampling rather than discarding alternative structures.
The usual residue crop is applied after loading the full complex; set
`data.crop_size=0` to train on all retained residues/chains. Custom filenames use
`source` as entry identity unless an explicit `pdb_id` is supplied in the manifest.

An epoch contains one draw per cluster (with tail padding for equal DDP step
counts). The same seed/epoch reproduces sampling across workers and ranks.
Validation evaluates fixed full records with the configured crop. Legacy manifests
without `chain_clusters` retain uniform row sampling under `auto`; set
`data.sampling=cluster` to require clustering, or `data.sampling=record` to select
uniform rows explicitly. The PDB trial wrapper requires cluster sampling.

Optional `data.source_weights={structure:1,ddi_positive:1,ddi_negative:0.25,sequence:1}`
assigns relative mass per source kind and draws source/cluster pairs with
replacement, followed by entry/model sampling. In record mode it balances rows
within each source instead. Only include present kinds; omitted present kinds
receive mass 1. Label reliability and structural weights are separate from these
sampling probabilities.

## Train and generate

```bash
python -m src.train
python -m src.train generative=beckmann train.precision=float32

torchrun --standalone --nproc_per_node=4 -m src.train \
  data.train_manifest=data/joint/train.jsonl data.val_manifest=data/joint/val.jsonl

python -m src.inference checkpoint=outputs/flow_matching_TIMESTAMP/last.pt \
  fasta=input.fasta embedding_dir=data/embeddings_e1 num_samples=20 \
  write_contact_maps=true
```

For a Beckmann checkpoint, `steps` counts total map evaluations per sample.
The default is 1. Experimental refinement feeds the centered prediction back
at the same read anchor without fresh noise. Compare 1, 2 and 4 passes on
validation first (`train.validation_sample_steps=2` or `4` for training previews).
More passes can reduce diversity or worsen geometry. For FM, `steps` still
counts Euler integration steps.

```bash
python -m src.inference checkpoint=outputs/beckmann_TIMESTAMP/epoch_0010.pt \
  fasta=data/proteins/test.fasta embedding_dir=data/embeddings_e1 steps=2
```

A FASTA record is one system; use `ACDE:GHIK:LMNP` for three chains. Prepare its
embeddings with the same E1/MSA recipe before inference. Single-device CPU/CUDA
and `torchrun` use PyTorch. Exact BM forward-mode JVP requires float32; FM supports
CUDA bfloat16. Sequence encoding is cached once per sampling batch during FM
rollout. There is no CFG or self-conditioning.

### Attention backends

`model.attention_backend=auto` is the default. No command changes are required.

| Setting | Behavior |
| --- | --- |
| `auto` | CUDA: compiled FlexAttention when eligible, otherwise SDPA; CPU: explicit |
| `flex` | Require an eligible CUDA setup; report unsupported configurations clearly |
| `sdpa` | PyTorch scaled dot-product attention |
| `explicit` | Original matrix multiplication/softmax implementation |

Flex eligibility requires PyTorch >=2.6 (2.8+ recommended), an Ampere-or-newer CUDA
GPU (SM80+), Triton, float32/float16/bfloat16, and head dimension 16–256 that is a
power of two. The default head dimension is 64. Core PyTorch 2.5 environments
remain supported through SDPA/explicit. All backends preserve chain gates,
registers, padding and gradients through learned pair/contact/distance biases.
If an eligible Flex kernel exceeds the GPU's per-block resources, `auto` warns
and uses SDPA for that device/dtype/head layout and grad mode for the rest of the
process. Explicit `flex` requests still raise the original error. Other compiler
errors and CUDA memory exhaustion are surfaced.

**BM's complete generative loss always uses explicit attention**, for both its
stopped-JVP target and matching prediction. Direct functorch transforms also take
this exact path. Ordinary BM sampling and auxiliary forwards can use the configured
accelerated backend. Kernel selection changes no weights or checkpoint keys.
Legacy nm-based checkpoints still require their original code.

```bash
# Force FlexAttention for CUDA FM training:
python -m src.train model.attention_backend=flex
# Override the checkpoint's choice at inference:
python -m src.inference attention_backend=sdpa
# Compare attention forward+backward on the cluster:
python -m scripts.benchmark_attention --lengths 256 512 1024 --backward
```

The benchmark checks outputs and learned-bias gradients against explicit attention
and reports first-call time, steady-state time and extra peak allocated memory.
Omit `--backward` for inference; use `--dtype float32` for BM-like sampling precision.
It measures the attention module with supplied biases, not full-model throughput.

SimpleFold2 uses FlexAttention for block-local atom attention and SDPA for global
attention. SurPass keeps its existing global intra/inter-chain pattern; the Flex
score function fuses its masks and learned biases without materializing attention
score/probability matrices. This version does not build sparse block masks or
truncate contacts. Pair biases/contact maps still use quadratic memory, so the
full model is not linear-memory. Speedup depends on length, GPU, precision and
compilation amortization. Triton is used for Flex because trainable captured-bias
backward is required; the newer FA4 backend does not currently support that path.
Small numerical differences and nondeterministic captured-bias gradient atomics
are possible; select explicit for strict comparisons.

When explicitly enabled, the optional annotation objective combines FM/BM with structural inter-chain contacts,
explicit PPI labels, explicit IDR/interface labels, and detached-candidate Cα
quality supervision. Unknown annotations contribute zero loss. See
`configs/train.yaml` for all coefficients. Set unused coefficients to zero;
quality adds an extra model prediction during training. Checkpoints record the
number of supervised labels actually used. Auxiliary scores with no training
labels are reported as untrained instead of as binding probabilities.

Inference writes Cα mmCIF/PDB samples, `generation.json`, and optional
`scores.json` with per-residue quality and explicit-label-trained interaction
scores. `write_contact_maps=true` also saves `ensemble_contacts.npz`: empirical
Cα contact occupancy at 8 Å (`cutoff_angstrom`), chain/residue indices and an inter-chain mask.
Use the mask when analyzing interfaces. Samples remain in generation order;
quality does not filter away flexible conformers. These maps describe generated
samples, not experimental occupancies or dynamical transition rates.

Each save replaces `last.pt` with the full training state. Resume with
`resume=.../last.pt` and keep the model/data/embedding/objective recipe and
world size unchanged. Numbered `epoch_NNNN.pt` snapshots contain full-precision
EMA weights and inference metadata only. Use the default `use_ema=true` with
these files. For online weights use `last.pt` with `use_ema=false`.
Existing full v3 checkpoints remain usable.
The angstrom recipe uses checkpoint format `surpass_ca_v3`. Earlier nm-based
checkpoints need their original code; start a fresh run for this recipe. This repository does not ship newly trained weights.

## Validation

```bash
python -m pytest -q
```

Tests exercise both objectives, stopped BM gradients, full coordinate JVP,
chain permutation and padding, nonzero pair-update gradients, deterministic
resume/inference, sequence-only masking, crop-aware labels, source splitting,
source balancing, quality invariance, and A3M/window alignment. Optional dependency
adapters have contract tests; run real AtomWorks and E1 smoke tests in the installed
cluster environment before large-scale preparation. See the design report for
the precise validation performed for this revision.
