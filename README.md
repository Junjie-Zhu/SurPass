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
Default depths are 4 encoder and 10 decoder blocks, width 768, 12 heads. Persistent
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
MSE + smooth Cα lDDT. Ordinary gated self-attention replaces the separate intra/
inter-chain branches for this trial. Annotation/confidence losses are disabled.
Each checkpoint round saves five fixed-seed validation GT/generated pairs and
periodic/latest checkpoints; no loss-selected best model is written.

Output-JVP rigid-motion removal is off by default. For the optional
pose-insensitive transport trial, set `generative.remove_transport_rigid_motion=true`
in a fresh output directory; endpoint MSE retains its separate Kabsch alignment.

See **[the complete PDB trial pipeline and loss equations](docs/pdb_trial.md)**.

```bash
# Download 1000 protein-containing X-ray/EM entries at resolution <5 Å, then prepare/split:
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

## Install

Use **Python 3.12+** and install a suitable PyTorch build for your cluster first.
AtomWorks 3.1.2 requires Python 3.12 and supplies its compatible Biotite dependency.
E1 code is pinned to the revision used by the inspected SimpleFold2 implementation;
its default weights revision is pinned separately by the embedding script.

```bash
pip install -e '.[structure,e1,test]'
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
  --manifest data/proteins/manifest.jsonl --val-fraction 0.01

python -m scripts.prepare_embeddings \
  --fasta data/proteins/sequences.fasta --output data/embeddings_e1 \
  --msa-dir /path/to/local_a3m --device cuda
```

Preparation recursively finds PDB/mmCIF files, including `.ent` and gzip files.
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

Entries/assemblies are capped at **10,000 total polymer residues / 100,000 atoms**.
Local input is capped at 64 MiB compressed and decompressed. A streaming metadata
check rejects oversized assembly expansions before AtomWorks runs. Each retained
protein chain needs a full sequence of **20–2048 residues inclusive**, at least
20 valid mapped Cα atoms, and non-collapsed coordinates. Unusable chains are
removed; models with no usable chains are discarded. FASTA is generated only
from retained coordinate-backed chains. `rejected.jsonl` and
`preparation_summary.json` record filtering and limits. A changed preparation
manifest invalidates old train/validation splits. The trial wrapper exposes
`MAX_ENTRY_RESIDUES`, `MAX_ENTRY_ATOMS`, `MAX_FILE_MB`, `MIN_SEQUENCE_LENGTH`, and
`MAX_SEQUENCE_LENGTH` for explicit overrides.

Outputs are `manifest.jsonl`, `structures/*.npz`, `sequences.fasta`, and
`errors.jsonl`. Cached/exported coordinates are Å; physical geometry and losses
use nm. Learned Cartesian inputs are **Å/16**, and the head outputs are multiplied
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
The trial wrapper passes `--manifest` to verify coordinate targets and constrain
embedding extraction to sequences in the prepared dataset. Standalone extraction
should supply it as well when generating training features. Rejection reports
are `rejected_sequences_shard_NNNN.jsonl` inside the embedding directory.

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
  --output data/joint --val-fraction 0.01
```

This produces combined `train.jsonl`, `val.jsonl`, and `sequences.fasta`. Train on
the combined files with the additional source settings left null to avoid double
loading. Exact chain sequences and conformers from one source stay in one split.
For homology-separated validation supply `--clusters` with an MMseqs representative/
member TSV covering all sequence hashes. Training rejects exact chain overlap
between validation and all configured training sources. This check alone does
not establish homology separation. Large connected groups can constrain splits.

By default, each manifest row is sampled uniformly. Optional
`data.source_weights={structure:1,ddi_positive:1,ddi_negative:0.25,sequence:1}`
assigns relative probability mass per source group and draws with replacement;
only include groups present in the input. Omitted present groups receive mass 1.
Group balancing is reproducible across epochs/ranks. Label reliability weights
and structural weights are separate from source sampling probabilities.

## Train and generate

```bash
python -m src.train
python -m src.train generative=beckmann train.precision=float32

torchrun --standalone --nproc_per_node=4 -m src.train \
  data.train_manifest=data/joint/train.jsonl data.val_manifest=data/joint/val.jsonl

python -m src.inference checkpoint=outputs/flow_matching/last.pt \
  fasta=input.fasta embedding_dir=data/embeddings_e1 num_samples=20 \
  write_contact_maps=true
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
Compilation errors on an otherwise eligible setup are surfaced; use `sdpa` or
`explicit` to diagnose them. `auto` does not hide runtime/compiler/OOM failures.

**BM's complete generative loss always uses explicit attention**, for both its
stopped-JVP target and matching prediction. Direct functorch transforms also take
this exact path. Ordinary BM sampling and auxiliary forwards can use the configured
accelerated backend. Changing kernels adds no weights; existing v2 checkpoint
weights remain compatible. Older v2 recipes without this setting default to auto.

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
Cα contact occupancy at 0.8 nm, chain/residue indices and an inter-chain mask.
Use the mask when analyzing interfaces. Samples remain in generation order;
quality does not filter away flexible conformers. These maps describe generated
samples, not experimental occupancies or dynamical transition rates.

`last.pt`, periodic checkpoints, `config.yaml`, and `metrics.jsonl`
contain the reproducible training state. No best checkpoint is selected from loss. Resume with `resume=.../last.pt`; the
model/data/embedding/objective recipe and world size must remain unchanged.
The new architecture uses checkpoint format `surpass_ca_v2`; old v1 models must
be retrained. This repository does not ship newly trained weights.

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
