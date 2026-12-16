# First PDB trial

The default `configs/train.yaml` now runs **plain Beckmann maps + smooth Cα lDDT**
on prepared protein structures. The model uses standard gated self-attention over
all residues (`chain_gated: false`), with no separate intra/inter-chain attention
branches and no chain-count filter. The residue crop budget remains 256. Entry/
assembly size caps exclude oversized structures before coordinate parsing and expansion.
Existing relative-chain/position and smooth geometry biases remain in the model.

## Run the pipeline

Run commands from the SurPass repository. Python 3.12+ is required for AtomWorks.
Install a suitable PyTorch/CUDA build, then:

```bash
pip install -e '.[structure,e1,test]'
```

The pipeline has five independently runnable stages: `download`, `prepare`,
`split`, `embed`, `train`. Defaults are 1000 downloaded entries, 16 preparation
workers, batch size 2 per GPU, and one GPU process. Data stay under
`data/pdb_trial`; output is `outputs/pdb_trial_beckmann`.

```bash
bash scripts/run_pdb_trial.sh download
bash scripts/run_pdb_trial.sh prepare
bash scripts/run_pdb_trial.sh split
```

For an existing local PDB/mmCIF mirror, skip downloading:

```bash
PDB_RAW_DIR=/path/to/pdb_mirror bash scripts/run_pdb_trial.sh prepare
bash scripts/run_pdb_trial.sh split
```

The downloader follows IDPFold2's experiment-type/resolution filtering: only
**X-ray diffraction or electron microscopy (EM)** entries containing protein,
with a reported resolution **strictly below 5 Å**. Exactly 5 Å, missing/invalid
resolution, NMR, other experimental methods and computed/integrative models are
excluded. EM uses PDB's `ELECTRON MICROSCOPY` method category, matching IDPFold2's
coarse EM selection. There is no upper or lower chain-count filter. Download
queries cap deposited models and candidate assemblies at **10,000 total polymer
residues** and **100,000 atoms**. These include all polymer types, not only the
protein chains eventually retained for training.
It freezes IDs, experiment methods, size caps and the resolution cutoff in
`raw/selection.json` and `raw/selected_ids.txt`, downloads compressed mmCIF,
validates gzip/mmCIF contents, retries transient HTTP failures with rate limiting,
and logs checksums/statuses. Repeating a command reuses completed downloads.
Use `PDB_IDS=/path/to/ids.txt` for an explicit list (the same filters still apply,
then the limit selects eligible IDs in file order) or `PDB_LIMIT=0` for all matching
entries. Snapshots from before these filters are rejected. Changing the downloaded selection requires a new output directory or
`python -m scripts.download_pdb ... --refresh-selection`. A full PDB mirror is
better obtained through the official archive/rsync service and used via
`PDB_RAW_DIR` than fetched entry by entry for this small-trial script.
When preparing a downloader output directory, only IDs in its current
`selection.json` are used; files left over from an older selection stay on disk
but do not enter the prepared manifest. A separate local mirror without a
selection snapshot is read as supplied, without a new metadata search.

Preparation uses AtomWorks's first available biological assembly, retains usable
protein chains, and excludes unresolved Cα from coordinate labels. Choose another
assembly policy through `python -m scripts.prepare_dataset --assembly all|asym|ID`.
`--all-models` is available for NMR models; the first model is used otherwise.
The script optionally prepares downloads directly with `download_pdb
--prepare-output ...`, or preprocessing can be run separately as above.

### Entry size and usable chain filters

| Setting | Default | Applied at |
| --- | --- | --- |
| `MAX_ENTRY_RESIDUES` / `--max-entry-residues` | 10,000 | Download query, local deposited/expanded assembly check, prepared model |
| `MAX_ENTRY_ATOMS` / `--max-entry-atoms` | 100,000 | Download query, local atom/assembly expansion check |
| `MAX_FILE_MB` / `--max-file-mb` | 64 MiB | Compressed and decompressed local input size before parsing |
| `MIN_SEQUENCE_LENGTH` / `--min-sequence-length` | 20 | Full chain sequence and minimum observed, valid Cα count |
| `MAX_SEQUENCE_LENGTH` / `--max-sequence-length` | 2048 | Full chain sequence, preparation and E1 input selection |

The sequence interval is **inclusive**, with no truncation to make a chain fit.
CIF metadata and atom rows are streamed before AtomWorks. Assembly operator
counts include Cartesian products and copies, preventing a small asymmetric
unit from expanding into an enormous complex. PDB files use a conservative
BIOMT expansion estimate; the normal trial downloads mmCIF. Exact checks are
repeated on the extracted protein model. Size checks precede chain filtering.

Full polymer sequences retain missing-residue positions for E1 indexing, but
sequence length alone never establishes a usable target. A retained chain must
have at least 20 finite, uniquely mapped Cα atoms, matching its sequence labels,
and non-collapsed coordinates. Empty, unknown-only, unmapped, too short/long, or
almost entirely unobserved chains are discarded. No coordinates are imputed.
Surviving chains retain their relative placement and are renumbered consecutively;
the result may be a subcomplex if other chains were excluded. If no chains
survive, the whole model is discarded. Dropped chains cannot enter the generated
FASTA or the training manifest.

`prepared/rejected.jsonl` records expected size exclusions and chain/model
rejections; `errors.jsonl` records parsing failures. `preparation_summary.json`
records counts and the limits used. Cache recipes include the filters, so changes
rebuild old caches. A changed manifest invalidates old train/validation splits;
rerun `split`. If all targets are discarded, manifest/FASTA are cleared and
preparation stops, preventing an old dataset from being reused accidentally.

Override limits consistently across stages, for example:

```bash
MAX_ENTRY_RESIDUES=6000 MAX_ENTRY_ATOMS=60000 bash scripts/run_pdb_trial.sh download
MAX_ENTRY_RESIDUES=6000 MAX_ENTRY_ATOMS=60000 bash scripts/run_pdb_trial.sh prepare
```

Existing download snapshots with changed size limits need `--refresh-selection`.

### E1 with local MSAs

E1-600m remains the sequence embedder. Supply per-chain unpaired A3Ms computed by
your existing MSA pipeline. If filenames are not already sequence hashes, index
them by the first/query sequence:

```bash
python -m scripts.index_msas \
  --fasta data/pdb_trial/prepared/sequences.fasta \
  --input /path/to/search_results --output data/pdb_trial/msas

MSA_DIR=data/pdb_trial/msas bash scripts/run_pdb_trial.sh embed
```

The indexer creates symlinks and reports missing query MSAs. E1 extraction defaults
to strict `provided` mode: no MSA is silently replaced by single-sequence features.
MSA searches and their databases are external prerequisites; this code does not
send sequences to a public MSA server. Existing E1 model access/authentication or
a local weights cache is needed as before.

For an explicitly **single-sequence E1 first trial**, which changes the embedding
context from the MSA recipe:

```bash
MSA_MODE=single bash scripts/run_pdb_trial.sh embed
MSA_MODE=single bash scripts/run_pdb_trial.sh train
```

The wrapper chooses `embeddings_e1_single`, `embeddings_e1_provided`, or
`embeddings_e1_auto` beneath `DATA_ROOT`, keeping these caches separate. Use the
same `MSA_MODE` for `embed` and `train`; `EMBEDDING_DIR` overrides either path
explicitly (also useful for existing `embeddings_e1` caches). `single` never reads
an MSA, even if `MSA_DIR` is set. `auto` allows missing MSAs and can run without
`MSA_DIR`. Training only reads the cached E1 features; it does not run E1 or an MSA
module. Choose one extraction recipe per directory. For GPU embedding shards,
run distinct `EMBED_SHARD=0 ... N-1 EMBED_SHARDS=N` commands and wait for every
shard to finish before training. Each default shard loads frozen E1 independently.

The wrapper explicitly selects **E1** and passes the prepared manifest through
`--manifest`. Before loading E1 weights, it validates the referenced coordinate
targets and accepts only their sequence hashes. Standalone extraction can pass
the same option:

```bash
python -m scripts.prepare_e1_embeddings \
  --fasta data/pdb_trial/prepared/sequences.fasta \
  --manifest data/pdb_trial/prepared/manifest.jsonl \
  --output data/pdb_trial/embeddings_e1_single --msa-mode single
```

E1 also filters full FASTA chains to 20–2048 residues and drops empty, invalid,
or unknown-only sequences before looking for MSAs/loading model weights. FASTA
entries absent from the manifest are discarded. Empty/invalid targets in an old
manifest cause a clear error to rerun preparation; they are never embedded as
sequence-only training targets. Rejections are written to
`rejected_sequences_shard_NNNN.jsonl`. Bare FASTA has no coordinate evidence;
`--manifest` provides that check. The default 2048-residue window fits each
accepted query in one pass. Limits are part of the extraction recipe: use a
fresh embedding directory when changing an old recipe.

For each chain independently, A3M insertion columns are removed and homologs
are aligned to query positions to select matching windows. Gaps are then removed
from the selected homolog fragments. E1 receives comma-separated sequences in
the order `homolog1,homolog2,...,query`, using its block-causal multi-sequence
attention so query tokens can use the preceding homolog context. Only the query
residue embeddings are saved, with boundary/context tokens discarded. This is
retrieval context, not an aligned MSA tensor fed to SurPass, and there is no
paired inter-chain MSA. `single` supplies only `query` to the same frozen E1.

### Train, inspect and resume

```bash
# One GPU, plain BM, full default model:
bash scripts/run_pdb_trial.sh train

# Four GPUs, batch size 2 per GPU:
NPROC=4 BATCH_SIZE=2 bash scripts/run_pdb_trial.sh train

# Shorter trial / lower memory, with explicit overrides:
bash scripts/run_pdb_trial.sh train train.epochs=10 data.crop_size=128 train.batch_size=1

# Resume the same recipe; the saved run config is authoritative:
python -m src.train --config outputs/pdb_trial_beckmann/config.yaml \
  resume=outputs/pdb_trial_beckmann/last.pt train.epochs=50
```

To run every stage in a single-sequence trial, explicitly select that context:

```bash
MSA_MODE=single PDB_LIMIT=1000 bash scripts/run_pdb_trial.sh all train.epochs=10
```

Alternatively, set `MSA_DIR` for `all`. For an existing mirror, combine
`PDB_RAW_DIR=/path/to/mirror` with that command. Set `DATA_ROOT`, `OUTPUT_DIR`,
`WORKERS`, `NPROC`, `BATCH_SIZE`, and `PYTHON` through environment variables as
needed. No Slurm submission or training run is performed by updating the code.

The optional FM control uses the same structure/alignment/lDDT helpers:

```bash
GENERATIVE=flow_matching bash scripts/run_pdb_trial.sh train train.precision=bfloat16
```

GPU BM training stays float32 and uses explicit attention for its full generative
loss/JVP. FM and ordinary sampling retain the selectable Flex/SDPA backends.
The BM default uses one network evaluation per generated conformation.

## Cached preprocessing and split

`prepare` writes uncompressed, memory-mappable structured `.npy` coordinate/feature
arrays and a manifest containing full chain sequences, sequence hashes and chain
labels. No PDB/mmCIF parsing, assembly construction or gzip/NPZ decompression is
performed while training. Only cache loading, residue cropping, centering, random
rotation and selected-row E1 embedding lookup remain on the data path. Repeated
preparation reuses unchanged sources/caches; `--force` rebuilds them. The legacy
NPZ format is still supported by `--cache-format npz`.

The split groups exact chain sequences and same-source conformers, and requires
at least five validation records in this pipeline. It writes `train.jsonl`,
`val.jsonl`, and a deduplicated chain `sequences.fasta`. Optional `CLUSTERS` points
to an MMseqs representative/member TSV for homology-aware grouping. The default
exact-sequence split is a development split, not a homology-separated benchmark.
No experimental PPI, artificial negative, IDR or confidence annotations are used.

## Coordinate augmentation and alignment

After cropping, subtract the **whole-complex** Cα centroid and apply one uniformly
sampled proper SO(3) rotation to every chain together. Residues retain their
relative placement and handedness. The training rotation changes each epoch;
validation crops/labels are deterministic. Gaussian noise is centered over the
same whole-complex mask.

For endpoint coordinate loss, fit the augmented GT to the detached prediction
with a masked Kabsch rotation and translation, constrained to determinant +1.
The fit is stopped: gradients flow to the prediction, not through the SVD.
Alignment is **global**, never independently per chain. There is no chain
permutation matching in this first trial.

For BM, the transport target stays in the interpolant's original coordinate
frame. Its JVP is taken through the raw coordinate predictor, with neither
alignment nor smooth lDDT inside the JVP. The endpoint term is changed to a shape
constraint up to rigid pose; this is an intentional SO(3)-invariant protein
adaptation of BM's original fixed-frame boundary condition. No claim is made that
the unmodified fixed-frame BM theory transfers unchanged to this adaptation.

## Exact losses

Caches and exported structures use **Å**. Dataset labels, interpolants, noise,
public model outputs, and geometric losses use **nm**. At the learned Cartesian
projection the input is divided by `16/10 = 1.6`, exactly **x_Å/16**. The linear
coordinate head produces dimensionless values, multiplied by `1.6` to restore
nm, exactly **output ×16 Å**. This applies to BM endpoints and FM coordinates/
velocities. `model.coordinate_scale_angstrom=16.0` controls both boundaries.
Geometric attention distance bases and lDDT continue to use physical nm. No
structure cache regeneration is needed, and noise remains at its existing 1 nm
standard deviation before whole-complex centering. Older v2 inference recipes
without the scale field retain their original direct-nm projection/head.

Define masked, per-complex coordinate error in nm² by

\[
\operatorname{MSE}_m(a,b)=\frac{\sum_i m_i\|a_i-b_i\|^2}{3\sum_i m_i}.
\]

Let `x` be the centered, augmented label, `z` centered Gaussian noise,
`I_t=(1-t)z+t x`, and `T` the coordinate endpoint map at fixed boundary level
`gamma` (the paper's guidance strength `omega` is 1: unguided). Following
[SBM Algorithm 2, page 29](https://arxiv.org/pdf/2611.28286#page=29), draw per example:

| Variable | Sampling law |
| --- | --- |
| `gamma` | Uniform `[anchor_min,1]`, default `[0.8,1]` |
| `t` (paper `S`) | 50% `sigmoid(Normal(-1.2,1))`, 50% Uniform `[0.3,gamma]` |
| `s` (paper `S′`) | 50% exactly `gamma`, 50% Uniform `[gamma,1]` |

Only `gamma` enters the network, held fixed through the coordinate JVP; `t` and
`s` select the inputs. The logit-normal branch can exceed `gamma`; do not clip it
to the late-uniform interval. Inference still uses `read_anchor=0.9` and one call.

\[
y_t=\operatorname{sg}\left[T(I_t;\gamma)+J_T(I_t;\gamma)(x-z)\right],
\qquad
L_{\mathrm{transport}}=\mathbb E\,\operatorname{MSE}_m(T(I_t;\gamma),y_t).
\]

The transport target is stopped and is **not** Kabsch aligned. At the endpoint,

\[
\hat x_s=T(I_s;\gamma),\qquad
L_{\mathrm{endpoint}}=\mathbb E\,\operatorname{MSE}_m
\left(\hat x_s,\operatorname{sg}[\operatorname{Align}(x,\hat x_s)]\right).
\]

For observed, distinct residue pairs with reference distance below 1.5 nm, define
`Delta_ij = |d_pred_ij - d_gt_ij|`. The smooth lDDT loss is

\[
L_{\mathrm{smooth}}=
\mathbb E\left[\frac{1}{|P|}\sum_{(i,j)\in P}
\left(1-\frac14\sum_{\tau\in\{0.05,0.10,0.20,0.40\}}
\sigma\left(\frac{\tau-\Delta_{ij}}{0.10}\right)\right)\right].
\]

It covers both intra- and inter-chain pairs present in the reference crop.
An example without valid pairs contributes zero. The plain sigmoid form has a
constant loss floor of about 0.196 even for perfect geometry; it is not a hard
lDDT score or a confidence label. Alignment is unnecessary for this distance term.

**The first trial uses exactly**

\[
\boxed{L=L_{\mathrm{transport}}+L_{\mathrm{endpoint}}+L_{\mathrm{smooth}}.}
\]

The default keeps all three coefficients at 1, with no residual normalization or
gradient balancing, as requested for the plain first trial. There is no bond/
contact classification, PPI, IDR, interface or confidence loss. Set
`losses.smooth_lddt_weight=0` for a BM-MSE ablation. Structural reliability weights
remain available for mixed datasets; ordinary PDB records have unit weight.

### What transport training does

See [the detailed transport/alignment analysis](transport_alignment.md) for the
stopped gradient, frame distinction, and shared versus independent fits. The
default trial keeps raw transport and endpoint-only alignment.

`J_T(I_t)(x-z)` is a Jacobian-vector product: the directional change in the
predicted endpoint when the input moves toward the sampled structure. BM wants
the endpoint map to be constant along its autonomous probability current. The
boundary regression anchors the endpoint values; transport propagates that
constraint into noisy regions, enabling the final `T(z;gamma)` read.

The vector `x-z` is a stochastic direction. The conservation condition concerns
its conditional average at an input, not constancy along every independently
sampled straight noise/data segment. Crucially, the entire target is stopped.
Although the numerical residual is `-J_T(x-z)`, this is **not** ordinary backprop
through a squared Jacobian penalty: differentiation reaches only the prediction
branch. This avoids second derivatives and implements the stopped map update.
Transport alone admits constant maps; the boundary term prevents that collapse.

### Optional pose-insensitive transport

`generative.remove_transport_rigid_motion` defaults to **false**. For a second,
fresh trial, enable it in a separate output directory:

```bash
OUTPUT_DIR=outputs/pdb_trial_bm_projected bash scripts/run_pdb_trial.sh train \
  generative.remove_transport_rigid_motion=true
```

This fits and subtracts one global translational/angular velocity from the
output JVP, around the predicted coordinates. The stopped target becomes
`sg(prediction + shape_jvp)`. The interpolant and input tangent `x-z` stay the
same. Endpoint MSE independently keeps `losses.rigid_alignment=true`; its Kabsch
fit is not reused. Global size, internal deformation and relative chain motion
remain in transport. The geometry and references are in the
[detailed analysis](transport_alignment.md#practical-rigid-motion-projection).
This is an experimental BM adaptation.

With projection enabled, `bm_transport_mse` is the projected residual. Two extra
diagnostics, `bm_transport_unprojected_mse` and
`bm_transport_removed_rigid_mse`, show the raw and removed components. Optional
paper weighting below applies to the projected residual when enabled. The flag
is saved in the run configuration; switching it requires a fresh run rather
than resuming the baseline checkpoint. Keep the same embedding/MSA settings
across the comparison.

### Optional paper-style weighting

```bash
MSA_MODE=single bash scripts/run_pdb_trial.sh train \
  losses.bm_normalize_transport=true losses.bm_balance_gradients=true
```

With `r_b = MSE_m(T(I_t),y_t)`, normalization uses
`r_b / stop_gradient(r_b + bm_transport_epsilon)`. The default epsilon is 0.01
**in this code's nm²/3N residual convention**. This transfers the paper's recipe
form, not its image-latent numerical scale. It applies only to transport.

Let `g_tr` and `g_end` be final linear coordinate-weight gradients of the two
batch-averaged losses (after optional residual normalization and fixed weights).
Balancing multiplies each loss by `max(norm(g_tr),norm(g_end))/norm(g_term)`;
the larger-gradient term keeps factor 1. Factors are stopped; a zero norm keeps
factor 1. This is Algorithm 2's immediate scale-up rule, without the additional
EMA smoothing used in some experiment-specific recipes. Head gradients are
computed analytically, including output scaling/masking/centering. Distributed
structure training averages these gradients across ranks before taking norms;
validation computes local norms without collectives. Smooth lDDT stays outside
this two-term balance and keeps its separate coefficient. No balancer history
needs checkpointing. `bm_transport_weight` and `bm_endpoint_weight` also allow
explicit fixed coefficients, both default 1; do not assume an image-specific
factor such as 2000 transfers to protein coordinates.

FM reconstructs `x_hat = I_t + (1-t) v_theta` for velocity prediction, and uses
aligned coordinate MSE divided by `(1-t)^2 + 1e-5`, plus the same smooth term.
It is a control; BM remains the default.

Loss code is separated into `src/losses/coordinates.py`, `geometry.py`,
`structure.py`, and opt-in `annotations.py`. BM's interpolants/JVP construction
remain in `src/generative/beckmann.py`. Progress and `metrics.jsonl` report the
three BM terms independently as `bm_transport_mse`, `bm_endpoint_aligned_mse`,
and `endpoint_smooth_lddt`.
When enabled, normalization and balance factors/norms are logged separately.

## Checkpoints and structure pairs

Each checkpoint round (default every epoch, and always the final epoch) writes:

- `last.pt` and `epoch_NNNN.pt`, containing online/EMA weights and resume state.
- `validation_samples/epoch_NNNN/01_gt.cif` and `01_pred.cif`, through pair 05.
- `samples.json`, with source IDs, crop index mappings, fixed seeds and geometry diagnostics.

The generated structures start from Gaussian noise using only sequence features;
GT coordinates are never passed to the sampler. EMA predictions are rigidly
aligned to GT only for display. Chain identities and sequence gaps are preserved
in mmCIF, including complexes exceeding PDB's 62-chain format limit. The same
validation examples and sampling seeds are used at each round; preview generation
restores training RNG state. A custom validation set smaller than five exports
all available examples without duplicating them; the supplied pipeline enforces
at least five.

At startup, rank 0 prints train/validation dataset statistics and saves
`dataset_summary.json`: structure/sequence-only/coordinate-target counts,
unique structure sources and chain sequences, monomer/dimer/multimer counts,
full chain sequence and observed Cα length statistics, crop settings, embedding
recipe, preparation recipes, and nominal global batch/optimizer steps per epoch.
Counts describe the full manifests before cropping and distributed/source
sampling; chain instances include repeated conformers and assembly copies.
Summary generation reads manifest/FASTA metadata without sampling the dataset,
loading coordinate/embedding caches or consuming training RNG.

`config.yaml` and `metrics.jsonl` record settings and individual train/validation
losses. **There is no loss-selected best checkpoint and no `best.pt` is written.**
Use the saved structures/independent ensemble diagnostics to inspect sample
quality. Old training objectives/chain-gated models need a fresh run for this
trial; the old config must not be used to resume a different objective.

## Verification and limits

Local tests exercise proper rotation, reflection rejection, global (not per-chain)
alignment, stopped-fit gradients, the sigmoid distance formula, memory-mapped
cache reuse, no chain-count cap, download/resume behavior with mocked HTTP,
noise-only preview generation, and fixed-seed/RNG-preserving exports. They also
run a full cached-data BM training round with five exported validation pairs.
Existing FM/BM derivative, resume, sampling and attention tests remain in use.

Real PDB downloads, installed AtomWorks/E1 execution, CUDA FlexAttention and
multi-GPU DDP still require validation on the cluster. Those optional dependencies
and CUDA are not available in the local test environment. No large dataset was
downloaded or full training started during this update.

Primary data-service documentation:
[Search API](https://search.rcsb.org/) and
[File download services](https://www.rcsb.org/docs/programmatic-access/file-download-services).
