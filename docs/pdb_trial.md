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
conda install -c conda-forge -c bioconda mmseqs2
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
| `MEMORY_BUDGET_GB` / `--memory-budget-gb` | Automatic | Total cgroup-charged memory (RSS fallback); 75% of tightest detected allocation |
| `PREPROCESS_WORKERS` / `--preprocess-workers` | `WORKERS` | Processes for directory discovery and selected-file checks |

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
rebuild old caches. A changed manifest invalidates old train/validation/test splits;
rerun `split`. If all targets are discarded, manifest/FASTA are cleared and
preparation stops, preventing an old dataset from being reused accidentally.

AtomWorks output is muted; recovered parser messages do not count as failures.
Actual failures are summarized at completion. Workers are reused across entries,
amortizing AtomWorks imports. Worker concurrency is controlled solely by total
cgroup-charged memory, or summed coordinator/worker RSS when unavailable. Entry/sequence limits in the table
are dataset eligibility filters, checked inside the preparation workers.

The detector resolves custom cgroup mount paths, namespaces and ancestor limits.
Node RAM does not establish a Slurm job/step allocation. If a Slurm cgroup limit
cannot be read, set an explicit budget based on the actual job/step limit.
Budgets above a detected allocation are rejected. `memory_limits.json` records
all detected limits and the selected budget.

At approximately 0.2-second intervals, the scheduler reads cgroup usage where
available, otherwise Linux procfs/macOS libproc process RSS. Under memory pressure it releases idle workers
first. If active work still exceeds the total budget, it interrupts the largest
resident worker and retries that file alone after other active files finish. A
file that still exceeds the total budget is reported in `errors.jsonl`.
No per-worker memory limits or aggregate atom/residue admission limits apply.
Sampling can miss sudden allocation spikes; keep headroom below the job limit.

`preparation_memory.jsonl` records worker PID/task number, elapsed time, current
RSS before/after each file, lifetime peak RSS, total accounted memory, summed RSS
and retries. `preparation_runtime.jsonl` flushes a snapshot of coordinator/worker
RSS and active file paths once per second for post-OOM diagnosis. Other log writes
are buffered. The progress bar shows the accounting source.
Discovery/selected-file checks have a progress bar before the preparation bar;
selected files are checked with one directory listing per PDB shard. `--force`
skips old-manifest loading. For a 128 GiB job allocation:

```bash
WORKERS=64 MEMORY_BUDGET_GB=96 bash scripts/run_pdb_trial.sh prepare
```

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

The wrapper explicitly selects **E1** and passes `--manifest`. Before loading E1
weights, extraction reads the manifest as a stream and accepts only its target
sequence hashes. The default `--manifest-validation auto` reuses validation
metadata from the known preparation recipe without reopening every NPZ/NPY.
Older manifests and stricter extraction filters fall back to coordinate checks
with bounded I/O threads. Use `--manifest-validation full` to reread every cache
and detect corruption/deletion after preparation; auto trusts preparation metadata.
Standalone extraction can pass the same options:

```bash
python -m scripts.prepare_e1_embeddings \
  --fasta data/pdb_trial/prepared/sequences.fasta \
  --manifest data/pdb_trial/prepared/manifest.jsonl \
  --output data/pdb_trial/embeddings_e1_single --msa-mode single --workers 16
```

Manifest validation, sequence selection, cache directory scanning and cache
checks have separate progress bars. `--workers` (alias `--preprocess-workers`)
controls startup I/O threads; GPU extraction still loads one E1 model and runs
sequentially. The wrapper forwards `PREPROCESS_WORKERS`, defaulting to `WORKERS`.
Existing embeddings are discovered by one directory listing, then metadata/MSA
fingerprints are checked in parallel. The startup report
`embedding_preparation_shard_NNNN.json` records how many models used preparation
metadata versus coordinate reads, and how many sequences are cached/pending.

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

Defaults now use the dense 98.2M model, angstrom coordinates, W&B, and timestamped
trial directories. See [the pretraining review](pretraining_check.md) for the
cluster paths and the 40 GB memory calculation/probe.

```bash
# One GPU, plain BM, full default model:
bash scripts/run_pdb_trial.sh train

# Four GPUs, batch size 2 per GPU:
NPROC=4 BATCH_SIZE=2 bash scripts/run_pdb_trial.sh train

# Shorter trial / lower memory, with explicit overrides:
bash scripts/run_pdb_trial.sh train train.epochs=10 data.crop_size=128 train.batch_size=1

# Resume the same recipe; the saved run config is authoritative:
RUN=outputs/pdb_trial_beckmann_TIMESTAMP  # Use the directory printed at startup.
python -m src.train --config "$RUN/config.yaml" \
  "resume=$RUN/last.pt" train.epochs=50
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

The wrapper clusters individual, exactly deduplicated chain sequences using
MMseqs2 at **30% identity and 80% coverage of both chains**. It uses alignment-derived
identity (`--alignment-mode 3 --seq-id-mode 0`), symmetric coverage (`--cov-mode 0`),
and single-step connected-component clustering (`--cluster-mode 1`). The options
follow the [MMseqs2 guide](https://github.com/soedinglab/MMseqs2/wiki#clustering-criteria).
Change the thresholds with `SEQUENCE_IDENTITY`, `CLUSTER_COVERAGE`, and CPU usage
with `CLUSTER_THREADS` (defaults to `WORKERS`); `MMSEQS` selects the executable.
Alternatively `CLUSTERS=/path/to/table.tsv` supplies a representative/member table
covering every hash in `sequences.fasta` and skips running MMseqs2.

The split joins all chain clusters occurring in each multimer, all same-source
conformers and all recognized records of one PDB entry. Every resulting connected
group stays in one split, so a partner chain cannot leak through a different
complex. The wrapper targets 2% validation (minimum five records) and
2% test (override with `TEST_FRACTION`). Whole groups can change these fractions
or prevent a split. Use `prepared/test.fasta` for inference after model selection.
Train afresh after splitting to avoid testing on previously seen examples. Sequence search is
heuristic, so separation of these clusters is not an exhaustive all-pairs identity
guarantee. No annotation sources are used in this trial.

Outputs include `train.jsonl`, `val.jsonl`, `test.jsonl`, `test.fasta`, `sequences.fasta`, `sequence_clusters.tsv`,
`sequence_clustering.json` (input digest and parameters), `split_summary.json`, and
`chain_map.jsonl`. Each chain-map row links a sequence hash and cluster representative
to its chain index, PDB ID, full structure record and split. Standard PDB mirror
filenames supply the PDB ID; custom names fall back to `source`, or can supply
`pdb_id` explicitly. The manifests carry aligned `sequence_keys`/`chain_clusters`
lists, preserving repeated assembly chains.

The wrapper trains with `data.sampling=cluster`: shuffle representatives, visit
each chain cluster once per epoch, choose an entry uniformly, and then choose a
full model/assembly uniformly from that entry. Homomer copies and extra conformers
do not increase an entry's within-cluster mass. A multimer can be selected through
each distinct chain cluster it contains. Structures remain available within clusters;
sequence deduplication does not delete alternative conformations. An epoch now has
one draw per cluster, with DDP tail padding to keep step counts equal across ranks.
Validation evaluates all its records deterministically. Startup summaries report
cluster counts and epoch draw counts as well as record counts.

Rerun `split` for existing prepared caches to add this metadata; no structure
repreparation or embedding extraction is needed if the sequences are unchanged.
The direct split CLI still permits an exact-sequence development split when neither
`--sequence-identity` nor `--clusters` is given. Direct training uses
`data.sampling=auto`: annotated manifests select cluster sampling, legacy manifests
fall back to uniform rows. `data.sampling=record` restores row sampling explicitly.
Full structures are selected before the existing 256-residue crop. For every
retained residue/chain, disable the crop:

```bash
bash scripts/run_pdb_trial.sh train data.crop_size=0
```

The current crop policy is `interface_sequential_v2`; see
[the crop and preview specification](cropping.md). Spatial crops prefer a
deterministic interface center, while sequential crops stop before adding a
fragment shorter than the configured remainder threshold. Variable-length crops
are padded by the batch collator. Validation loss uses these same deterministic
training-style crops; validation **generation** instead selects complete chains
under the separate `train.validation_max_residues` budget.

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

Caches, dataset labels, interpolants, noise, public model outputs, and geometric
losses all use **Å**. Learned Cartesian inputs are **x_Å/16**; the dimensionless
coordinate head is multiplied by **16 Å**. This applies to BM endpoints and FM
coordinates/velocities. `model.coordinate_scale_angstrom=16.0` controls both
boundaries. Distance bases extend to `model.distance_max_angstrom=30.0`; Gaussian
noise uses `generative.noise_scale_angstrom=10.0` before whole-complex centering.
Prepared caches stay unchanged. New checkpoints use `surpass_ca_v3`; legacy
nm-based checkpoints need their original code and cannot be silently resumed.

Define masked, per-complex coordinate error in Å² by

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
to the late-uniform interval. Inference defaults to `read_anchor=0.9` and one call.
Experimental `steps=2` or `steps=4` repeats the map at that fixed anchor.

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

For observed, distinct residue pairs with reference distance below 15 Å, define
`Delta_ij = |d_pred_ij - d_gt_ij|`. The smooth lDDT loss is

\[
L_{\mathrm{smooth}}=
\mathbb E\left[\frac{1}{|P|}\sum_{(i,j)\in P}
\left(1-\frac14\sum_{\tau\in\{0.5,1.0,2.0,4.0\}}
\sigma\left(\frac{\tau-\Delta_{ij}}{1.0}\right)\right)\right].
\]

It covers both intra- and inter-chain pairs present in the reference crop.
An example without valid pairs contributes zero. The plain sigmoid form has a
constant loss floor of about 0.196 even for perfect geometry; it is not a hard
lDDT score or a confidence label. Alignment is unnecessary for this distance term.

### Coordinate scale and local backbone supervision

The default BM objective with raw transport and no gradient balancing is

\[
L=0.01(L_{\mathrm{transport}}+L_{\mathrm{endpoint}})+L_{\mathrm{smooth}}
+0.1 L_{\mathrm{bond}}+0.2 L_{\mathrm{chirality}}.
\]

`losses.coordinate_mse_weight=0.01` Å⁻² preserves the earlier nm-scale
objective because squaring a distance in Å gives 100 times the value in nm.
A raw per-coordinate MSE of 25 Å² therefore contributes 0.25 before any
additional weights. This scalar does not rescale coordinates or change the
reported MSE. It applies to endpoint MSE, raw transport MSE and the FM MSE.
Normalized BM transport bypasses it. The model's 16 Å input/output scale is
independent. BM gradient balancing uses the already scaled MSE gradients.

Both methods supervise local geometry on their predicted clean coordinates.
BM uses the boundary prediction only, outside the transport JVP. FM uses the
reconstructed endpoint, without additional time weighting for local terms.

- `losses.bond_weight=0.1` Å⁻¹ multiplies smooth L1 error (β = 0.5 Å)
  between predicted and observed adjacent Cα distances.
- `losses.chirality_weight=0.2` multiplies the mean squared difference in
  signed triple products `(u × v) · w` of three successive normalized Cα
  displacements. The denominator for each vector is floored at 0.5 Å for
  stability. Proper rotations preserve this value and reflections reverse it.

Each loss averages over valid windows within a structure, then across structures
using reliability weights. Chain boundaries, residue or sequence gaps, missing
observations and padding interrupt windows. Structures without eligible windows
are excluded from that term. Empty batches of windows contribute zero.
Both weights are initial choices for a new run. Set both to zero to recover
the previous objective. Also set `losses.smooth_lddt_weight=0` for MSE alone.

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
`r_b / stop_gradient(r_b + bm_transport_epsilon_angstrom2)`. The default epsilon
is **1.0 Å²** in the 3N residual convention. The normalized transport ratio is
dimensionless and is not multiplied by `coordinate_mse_weight`; endpoint and FM
MSE still receive that factor. This transfers the paper's recipe
form, not its image-latent numerical scale. It applies only to transport.

Let `g_tr` and `g_end` be final linear coordinate-weight gradients of the two
batch-averaged losses (after optional residual normalization and fixed weights).
Balancing multiplies each loss by `max(norm(g_tr),norm(g_end))/norm(g_term)`;
the larger-gradient term keeps factor 1. Factors are stopped; a zero norm keeps
factor 1. This is Algorithm 2's immediate scale-up rule, without the additional
EMA smoothing used in some experiment-specific recipes. Head gradients are
computed analytically, including output scaling/masking/centering. Distributed
structure training averages these gradients across ranks before taking norms;
validation computes local norms without collectives. Smooth lDDT and local losses stay outside
this two-term balance and keep separate coefficients. No balancer history
needs checkpointing. `bm_transport_weight` and `bm_endpoint_weight` also allow
explicit fixed coefficients, both default 1; do not assume an image-specific
factor such as 2000 transfers to protein coordinates.

FM reconstructs `x_hat = I_t + (1-t) v_theta` for velocity prediction, and uses
aligned coordinate MSE divided by `(1-t)^2 + 1e-5`, plus the same smooth and local terms.
It is a control; BM remains the default.

Loss code is separated into `src/losses/coordinates.py`, `geometry.py`,
`structure.py`, `backbone.py`, and opt-in `annotations.py`. BM's interpolants/JVP construction
remain in `src/generative/beckmann.py`. Progress and `metrics.jsonl` report the
original BM terms independently as `bm_transport_mse`, `bm_endpoint_aligned_mse`,
and `endpoint_smooth_lddt`. When either local weight is positive, the raw
`endpoint_bond` and `endpoint_chirality` terms are also logged.
When enabled, normalization and balance factors/norms are logged separately.

## Checkpoints and structure pairs

Each checkpoint round (default every epoch, and always the final epoch) writes:

- `last.pt` contains online/EMA weights and the full resume state.
- `epoch_NNNN.pt` contains EMA weights and inference metadata only.
- `validation_samples/epoch_NNNN/01_gt.cif` and `01_pred.cif`, through pair 05.
- `samples.json`, with source IDs, full-chain selection mappings, observed-reference
  masks, fixed seeds and geometry diagnostics.
- `selection.json`, recording the preview residue budget and skipped candidates.

The generated structures start from Gaussian noise using only sequence features;
GT coordinates are never passed to the sampler. EMA predictions are rigidly
aligned to GT only for display. Chain identities and sequence gaps are preserved
in mmCIF, including complexes exceeding PDB's 62-chain format limit. The same
eligible validation examples and sampling seeds are used at each round; preview
generation restores training RNG state. Complete sequences are generated,
including unresolved positions; GT exports and reference metrics use only the
observed-coordinate mask. The full assembly is retained if its sequence lengths
fit `train.validation_max_residues` (default 512). Otherwise the preview selects
whole chains, preferring nearby ones without requiring contact. A chain is never
truncated to fill this budget. Candidates with no fitting complete chain are
skipped, and later validation records are considered. Fewer than five pairs can
therefore be saved when fewer eligible records exist; `selection.json` explains
the selection.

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
