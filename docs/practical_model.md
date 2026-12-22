# SurPass practical model revision

**Historical architecture/annotation design note.** The current first-trial
defaults supersede its loss/attention/checkpoint settings; see
[the PDB trial guide](pdb_trial.md). Annotation training below is now opt-in.

This revision implements a Cα sequence encoder/coordinate decoder and independently
masked supervision for structures, PPI pairs, IDR/interface sites and generated
structure quality. PDB remains the configured structural input. DDI and sequence
annotation source settings remain null, as requested. No new training data or
pretrained SurPass weights have been created.

## Reference and scope decisions

The supplied SimpleFold repository currently points to **SimpleFold2**, with the
original SimpleFold retained on its `simplefold1` branch. The current model has
sequence encoding, atom encoding/decoding and a flow trunk, and uses fused E1/ESMC
features. Its released inference sampler also has diffusion-style settings.
SurPass adapts the encoder/decoder idea at the **residue/Cα level** and retains its
own FM/BM objectives and samplers. It is not a port or weight-compatible copy.
The inspected SimpleFold2 commit was
`68e42288b5b29967f73e1bb71b0d34f06ce602e8`.

| Underspecified detail | Implemented decision and reason |
| --- | --- |
| Atom resolution | Keep Cα output from the existing framework; an all-atom hierarchy would be a separate scope expansion |
| Sequence/structure separation | A time- and coordinate-independent sequence encoder supplies the coordinate decoder and annotation heads |
| Backbone size | Width 640, 4 encoder blocks, 10 decoder blocks, 10 heads (98.2M parameters); configurable, not claimed optimal |
| Pair processing | Smooth relative-position/distance biases and rank-32 refreshes every 4 decoder blocks; no triangle stack |
| E1 features | Frozen E1-600m, 1280-dimensional final layer, local unpaired MSA context; no ESMC or per-layer fusion |
| Long sequences | Overlapping PLM windows; existing sequential/spatial structure crops; full-chain sequence labels are never silently reused for arbitrary crops |
| Assembly policy | AtomWorks first biological assembly by default; `all`, `asym`, or explicit ID available |
| Missing residues | Full sequence preserved, unresolved Cα excluded from coordinate targets; missingness does not imply disorder |
| Negative complexes | Explicit sequence/PPI evidence by default; their predicted geometry is not treated as an experimental unbound ensemble |
| Quality target | Cα lDDT on detached current-model denoising candidates; separate from PPI/IDR scores |
| Runtime | PyTorch only; selectable auto/Flex/SDPA/explicit kernels, exact explicit BM loss, float32 BM and optional CUDA bfloat16 FM |
| Previous weights | Current `surpass_ca_v3` angstrom format; retrain because architecture/state changed |

## Modules and their interpretation

**Sequence encoder.** Amino-acid identity, per-chain residue positions, chain-break
indicators, six fixed chemical features and E1 embeddings form residue tokens.
No observed coordinates, experimental interaction labels or absolute numeric
chain identities are embedded here. This lets a sequence-only example train
features that also condition coordinate generation. Chain numbering changes do
not create new identities.

**Coordinate decoder.** Noisy coordinates are projected, fused with the encoded
sequence and processed with time/anchor-conditioned transformer blocks. Whole-
system centering preserves relative chain placement. The existing linear FM
and stopped-JVP BM formulations remain in use. In particular, BM receives anchor
omega rather than interpolation time t; smooth geometric and low-rank bias paths
remain inside its coordinate JVP.

**Intra/inter-chain attention.** Each head calculates separate attention over the
same chain and other chains, then mixes the updates with a query-dependent gate.
A missing inter-chain branch contributes zero. Register tokens participate in the
intra branch. This separates intramolecular folding from intermolecular exchange
without hard-wiring a bound state. Gates can be inspected and ablated, but should
not be interpreted as physical contact probabilities or causal explanations.

**Contact readout and decoder bias.** A symmetric low-rank latent score is combined
with three explicit symmetric channels: hydropathy products, charge
complementarity and aromaticity products. Their coefficients are learned. The
score supplies a weak learned attention bias to the decoder and is read by the
interaction heads. Decoder states also refresh low-rank attention biases at a
few blocks. All persistent representations remain residue tensors. Attention and
contact maps still require quadratic memory; this is not a linear-attention model.
Chemical coefficients are feature weights, not a force field or free-energy
scale. Histidine has no fixed charge in this initial feature table; no pH-dependent
protonation or salt conditioning is implemented.

**Interaction head.** Symmetric pooled chain features are combined with
log-mean-exp multiple-instance evidence over their residue contact logits. This
connects an explicit chain-pair label to contact features while allowing uncertainty
about the contacting residues. It handles arbitrary chain counts and masks
self-pairs. The multiple-instance term controls simple length scaling, but does
not prove localization: alternative motifs can explain the same PPI label.

**Quality head.** Sequence tokens plus invariant geometric neighborhood summaries
predict a per-residue Cα lDDT-like score. Targets compare detached predictions
from the current generator with the trusted reference. Auxiliary quality gradients
do not move the generated candidate coordinates. Training currently uses a
single denoising prediction at a sampled input-noise level, not a complete FM
rollout. Calibration on held-out complete generated ensembles is still needed.
There is no PAE/ipTM head in this version. Local Cα quality is not docking quality
and is not an interaction score.

**IDR/interface heads.** Explicit residue annotations can supervise IDR propensity
and interface evidence. Unknown labels are masked. Structural absence, low AFDB
confidence and low predicted quality are not automatically used as IDR labels.
An ensemble of flexible conformers should not be penalized simply because a
single structure is uncertain.

## Supervision and data treatment

The objective is

`L = L_FM_or_BM + 0.1 L_contact + 0.1 L_PPI + 0.05 L_IDR + 0.05 L_interface + 0.1 L_quality`.

Each term has an independent supervision mask and configurable coefficient.
The first term includes only trusted positive-weight structures; a sequence-only
batch never evaluates a coordinate loss. Contact labels use observed inter-chain
Cα pairs at 8 Å, balancing present/absent contacts per example. This threshold
is an initial geometric convention, not a definition of every weak interaction.
PPI labels have independent reliability weights. Monomers do not imply PPI
negatives. An unlabeled pair is unknown rather than non-interacting.

Artificial negative coordinates normally have zero structural weight; these
records use full sequences instead of crops of the artificial geometry. Their
sequence-pair label can still train the encoder, contact readout and interaction
head. Distillation confidence must be an explicit structural reliability choice;
AFDB/DDI coordinates should not silently be given the status of experimental
weak-contact ensembles. A monomer structure provides a marginal conformation
sample, not evidence that the protein cannot bind another partner.

Cropping preserves residue-label/PLM alignment. A full-chain PPI annotation is
masked if either labeled structural chain is cropped or incompletely observed.
This conservative rule avoids assigning a whole-protein positive to a fragment
that contains no binding site. Sequence-only records retain their full chains;
the length cap raises an actionable error. Future region annotations can permit
explicitly justified local crops.

A source-balanced replacement sampler can set relative mass for the future
structure/DDI-positive/DDI-negative/sequence groups. Its default is uniform rows;
no mixture ratio has been assumed while source selection is pending. Repeated
NMR conformers and duplicated structures can otherwise overweight one system,
so source balance is not a substitute for deduplication and per-system weights.
Splits combine all supervision sources and group shared exact chain sequences
and source conformers; external homology clusters are supported. Training also
checks exact sequence leakage from every configured extra source.

Label counts used during training are saved in checkpoints. Inference suppresses
untrained PPI/IDR/interface/quality scores rather than displaying random-head
probabilities. Trained scores are still marked as uncalibrated. Optional empirical
contact-frequency maps come from generated coordinates, independently of the
sequence contact prior. No confidence-based sample filtering is applied.

## Proposed use of sequence and structure information

I recommend first establishing a structural baseline with monomers and curated
complexes, then adding explicit sequence supervision at a modest weight. Keep a
held-out benchmark that separates monomer geometry, interface localization,
interaction discrimination and ensemble observables. A single combined validation
loss is useful for execution but cannot establish improvement on all four.

Use experimental positives and verified negatives when available. Keep artificial
negatives in a distinct provenance group and downweight or curriculum-train them;
sequence shuffling can create trivial shortcuts. Build harder negatives matched
for family, domain architecture, length, disorder and cellular context when those
annotations become available. “Not reported to interact” should remain unlabeled;
positive-unlabeled learning is a sensible later option if verified negatives are
scarce. Annotation provenance, assay, organism and conditions should travel with
records even when not yet consumed by the model.

For IDR contacts, residue/region interaction annotations would be much more
informative than a binary pair label. They can identify the relevant region
without pretending there is one native contact map. Add experimentally supported
IDR intervals, interface regions and continuous interaction strength only after
choosing sources and defining missing-label semantics. Domain-level DDI labels
must remain domain labels unless their mapping to complete proteins is known.

The current auxiliary path is a first bridge: sequence labels update contact
features that also bias generation. It does **not** force generated ensemble
occupancy to match a biological binding probability, and cannot identify the
correct interface from pair labels alone. Once suitable data are selected,
ensemble-level restraints can compare aggregate observables—contact occupancy,
FRET, SAXS, PRE or binding measurements—with measurements under matching
conditions. Any MIL or ensemble constraint should remain weak enough to allow
multiple interfaces and transient contacts rather than forcing every sample
into one native pose.

A binary PPI label does not determine bound fraction or Kd: concentration,
stoichiometry, salt, temperature and assay context matter. Generated contact
frequencies currently describe the model distribution only. PDB and sequence
annotations do not identify equilibrium weights, transition paths or kinetics.
For dynamics, add validated ensemble/trajectory data or physical/reweighting
constraints, then benchmark time-independent ensembles first. Learning kinetic
rates or temporally connected trajectories requires a separate dynamical model
and time-resolved supervision; FM integration time is not physical time.

## FlexAttention integration

The default `attention_backend=auto` selects compiled FlexAttention on eligible
CUDA setups and SDPA on other CUDA setups; CPU uses explicit attention. `flex`,
`sdpa`, and `explicit` can also be requested directly. Eligibility checks require
PyTorch >=2.6 for captured-bias gradients, SM80+, Triton, a supported dtype and a
power-of-two head width from 16 to 256. PyTorch 2.8+ is recommended. The core minimum
remains 2.5 because the alternative kernels work there.

The inspected SimpleFold2 implementation uses Flex for block-local atom attention
and SDPA for global attention. SurPass keeps global chain-gated attention with
its original masks and bias tensors. Its Flex score modification reads live
padding/chain masks and differentiable learned biases. No static mask is cached
by shape, and no new local cutoff is introduced. Attention scores/probabilities
are fused; existing dense pair biases and contact heads remain quadratic-memory.
There is no claim of the same sparsity or speedup as SimpleFold2's atom trunks.

The attention-only wrapper is compiled lazily with an isolated dynamic-shape cache
so it does not share E1's compiled function cache. Newer PyTorch versions are
explicitly routed to the Triton Flex backend: captured trainable-bias backward is
not supported by the FA4 Flex backend described in the current PyTorch docs.
Under `auto`, a Flex kernel resource-limit failure produces a warning and SDPA
fallback, remembered for the device/dtype/head layout and grad mode. Other
compile/runtime failures and CUDA allocator OOMs propagate. Explicit `flex`
remains strict; SDPA and explicit attention remain selectable directly.

An exact-attention context surrounds the complete BM generative loss, so the
stopped JVP and its matching trainable forward use identical arithmetic. Direct
functorch transforms select explicit attention too. Normal FM training, auxiliary
forwards and FM/BM sampling can use acceleration. Weights/state-dict keys are
unchanged; existing v2 checkpoints remain compatible. Kernel choice is recorded
in training config and can be overridden at inference. Flex captured-bias atomics
can introduce nondeterminism; CPU deterministic-resume tests do not establish
bitwise CUDA reproducibility.

`python -m scripts.benchmark_attention --lengths 256 512 1024 --backward` validates
outputs/bias gradients and reports compilation/first-call time separately from
steady-state forward+backward time and extra peak allocated memory. It benchmarks
the chain-gated module with supplied biases rather than the whole model. CUDA
unit tests additionally compare Q/K/V/bias gradients, fully masked rows, changing
masks and non-tile-aligned sequence lengths in float32 and bfloat16.

## Validation performed and remaining checks

**51 local tests pass; 2 CUDA Flex tests are skipped on this CPU-only machine.** Tests cover FM and BM backward/sampling, exact stopped-JVP targets,
finite-difference coordinate derivatives through active pair updates, padding,
chain permutation, deterministic train/resume/inference, sequence-only gradients,
negative-coordinate exclusion, crop-aware labels, A3M alignment/window budgets,
source splits/overlap rejection, source balancing and quality invariance.
AtomWorks's assembly/full-sequence reduction has a mocked contract test.

The execution environment has PyTorch/NumPy/PyTest but **does not have AtomWorks,
Biotite or E1 installed**. Their real parsing and embedding passes, GPU memory
requirements and cluster dependency resolution have not been tested here.
The adapters were checked against upstream source/API documentation. A two-rank
DDP run was attempted but the local sandbox forbids binding its rendezvous socket
(`EPERM`), so distributed execution remains to be verified on the cluster.
No claim is made about folding accuracy, PPI accuracy, calibrated confidence,
weak-binding ensembles or dynamics before training and scientific validation.

## Primary references

- [SimpleFold repository](https://github.com/apple-aiml-research/ml-simplefold)
- [Inspected flow transformer](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/simplefold2/model/flow_transformer.py)
- [Profluent-E1 code and batch/embedding API](https://github.com/Profluent-AI/E1)
- [E1-600m model configuration](https://huggingface.co/Profluent-Bio/E1-600m/blob/main/config.json)
- [AtomWorks parser and assembly API](https://rosettacommons.github.io/atomworks/latest/io/parser.html)
- [AtomWorks chain information source](https://github.com/RosettaCommons/atomworks/blob/a958cc9fdf89137deefce5ca74b7846074e8c3a4/src/atomworks/io/utils/chain_info.py)

- [PyTorch FlexAttention trainable biases](https://pytorch.org/blog/flexattention-for-inference/)
- [PyTorch FlexAttention backends and captured-bias limitations](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)
