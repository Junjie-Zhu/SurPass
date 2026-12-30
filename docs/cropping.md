# Training crops and complete-chain generation previews

`data.crop_policy=interface_sequential_v2` replaces the independent small segment
per chain policy. The prepared NPY/NPZ caches and full-sequence E1 embeddings are
reused. No structure parsing or embedding regeneration is required.

## Spatial training crops

The existing nearest-residue spatial crop is retained. For a multimer with an
observed inter-chain Cα contact below `data.interface_cutoff_angstrom` (8 Å by
default), count contacts at each residue and choose the highest-contact site.
Ties follow source residue order. Its nearest opposite-chain partner defines
the interface midpoint. This center is deterministic and is not jittered.
The contact pair is retained when the budget is at least two residues; remaining
positions are filled by spatial proximity to the midpoint, in original residue
order. There is no new connectivity filter or global chain-count restriction.

Distances are evaluated in blocks of at most 256 query residues against the
cached assembly, avoiding a persistent full N×N distance matrix per worker.
Monomers and records without an observed interface use the original random
residue center and `data.center_jitter` fallback; no interface is fabricated.
Records already within the crop budget are kept in full.

`data.spatial_probability=0.5` still selects between spatial and sequential
training crops. The probability is unchanged; only the multimer spatial center
and the sequential packing rule change.

## Sequential training crops

Randomize chain order. Keep the next whole chain if it fits, or one contiguous
segment in observed residue order if it exceeds the remaining budget. Stop
before starting another chain fragment when the remainder is below
`data.sequential_min_residues` (default 32). Unresolved gaps already present in
the source remain gaps; this does not impute missing atoms.

For example, with a 256-residue budget, a selected complete 240-residue chain
leaves 16 unused positions. Those positions are padding when collated with a
longer sample, rather than a new 16-residue fragment from another chain. A large
assembly no longer forces one small excerpt from every chain into the crop.

The minimum applies to opening a new fragment, not to excluding genuinely short
native chains. The first chain and deliberately tiny crop budgets are supported.
`crop_size` is an upper bound: the collator pads to the longest sample in the
batch, with padding mask False. It need not allocate an all-padding suffix up to
the configured crop budget when every sample is shorter.

## Validation loss versus generation

Validation loss retains the deterministic training-style crop, without random
rotation. The sample-generation panel bypasses that crop entirely through
`StructureDataset.generation_sample()` (also supported for structural targets
in `MixedDataset`).

`train.validation_max_residues=512` is a separate **full-sequence** token budget
for one generated example, including unresolved positions. Change it to include
longer chains and re-run the GPU capacity probe. If all chains of an assembly
fit together, retain the whole assembly. Otherwise start with the longest chain
that fits and greedily add the closest remaining whole chain that fits. Distance
is the minimum observed Cα distance to the already selected chains. Proximity is
preferred, but a distant chain may still be selected: contact/connectivity is
not mandatory. Original inter-chain coordinates are preserved.

Every selected chain includes its complete polymer sequence. The model generates
coordinates for unresolved sequence positions too. Experimental coordinates
remain unavailable there: GT CIF exports omit those atoms, and Kabsch fitting,
RMSD and smooth-lDDT use the separate `observed_mask`. The fitted global display
transform is also applied to unresolved **predicted** positions so the complete
generated chains remain intact. GT coordinates and observation masks are never
passed as sampler inputs.

If no complete chain fits the budget, skip that record and consider the next
validation candidate. The preview scans deterministically in validation-manifest
order until it has the requested sample count or exhausts candidates. Missing
coordinate labels are not treated as an excuse to truncate sequence length.
Source chain indices/IDs, selected/full residue counts, masks and selection scope
are saved in `samples.json`; `selection.json` records skipped candidates. Fewer
than the requested number may be saved if too few eligible targets exist.

## Configuration and reproducibility

```yaml
data:
  crop_policy: interface_sequential_v2
  crop_size: 256
  spatial_probability: 0.5
  sequential_min_residues: 32
  interface_cutoff_angstrom: 8.0
  center_jitter: 0.5  # Only the monomer/no-interface fallback.
train:
  validation_max_residues: 512
```

Use the current default configuration for a fresh trial. Old saved training
recipes without this policy field are rejected to prevent a silent change to
their training distribution. Existing model weights and inference formats do
not change. Epoch metrics from the loss crops and full-chain generation metrics
describe different evaluation inputs and must be compared accordingly.

The CUDA capacity probe now samples a full synthetic preview at the configured
generation budget in addition to the training/validation loss batches. The
shape-only batch estimate describes training crops; the real probe is required
to include the preview's GPU peak.
