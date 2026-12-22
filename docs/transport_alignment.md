# Beckmann transport and rigid alignment

The default keeps raw BM transport and the existing endpoint-only Kabsch
alignment. Set `generative.remove_transport_rigid_motion=true` to remove
whole-complex translation and rotation from the **output JVP** before building
the stopped transport target. This option is off by default. Both modes retain
the original interpolation and input tangent; neither fits clean coordinates
to noise nor reuses the endpoint alignment in the transport branch.

References: [the authors' BTM explanation](https://florentincdx.github.io/BTM-website/)
and [SBM Algorithm 2, page 29](https://arxiv.org/pdf/2611.28286#page=29).
The alignment conclusions below are our analysis of the protein adaptation.

## The transport calculation

Let x be centered, randomly rotated clean coordinates; z centered Gaussian noise;
c sequence features; gamma a fixed boundary level. For transport input time s:

\[
I_s=(1-s)z+sx,\quad v=x-z,\quad p=T_\theta(I_s;c,\gamma).
\]

T predicts endpoint coordinates, not velocity. It receives gamma but not s.
The coordinate Jacobian-vector product is

\[
u=DT_\theta(I_s;c,\gamma)[v]
 =\left.\frac{d}{d\epsilon}T_\theta(I_s+\epsilon v;c,\gamma)\right|_{\epsilon=0}.
\]

Sequence, mask and gamma remain fixed. u measures how the predicted endpoint
changes when the input is displaced along v. Its shape and units match output
coordinates. It is not an input-space displacement to add to I_s.

Let h=u for the default raw transport, or h=u_shape for the optional projection
described below. The stopped target and transport loss are

\[
a=\operatorname{sg}(p+h),\qquad
L_{tr}=\frac{1}{d}\|p-a\|_m^2,\qquad d=3\sum_i m_i.
\]

a is a mathematical pseudo-target, not a second experimental structure, and
need not be a physically valid protein conformation.

## The stopped gradient is essential

Numerically, p-a=-h at the current parameters. Nevertheless, backward gives

\[
\nabla_\theta L_{tr}=-\frac{2}{d}(D_\theta p)^\mathsf{T}h,
\]

with only observed residues entering the flattened inner product. For raw
transport, this differs from ordinary differentiation through a squared-Jacobian
penalty:

\[
\nabla_\theta(\|u\|_m^2/d)=\frac{2}{d}(D_\theta u)^\mathsf{T}u.
\]

Holding the whole target fixed avoids second derivatives through u and any
derivatives through the optional rigid-motion solve. The code uses a forward-mode
coordinate JVP and an ordinary backward through p. Reading the numeric loss as a
standard Jacobian regularizer would miss its update rule.

## Why this supports one-step generation

Every point along an autonomous transport trajectory has the same endpoint.
The ideal endpoint map satisfies DT(y)b(y)=0, where b is the time-averaged
direction at y. The original clean-boundary condition T(x)=x anchors the map on
data. These are the two ingredients in the original BTM construction.

For our sampling law and fixed gamma, the conditional average of v at I_s=y
defines the corresponding direction. The average JVP is
DT(y)E[v|I_s=y,gamma]. Consistency concerns this average, not every independently
drawn straight noise/data segment. Individual u values need not vanish even if
their conditional mean does. The stopped update, rather than ordinary
minimization of E||u||², is important for this distinction.

Transport alone admits every constant map: u=0 everywhere. Boundary supervision
anchors conformations; transport supplies map consistency in noisy regions.
Sampling evaluates T(z;c,gamma) directly, rather than integrating a velocity.

SBM uses noisy boundary inputs; SurPass additionally uses aligned clean labels
and smooth lDDT for proteins. Nonuniform time sampling, optional residual
weighting, noisy boundaries and the pose-invariant boundary are adaptations.
The original clean-boundary fixed-frame exact-transport guarantees do not by
themselves establish correctness for their combination on protein shape space.

## Why endpoint alignment is different

The endpoint branch predicts p_end=T(I_sprime), where sprime generally differs
from s. Its loss is

\[
L_{end}=\operatorname{MSE}_m\left(p_{end},
 \operatorname{sg}[\operatorname{Align}(x,p_{end})]\right).
\]

x is an independently posed structural label, so this removes a nuisance pose.
The fit is global across all chains and does not change x in I_s or v. Translation
has already been removed by whole-complex centering; Kabsch also handles residual
centroid offsets. Independent chain fits would erase relative chain placement.

In contrast, p and p+u come from the same map at the same input, so their frames
already agree. The endpoint fit comes from another pair of structures and is
not their missing correspondence.

| Alignment choice | Effect | Assessment |
| --- | --- | --- |
| Align x to p_end for endpoint MSE only | Removes arbitrary experimental-label pose | Keep |
| Apply the endpoint fit to the transport target alone | Rotates a target already in p's frame | Incorrect reuse |
| Rotate p and p+u by the same fixed/stopped rotation | Preserves their difference norm and stopped update | Equivalent, unnecessary |
| Independently fit p+u to p | Removes a finite rigid discrepancy | Different nonlinear update; not implemented |
| Project u perpendicular to rigid motion at p | Removes infinitesimal output pose changes | Implemented, opt-in |
| Replace x with endpoint-aligned x only in v | v stops matching the derivative of the existing interpolant | Inconsistent |
| Rebuild x, I_s, v and both branches using a prediction-dependent fit | Changes the interpolation coupling/current | Not implemented |

A counterexample to reusing the endpoint fit: set u=0. The target is exactly p
and transport loss is zero. Rotating that target alone by an unrelated endpoint
fit generally creates an error from an already matching pair.

## Practical rigid-motion projection

Using only observed residues, compute the means p_bar and u_bar, and let
r_i=p_i-p_bar. Fit one translational velocity a and angular velocity omega:

\[
\min_{a,\omega}\sum_i m_i\|u_i-a-\omega\times r_i\|^2.
\]

Centering gives a=u_bar. The remaining 3-by-3 normal equation is

\[
A=\sum_i m_i(\|r_i\|^2 I-r_i r_i^\mathsf T),\quad
b=\sum_i m_i r_i\times(u_i-\bar u),\quad \omega=A^+b.
\]

Here A^+ is the symmetric pseudoinverse. The implementation uses float32
(float64 for double inputs), disables autocast for the solve, and discards
eigenvalues below 1e-6 times the largest absolute eigenvalue. This handles
collapsed, collinear and short crops without inverting a singular matrix.
Finally,

\[
u_{rigid,i}=\bar u+\omega\times r_i,\qquad
u_{shape,i}=u_i-u_{rigid,i},\qquad
a_{target}=\operatorname{sg}(p+u_{shape}).
\]

There is **one fit for the entire complex**, not one per chain. The projection
removes the component representing global translation/rotation; size changes,
internal deformations and changes in relative chain placement remain. In
particular, uniform expansion u_i=k*r_i is retained. It does not normalize
radius of gyration or align a vector field with a structure using Kabsch.

This is an infinitesimal projection at p. A finite Kabsch fit of p+u to p would
give a different target because a rotational tangent is only the first-order
term of a finite rotation. The endpoint Kabsch matrix is not used in this solve.

The rotational construction is the 3D angular-vector form of the vertical
projection in [Nava-Yazdani et al. (2020), Section 2.1, Lemma 1(a), Eq. (2)](
https://doi.org/10.1007/s10851-020-00945-w).
[Geomstats `PreShapeBundle.vertical_projection`](https://github.com/geomstats/geomstats/blob/main/geomstats/geometry/pre_shape.py)
implements the equivalent Sylvester-equation formulation. We borrow the
rotational projection, **not Kendall shape-space scale normalization**. Combining
this projection with BM's stopped transport target is our experimental protein
adaptation, not an algorithm or correctness guarantee from those references.

## Compatibility of the current two terms

For any constant Q in SO(3), define Tprime(y)=T(y)Q, using row coordinates. Then

\[
DTprime(y)[v]=(DT(y)[v])Q,\qquad
\|(DT(y)[v])Q\|_m^2=\|DT(y)[v]\|_m^2.
\]

Both p and its target rotate together, so raw transport is insensitive to an
overall choice of output orientation. Aligned endpoint MSE is also unchanged.
They can share an arbitrary but consistent output orientation without sharing
a Kabsch matrix. This is a function-level observation; SurPass's Cartesian
network is not guaranteed to be exactly rotation-equivariant.

If Q depends on y, DTprime additionally contains T(y) DQ(y)[v]. Raw BM retains
these orientation changes in its consistency update. The optional projection
removes this infinitesimal rigid contribution and keeps the remaining tangent
in the corresponding output frame. This changes transport consistency to ignore
output pose motion. It does not make the Cartesian network exactly equivariant.

## Code correspondence

- `src/generative/beckmann.py`: shared interpolants, model JVP, optional projection
  and stopped target.
- `src/losses/structure.py`: transport MSE against the supplied stopped target,
  and endpoint-only rigid alignment.
- `src/losses/geometry.py`: `split_rigid_motion` and masked whole-complex Kabsch,
  both without fit gradients.

The JVP and matching prediction must use the same arithmetic/backend, mask and
scale. Our Å/16 Cartesian channels are differentiated as part of the full map;
both prediction and tangent return in Å; raw residual MSE is reported in Å².

`bm_transport_mse` reports the residual actually used (projected when enabled),
before optional residual normalization/gradient balancing. The enabled mode also
logs `bm_transport_unprojected_mse` and `bm_transport_removed_rigid_mse`. Up to
floating-point error, the unprojected MSE is the sum of the projected and removed
MSEs because the two components are orthogonal. All use the same residue mask,
3N normalization and optional structure weights.

## Running the comparison

```bash
# Baseline: raw transport; the new setting defaults to false.
bash scripts/run_pdb_trial.sh train

# Second trial: fresh run with output-JVP rigid-motion removal.
OUTPUT_DIR=outputs/pdb_trial_bm_projected bash scripts/run_pdb_trial.sh train \
  generative.remove_transport_rigid_motion=true
```

Use the same embedding-directory/MSA settings for both trials. The independent
endpoint setting `losses.rigid_alignment=true` stays enabled in both. The new
flag is saved in each run's config/checkpoint and printed at startup. Strict
resume rejects switching it mid-run; older checkpoints without the flag are
treated as false. Inference and model architecture are unchanged.
