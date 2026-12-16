# Beckmann transport and rigid alignment

The current code retains endpoint-only Kabsch alignment and the original BM
interpolation. The proposed change concerns using prediction-aligned clean
coordinates consistently in the transport path; that variant is still under
discussion. This note distinguishes alignment of the path from alignment of
the transport pseudo-target.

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

The stopped target and transport loss are

\[
a=\operatorname{sg}(p+u),\qquad
L_{tr}=\frac{1}{d}\|p-a\|_m^2,\qquad d=3\sum_i m_i.
\]

a is a mathematical pseudo-target, not a second experimental structure, and
need not be a physically valid protein conformation.

## The stopped gradient is essential

Numerically, p-a=-u at the current parameters. Nevertheless, backward gives

\[
\nabla_\theta L_{tr}=-\frac{2}{d}(D_\theta p)^\mathsf{T}u,
\]

with only observed residues entering the flattened inner product. This differs
from ordinary differentiation through a squared-Jacobian penalty:

\[
\nabla_\theta(\|u\|_m^2/d)=\frac{2}{d}(D_\theta u)^\mathsf{T}u.
\]

Holding the whole target fixed avoids second derivatives through u. The code
uses a forward-mode coordinate JVP and an ordinary backward through p. Reading
the numeric loss as a standard Jacobian regularizer would miss its update rule.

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
| Independently fit p+u to p | Removes rigid components of their discrepancy | A different transport update |
| Replace x with endpoint-aligned x only in v | v stops matching the derivative of the existing interpolant | Inconsistent |
| Rebuild x, I_s, v and both branches using a prediction-dependent fit | Changes the interpolation coupling/current | Proposed variant; requires a precise path definition |

A counterexample to reusing the endpoint fit: set u=0. The target is exactly p
and transport loss is zero. Rotating that target alone by an unrelated endpoint
fit generally creates an error from an already matching pair.

## What an independent transport fit removes

For centered row-coordinate matrices, take u=p Omega with Omega skew-symmetric.
Then p+epsilon*u is an infinitesimal rotation of p. Raw coordinate discrepancy is
first order in epsilon. A fitted comparison removes that first-order change.
Thus independently fitted transport changes the consistency condition from
"the same endpoint coordinates" to "the same endpoint shape up to pose".

That may be an interesting protein-specific objective, but the finite fitted
target is a different nonlinear stopped update. A more explicit alternative is
to project the output tangent onto its rotation-free component before building
the target. This also needs a shape-space formulation and validation. If a
gauge-fixing fit is instead put inside T for the JVP, its derivatives become
part of the map; freezing that fit defines another local rule. Degenerate crops
require care when differentiating fits. These changes are not needed for the
present plain-BM trial.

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
these orientation changes in its consistency update. An aligned transport loss
would remove some of them. This is an extra orientation-consistency constraint,
not a contradiction between the present endpoint and transport terms.

## Code correspondence

- `src/generative/beckmann.py`: shared interpolants, raw model JVP and stopped target.
- `src/losses/structure.py`: raw transport MSE and endpoint-only rigid alignment.
- `src/losses/geometry.py`: masked proper whole-complex Kabsch without fit gradients.

The JVP and matching prediction must use the same arithmetic/backend, mask and
scale. Our Å/16 Cartesian channels are differentiated as part of the full map;
both prediction and tangent return in physical nm.
