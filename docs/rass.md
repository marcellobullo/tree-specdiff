# RASS list coupling

RASS is a verifier, not a separate sampler. Use the existing draft tree, proposal,
schedule, batching and prefetch machinery:

```python
from specdiff import DraftTree, RankSelectionCoupling, create_verifier

tree = DraftTree.uniform(branching=2, lookahead=3)
verifier = create_verifier("rass")
# Equivalent: RankSelectionCoupling(rank_policy="optimized", residual_complement="first")
# Pass tree and verifier to SpeculativeSampler or BatchedSpeculativeSampler.
```

RASS is the rule of *Rank-Aware Speculative Sampling for Diffusion Draft
Trees*. SciPy is a required dependency. There is no temperature parameter.

| option | values | default |
| --- | --- | --- |
| `rank_policy` | `"optimized"` (the linear program of the paper), `"max"` (top rank), `"uniform"`, or a callable `(delta, K) -> weights` | `"optimized"` |
| `residual_complement` | `"first"`, `"fresh"`, `"nearest_projection"` | `"first"` |
| `residual_method` | `"rejection"` or `"inverse_cdf"` | `"rejection"` |
| `residual_max_trials` | trials of the rejection sampler before it uses the inverse CDF | 10,000 |

The RASS paper uses `residual_method="inverse_cdf"` for its target-call and
sample-quality results and the default, rejection, for its wall-clock results.
Both draw the same residual law.

## Why the coupling works

Condition on the current state and any information used to construct the proposal
mean. The outgoing children must be conditionally iid
\(X_i\sim p=\mathcal N(m_p,\sigma^2I)\), and the target transition must be
\(q=\mathcal N(m_q,\sigma^2I)\), with shared \(\sigma>0\).

Let \(e=(m_q-m_p)/\|m_q-m_p\|\) and
\(\delta=\|m_q-m_p\|/\sigma\). Write
\(X_i=m_p+\sigma(S_ie+W_i)\). The \(S_i\) are iid standard normals;
the Gaussian orthogonal components \(W_i\) are independent of every projection.
Under the target, only the scalar law changes, to \(S\sim\mathcal N(\delta,1)\).

Sort \(U_i=\Phi(S_i)\). Choose a rank independently of the realized list, using
probabilities \(\lambda_1,\ldots,\lambda_K\). Its uniform-coordinate density is

\[
\beta_\lambda(u)=\sum_{r=1}^K\lambda_r
  \frac{K!}{(r-1)!(K-r)!}u^{r-1}(1-u)^{K-r}.
\]

The selected projection has density
\(g(s)=\phi(s)\beta_\lambda(\Phi(s))\), while the target has
\(f(s)=\phi(s-\delta)\). Accept the selected child with probability
\(\min(1,f(s)/g(s))\). The accepted output has unnormalized density
\(\min(f,g)\), and total acceptance probability
\(A=\int\min(f,g)\).

On rejection, sample a projection from
\((f-g)_+/(1-A)\). Then the total scalar output density is exactly

\[
\min(f,g)+(f-g)_+=f.
\]

The decision uses only scalar projections and independent randomness, leaving
the selected child's orthogonal Gaussian component unchanged in law. On
rejection, each complement policy below has that same independence property.
Thus the full state has distribution \(q\).

An accepted output is the actual child at its original, unsorted index, so the
sampler can descend into its subtree. A rejected output is corrected and ends
the round. Repeating this conditional argument gives the target Markov
trajectory, not merely the right terminal marginal. Proposal construction must
never inspect its own outgoing innovations.

This is maximal coupling of the *rank-selected density* with the target.
Optimizing over rank weights is not the same as optimizing over every possible
list-selection rule, and does not establish dominance over D-GRS.

## Independent variant choices

| Option | Choices | Meaning |
| --- | --- | --- |
| `rank_policy` | `optimized` (default) | Cached linear-program approximation to maximum overlap |
| | `uniform` | Equal rank probabilities; selected density is the original proposal |
| | `max` | Largest projection toward the target mean; not necessarily best at small gaps |
| | callable `(delta, K) -> weights` | Finite, nonnegative weights with positive sum, normalized internally |
| `residual_complement` | `first` (default) | Reuse the first child's orthogonal component, as D-GRS does |
| | `fresh` | Draw independent Gaussian noise and remove its projection |
| | `nearest_projection` | Reuse the component of the child closest to the corrected scalar |

A callable rank policy must not depend on the realized children, orthogonal
components, or future subtree information. Nearest *full-vector* selection is
not an interchangeable complement policy: it generally biases the orthogonal
component. `first` means first in drafting order, not first after sorting.

For `K=1` (or uniform ranks for any `K`), acceptance is
\(2\Phi(-\delta/2)\). This agrees with RMC's acceptance probability, but the
rejection coupling and random-number consumption differ.

## Numerical implementation

Acceptance is evaluated in log space with the **actual** normalized mean gap,
using stable log-normal-CDF and log-survival values. The optimizer alone rounds
the gap to three significant digits for its bounded cache. Its finite-grid LP
is approximate; uniform and maximum-rank policies are retained as candidates.
Extremely large gaps use maximum rank directly. These choices affect efficiency,
not the correction formula.

The residual uses **inverse-CDF sampling with a closed-form CDF**. There is no
numerical integration. Both laws have exact CDFs, so the residual mass on any
interval where \(f>g\) is arithmetic:

\[
\text{mass}(a,b)=\bigl(T(a)-T(b)\bigr)-\bigl(D(b)-D(a)\bigr),
\qquad T(x)=\Phi(x)-\Phi(x-\delta).
\]

\(\beta_\lambda\) is a degree \(K-1\) polynomial in \(u=\Phi(s)\), being a
mixture of Beta order-statistic densities with integer parameters. Its integral
is therefore the degree \(K\) Bernstein polynomial whose coefficients are the
**cumulative** rank weights \(\Lambda_j=\lambda_1+\cdots+\lambda_j\):

\[
P(S_{\text{sel}}\le s)=\sum_{j=1}^{K}\Lambda_j\binom{K}{j}u^j(1-u)^{K-j}.
\]

Two deviation forms keep the arithmetic *relative* rather than absolute, which
is what makes small gaps work. \(\sum_j (j/K)\binom{K}{j}u^j(1-u)^{K-j}=u\)
exactly, so \(D\), the selected CDF's deviation from \(\Phi\), uses
coefficients \(\Lambda_j-j/K\); these vanish identically for uniform weights.
And \(T\) is computed from the midpoint series
\(\delta\,\phi(m)\bigl(1+h^2He_2(m)/6+\cdots\bigr)\), \(m=x-\delta/2\),
\(h=\delta/2\), rather than by differencing two normal CDFs, which loses every
digit as \(\delta\to0\). Every term is then the size of the residual, not the
size of a CDF. Both \(T\) and \(D\) vanish at \(\pm\infty\), so the two
unbounded spans need no special case.

The only numerical step is locating the crossings of \(f-g\), by a vectorised
sign sweep refined with Brent. That step is well conditioned in exactly the way
quadrature was not: \(f-g\) vanishes **linearly** at a crossing, so an error
\(\varepsilon\) in a crossing location costs only \(O(\varepsilon^2)\) of
mass. Support may be disconnected -- two spans is the normal case, and
maximum-rank selection puts one in each tail -- so spans are found, not assumed.
Residual caches use the exact gap and weights, not the optimizer's rounded key.

This is still numerical, not symbolic: floating-point arithmetic, the accuracy
of `ndtr`/`log_ndtr` in the far tails, crossing location, Brent inversion
(`xtol=2e-13`), and the shared `Rank1Frame` degeneracy tolerance
(`delta <= 1e-10` by default) qualify claims of exactness. For the small-gap
shortcut alone, the total-variation discrepancy is approximately
\(\delta/\sqrt{2\pi}\).

### Residual by rejection (the default)

`residual_method="rejection"` proposes \(S\sim\mathcal N(\delta,1)\) and keeps
it with probability \((1-p_\omega(S)/q_\delta(S))_+\), evaluated from the
log-density ratio; the kept law is the normalized residual. A correction takes
on average \(1/(1-A)\) trials **conditional on needing one**, which is large when
acceptance is high, but a correction happens only with probability \(1-A\), so
the expected number of trials per verification is one. Proposals are drawn in
blocks of 32 on the host, and the first kept one is returned (the output of the
sequential loop). After `residual_max_trials` trials, the sampler draws from the
inverse CDF instead: the discarded trials carry no information about that draw,
so the cap bounds the work without a change of law. With cached rank weights,
the verification time of RASS is then close to that of D-GRS (Appendix D.3 of
the RASS paper).

The inverse CDF removes the random retry loop and costs only root finding:
0.34 ms per correction, against 4.75 ms for the adaptive-quadrature version it
replaced.

### Precomputed rank weights

The optimized weights depend only on \((\delta, K)\), with \(\delta\) rounded
to three significant digits in \([10^{-7}, 12]\) (beyond that, the top rank is
used). RASS solves one small linear program for each new pair and caches it.
For timed runs, solve the whole grid once and load it before sampling:

```python
from specdiff.verifiers.rass import preload_rank_weights, save_rank_weights

save_rank_weights("rank_weights.npz", ks=[2, 3, 4, 5, 6], processes=8)   # once
preload_rank_weights("rank_weights.npz")                                 # in every run
```

Scalar numerical work runs on CPU; states remain on their original backend.
In the batched sampler, `tree_decision` decides a node from its projected
coordinates, so the whole tree is decided after one transfer of the
projections to the host (see
[the one-transfer fast path](writing-a-verifier.md#the-one-transfer-fast-path)).
GPU scalar synchronization and numerical inversion can matter for throughput.
Benchmark wall time and evaluated nodes as well as sequential target calls before
claiming acceleration. Tree memory still grows as \(K+\cdots+K^L\).
`proposals_examined` counts all `K` projections used by list selection
(except the equal-kernel shortcut, which uses one child).

## Experiments

The GM sweep includes `rass` in its default rule list, and the image generation
scripts accept `--rule rass`. All use verifier
capabilities (`requires_chain`, `matched_tree`) to allocate trees or matched
chains. Image adapters handle deterministic endpoints outside speculation;
passing zero noise directly to RASS is an error.

Variants use a per-rule JSON mapping, so RASS options are not passed to RMC or
D-GRS:

```bash
python -m specdiff.generate.gaussian_mixture --out results/rass-smoke \
  --rules rass --dimension 8 --num-steps 8 --K-values 2 --L-values 2 \
  --replicates 4 --n-workers 1 \
  --verifier-options '{"rass":{"rank_policy":"max","residual_complement":"first"}}'

python -m specdiff.generate.edm --toy --device cpu \
  --rule rass --branching 2 --lookahead 2 --num-steps 8 --num-samples 4 \
  --out results/rass-edm-smoke
```

Every generation script takes the same `--verifier-options` option. In a run
config, `method.verifier_options` is a JSON **string** with that mapping. Run
signatures and `meta.json` record these options, and resume checks reject
incompatible settings. Use separate output
directories for separate variants; plotting labels the rule as RASS, not as a
distinct series for every option combination.

Tests cover scalar target laws, joint orthogonal laws, disconnected residual
quantiles, single-child acceptance, optimizer efficiency, original child
indexing, zero uniforms, tiny absolute gaps, CPU Torch dtypes, batching,
truncated/nonuniform trees, and experiment wiring.
`tests/test_rass_residual.py` covers the closed form specifically: the gaps from
the reported eps=0.1 sweep cells, quantile monotonicity, crossing-scan
completeness, and both deviation forms. It checks against two oracles, because
neither alone suffices -- quadrature split at the crossings validates the
formula where the density is well scaled, and arbitrary precision (`mpmath`,
skipped if absent) validates the arithmetic everywhere, including a span near
\(s=-29\) whose mass every float64 intermediate underflows.
