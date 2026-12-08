# Appendix D.6: numerical validation of the residual sampler

| paper item | script |
| --- | --- |
| Table 7 (D.6.1, interval detection of the 513-point crossing search) | `interval_detection.py` |
| Table 8 (D.6.2, quantile accuracy and output law of the verifier) | `quantile_accuracy.py` |
| Table 9 (D.6.3, the rejection sampler) | `rejection_sampler.py` |

```bash
WORKERS=16 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d6-residual-sampler-validation/run.sh
```

All three run on the CPU and need no diffusion model.

- `interval_detection.py` builds each residual twice with the inverse-CDF code
  of `specdiff.verifiers.rass`: with the 513-point grid of the sampler and with
  a 200,001-point grid, and compares both with a quadrature on 400,001 points.
  289 gaps between 1e-3 and 70, K in {2, ..., 7}, three weight policies; the
  second call extends the optimized weights to K = 8, 10 and 15.
- `quantile_accuracy.py` compares the quantiles of the sampler with an
  independent reference CDF (`specdiff.testing.rass_reference`, which shares no
  code with the verifier), and tests the output law of the complete verifier.
  Three cases use the median gap logged by the rank ablation of Appendix E.7.
- `rejection_sampler.py` checks the rejection sampler (`residual_method=
  "rejection"`, the library default): the error of its acceptance function
  over the same gaps (part A) and its output law on the cases of D.6.2 plus
  two failures of the crossing search (part B).
