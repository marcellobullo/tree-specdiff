# Rebuttal: wall clock and break-even on one GPU

Where does the per-call cost of a larger verification batch cancel the NFE
reduction? These scripts measure and model the single-GPU wall clock of EDM
and SD3.5 (not in the paper PDF).

| script | what it does |
| --- | --- |
| `benchmark_edm_runtime.py` | EDM: per-call latency against the number of nodes per call (`--mode probe`) and interleaved full-image timing (`--mode full`) |
| `benchmark_sd3_runtime.py` | the same for SD3.5 |
| `bench_sampler_overhead.py` | the sampler time per round outside the network calls (Python and host syncs) |
| `breakeven.py` | the predicted wall-clock speedup W = s (lat(1) + o_1) / (lat(R) + o_round) and the break-even budgets |
| `predict_wallclock.py` | the same model for the NFE sweeps of a run |
| `plot_breakeven.py` | figure: per-call cost growth against the NFE speedup, by nodes per call (`--curve`) |
| `plot_breakeven_sd3.py` | the SD3.5 figure, from one report of the RASS wall-clock harness |

Inputs:

- `results/runtime/batch_scaling/medians_ms.json`: the latency probe of an idle
  GPU, from `benchmark_edm_runtime.py --mode probe`.
- `results/runtime/nfe_large/...` and `results/runtime/nfe_eps/...`: NFE sweeps
  at T = 100. The script that made them (`nfe_sweep_edm.py`) was a pilot and is
  not in this repository; the NFE results of
  [Section 5.2](../section-5-2-pixel-space/README.md) have the same content.

Each script prints its usage with `--help`. The scripts run from the
repository root.
