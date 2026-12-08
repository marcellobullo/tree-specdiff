"""Screen EDM batch latency or measure interleaved full-image generation latency.

Uses the model and schedule options of specdiff.generate.edm and the SD3 benchmark's synchronized
measurement implementation. --mode full includes deterministic endpoints,
all sampler work, quantization and CPU image transfer. Model loading is excluded.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.models import edm as pixel  # noqa: E402
from benchmark_sd3_runtime import full, probe  # noqa: E402
from specdiff.timing.trials import edm_image_trial  # noqa: E402
from specdiff.timing import ForwardCounter, memory_result, memory_start, save_report, standard_sample, synchronize


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--mode", choices=("probe", "full", "both"), default="probe")
    parser.add_argument("--probe-batches", type=int, nargs="+", default=[1, 2, 3, 7, 15])
    parser.add_argument("--probe-repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cells", nargs="*", default=["2,3"])
    parser.add_argument("--rmc-depths", type=int, nargs="*", default=[2, 4, 8])
    parser.add_argument("--trees", nargs="*", default=[],
                        help="extra D-GRS trees as per-level widths, e.g. 1-1-4 2-1-1-4")
    parser.add_argument("--order-seed", type=int, default=0)
    bench, remaining = parse_with_generation_options(parser, script)
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        parser.print_help()
    args = script.parse_args(["--num-samples", "3", "--sample-batch", "1",
                              *remaining])
    if 1 not in bench.probe_batches or min(
        bench.warmup, bench.probe_repeats, bench.repeats, *bench.probe_batches
    ) < 1:
        parser.error("use positive counts and include probe batch 1")
    if args.sample_batch != 1:
        parser.error("use --sample-batch 1 for this latency benchmark")
    bench.cells = [tuple(map(int, cell.split(","))) for cell in bench.cells if cell]
    if any(len(cell) != 2 or min(cell) < 1 for cell in bench.cells):
        parser.error("--cells entries must be positive K,L pairs")
    if any(depth < 1 for depth in bench.rmc_depths):
        parser.error("RMC depths must be positive")
    args.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    path = Path(args.out) / "runtime.json"
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists; choose another output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": 1, "config": vars(args), "benchmark": vars(bench),
              "torch": torch.__version__, "toy": args.toy, "probe": [], "trials": [],
              "telemetry": [], "source_sha256": {
                  str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [Path(__file__), Path(__file__).with_name("benchmark_sd3_runtime.py"),
                            Path(pixel.__file__), ROOT / "src/specdiff/batched.py",
                            ROOT / "src/specdiff/verifiers/dgrs.py", ROOT / "src/specdiff/verifiers/rmc.py"]},
              "timing_boundary": "probe: target means; full: initialization + all denoising endpoints + quantization + CPU image",
              "limitations": ["Shared GPU; telemetry does not establish exclusive access.",
                              "Pilot data does not establish publication-level speedup."]}
    with torch.inference_mode():
        denoiser = script.build_denoiser(args)
        report["model_dtype"] = str(denoiser.dtype)
        report["runtime"] = {"cuda": torch.version.cuda,
                             "cudnn": torch.backends.cudnn.version(),
                             "cpu_threads": torch.get_num_threads(),
                             "cudnn_benchmark": torch.backends.cudnn.benchmark,
                             "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                             "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
        setting = script.build_setting(args, denoiser)
        mode = script.resolve_label_mode(args, denoiser)
        labels = script.all_labels(mode, args.num_samples, denoiser, args.seed)
        denoiser.benchmark_labels = labels
        setting.target.set_class_labels(None if labels is None else labels[:1].to(args.device))
        report["labels"] = None if labels is None else labels.tolist()
        report["state_shape"] = list(setting.state_shape)
        counter = ForwardCounter(denoiser.velocity)
        denoiser.velocity = counter
        context = SimpleNamespace(set_prompt_batch=lambda indices: None)
        save_report(path, report)
        if bench.mode in ("probe", "both"):
            probe(bench, args, setting, context, counter, report, path)
        if bench.mode in ("full", "both"):
            full(bench, args, setting, denoiser, counter, report, path, trial_fn=edm_image_trial)
    print(json.dumps({"probe": report.get("probe_summary"),
                      "full": report.get("summary"), "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()
