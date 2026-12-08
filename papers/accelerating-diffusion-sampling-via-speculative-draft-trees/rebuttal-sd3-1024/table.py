"""Markdown table of an SD3 benchmark run: s/image, wall-clock speed-up vs the
standard sampler (prompt-bootstrap 95% CI), NFE and NFE speed-up per method.

    python papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-sd3-1024/table.py RUN_DIR
"""
import argparse
import json


def cell(m, std):
    lo, hi = m["speedup_prompt_bootstrap_95ci"]
    nfe = m["mean_target_calls"]
    return (f"{m['mean_seconds']:.2f} | {m['speedup_vs_standard']:.2f} [{lo:.2f}, {hi:.2f}] | "
            f"{nfe:.1f} ({std['mean_target_calls'] / nfe:.2f}×)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="directory of the benchmark run (holds runtime.json)")
    run = p.parse_args().run
    r = json.load(open(f"{run}/runtime.json"))
    s = r["summary"]
    std = s["standard"]
    print(f"standard: {std['mean_seconds']:.2f} s/image, NFE {std['mean_target_calls']:.1f}, "
          f"n = {std['n']}\n")
    print("| K | B | D-GRS s/img | D-GRS speed-up [95% CI] | D-GRS NFE "
          "| RMC s/img | RMC speed-up [95% CI] | RMC NFE |")
    print("|---|---|---|---|---|---|---|---|")
    n_gpu = r["num_gpus"]
    for k in range(2, 8):
        d, c = s.get(f"dgrs_{k}_2_1_{n_gpu}gpu"), s.get(f"rmc_1_{k + k * k}_1_{n_gpu}gpu")
        if d and c:
            print(f"| {k} | {k + k * k} | {cell(d, std)} | {cell(c, std)} |")


if __name__ == "__main__":
    main()
