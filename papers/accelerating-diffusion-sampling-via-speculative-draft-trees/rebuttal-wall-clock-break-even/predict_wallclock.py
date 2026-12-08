"""Predict single-GPU wall-clock speedup from NFE sweeps and idle-GPU latency probes.

time(method) ~= calls x (lat(nodes) + overhead(levels));   time(standard) ~= T x (lat(1) + 0.2 ms)
lat(nodes) is interpolated from latencies measured on an idle RTX A6000 (one image,
batch = nodes). Per-round sampler overhead (Python + host syncs) was measured after the
optimizations: about 2.3 ms + 0.2 ms per tree level. This is a model, not a measurement.
"""
import argparse, json
from pathlib import Path
import numpy as np

# nodes per call -> ms, idle A6000, one image. eager = probes / stream bench; graphs = stream bench.
LAT = {
    "cifar": {"eager": {1: 17.5, 2: 16.9, 3: 20.1, 4: 17.6, 7: 17.6, 15: 24.5, 31: 56.2, 63: 105.9},
              "graphs": {1: 4.5, 2: 5.3, 3: 7.2, 4: 8.8, 7: 13.9, 15: 23.6}},
    "ffhq": {"eager": {1: 22.4, 2: 22.4, 3: 22.4, 4: 22.2, 7: 28.9, 15: 53.3, 31: 125.4},
             "graphs": {1: 6.7, 2: 9.2, 3: 13.9, 4: 17.3, 7: 27.6, 15: 52.1}},
}


def lat(table, nodes):
    xs = sorted(table)
    return float(np.interp(nodes, xs, [table[x] for x in xs]))


def predict(row, dataset, mode, T):
    nodes = row["verified_nodes"]
    levels = row["L"] if row["rule"] == "rmc" else len(row["config"].split(":")[1].split("-")) \
        if "-" in row["config"].split(":")[1] else row["L"]
    per_call = lat(LAT[dataset][mode], nodes) + 2.3 + 0.2 * levels
    standard = T * (lat(LAT[dataset][mode], 1) + 0.2)
    return standard / (row["mean_calls"] * per_call)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    for f in a.files:
        d = json.loads(f.read_text())
        dataset = "cifar" if "cifar" in d["config"]["network"] else "ffhq"
        T, eps = d["config"]["num_steps"], d["config"]["eps"]
        print(f"\n### {dataset} T={T} eps={eps}")
        print("| config | nodes per call | NFE speedup | predicted wall-clock, eager | predicted wall-clock, CUDA graphs |")
        print("|---|---|---|---|---|")
        for r in sorted(d["rows"], key=lambda r: -predict(r, dataset, "eager", T)):
            print(f"| {r['config']} | {r['verified_nodes']} | {r['nfe_speedup']:.3f} | "
                  f"{predict(r, dataset, 'eager', T):.2f} | {predict(r, dataset, 'graphs', T):.2f} |")


if __name__ == "__main__":
    main()
