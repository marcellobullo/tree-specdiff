"""Where does hardware saturation cancel the NFE reduction?

Inputs: measured per-call latency vs nodes per call (batch_scaling/medians_ms.json, one image,
idle GPU) and NFE sweeps at T=100. For a configuration evaluating R nodes per call
with NFE speedup s, the predicted single-GPU wall-clock speedup over standard is

    W = s * (lat(1) + o_1) / (lat(R) + o_round)

with o_1 = 0.2 ms per standard step and o_round = 2.3 ms + 0.2 ms per tree level
(per-round sampler overhead, measured). W = 1 at the break-even cost ratio
lat(R) / lat(1) ~= s: past that node count, speculation is slower than standard.
D-GRS beats the best RMC only if s_D / s_R > (cost of D-GRS's call) / (cost of RMC's call).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def lat_fn(table):
    xs = sorted(int(k) for k in table)
    ys = [table[str(x)] if str(x) in table else table[x] for x in xs]
    return lambda r: float(np.interp(r, xs, ys))


def levels(cfg):
    spec = cfg.split(":")
    return len(spec[1].split("-")) if "-" in spec[1] else int(spec[2])


def load_rows(dataset, eps):
    rows = {}
    # large-tree sweep first, then the 64-image sweep overrides duplicates
    for path in (ROOT / f"results/runtime/nfe_large/{dataset}_e{eps}.json",
                 ROOT / f"results/runtime/nfe_eps/{dataset}_e{eps}.json"):
        if path.exists():
            for r in json.loads(path.read_text())["rows"]:
                rows[r["config"]] = r
    return list(rows.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eps", nargs="+", default=["0.1", "0.3", "0.6"])
    p.add_argument("--json", type=Path, default=ROOT / "results/runtime/batch_scaling/breakeven.json")
    a = p.parse_args()
    med = json.loads((ROOT / "results/runtime/batch_scaling/medians_ms.json").read_text())
    out = {}
    for dataset in ("cifar", "ffhq"):
        for mode in ("eager", "graphs"):
            lat = lat_fn(med[f"{dataset}-{mode}"])
            # break-even node count for a given NFE speedup s: smallest R with lat(R)/lat(1) >= s
            grid = np.arange(1, 129)
            ratio = np.array([lat(r) / lat(1) for r in grid])
            for eps in a.eps:
                rows = load_rows(dataset, eps)
                if not rows:
                    continue
                key = f"{dataset} {mode} eps={eps}"
                print(f"\n### {key}")
                print("| config | nodes per call | NFE speedup | cost ratio lat(R)/lat(1) | predicted wall-clock | break-even nodes per call for this NFE |")
                print("|---|---|---|---|---|---|")
                res = []
                for r in sorted(rows, key=lambda r: (r["verified_nodes"], r["rule"])):
                    R, s = r["verified_nodes"], r["nfe_speedup"]
                    W = s * (lat(1) + 0.2) / (lat(R) + 2.3 + 0.2 * levels(r["config"]))
                    be = int(grid[np.argmax(ratio >= s)]) if (ratio >= s).any() else None
                    res.append({"config": r["config"], "rule": r["rule"], "nodes": R, "nfe": s,
                                "cost_ratio": lat(R) / lat(1), "wallclock": W, "breakeven_nodes": be})
                    print(f"| {r['config']} | {R} | {s:.3f} | {lat(R)/lat(1):.2f} | {W:.2f} | {be} |")
                best = {rule: max((x for x in res if x["rule"] == rule), key=lambda x: x["wallclock"])
                        for rule in ("rmc", "d-grs")}
                bestnfe = {rule: max((x for x in res if x["rule"] == rule), key=lambda x: x["nfe"])
                           for rule in ("rmc", "d-grs")}
                print(f"- fastest RMC: {best['rmc']['config']} ({best['rmc']['wallclock']:.2f}x); "
                      f"fastest D-GRS: {best['d-grs']['config']} ({best['d-grs']['wallclock']:.2f}x)")
                d, rr = bestnfe["d-grs"], best["rmc"]
                print(f"- D-GRS's lowest-NFE config {d['config']} ({d['nodes']} nodes, NFE {d['nfe']:.3f}) "
                      f"would need a call costing <= {d['nfe']/rr['nfe']:.3f}x RMC's {rr['config']} call to win; "
                      f"it costs {(lat(d['nodes'])+2.3+0.2*levels(d['config']))/(lat(rr['nodes'])+2.3+0.2*levels(rr['config'])):.2f}x")
                out[key] = {"configs": res, "fastest": best}
    a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
