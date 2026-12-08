"""Table 18: per-node acceptance by normalized mean gap δ, nearest-node prefetch.

Reads the per-node logs (δ and the outcome of every verified node) of the
nearest-node runs and prints, for each setting and each range of δ, the share
of the verified nodes of RASS in that range and the acceptance rate of RASS,
D-GRS and RMC. Entries with fewer than `--min-nodes` nodes are omitted.

Inputs (100 inputs per setting, all nearest-node prefetch, leaves evaluated):

- CIFAR-10 and FFHQ, (K, L) = (2, 5), eps 0.3: the rank-ablation logs of
  Appendix E.7, `<rank-dir>/<dataset>_e0.3/K2_L5_deltas.npz`.
- SD3.5-medium, (K, L) = (6, 2): the logs of this appendix,
  `<cache-dir>/sd3_512_K6_L2/<method>_nearest_*_nodes.npz` (RASS imported from
  the rank ablation with `import_rank_logs.py --sd3`).

Nodes without a finite δ are left out. They are the nodes at the zero-variance
steps of SD3.5, which the D-GRS and RMC runs log and the imported RASS log
does not hold.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/table18_gap_acceptance.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np

EDGES = (0.0, 0.5, 1.0, 2.0, 4.0, np.inf)
METHODS = ("RASS", "D-GRS", "RMC")


def edm_logs(path, keys):
    log = np.load(path)
    return {m: (log[f"{k}_delta"], log[f"{k}_accepted"]) for m, k in zip(METHODS, keys)}


def sd3_logs(folder, keys):
    out = {}
    for m, k in zip(METHODS, keys):
        files = sorted(folder.glob(f"{k}_nearest_*nodes.npz"))
        if not files:
            raise FileNotFoundError(f"no {k}_nearest_*nodes.npz in {folder}")
        logs = [np.load(f) for f in files]
        out[m] = (np.concatenate([g["delta"] for g in logs]), np.concatenate([g["accepted"] for g in logs]))
    return out


def label(lo, hi):
    return f"[{lo:g}, {hi:g})" if np.isfinite(hi) else f"[{lo:g}, inf)"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rank-dir", type=Path, default=Path("results/ablation_rank"))
    p.add_argument("--cache-dir", type=Path, default=Path("results/ablation_parent_cache"))
    p.add_argument("--keys", nargs=3, default=["rass_optimized", "dgrs", "rmc"], metavar=("RASS", "DGRS", "RMC"),
                   help="names of RASS, D-GRS and RMC in the log files")
    p.add_argument("--min-nodes", type=int, default=50)
    p.add_argument("--out", type=Path, default=None, help="also write the table as CSV")
    a = p.parse_args()

    settings = {
        "CIFAR-10 (K=2, L=5)": edm_logs(a.rank_dir / "cifar_e0.3" / "K2_L5_deltas.npz", a.keys),
        "FFHQ (K=2, L=5)": edm_logs(a.rank_dir / "ffhq_e0.3" / "K2_L5_deltas.npz", a.keys),
        "SD3.5 (K=6, L=2)": sd3_logs(a.cache_dir / "sd3_512_K6_L2", a.keys),
    }
    rows = []
    for name, logs in settings.items():
        logs = {m: (d[np.isfinite(d)], acc[np.isfinite(d)]) for m, (d, acc) in logs.items()}
        share_gap = 0.0
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            row = {"setting": name, "delta": label(lo, hi)}
            for m, (d, acc) in logs.items():
                inside = (d >= lo) & (d < hi)
                if m == "RASS":
                    row["nodes"] = inside.mean()
                else:
                    share_gap = max(share_gap, abs(inside.mean() - row["nodes"]))
                row[m] = acc[inside].mean() if inside.sum() >= a.min_nodes else np.nan
            rows.append(row)
        rows.append({"setting": name, "delta": "all", "nodes": 1.0,
                     **{m: acc.mean() for m, (_, acc) in logs.items()}})
        rows.append({"setting": name, "delta": "median delta", "nodes": np.median(logs["RASS"][0]),
                     **{m: np.nan for m in METHODS}})
        print(f"{name}: {len(logs['RASS'][0])} RASS nodes; the shares of D-GRS and RMC differ from those "
              f"of RASS by at most {100 * share_gap:.1f} percentage points")

    print()
    print(f"| setting | delta | nodes | {' | '.join(METHODS)} |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        nodes = f"{r['nodes']:.2f}" if r["delta"] == "median delta" else f"{100 * r['nodes']:.1f}%"
        vals = " | ".join("-" if np.isnan(r[m]) else f"{r[m]:.3f}" for m in METHODS)
        print(f"| {r['setting']} | {r['delta']} | {nodes} | {vals} |")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["setting", "delta", "nodes", *METHODS])
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
