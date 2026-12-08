"""Analysis of the cache-policy ablation (results/ablation_parent_cache).

Per setting (CIFAR-10 K2 L5 eps 0.3, SD3.5 K6 L2), six methods: RASS / D-GRS / RMC
x nearest / parent. Calls C per input; speed-up S = T / C.

For each baseline b and policy p: Delta_{b,p} = mean(C_{b,p} - C_{RASS,p}) (> 0:
RASS saves calls), the relative speed-up gain mean(S_RASS) / mean(S_b) - 1, the
retention Delta_{b,parent} / Delta_{b,nearest} and the change Delta_{b,parent} -
Delta_{b,nearest}. 95% intervals: 10,000 paired bootstrap resamples over inputs,
all six methods resampled jointly.

Mechanism: accepted depth per round, and the delta at the root of the next round,
split by the outcome of the round before (full acceptance / rejection). On SD3.5
the round-level and node-level summaries use steps 2..47 for every method (the
imported RASS-nearest log has no nodes at steps 0, 1, 48, 49).

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/analyze_cache_ablation.py [--md OUT.md]
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "results" / "ablation_parent_cache"
RULES = {"rass_optimized": "RASS", "dgrs": "D-GRS", "rmc": "RMC"}
POLICIES = ("nearest", "parent")
SETTINGS = {"cifar_e0.3_K2_L5": dict(name="CIFAR-10, K=2 L=5, ε=0.3", T=100, window=None),
            "sd3_512_K6_L2": dict(name="SD3.5 512, K=6 L=2, ε=0.8", T=50, window=(2, 48))}
B = 10_000


def load_method(d, key, policy):
    """Per-input calls (by input id), node and round arrays, merged over chunk files."""
    calls, nodes, rounds = {}, [], []
    for f in sorted(d.glob(f"{key}_{policy}*.json")):
        if f.stem.endswith(("_check", "_leaves")):
            continue
        row = json.loads(f.read_text())["row"]
        if "per_image_calls" in row:
            ids = range(*row["images"])
            vals = row["per_image_calls"][:len(ids)] if row["images"][0] == 0 else row["per_image_calls"]
        else:
            ids, vals = range(*row["prompts"]), row["target_calls"]
        calls.update(zip(ids, vals))
        nodes.append(dict(np.load(f.with_name(f.stem + "_nodes.npz"))))
        rounds.append(dict(np.load(f.with_name(f.stem + "_rounds.npz"))))
    if not calls:
        return None
    cat = lambda parts: {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return dict(calls=calls, nodes=cat(nodes), rounds=cat(rounds))


def ci(samples):
    return np.percentile(samples, [2.5, 97.5])


def fmt(m, lo, hi, pct=False):
    s = "%" if pct else ""
    return f"{m:+.2f}{s} [{lo:+.2f}, {hi:+.2f}]"


def next_root(method, window):
    """Level-1 delta of the next round, keyed by the outcome of the round before."""
    n, r = method["nodes"], method["rounds"]
    root = {(int(i), int(s)): float(d) for i, s, l, d in
            zip(n["image"], n["step"], n["level"], n["delta"]) if l == 1}
    out = {"full": [], "rejected": []}
    for i, s, c, dep, rej, look in zip(r["image"], r["start"], r["committed"], r["depth"],
                                       r["rejected"], r["lookahead"]):
        if window and not (window[0] <= s and s + c < window[1]):
            continue
        d = root.get((int(i), int(s + c)))
        if d is None or not np.isfinite(d):
            continue
        out["rejected" if rej else "full"].append(d)
    return {k: np.array(v) for k, v in out.items()}


def analyse(setting, meta):
    d = ROOT / setting
    methods = {(k, p): load_method(d, k, p) for k in RULES for p in POLICIES}
    missing = [f"{RULES[k]}-{p}" for (k, p), a in methods.items() if a is None]
    if missing:
        return f"### {meta['name']}\n\nMissing methods: {', '.join(missing)}\n", None
    ids = sorted(set.intersection(*(set(a["calls"]) for a in methods.values())))
    C = {kp: np.array([a["calls"][i] for i in ids], float) for kp, a in methods.items()}
    T, n = meta["T"], len(ids)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(B, n))
    res = {"n": n, "methods": {}, "baselines": {}}
    lines = [f"### {meta['name']} (n = {n})", "",
             "| Method | mean calls | speed-up T/C | mean accepted depth | full-acceptance rounds | next-root δ after full acc. (median) | after rejection (median) |",
             "|---|---|---|---|---|---|---|"]
    for (k, p), a in methods.items():
        S = T / C[(k, p)]
        sb = S[idx].mean(1)
        r = a["rounds"]
        keep = np.ones(len(r["start"]), bool) if meta["window"] is None else \
            (r["start"] >= meta["window"][0]) & (r["start"] + r["committed"] <= meta["window"][1])
        depth = r["depth"][keep]
        full = (~r["rejected"][keep]).mean()
        nr = next_root(a, meta["window"])
        med = lambda x: f"{np.median(x):.2f} (n={len(x)})" if len(x) else "—"
        res["methods"][f"{RULES[k]}-{p}"] = dict(mean_calls=C[(k, p)].mean(), speedup=S.mean(),
                                               speedup_ci=ci(sb).tolist(), mean_depth=depth.mean(),
                                               depth_hist=np.bincount(depth).tolist(), full_share=full,
                                               next_root_full=nr["full"].tolist() and float(np.median(nr["full"])),
                                               next_root_rej=nr["rejected"].tolist() and float(np.median(nr["rejected"])))
        lines.append(f"| {RULES[k]}-{p} | {C[(k, p)].mean():.2f} | {S.mean():.3f} [{ci(sb)[0]:.3f}, {ci(sb)[1]:.3f}] | "
                     f"{depth.mean():.2f} | {full:.1%} | {med(nr['full'])} | {med(nr['rejected'])} |")
    lines += ["", "| Baseline | calls saved, nearest | calls saved, parent | speed-up gain, nearest | speed-up gain, parent | retained (parent / nearest) | change (parent − nearest) |",
              "|---|---|---|---|---|---|---|"]
    for b in ("dgrs", "rmc"):
        cells, stats = [], {}
        for p in POLICIES:
            diff = C[(b, p)] - C[("rass_optimized", p)]
            db = diff[idx].mean(1)
            gain = (T / C[("rass_optimized", p)])[idx].mean(1) / (T / C[(b, p)])[idx].mean(1) - 1
            g0 = (T / C[("rass_optimized", p)]).mean() / (T / C[(b, p)]).mean() - 1
            stats[p] = dict(delta=diff.mean(), delta_ci=ci(db).tolist(), gain=100 * g0,
                            gain_ci=(100 * ci(gain)).tolist(), boot=db)
        dn, dp = stats["nearest"]["boot"], stats["parent"]["boot"]
        ratio = dp / dn
        r0 = stats["parent"]["delta"] / stats["nearest"]["delta"]
        conclusive = stats["nearest"]["delta_ci"][0] > 0
        ratio_txt = (f"{r0:.2f} [{ci(ratio)[0]:.2f}, {ci(ratio)[1]:.2f}]" if conclusive
                     else f"inconclusive ({r0:.2f}; nearest advantage not resolved)")
        change = dp - dn
        lines.append(f"| {RULES[b]} | {fmt(stats['nearest']['delta'], *stats['nearest']['delta_ci'])} | "
                     f"{fmt(stats['parent']['delta'], *stats['parent']['delta_ci'])} | "
                     f"{fmt(stats['nearest']['gain'], *stats['nearest']['gain_ci'], pct=True)} | "
                     f"{fmt(stats['parent']['gain'], *stats['parent']['gain_ci'], pct=True)} | {ratio_txt} | "
                     f"{fmt(stats['parent']['delta'] - stats['nearest']['delta'], *ci(change))} |")
        for p in POLICIES:
            stats[p].pop("boot")
        res["baselines"][RULES[b]] = dict(**stats, retained=r0, retained_ci=ci(ratio).tolist(),
                                          conclusive=bool(conclusive),
                                          change=stats["parent"]["delta"] - stats["nearest"]["delta"],
                                          change_ci=ci(change).tolist())
    return "\n".join(lines) + "\n", res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--md", type=Path, default=None)
    a = p.parse_args()
    text, allres = "", {}
    for s, meta in SETTINGS.items():
        t, r = analyse(s, meta)
        text += t + "\n"
        allres[s] = r
    print(text)
    if a.md:
        a.md.write_text(text)
        a.md.with_suffix(".json").write_text(json.dumps(allres, indent=1, default=float))


if __name__ == "__main__":
    main()
