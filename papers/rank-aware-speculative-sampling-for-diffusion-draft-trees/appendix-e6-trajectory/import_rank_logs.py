"""Import nearest-policy methods of results/ablation_rank into the cache-ablation layout.

The rank-ablation logs hold (K, delta, accepted) per node in the order of the
tree walk: chunk by chunk, round by round, and inside a round image by image
(ascending), each image's nodes from level 1 until its first rejection or its
lookahead. This replays that order to recover image, step and level, and checks:
every image ends at exactly N transitions, the log is consumed exactly, and
calls - rounds is the same for every image (initialisation and endpoints).
Valid only where no round fell back to the level loop (no zero-variance step).

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/import_rank_logs.py --src results/ablation_rank/cifar_e0.3 \
        --tree 2:5 --methods rass@optimized d-grs rmc --chunk 50 \
        --out results/ablation_parent_cache/cifar_e0.3_K2_L5
"""
import argparse, json
from pathlib import Path
import numpy as np


def replay(K, delta, accepted, n_images, chunk, num_steps, depth):
    nodes, rounds, pos = [], [], 0
    for c0 in range(0, n_images, chunk):
        done = {i: 0 for i in range(c0, min(n_images, c0 + chunk))}
        while any(s < num_steps for s in done.values()):
            for i in sorted(i for i, s in done.items() if s < num_steps):
                start, look = done[i], min(depth, num_steps - done[i])
                level, rejected = 0, False
                while level < look:
                    if pos >= len(delta):
                        raise RuntimeError(f"log ends early at image {i}, step {start + level}")
                    level += 1
                    nodes.append((i, start + level - 1, level, K[pos], delta[pos], accepted[pos]))
                    pos += 1
                    if not accepted[pos - 1]:
                        rejected = True
                        break
                done[i] += level
                rounds.append((i, start, level, level - rejected, rejected, look))
    if pos != len(delta):
        raise RuntimeError(f"{len(delta) - pos} logged nodes left after the replay")
    return nodes, rounds


def import_sd3(src_dir, tree, rule, out_dir, lo=2, hi=48):
    """SD3.5, one prompt at a time: the tree walk logged steps lo..hi-1 only.

    Steps 0 and 49 have zero variance, so the rounds at steps 0-1, 48 and 49 ran
    in the level loop and were not logged (checked on instrumented reruns of the
    L = 2 trees). Each prompt's nodes are contiguous, in step order, from lo.
    """
    k, depth = map(int, tree.split(":"))
    key = rule.replace("@", "_").replace("-", "")
    files = sorted(src_dir.glob(f"K{k}_L{depth}_{key}_p*.json"),
                   key=lambda f: int(f.stem.split("_p")[-1].split("-")[0]))
    nodes, rounds, calls, seeds = [], [], [], []
    for f in files:
        row = json.loads(f.read_text())["row"]
        log = np.load(f.with_name(f.stem + "_deltas.npz"))
        K, delta, acc = log["K"], log["delta"], log["accepted"]
        pos = 0
        for j, pid in enumerate(range(*row["prompts"])):
            s, n_rounds = lo, 3                  # + the unlogged boundary rounds at steps 0, 48, 49
            while s < hi:
                look, level, rejected = min(depth, hi - s), 0, False
                while level < look:
                    level += 1
                    nodes.append((pid, s + level - 1, level, K[pos], delta[pos], acc[pos]))
                    pos += 1
                    if not acc[pos - 1]:
                        rejected = True
                        break
                rounds.append((pid, s, level, level - rejected, rejected, look))
                s += level
                n_rounds += 1
            if s != hi:
                raise RuntimeError(f"prompt {pid}: replay ends at step {s}, not {hi}")
            calls.append(row["target_calls"][j])
            seeds.append(row["seeds"][j])
        if pos != len(delta):
            raise RuntimeError(f"{f.name}: {len(delta) - pos} nodes left after the replay")
    nd, rd = np.array(nodes, dtype=np.float64), np.array(rounds, dtype=np.int64)
    per_rounds = np.bincount(rd[:, 0], minlength=max(rd[:, 0]) + 1)[sorted(set(rd[:, 0]))] + 3
    extra = np.array(calls) - per_rounds
    if len(set(extra.tolist())) != 1:
        raise RuntimeError(f"calls - rounds differs across prompts: {sorted(set(extra.tolist()))}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{key}_nearest_p0-{len(calls)}"
    np.savez_compressed(f"{stem}_nodes.npz", image=nd[:, 0].astype(np.int32),
                        step=nd[:, 1].astype(np.int16), level=nd[:, 2].astype(np.int16),
                        K=nd[:, 3].astype(np.int16), delta=nd[:, 4].astype(np.float32),
                        accepted=nd[:, 5].astype(bool), fast=np.ones(len(nd), bool))
    np.savez_compressed(f"{stem}_rounds.npz",
                        **{f: rd[:, j].astype(bool if f == "rejected" else np.int32) for j, f in
                           enumerate(("image", "start", "committed", "depth", "rejected", "lookahead"))})
    speed = [50 / c for c in calls]
    row = dict(method=f"{rule}:nearest", rule=rule, prefetch="nearest", evaluate_leaves=True,
               topology="tree", K=k, L=depth, prompts=[0, len(calls)], seeds=seeds,
               target_calls=calls, mean_calls=float(np.mean(calls)), nfe_speedup=float(np.mean(speed)),
               se=float(np.std(speed, ddof=1) / np.sqrt(len(speed))), per_image_rounds=per_rounds.tolist(),
               calls_minus_rounds=int(extra[0]), logged_steps=[lo, hi - 1], num_steps=50,
               source=[str(f) for f in files])
    Path(f"{stem}.json").write_text(json.dumps({"row": row}, indent=1))
    print(f"{rule} SD3.5: {len(nd)} nodes, {len(rd)} logged rounds, calls - rounds = {extra[0]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sd3", action="store_true", help="SD3.5 layout (one prompt at a time)")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.sd3:
        for method in a.methods:
            import_sd3(a.src, a.tree, method, a.out)
        return
    k, depth = map(int, a.tree.split(":"))
    src = json.loads((a.src / f"K{k}_L{depth}.json").read_text())
    logs = np.load(a.src / f"K{k}_L{depth}_deltas.npz")
    a.out.mkdir(parents=True, exist_ok=True)
    num_steps = src["config"]["num_steps"] - 2       # EDM: total minus the two endpoints
    for method in a.methods:
        row = next(r for r in src["rows"] if r["method"] == method)
        key = method.replace("@", "_").replace("-", "")
        tree_depth = row["drafted_budget"] if method == "rmc" else depth
        nodes, rounds = replay(logs[f"{key}_K"], logs[f"{key}_delta"], logs[f"{key}_accepted"],
                               len(row["per_image_calls"]), a.chunk, num_steps, tree_depth)
        nd = np.array(nodes, dtype=np.float64)
        rd = np.array(rounds, dtype=np.int64)
        per_rounds = np.bincount(rd[:, 0], minlength=len(row["per_image_calls"]))
        extra = np.array(row["per_image_calls"]) - per_rounds
        if len(set(extra.tolist())) != 1:
            raise RuntimeError(f"{method}: calls - rounds differs across images: {sorted(set(extra.tolist()))}")
        np.savez_compressed(a.out / f"{key}_nearest_nodes.npz",
                            image=nd[:, 0].astype(np.int32), step=nd[:, 1].astype(np.int16),
                            level=nd[:, 2].astype(np.int16), K=nd[:, 3].astype(np.int16),
                            delta=nd[:, 4].astype(np.float32), accepted=nd[:, 5].astype(bool),
                            fast=np.ones(len(nd), bool))
        np.savez_compressed(a.out / f"{key}_nearest_rounds.npz",
                            **{f: rd[:, j].astype(bool if f == "rejected" else np.int32) for j, f in
                               enumerate(("image", "start", "committed", "depth", "rejected", "lookahead"))})
        out_row = dict(method=f"{method}:nearest", rule=method, prefetch="nearest", evaluate_leaves=True,
                       topology="chain" if method == "rmc" else "tree", K=k, L=depth,
                       drafted_budget=row["drafted_budget"], images=[0, len(row["per_image_calls"])],
                       chunk=a.chunk, mean_calls=row["mean_calls"], nfe_speedup=row["nfe_speedup"],
                       se=row["se"], nodes_verified=len(nd), per_image_calls=row["per_image_calls"],
                       per_image_rounds=per_rounds.tolist(), calls_minus_rounds=int(extra[0]),
                       num_steps=num_steps, total_steps=src["config"]["num_steps"],
                       source=str(a.src / f"K{k}_L{depth}.json"))
        (a.out / f"{key}_nearest.json").write_text(json.dumps({"config": src["config"], "row": out_row}, indent=1))
        print(f"{method}: {len(nd)} nodes, {len(rd)} rounds, calls - rounds = {extra[0]}")


if __name__ == "__main__":
    main()
