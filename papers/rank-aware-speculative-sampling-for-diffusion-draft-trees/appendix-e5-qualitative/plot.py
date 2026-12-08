"""Qualitative exactness grids (Appendix E.3).

Rows are predetermined samples drawn uniformly at random (numpy
``default_rng(14)``, without replacement); columns are the standard target
sampler and the three speculative methods. Samples are never selected by
visual quality, except where ``REPLACE`` swaps a drawn index for a hand-picked
one (recorded there so the figure stays reproducible). SD3.5 prompts are taken
in a seed-14 random order, skipping captions with typos (``TYPO_PROMPTS``);
this screens the prompt text only, never the images. Figures are written at
400 dpi.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e5-qualitative/plot.py [--datasets cifar10 ffhq sd3]
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
SEED = 14
N_ROWS = 4
METHODS = [("plain-target", "Target"), ("rmc", "RMC"), ("d-grs", "D-GRS"), ("rass", "RASS")]
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# Hand-picked replacements for drawn indices, per dataset: {drawn: replacement}.
REPLACE = {"cifar10": {414: 143}}
# SD3.5 captions (1-based) with typos, skipped when drawing prompts:
# 15 "where their use to be water", 82 "a close up of an the front".
TYPO_PROMPTS = {15, 82}
# Grid cell size in inches; CIFAR-10 is 32x32, so it is drawn smaller.
CELL_INCHES = {"cifar10": 0.75, "ffhq": 1.3, "sd3": 1.3}

CELL = {"cifar10": "K4_L4", "ffhq": "K4_L4", "sd3": "K6_L3"}
# The runs of Section 5 (section-5-pixel-space/run.sh and section-5-latent-space/run.sh).
DATASETS = {
    "cifar10": REPO / "results/rass/section-5-pixel-space/cifar10_n500_eps0.3_budget",
    "ffhq": REPO / "results/rass/section-5-pixel-space/ffhq_n500_eps0.3_budget",
    "sd3": REPO / "results/rass/section-5-latent-space/sd3_n100_eps0.8_budget",
}


def draw_indices(dataset: str, n_total: int) -> list[int]:
    """1-based indices drawn uniformly without replacement, then REPLACE applied, sorted."""
    rng = np.random.default_rng(SEED)
    if dataset == "sd3":
        order = rng.permutation(np.arange(1, n_total + 1))
        return sorted([int(i) for i in order if i not in TYPO_PROMPTS][:N_ROWS])
    drawn = [int(i) for i in rng.choice(np.arange(1, n_total + 1), N_ROWS, replace=False)]
    swap = REPLACE.get(dataset, {})
    assert set(swap) <= set(drawn), f"{dataset}: REPLACE keys {set(swap) - set(drawn)} were not drawn"
    return sorted(swap.get(i, i) for i in drawn)


def run_dirs(dataset: str) -> list[Path]:
    root = DATASETS[dataset]
    return [root / "plain-target"] + [root / CELL[dataset] / rule for rule, _ in METHODS[1:]]


def load(run: Path) -> torch.Tensor:
    return torch.load(run / "samples.pt", map_location="cpu", weights_only=True)


def row_labels(dataset: str, idx: list[int]) -> list[str]:
    if dataset == "cifar10":
        # Mirrors specdiff.generate.edm.all_labels: one uniform label per image, CPU generator seeded by --seed (0).
        labels = torch.randint(10, (500,), generator=torch.Generator().manual_seed(0))
        return [f"#{i}\n{CIFAR10_CLASSES[labels[i - 1]]}" for i in idx]
    if dataset == "sd3":
        prompts = (REPO / "data/coco30k_val2014.txt").read_text().splitlines()
        return [f"#{i}\n" + textwrap.fill(f"“{prompts[i - 1].strip()}”", 24) for i in idx]
    return [f"#{i}" for i in idx]


def plot(dataset: str, out: Path) -> Path:
    runs = run_dirs(dataset)
    samples = [load(r) for r in runs]
    n_total = samples[0].shape[0]
    assert all(s.shape == samples[0].shape for s in samples), [s.shape for s in samples]
    idx = draw_indices(dataset, n_total)
    labels = row_labels(dataset, idx)

    label_w = {"sd3": 1.25, "cifar10": 0.6}.get(dataset, 0.55)
    cell = CELL_INCHES[dataset]
    fig, axes = plt.subplots(
        N_ROWS, len(METHODS), figsize=(label_w + cell * len(METHODS), 0.25 + cell * N_ROWS),
        gridspec_kw=dict(wspace=0.04, hspace=0.04),
    )
    fig.subplots_adjust(left=label_w / (label_w + cell * len(METHODS)), right=0.995,
                        top=1 - 0.22 / (0.25 + cell * N_ROWS), bottom=0.005)
    for r, i in enumerate(idx):
        for c, (s, (_, name)) in enumerate(zip(samples, METHODS)):
            ax = axes[r, c]
            ax.imshow(s[i - 1].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=7 if dataset == "cifar10" else 9, pad=2)
        axes[r, 0].set_ylabel(labels[r], fontsize=6 if dataset in ("sd3", "cifar10") else 7,
                              rotation=0, ha="right", va="center", labelpad=4)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"exactness-grid-{dataset}.png"
    fig.savefig(path, dpi=400)
    plt.close(fig)
    print(f"{dataset}: indices {idx} from {[str(r) for r in runs]} -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/rass/appendix-e5-qualitative")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix"})
    for d in args.datasets:
        plot(d, args.out)


if __name__ == "__main__":
    main()
