"""Figure 3, bottom: acceptance over the rank-weight simplex W_3.

Each triangle is W_3 at one gap δ in {0.25, 0.5, 1, 2}. The shading is
α_3(δ; ω) / α_3^up(δ), clipped below at 0.5. The uniform weights (RMC) are at
the centroid and the top-rank weights at the apex. The solid contour is the
acceptance of D-GRS, so the weights inside it beat D-GRS. The dotted curve is
the path of the optimized weights ω*(δ) for δ in (0, 2.5], and the star is
ω*(δ) at the δ of the panel.

Writes the pgfplots data that `pgfplots/rank-simplex-plot.tex` draws
(`rank-simplex-mesh.csv`, `rank-simplex-dgrs-<i>.csv`, `rank-simplex-path.csv`,
`rank-simplex-points.csv`) and a matplotlib preview `figure3-simplex.pdf`.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-4-acceptance/figure3_simplex.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from scipy.stats import norm

from gaussian_acceptance import dgrs_acceptance, upper_bound
from specdiff.verifiers.rass import rank_weights

K = 3
DELTAS = (0.25, 0.5, 1.0, 2.0)
GRID = 150   # simplex points per edge for the preview
MESH = 48    # subdivisions per edge of the pgfplots mesh

# Riemann sum on a fine s-grid: the K = 3 rank densities (lowest rank first) times φ.
s = np.linspace(-10, 14, 6001)
ds = s[1] - s[0]
u = norm.cdf(s)
basis = np.stack([3 * (1 - u) ** 2, 6 * u * (1 - u), 3 * u ** 2], 1) * norm.pdf(s)[:, None]


def xy(w):
    """Barycentric (rank 1, rank 2, rank 3) to the plane; rank 3 (top) at the apex."""
    w = np.atleast_2d(w)
    return w[:, 1] + 0.5 * w[:, 2], w[:, 2] * np.sqrt(3) / 2


def acceptance(w, delta):
    return np.minimum(basis @ np.atleast_2d(w).T, norm.pdf(s - delta)[:, None]).sum(0) * ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/rass/section-4-acceptance"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    W = np.array([(i / GRID, j / GRID, (GRID - i - j) / GRID)
                  for i in range(GRID + 1) for j in range(GRID + 1 - i)])
    tri = mtri.Triangulation(*xy(W))
    path_d = np.r_[np.linspace(0.005, 0.1, 20), np.linspace(0.1, 2.5, 120)]
    path = np.array([rank_weights(d, K) for d in path_d])
    corners = np.eye(3)
    outline = xy(np.r_[corners, corners[:1]])

    contours, points = [], []
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, len(DELTAS), figsize=(7.0, 2.25))
    for ax, d in zip(axes, DELTAS):
        up, dgrs = upper_bound(d, K), dgrs_acceptance(d, K)
        ratio = acceptance(W, d) / up
        cf = ax.tricontourf(tri, np.clip(ratio, 0.5, 1), levels=np.linspace(0.5, 1, 11), cmap="Greys")
        contour = ax.tricontour(tri, ratio, levels=[dgrs / up], colors="#1F77B4", linewidths=1.1)
        contours.append(contour.allsegs[0])
        ax.plot(*outline, color="k", lw=0.6)
        ax.plot(*xy(path), color="#FF7F0E", lw=1.4, ls=":")
        w_star = np.array(rank_weights(d, K))
        marks = [(np.full(3, 1 / 3), "o", "white", r"$\omega_{\mathrm{unif}}$ (RMC)"),
                 (corners[2], "^", "#9467BD", r"$\omega_{\mathrm{max}}$"),
                 (w_star, "*", "#FF7F0E", r"RASS $\omega^\star$")]
        for w, m, c, lab in marks:
            ax.plot(*xy(w), m, ms=10 if m == "*" else 6.5, mfc=c, mec="k", mew=0.6,
                    label=lab, clip_on=False, zorder=5)
        a_unif, a_max, a_rass = acceptance(np.array([m[0] for m in marks]), d)
        ax.set_title(rf"$\delta={d}$", pad=6)
        for x, y, lab, v in ((0.08, -0.05, r"$\omega_{\mathrm{unif}}$", a_unif),
                             (0.6, -0.05, r"$\omega_{\mathrm{max}}$", a_max),
                             (0.08, -0.17, "D-GRS", dgrs), (0.6, -0.17, "RASS", a_rass)):
            ax.text(x, y, f"{lab}: {v:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.04, 0.9)
        points.append((d, *xy(w_star), *w_star, a_unif, a_max, dgrs, a_rass, up))
        print(f"delta = {d}: w* = {w_star.round(3)}, uniform {a_unif:.4f}, top rank {a_max:.4f}, "
              f"D-GRS {dgrs:.4f}, RASS {a_rass:.4f}, upper bound {up:.4f}, "
              f"share of W_3 above D-GRS {np.mean(ratio * up > dgrs):.3f}")

    for w, lab, ha in ((corners[0], "$r=1$", "right"), (corners[1], "$r=2$", "left")):
        x, y = xy(w)
        axes[0].text(x[0] + (-0.03 if ha == "right" else 0.03), y[0], lab, ha=ha, va="center", fontsize=7)
    x, y = xy(corners[2])
    axes[0].text(x[0] + 0.06, y[0], "$r=3$", ha="left", va="center", fontsize=7)
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="#1F77B4"), plt.Line2D([], [], color="#FF7F0E", ls=":", lw=1.4)]
    lab += ["D-GRS acceptance", r"$\omega^\star(\delta)$ path"]
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.45, 0.0), handletextpad=0.3, columnspacing=1.0)
    cb = fig.colorbar(cf, cax=fig.add_axes([0.93, 0.28, 0.012, 0.52]), ticks=[0.5, 0.75, 1.0])
    cb.set_label(r"$\alpha_3(\delta;\omega)\,/\,\alpha^{\rm up}_3(\delta)$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.subplots_adjust(left=0.02, right=0.91, top=0.86, bottom=0.2, wspace=0.08)
    fig.savefig(a.out / "figure3-simplex.pdf", bbox_inches="tight")

    # pgfplots data, in the plane of xy(); the shading is clipped to [0.5, 1] as above.
    vertex = {(i, j): (i / MESH, j / MESH, (MESH - i - j) / MESH)
              for i in range(MESH + 1) for j in range(MESH + 1 - i)}
    triangles = []
    for i in range(MESH):
        for j in range(MESH - i):
            triangles.append([(i, j), (i + 1, j), (i, j + 1)])
            if i + j < MESH - 1:
                triangles.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
    corner_w = np.array([vertex[v] for t in triangles for v in t])
    mx, my = xy(corner_w)
    shade = [np.clip(acceptance(corner_w, d) / upper_bound(d, K), 0.5, 1) for d in DELTAS]
    np.savetxt(a.out / "rank-simplex-mesh.csv", np.column_stack([mx, my, *shade]), delimiter=",",
               fmt="%.6f", header="x,y," + ",".join(f"c{i}" for i in range(len(DELTAS))), comments="")
    for i, segs in enumerate(contours):
        with open(a.out / f"rank-simplex-dgrs-{i}.csv", "w") as f:
            f.write("x,y\n")
            for j, seg in enumerate(segs):
                if j:
                    f.write("nan,nan\n")
                f.writelines(f"{x:.5f},{y:.5f}\n" for x, y in seg)
    px, py = xy(path)
    np.savetxt(a.out / "rank-simplex-path.csv", np.column_stack([px, py, path_d]), delimiter=",",
               fmt="%.6f", header="x,y,delta", comments="")
    with open(a.out / "rank-simplex-points.csv", "w") as f:
        f.write("delta,star_x,star_y,w1,w2,w3,alpha_unif,alpha_max,alpha_dgrs,"
                "alpha_rass,alpha_up,lab_unif,lab_max,lab_dgrs,lab_rass\n")
        for d, sx, sy, w1, w2, w3, au, am, ag, ar, aup in points:
            f.write(f"{d},{sx[0]:.6f},{sy[0]:.6f},{w1:.6f},{w2:.6f},{w3:.6f},"
                    f"{au:.6f},{am:.6f},{ag:.6f},{ar:.6f},{aup:.6f},"
                    f"{au:.2f},{am:.2f},{ag:.2f},{ar:.2f}\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
