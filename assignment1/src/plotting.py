"""Plot helpers for Part 2.1 (hybrid images).

show_points_evidence draws both images with pixel axes and a grid, marks the two
points chosen on each image and labels them (x, y). If the aligned second image
is given, a third panel overlays it on the first one as proof that the alignment
worked.

Usage:
    from plotting import show_points_evidence      # or: from src.plotting import ...
    show_points_evidence(man, cat, man_pts, cat_pts, im2_aligned=cat_aligned,
                         names=("Man", "Cat"), path="figures/part2/2.1/points_man_cat.png")

Points are (x, y) in pixels: x = column, y = row, and y = 0 is the TOP of the image.
P1 on image 1 must be the same feature as P1 on image 2 (same colour = same feature).
"""
import numpy as np
import matplotlib.pyplot as plt


def _panel(ax, im, pts, title, step, colors=("red", "cyan")):
    """One image with axes ticks, grid, guide lines to the axes and labelled points."""
    h, w = im.shape[:2]
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
    ax.set_xticks(np.arange(0, w, step))
    ax.set_yticks(np.arange(0, h, step))
    ax.tick_params(labelsize=7)
    ax.grid(True, color="yellow", alpha=0.35, linewidth=0.6)
    ax.set_xlabel("x (column, pixels)")
    ax.set_ylabel("y (row, pixels, 0 = top)")
    for k, (x, y) in enumerate(pts):
        c = colors[k % len(colors)]
        ax.axvline(x, color=c, lw=0.6, ls="--")          # guide lines to the axes
        ax.axhline(y, color=c, lw=0.6, ls="--")
        ax.plot(x, y, "+", color=c, markersize=16, mew=2)
        ax.annotate(f"P{k + 1} = ({x}, {y})", (x, y), xytext=(8, -10),
                    textcoords="offset points", color=c, fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))
    ax.set_title(title, fontsize=10)


def show_points_evidence(im1, im2, pts1, pts2, im2_aligned=None,
                         names=("Image 1", "Image 2"), step=50, path=None):
    """Both images with axes, grid and the chosen points labelled (x, y).

    im2_aligned: optional output of align_images; adds a third panel with the
                 aligned image 2 laid over image 1 (50% opacity) and circles at
                 image 1's points. The matching features should sit in the circles.
    step: spacing of the grid / tick marks in pixels.
    path: if given, the figure is also saved there.
    """
    n = 3 if im2_aligned is not None else 2
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 7))
    _panel(axes[0], im1, pts1, f"{names[0]}: chosen points", step)
    _panel(axes[1], im2, pts2, f"{names[1]}: chosen points", step)
    if im2_aligned is not None:
        a = axes[2]
        g1 = im1 if im1.ndim == 2 else im1.mean(axis=2)
        g2 = im2_aligned if im2_aligned.ndim == 2 else im2_aligned.mean(axis=2)
        a.imshow(g1, cmap="gray")
        a.imshow(g2, cmap="gray", alpha=0.5)
        for k, (x, y) in enumerate(pts1):
            a.plot(x, y, "o", mfc="none", mec=("red", "cyan")[k % 2], markersize=14, mew=2)
        a.set_title("Overlay after align_images:\nfeatures should sit inside the circles", fontsize=10)
        a.set_xlabel("x (pixels)")
        a.set_ylabel("y (pixels)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A, B = rng.random((400, 300)), rng.random((500, 380))
    show_points_evidence(A, B, [(100, 150), (200, 160)], [(120, 200), (260, 190)], im2_aligned=A[::-1])
