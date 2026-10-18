"""Part 2.4: multiresolution blending (Burt & Adelson).

Uses only our own pyramids.py. pyramids work on 2D arrays, so a colour image is
blended channel by channel with the same mask.
Images: float arrays in [0, 1], (H, W) or (H, W, 3). Mask: float (H, W) in [0, 1].
"""
import numpy as np
import matplotlib.pyplot as plt

import pyramids as P


# ---------------------------------------------------------------- masks
def ellipse_mask(shape, center, axes, angle=0.0):
    """Float (H, W) mask, 1 inside a filled ellipse. center=(x, y), axes=(half-width, half-height)."""
    import cv2
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.ellipse(m, (int(round(center[0])), int(round(center[1]))),
                (int(round(axes[0])), int(round(axes[1]))), angle, 0, 360, 1, -1)
    return m.astype(np.float64)


def polygon_mask(shape, points):
    """Float (H, W) mask, 1 inside a filled polygon. points=[(x, y), ...]."""
    import cv2
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(m, [np.asarray(points, dtype=np.int32)], 1)
    return m.astype(np.float64)


def left_half_mask(shape):
    """White (1) on the left half, black (0) on the right half (the oraple mask)."""
    m = np.zeros(shape[:2], dtype=np.float64)
    m[:, : shape[1] // 2] = 1.0
    return m


# ---------------------------------------------------------------- blending
def _blend_channel(a, b, mask, levels):
    La = P.laplacian_pyramid(P.gaussian_pyramid(a, levels))
    Lb = P.laplacian_pyramid(P.gaussian_pyramid(b, levels))
    Gm = P.gaussian_pyramid(mask, levels)                   # the mask stays sharp; its pyramid softens it
    part_a = [m * la for m, la in zip(Gm, La)]              # M  * L1
    part_b = [(1.0 - m) * lb for m, lb in zip(Gm, Lb)]      # (1 - M) * L2
    combined = [x + y for x, y in zip(part_a, part_b)]
    return P.reconstruct(combined), part_a, part_b, combined


def blend(a, b, mask, levels):
    """Blend a (where mask=1) and b (where mask=0).

    Returns (result, part_a, part_b, combined); the three lists hold one array per level.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    if a.shape != b.shape or mask.shape != a.shape[:2]:
        raise ValueError(f"shapes differ: a {a.shape}, b {b.shape}, mask {mask.shape}")
    if a.ndim == 2:
        out, pa, pb, c = _blend_channel(a, b, mask, levels)
        return np.clip(out, 0, 1), pa, pb, c
    res = [_blend_channel(a[..., k], b[..., k], mask, levels) for k in range(a.shape[2])]
    out = np.clip(np.dstack([r[0] for r in res]), 0, 1)
    stack = lambda i: [np.dstack([r[i][lvl] for r in res]) for lvl in range(levels)]
    return out, stack(1), stack(2), stack(3)


def hard_cut(a, b, mask):
    """Paste a over b with the sharp mask, no blending."""
    m = mask > 0.5
    return np.where(m[..., None] if a.ndim == 3 else m, a, b)


# ---------------------------------------------------------------- display
def _show(ax, im, title):
    ax.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def show_blend(a, b, mask, cut, out, levels=None, path=None, size=3.6):
    """Image 1 | image 2 | mask | hard cut | blend."""
    fig, axes = plt.subplots(1, 5, figsize=(size * 5, size))
    names = ["Image 1", "Image 2", "Mask", "Hard cut",
             f"Blend ({levels} levels)" if levels else "Blend"]
    for ax, im, t in zip(axes, [a, b, mask, cut, out], names):
        _show(ax, im, t)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()


def show_bands(part_a, part_b, combined, gain=4.0, path=None, size=2.8):
    """Row 1: M*L1, row 2: (1-M)*L2, row 3: their sum, one column per level.

    Detail levels are shown with 0 as mid-gray and a contrast gain (as in 2.3);
    the last level is a normal small image and is shown as it is.
    """
    n = len(part_a)
    fig, axes = plt.subplots(3, n, figsize=(size * n, size * 3))
    for k in range(n):
        for r, (band, name) in enumerate([(part_a[k], "M·L1"),
                                          (part_b[k], "(1−M)·L2"),
                                          (combined[k], "sum")]):
            im = band if k == n - 1 else 0.5 + gain * band
            _show(axes[r, k], im, f"{name}  level {k}")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()


# ---------------------------------------------------------------- checks
def sanity_checks():
    rng = np.random.default_rng(0)
    a, b = rng.random((101, 131, 3)), rng.random((101, 131, 3))
    # mask all 1 -> a, all 0 -> b (the pyramid is exact, so these are exact too)
    assert np.abs(blend(a, b, np.ones(a.shape[:2]), 4)[0] - a).max() < 1e-9
    assert np.abs(blend(a, b, np.zeros(a.shape[:2]), 4)[0] - b).max() < 1e-9
    # gray works too, odd sizes work
    g = blend(a[..., 0], b[..., 0], left_half_mask(a.shape), 5)[0]
    assert g.shape == a.shape[:2]
    print("blending sanity checks passed")


if __name__ == "__main__":
    sanity_checks()