import numpy as np


def to_display(x, signed=True, scale=None):
    """Rescale a float image to [0, 1].

    signed=True : zero -> mid-gray (derivatives, high-pass, Laplacian levels)
    signed=False: 0 -> black, scale -> white (gradient magnitude)
    scale: the value that maps to the extreme. Pass the same scale to images
           that must be compared with each other.
    """
    x = np.asarray(x, dtype=np.float64)
    if scale is None:
        scale = np.abs(x).max()
    if scale == 0:
        scale = 1.0  # all-zero image: avoid dividing by zero
    if signed:
        return np.clip(0.5 + 0.5 * x / scale, 0, 1)
    return np.clip(x / scale, 0, 1)


def _to_rgb(img):
    # Float RGB copy of a grayscale or colour image
    out = np.asarray(img, dtype=np.float64)
    return np.dstack([out] * 3) if out.ndim == 2 else out[..., :3].copy()


def seam_mask(shape, seams, vertical=True):
    """Boolean (H, W) map that is True on every pixel of every seam."""
    mask = np.zeros(shape[:2], dtype=bool)
    seams = np.asarray(seams)
    pos = np.arange(seams.shape[1])[None, :]     # index along each seam
    if vertical:
        mask[pos, seams] = True                  # (row, column) pairs
    else:
        mask[seams, pos] = True
    return mask


def draw_seams(img, seams, color=(1.0, 0.0, 0.0), vertical=True):
    """Return an RGB copy of img with every seam painted in `color`.

    seams: (n_seams, L) positions in the original image, as returned by seam_carve.
    """
    out = _to_rgb(img)
    out[seam_mask(out.shape, seams, vertical)] = color
    return out


def draw_seam_overlap(img, seams_a, seams_b, vertical=True,
                      colors=((1.0, 0.0, 0.0), (0.0, 0.3, 1.0), (1.0, 1.0, 0.0))):
    """Seams of two methods on one image: only A, only B, or both (colors in that order)."""
    out = _to_rgb(img)
    a = seam_mask(out.shape, seams_a, vertical)
    b = seam_mask(out.shape, seams_b, vertical)
    out[a & ~b] = colors[0]
    out[b & ~a] = colors[1]
    out[a & b] = colors[2]
    return out


def show_row(images, titles, size=4, path=None):
    """Show images in one row, all at the same pixel scale (panel width follows image width)."""
    import matplotlib.pyplot as plt

    widths = [im.shape[1] for im in images]
    height = max(im.shape[0] for im in images)
    fig, axes = plt.subplots(1, len(images), gridspec_kw={"width_ratios": widths},
                             figsize=(size * sum(widths) / height, 1.25 * size))
    for ax, im, title in zip(np.atleast_1d(axes), images, titles):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def show_carving(img, energy, seams, carved, vertical=True, color=(1.0, 0.0, 0.0),
                 size=5, path=None):
    """Energy | removed seams drawn on the original | carved image."""
    n = len(seams)
    pct = 100 * n / img.shape[1 if vertical else 0]
    show_row([to_display(energy, signed=False),
              draw_seams(img, seams, color, vertical),
              np.asarray(carved)],
             ["Energy",
              f"Removed seams ({n}, {pct:.0f}% of the {'width' if vertical else 'height'})",
              f"Carved ({carved.shape[1]}x{carved.shape[0]})"],
             size, path)