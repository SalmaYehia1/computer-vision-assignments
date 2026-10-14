from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from conv import conv2d

# ---------------------------------------------------------------- paths
SRC_DIR = Path(__file__).resolve().parent            # .../assignment1/src
ROOT = SRC_DIR.parent                                 # .../assignment1
IMG_PATH = ROOT / "starter" / "images" / "part1_filters" / "facade.png"
OUT_DIR = ROOT / "images" / "part1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_gray(path):
    """Load an image as a 2D float array with values in [0, 1]."""
    img = Image.open(path).convert("L")     # makes it grayscale           # "L" = 8-bit grayscale
    return np.asarray(img, dtype=np.float64) / 255.0  # The PNG stores integers 0–255. Dividing by 255.0 gives floats in 0–1

Dx = np.array([[1.0, 0.0, -1.0]])                     # shape (1, 3)
Dy = Dx.T                                             # shape (3, 1)


def derivatives(img):
    """Return (dI/dx, dI/dy) using the finite-difference kernels."""
    ix = conv2d(img, Dx)                              # zero padding (default)
    iy = conv2d(img, Dy)
    return ix, iy


def gradient_magnitude(ix, iy):
    return np.sqrt(ix ** 2 + iy ** 2)

def binarize(mag, thresh):
    """1.0 where the gradient magnitude is above thresh, else 0.0."""
    return (mag > thresh).astype(np.float64)


# ---------------------------------------------------------------- display
def to_display(d):
    """Signed array -> [0, 1] with zero shown as mid-gray."""
    m = np.abs(d).max()
    if m == 0:
        return np.full_like(d, 0.5)
    return 0.5 + 0.5 * d / m


def save_four_maps(ix, iy, mag, edges, path, title_suffix=""):
    maps = [to_display(ix), to_display(iy), mag / mag.max(), edges]
    titles = ["dI/dx", "dI/dy", "Gradient magnitude", "Edges"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, m, t in zip(axes, maps, titles):
        ax.imshow(m, cmap="gray", vmin=0, vmax=1)
        ax.set_title(t + title_suffix)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_sweep(mag, thresholds, path):
    """Edge images for several thresholds side by side (to pick one)."""
    fig, axes = plt.subplots(1, len(thresholds), figsize=(4 * len(thresholds), 4.5))
    for ax, t in zip(axes, thresholds):
        ax.imshow(binarize(mag, t), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"threshold = {t}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_corner(edges, path, size=60):
    """Top-left corner of the edge image, enlarged, to show the frame lines."""
    plt.imsave(path, np.kron(edges[:size, :size], np.ones((8, 8))),
               cmap="gray", vmin=0, vmax=1)



# ---------------------------------------------------------------- main
if __name__ == "__main__":
    THRESH = 0.15                                     # <- tune with the sweep

    img = load_gray(IMG_PATH)
    print("image:", img.shape, "min/max:", img.min(), img.max())

    ix, iy = derivatives(img)
    print("ix range:", ix.min(), ix.max(), "| iy range:", iy.min(), iy.max())

    mag = gradient_magnitude(ix, iy)
    print("mag max:", mag.max(), "| mean:", mag.mean(),
          "| 90th/99th percentile:", np.percentile(mag, [90, 99]))

    threshold_sweep(mag, [0.1, 0.15, 0.2, 0.25], OUT_DIR / "1_2_threshold_sweep.png")

    edges = binarize(mag, THRESH)
    save_four_maps(ix, iy, mag, edges, OUT_DIR / "1_2_four_maps.png")
    save_corner(edges, OUT_DIR / "1_2_corner.png")
    print("saved to", OUT_DIR)