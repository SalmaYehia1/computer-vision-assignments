from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from conv import conv2d


SRC_DIR = Path(__file__).resolve().parent             # .../assignment1/src
ROOT = SRC_DIR.parent                                  # .../assignment1
IMG_PATH = ROOT / "starter" / "images" / "part1_filters" / "facade.png"
OUT_DIR = ROOT / "images" / "part2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- kernel
# 1/16 * [1 4 6 4 1]
K1D = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
ROW = K1D.reshape(1, -1)                               # shape (1, 5): blurs along x
COL = K1D.reshape(-1, 1)                               # shape (5, 1): blurs along y


def load_image(path):
    """Load an image as float64 in [0, 1] (grayscale, shape (H, W))."""
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float64) / 255.0


# ---------------------------------------------------------------- step 1
def blur(img):
    """Blur along x, then along y, padding by reflection"""
    return conv2d(conv2d(img, ROW, pad_mode="reflect"), COL, pad_mode="reflect")


def reduce(img):
    """Blur, then keep every other row and column (rows/cols 0, 2, 4, ...).
    every second item starting from 0, so rows 0, 2, 4, … and columns 0, 2, 4
    """
    return blur(img)[::2, ::2]


# ---------------------------------------------------------------- step 2
def expand(img, shape):
    """Double the size of img, then crop to `shape` (the target level's size).

    1. put each pixel at the top-left of a 2x2 block of zeros
    2. blur (this fills the zeros by interpolation)
    3. multiply by 4 (three pixels in four were zeros)
    4. drop the extra last row / column when the target size is odd
    """
    H, W = img.shape

    # the target must be either double the size or one less
    assert 2 * H - 1 <= shape[0] <= 2 * H, f"cannot expand {img.shape} to {shape}"
    assert 2 * W - 1 <= shape[1] <= 2 * W, f"cannot expand {img.shape} to {shape}"
    up = np.zeros((2 * H, 2 * W), dtype=np.float64)
    # Puts each small pixel at the top-left of its 2×2 block, leaving the other three at zero.
    up[::2, ::2] = img
    out = 4.0 * blur(up) # ×4 restores the brightness the zeros took away.
    return out[:shape[0], :shape[1]] # keep only the first rows/columns that fit the target.


# ---------------------------------------------------------------- step 3
def gaussian_pyramid(img, levels):
    """List [G0, G1, ...]: G0 is the image, each next level = reduce(previous)."""
    pyr = [np.asarray(img, dtype=np.float64)]
    # G0 already exists in the array
    for _ in range(levels - 1):
        pyr.append(reduce(pyr[-1]))
    return pyr


# ---------------------------------------------------------------- step 4
def laplacian_pyramid(gauss):
    """L_k = G_k - expand(G_{k+1}) for every level but the last; last = G_last."""
    # The detail lost between level k and k+1
    lap = [gauss[k] - expand(gauss[k + 1], gauss[k].shape) for k in range(len(gauss) - 1)]
    lap.append(gauss[-1]) # The last Laplacian level is the smallest Gaussian image itself
    return lap


# ---------------------------------------------------------------- step 5
def reconstruct(lap):
    """ rebuild from small to bi
        For lap = [L0, L1, L2, L3]:
        lap[-1]           →  L3
        lap[:-1]          →  [L0, L1, L2]
        reversed(lap[:-1])→  L2, L1, L0

    """
    out = lap[-1] # starting point
    for level in reversed(lap[:-1]): # everything except the last element (stop before the last) (it is already the starting point)
        out = expand(out, level.shape) + level
    return out


def total_size_ratio(pyr):
    """Total number of pixels in the pyramid / pixels in the image."""
    return sum(level.size for level in pyr) / pyr[0].size


# ---------------------------------------------------------------- display
def pyramid_canvas(levels, bg=1.0):
    """Level 0 on the left, all other levels stacked on its right."""
    H0, W0 = levels[0].shape
    W1 = levels[1].shape[1]
    stack_h = sum(level.shape[0] for level in levels[1:])
    canvas = np.full((max(H0, stack_h), W0 + W1), bg, dtype=np.float64)
    canvas[:H0, :W0] = levels[0]
    y = 0
    for level in levels[1:]:
        h, w = level.shape
        canvas[y:y + h, W0:W0 + w] = level
        y += h
    return canvas


def laplacian_for_display(lap, gain=4.0):
    """ 0.5 +: puts zero in the middle of the gray scale , gain *: makes small values visible
    Zero detail becomes mid-gray, negative detail becomes darker,
    positive detail lighter. This is the same trick as before.Detail levels: zero -> mid-gray, contrast boosted by `gain`.
    The last level is a normal (small) image and is shown as it is."""
    shown = [np.clip(0.5 + gain * level, 0.0, 1.0) for level in lap[:-1]]
    shown.append(np.clip(lap[-1], 0.0, 1.0))
    return shown


def save_rebuild_figure(original, rebuilt, path):
    error = np.abs(original - rebuilt)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, im, title in zip(
            axes, [original, rebuilt, error],
            ["Original", "Rebuilt from the Laplacian pyramid",
             f"|Original - Rebuilt|   (max = {error.max():.2e})"]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)    # error shown on the SAME 0..1 scale
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- checks
def sanity_checks():
    rng = np.random.default_rng(0)

    # reduce follows the "round up" size rule
    for h, w, eh, ew in [(8, 8, 4, 4), (7, 9, 4, 5), (5, 6, 3, 3)]:
        assert reduce(rng.random((h, w))).shape == (eh, ew)

    # expand: right size, and a flat image stays flat (tests the x4)
    flat = np.full((21, 23), 0.7)
    big = expand(flat, (41, 45))
    # odd target -> last row/col dropped
    # The target can only be double the size (even case) or double minus one (odd case).
    assert big.shape == (41, 45)
    assert np.allclose(big, 0.7), "expand of a flat image must stay flat"

    # build + rebuild is exact, for sides that are NOT powers of two
    img = rng.random((301, 403))
    lap = laplacian_pyramid(gaussian_pyramid(img, 5))
    assert np.abs(reconstruct(lap) - img).max() < 1e-12
    print("sanity checks passed")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    LEVELS = 6                                         # <- number of pyramid levels
    GAIN = 4.0                                         # <- contrast boost for Laplacian display

    sanity_checks()

    img = load_image(IMG_PATH)
    print("image:", img.shape)

    gauss = gaussian_pyramid(img, LEVELS)
    lap = laplacian_pyramid(gauss)
    rebuilt = reconstruct(lap)

    print("level | Gaussian size | Laplacian size")
    for k, (g, l) in enumerate(zip(gauss, lap)):
        print(f"  {k}   | {g.shape}   | {l.shape}")

    print("max |original - rebuilt| =", np.abs(img - rebuilt).max())
    print("Gaussian pyramid total size / image size =", total_size_ratio(gauss))

    plt.imsave(OUT_DIR / "2_3_gaussian_pyramid.png",
               pyramid_canvas(gauss), cmap="gray", vmin=0, vmax=1)
    plt.imsave(OUT_DIR / "2_3_laplacian_pyramid.png",
               pyramid_canvas(laplacian_for_display(lap, GAIN)),
               cmap="gray", vmin=0, vmax=1)
    save_rebuild_figure(img, rebuilt, OUT_DIR / "2_3_rebuild.png")
    print("saved to", OUT_DIR)