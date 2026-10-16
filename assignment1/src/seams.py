from typing import NamedTuple
import numpy as np

from energy import energy_gradient


class SeamResult(NamedTuple):
    image: np.ndarray     # the narrower image
    seams: np.ndarray     # (n_seams, L): position of every seam in the ORIGINAL image,
                          # in removal order (one column per row, or one row per column)
    energy: np.ndarray    # energy of the original image, before any seam was removed
    vertical: bool        # True: seams run top to bottom, False: left to right


def cumulative_energy(energy):
    # M[i, j] = lowest total energy of a seam running from the top row to pixel (i, j)
    M = energy.astype(np.float64)                      # astype makes a copy
    inf = np.array([np.inf])
    for i in range(1, M.shape[0]):
        prev = M[i - 1]
        up_left = np.concatenate((inf, prev[:-1]))
        up_right = np.concatenate((prev[1:], inf))
        M[i] += np.minimum(np.minimum(up_left, prev), up_right)
    return M


def find_seam(M):
    # Trace back from the cheapest pixel of the bottom row up to the top row
    H, W = M.shape
    seam = np.empty(H, dtype=int)
    seam[-1] = np.argmin(M[-1])
    for i in range(H - 2, -1, -1):
        j = seam[i + 1]
        lo, hi = max(j - 1, 0), min(j + 2, W)          # the three pixels above, clipped
        seam[i] = lo + np.argmin(M[i, lo:hi])
    return seam


def remove_seam(arr, seam):
    # Drop one pixel per row; works for (H, W) and (H, W, C) arrays
    H, W = arr.shape[:2]
    keep = np.ones((H, W), dtype=bool)
    keep[np.arange(H), seam] = False
    return arr[keep].reshape((H, W - 1) + arr.shape[2:])


def seam_carve(img, n_seams, energy_fn=energy_gradient, vertical=True):
    """Narrow an image by n_seams pixels, removing the lowest-energy seam each time.

    energy_fn(img) -> 2D energy array (see energy.py).
    vertical=False removes horizontal seams (the image gets shorter instead).
    """
    img = np.asarray(img)
    if not vertical:
        img = np.swapaxes(img, 0, 1)         # a horizontal seam becomes a vertical one

    H, W = img.shape[:2]
    if not 0 <= n_seams < W:
        raise ValueError(f"n_seams must be in [0, {W - 1}], got {n_seams}")

    cols = np.tile(np.arange(W), (H, 1))     # original column of every remaining pixel
    rows = np.arange(H)
    seams = np.empty((n_seams, H), dtype=int)
    first_energy = None

    for k in range(n_seams):
        energy = energy_fn(img)                           # recomputed after every removal
        if first_energy is None:
            first_energy = energy
        seam = find_seam(cumulative_energy(energy))
        seams[k] = cols[rows, seam]                       # where the seam sat originally
        img = remove_seam(img, seam)
        cols = remove_seam(cols, seam)

    if first_energy is None:                              # n_seams == 0
        first_energy = energy_fn(img)

    if not vertical:                                      # back to the original orientation
        img = np.ascontiguousarray(np.swapaxes(img, 0, 1))
        first_energy = first_energy.T
    return SeamResult(img, seams, first_energy, vertical)