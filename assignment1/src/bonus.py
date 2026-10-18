from typing import NamedTuple

import numpy as np

from display import seam_mask, show_row
from energy import energy_gradient
from seams import cumulative_energy, find_seam, remove_seam, seam_carve


# we want the seam to go through the object, not around it. So we trick the algorithm:
# give the masked pixels an energy so low that the cheapest
# seam is always the one that passes through them.
BIG_NEGATIVE = -1e6

class Removal(NamedTuple):
    image: np.ndarray        # the photo without the object, k pixels narrower
    k: int                   # number of seams removed
    seams: np.ndarray        # (k, H): column of each removed seam in the ORIGINAL photo


class Widened(NamedTuple):
    image: np.ndarray        # the reduced photo widened by k pixels
    inserted: np.ndarray     # (H, W + k) bool: True on the inserted pixels (both copies)
    seams: np.ndarray        # (k, H): the seams found on the copy, in the REDUCED photo


class BonusResult(NamedTuple):
    original: np.ndarray
    mask: np.ndarray
    reduced: np.ndarray
    k: int
    restored: np.ndarray
    inserted: np.ndarray
    removed_seams: np.ndarray
    new_seams: np.ndarray


# ---------------------------------------------------------------- helpers
def to_float01(img):
    """Float64 image in [0, 1] (8-bit images are divided by 255)."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0
    return arr.astype(np.float64)


def ellipse_mask(shape, center, axes, angle=0.0):
    """Boolean (H, W) mask: a filled ellipse. center = (x, y), axes = (half-width, half-height)."""
    import cv2
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.ellipse(m, (int(round(center[0])), int(round(center[1]))),
                (int(round(axes[0])), int(round(axes[1]))), angle, 0, 360, 1, -1)
    return m.astype(bool)

# A mask is a grid of True/False, the same size as the photo
# True means “this pixel belongs to the object”, False means “this pixel doesn’t”
# def polygon_mask(shape, points):
#     """Boolean (H, W) mask: a filled polygon. points = [(x, y), ...]."""
#     import cv2
#     m = np.zeros(shape[:2], dtype=np.uint8)
#     ## Draw the filled polygon into m using the value 1
#     cv2.fillPoly(m, [np.asarray(points, dtype=np.int32)], 1)
#     return m.astype(bool)


def paint(img, mask, color=(1.0, 0.0, 0.0)):
    """RGB copy of img with the masked pixels painted in `color`."""
    img = np.asarray(img, dtype=np.float64)
    out = np.dstack([img] * 3) if img.ndim == 2 else img[..., :3].copy()
    out[mask] = color
    return out


# ---------------------------------------------------------------- part 1: remove the object
def remove_object(img, mask, energy_fn=energy_gradient):
    """Remove vertical seams through the masked pixels until none is left.

    Each round: energy in float64, masked pixels set to a large negative value,
    cheapest seam, remove it from the photo, the mask and the column map.
    """
    img = to_float01(img)
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.shape != img.shape[:2]:
        raise ValueError(f"mask {mask.shape} must have the photo's size {img.shape[:2]}")

    H, W = img.shape[:2]
    # cols is a grid the same size as the photo where
    # each pixel stores its own original column.
    cols = np.tile(np.arange(W), (H, 1))
    rows = np.arange(H)
    seams = []

    while mask.any():
        if img.shape[1] <= 1:
            raise ValueError("the mask covers too much of the photo")
        energy = np.array(energy_fn(img), dtype=np.float64)   # float64 copy
        energy[mask] = BIG_NEGATIVE

        # build the cumulative table and trace the cheapest seam. seam is a list of one column per row.
        seam = find_seam(cumulative_energy(energy))
        seams.append(cols[rows, seam]) # the original column of that seam pixel. We save it.
        img = remove_seam(img, seam)
        mask = remove_seam(mask, seam)
        cols = remove_seam(cols, seam)

    return Removal(img, len(seams), np.array(seams, dtype=int).reshape(len(seams), H))


# ---------------------------------------------------------------- part 2: grow back
def insert_seams(img, seams):
    """Widen img by len(seams) pixels, row by row.

    Every pixel is written once, but each pixel of a seam twice: the first copy
    averaged with its left neighbour, the second with its right neighbour
    (at the border the pixel itself stands in for the missing neighbour).
    """
    img = np.asarray(img, dtype=np.float64)
    seams = np.asarray(seams)
    k = seams.shape[0]
    H, W = img.shape[:2]

    is_seam = seam_mask(img.shape, seams)                       # (H, W) True on seam pixels
    if not np.all(is_seam.sum(axis=1) == k):
        raise ValueError("every row must contain exactly one pixel of each seam")
    flag = is_seam.reshape(is_seam.shape + (1,) * (img.ndim - 2))

    left = np.concatenate([img[:, :1], img[:, :-1]], axis=1)    # left neighbour (border: itself)
    right = np.concatenate([img[:, 1:], img[:, -1:]], axis=1)   # right neighbour (border: itself)

    first = np.where(flag, (img + left) / 2.0, img)             # seam pixel: left-averaged copy
    second = (img + right) / 2.0                                # only used on seam pixels

    items = np.stack([first, second], axis=2)                   # (H, W, 2, ...): two slots per pixel
    keep = np.stack([np.ones_like(is_seam), is_seam], axis=2)   # slot 2 only on seam pixels
    new = items[keep].reshape((H, W + k) + img.shape[2:])       # row-major: row by row, left to right

    tagged = np.stack([is_seam, is_seam], axis=2)
    inserted = tagged[keep].reshape(H, W + k)
    return Widened(new, inserted, seams)


def grow_back(reduced, k, energy_fn=energy_gradient):
    """Find k seams on a COPY of the reduced photo, then insert them into the photo itself."""
    found = seam_carve(reduced.copy(), k, energy_fn)            # copy is only used to find the seams
    return insert_seams(reduced, found.seams) # found.seams -> Where each of the k seams sits in reduce


# ---------------------------------------------------------------- whole bonus
def run_bonus(img, mask, energy_fn=energy_gradient):
    img = to_float01(img)
    removal = remove_object(img, mask, energy_fn)
    widened = grow_back(removal.image, removal.k, energy_fn)
    return BonusResult(img, np.asarray(mask, dtype=bool), removal.image, removal.k,
                       widened.image, widened.inserted, removal.seams, widened.seams)


def show_bonus(res, mask_color=(1.0, 0.0, 0.0), seam_color=(0.0, 1.0, 0.0), size=5, path=None):
    """Photo with its mask | photo without the object | original width, inserted seams drawn."""
    H, W = res.original.shape[:2]
    show_row([paint(res.original, res.mask, mask_color),
              res.reduced,
              paint(res.restored, res.inserted, seam_color)],
             ["Photo with its mask",
              f"Object removed ({res.k} seams, {res.reduced.shape[1]}x{H})",
              f"Width restored ({res.restored.shape[1]}x{H}), inserted seams in green"],
             size, path)


# ---------------------------------------------------------------- checks
def sanity_checks():
    # 1. insertion rule on a tiny row: [0 10 20 30], seam at column 1
    row = np.array([[0.0, 10.0, 20.0, 30.0]])
    out = insert_seams(row, np.array([[1]])).image
    assert np.allclose(out, [[0, 5, 15, 20, 30]]), out
    # border: seam at column 0 uses the pixel itself as the missing left neighbour
    out = insert_seams(row, np.array([[0]])).image
    assert np.allclose(out, [[0, 5, 10, 20, 30]]), out

    # 2. remove an object from a synthetic photo, then restore the width
    rng = np.random.default_rng(0)
    img = np.clip(0.4 + 0.05 * rng.standard_normal((60, 80, 3)), 0, 1)
    img[20:40, 30:42] = [0.9, 0.1, 0.1]                         # the "object"
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[18:42, 28:44] = True
    res = run_bonus(img, mask)
    assert res.restored.shape == img.shape
    assert res.reduced.shape[1] == img.shape[1] - res.k
    assert seam_mask(img.shape, res.removed_seams)[mask].all(), "a masked pixel was not removed"
    assert np.all(res.inserted.sum(axis=1) == 2 * res.k)
    print("sanity checks passed, k =", res.k)