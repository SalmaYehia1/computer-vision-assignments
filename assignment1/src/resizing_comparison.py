from pathlib import Path
from typing import NamedTuple

import numpy as np

from display import show_row, draw_seams, draw_seam_overlap, seam_mask
from energy import energy_gradient
from seams import seam_carve, SeamResult


class Narrowed(NamedTuple):
    resized: np.ndarray    
    cropped: np.ndarray    
    carved: SeamResult     # seam carving result (image, seams, energy, vertical)
    n_seams: int           # how many columns each method removed


def resize_width(img, new_w):
    # Normal resizing: squash the image to the new width 
    import cv2
    return cv2.resize(img, (new_w, img.shape[0]), interpolation=cv2.INTER_AREA)


def center_crop(img, new_w):
    # Keep the middle new_w columns
    left = (img.shape[1] - new_w) // 2
    return img[:, left:left + new_w].copy()


def narrow_versions(img, fraction=0.30, energy_fn=energy_gradient):
    """The three narrower versions at the same width: resized, cropped, seam carved."""
    img = np.asarray(img)
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    n = int(round(fraction * img.shape[1]))
    new_w = img.shape[1] - n
    return Narrowed(resize_width(img, new_w), center_crop(img, new_w),
                    seam_carve(img, n, energy_fn), n)


def compare_image(img, fraction=0.30, energy_fn=energy_gradient, size=4, path=None):
    """Original | resized | cropped | seam carved, at one pixel scale."""
    out = narrow_versions(img, fraction, energy_fn)
    panels = [img, out.resized, out.cropped, out.carved.image]
    names = ["Original", "Resized", "Cropped", "Seam carved"]
    titles = [f"{name} ({p.shape[1]}x{p.shape[0]})" for name, p in zip(names, panels)]
    show_row(panels, titles, size, path)
    return out


def compare_energies(img, energy_fns, fraction=0.30, size=4, path=None):
    """Seams picked by each energy function, drawn on the original.

    energy_fns: {"name": energy_function}. With exactly two, an overlap panel is added.
    """
    img = np.asarray(img)
    n = int(round(fraction * img.shape[1]))
    results = {name: seam_carve(img, n, fn) for name, fn in energy_fns.items()}

    panels = [draw_seams(img, r.seams) for r in results.values()]
    titles = [f"{name}: seams" for name in results]
    if len(results) == 2:
        (name_a, a), (name_b, b) = results.items()
        both = seam_mask(img.shape, a.seams) & seam_mask(img.shape, b.seams)
        shared = 100 * both.sum() / seam_mask(img.shape, a.seams).sum()
        panels.append(draw_seam_overlap(img, a.seams, b.seams))
        titles.append(f"red: {name_a} only, blue: {name_b} only\nyellow: both ({shared:.0f}% shared)")
    show_row(panels, titles, size, path)
    return results


def compare_all(images, fraction=0.30, energy_fn=energy_gradient, out_dir="outputs/part3_2", size=4):
    """images: {name: array}. Saves one comparison figure per image, returns {name: Narrowed}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, img in images.items():
        print(f"{name}: {img.shape[1]}x{img.shape[0]} ...", flush=True)
        results[name] = compare_image(img, fraction, energy_fn, size, out_dir / f"{name}_comparison.png")
    print(f"saved figures to {out_dir.resolve()}")
    return results