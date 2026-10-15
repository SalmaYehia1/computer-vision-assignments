import numpy as np
import matplotlib.pyplot as plt   
from pathlib import Path

from conv import conv2d
from dog_filter import gaussian_kernel


def shrink(img, factor=4, sigma=None, pad_mode="reflect"):
    img = np.asarray(img, dtype=np.float64)

    # blur with a Gaussian before dropping pixels
    if sigma is not None and sigma > 0:
        kernel = gaussian_kernel(sigma)
        img = conv2d(img, kernel, pad_mode=pad_mode)

    # Keep every factor-th pixel in both directions
    return img[::factor, ::factor]


def shrink_sweep(img, sigmas, factor=4, ncols=3, path=None, out_dir=None,
                 pad_mode="reflect", dpi=100):
    """Shrink with several sigmas and lay the results out pixel for pixel.

    The first panel is the plain subsample (no blur). Every panel is drawn at its
    true size, so the figure itself never resamples (or aliases) the images.
    """
    # Shrink once per sigma
    panels = [("no blur", shrink(img, factor))]
    for s in sigmas:
        panels.append((f"sigma={s}", shrink(img, factor, sigma=s, pad_mode=pad_mode)))

    # Optionally save each panel as its own PNG at native size (view at 100% zoom)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for title, im in panels:
            name = title.replace("=", "_").replace(" ", "_")
            if im.ndim == 2:
                plt.imsave(out_dir / f"{name}.png", im, cmap="gray", vmin=0, vmax=1)
            else:
                plt.imsave(out_dir / f"{name}.png", np.clip(im, 0, 1))

    # Figure size in pixels: one cell per panel, plus a strip above it for the title
    h, w = panels[0][1].shape[:2]
    ncols = min(ncols, len(panels))
    nrows = -(-len(panels) // ncols)          # ceil
    title_px = 30
    W, H = ncols * w, nrows * (h + title_px)
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)

    for k, (title, im) in enumerate(panels):
        r, c = divmod(k, ncols)
        # axes of exactly w x h pixels, just below its title strip
        ax = fig.add_axes([c * w / W, (H - (r + 1) * (h + title_px)) / H, w / W, h / H])
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    if path is not None:      # script use: save to file
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
    else:                     # notebook use: show inline
        plt.show()