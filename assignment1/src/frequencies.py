"""Part 2.1: hybrid images.

All filtering goes through our own convolution (conv.py), which runs the
separable version, and pads by reflection as required from Part 2 on.
Images are float arrays in [0, 1]: (H, W) grayscale or (H, W, 3) colour.
"""
import numpy as np
import matplotlib.pyplot as plt

from conv import conv2d, gaussian_kernel_2d
from starter.code.align_images import align_images


# ----------------------------------------------------------------- basics
def to_gray(im):
    """Luminance of an RGB image (BT.601 weights). Grayscale passes through."""
    im = np.asarray(im, dtype=np.float64)
    if im.ndim == 2:
        return im
    return im @ np.array([0.299, 0.587, 0.114])


def kernel_size_for(sigma):
    """Odd kernel size that keeps +-3 sigma of the Gaussian."""
    return 2 * int(np.ceil(3.0 * sigma)) + 1


def gaussian_blur(im, sigma):
    """Gaussian blur with our own separable convolution and reflect padding."""
    kernel = gaussian_kernel_2d(kernel_size_for(sigma), sigma)
    return conv2d(im, kernel, pad_mode="reflect")


def low_pass(im, sigma):
    """Keep the low frequencies: the Gaussian blur."""
    return gaussian_blur(im, sigma)


def high_pass(im, sigma):
    """Keep the high frequencies: the image minus its blur (has negative values)."""
    im = np.asarray(im, dtype=np.float64)
    return im - gaussian_blur(im, sigma)


def hybrid_image(im_low, im_high, sigma_low, sigma_high):
    """Low frequencies of im_low plus high frequencies of im_high.

    Returns (hybrid, low, high). The hybrid is NOT clipped; clip to [0, 1]
    only for display or saving.
    """
    low = low_pass(im_low, sigma_low)
    high = high_pass(im_high, sigma_high)
    return low + high, low, high


def align_pair(im1, im2, pts1, pts2):
    """Wrap align_images.py: warp im2 so its points land on im1's points."""
    return align_images(im1, im2, pts1, pts2)


# ----------------------------------------------------------- spectra / plots
def log_fourier(im, eps=1e-12):
    """log |FFT| of the grayscale image, zero frequency centred (as in the brief).

    eps only avoids log(0) on a perfectly empty frequency.
    """
    g = to_gray(im)
    return np.log(np.abs(np.fft.fftshift(np.fft.fft2(g))) + eps)


def far_view(im, factor=4, sigma=None):
    """Simulate viewing from far away: blur first, then keep every factor-th pixel."""
    sigma = factor / 2.0 if sigma is None else sigma
    return gaussian_blur(im, sigma)[::factor, ::factor]


def _show(ax, im, title):
    ax.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_process(im1, im2_aligned, low, high, hybrid, titles=None, size=3.2):
    """Row 1: the five images. Row 2: their log-magnitude spectra.

    The high-pass image is shown with 0 as mid-gray (+0.5). All five spectra
    share one gray range so they can be compared.
    """
    titles = titles or ["Image 1", "Image 2, aligned", "Image 1, low-pass",
                        "Image 2, high-pass", "Hybrid"]
    shown = [im1, im2_aligned, low, high + 0.5, hybrid]
    specs = [log_fourier(x) for x in (im1, im2_aligned, low, high, hybrid)]
    lo, hi = min(s.min() for s in specs), max(s.max() for s in specs)
    fig, axes = plt.subplots(2, 5, figsize=(size * 5, size * 2))
    for k in range(5):
        _show(axes[0, k], shown[k], titles[k])
        axes[1, k].imshow(specs[k], cmap="gray", vmin=lo, vmax=hi)
        axes[1, k].axis("off")
    axes[1, 2].set_title("log |FFT| of each image above", fontsize=9)
    plt.tight_layout()
    return fig


def build_hybrid(im1, im2, pts1, pts2, sigma_low, sigma_high, gray=True):
    """Whole 2.1 pipeline for one pair.

    im1 is low-passed, im2 is aligned to im1 (two matching points each) and
    high-passed. gray=True works on luminance, which is the safest choice;
    gray=False filters each colour channel.
    Returns a dict with every image the report needs.
    """
    im2_aligned = align_pair(im1, im2, pts1, pts2)
    a, b = (to_gray(im1), to_gray(im2_aligned)) if gray else (im1, im2_aligned)
    hybrid, low, high = hybrid_image(a, b, sigma_low, sigma_high)
    return dict(im1=a, im2=b, low=low, high=high, hybrid=hybrid,
                sigma_low=sigma_low, sigma_high=sigma_high)