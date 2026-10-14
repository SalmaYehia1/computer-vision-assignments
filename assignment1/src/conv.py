import numpy as np
from conv_loop import conv2d_loop
from conv_vec import conv2d_vec
from conv_sep import conv2d_sep, separable_factors

__all__ = ["conv2d", "conv2d_loop", "conv2d_vec", "conv2d_sep",
           "separable_factors", "gaussian_kernel_1d", "gaussian_kernel_2d"]


def conv2d(img, kernel, pad_mode="zeros"):
    """Convolve a grayscale (H, W) or colour (H, W, C) image.

    Colour images are filtered channel by channel with the same kernel.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return conv2d_sep(img, kernel, pad_mode)
    return np.stack([conv2d_sep(img[..., c], kernel, pad_mode)
                     for c in range(img.shape[2])], axis=-1)


def gaussian_kernel_1d(size, sigma=None):
    """Normalised 1D Gaussian with an odd size (default sigma = size / 6)."""
    if sigma is None:
        sigma = size / 6.0
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_kernel_2d(size, sigma=None):
    """2D Gaussian as the outer product of two 1D Gaussians (rank 1)."""
    g = gaussian_kernel_1d(size, sigma).reshape(-1, 1)
    return g @ g.T