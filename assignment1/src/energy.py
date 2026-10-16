import numpy as np

from edges import derivatives, gradient_magnitude
from dog_filter import dog_gradient


def to_gray(img):
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img
    return img[..., :3] @ np.array([0.299, 0.587, 0.114])


def energy_gradient(img, pad_mode="reflect"):
    # gradient magnitude of the finite differences
    ix, iy = derivatives(to_gray(img), pad_mode=pad_mode)
    return gradient_magnitude(ix, iy)


def energy_dog(img, sigma=1.0, pad_mode="reflect"):
    # gradient magnitude of the derivative-of-Gaussian responses
    dx, dy = dog_gradient(to_gray(img), sigma, pad_mode)
    return gradient_magnitude(dx, dy)