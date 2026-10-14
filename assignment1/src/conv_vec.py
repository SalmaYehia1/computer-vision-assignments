import numpy as np
from padding import pad_image


def conv2d_vec(img, kernel, pad_mode="zeros"):
    """2D convolution, 'same' output size, no loop over the pixels.

    The only loop is over the kh*kw kernel entries.  Each iteration adds
    one weighted, shifted copy of the whole image, using whole-array NumPy
    operations:

        out += flipped[u, v] * padded[u:u+H, v:v+W]
    """
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    H, W = img.shape
    kh, kw = kernel.shape

    padded = pad_image(img, kh, kw, pad_mode)
    flipped = kernel[::-1, ::-1]

    out = np.zeros((H, W), dtype=np.float64)
    for u in range(kh):
        for v in range(kw):
            out += flipped[u, v] * padded[u:u + H, v:v + W]
    return out