import numpy as np
from conv_vec import conv2d_vec


def separable_factors(kernel, tol=1e-10):
    """Return (col, row) with kernel == col @ row, or None if rank > 1.

    SVD: kernel = sum_i s_i u_i v_i^T.  The kernel is rank 1 (separable)
    iff every singular value after the first is zero up to rounding error.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    U, s, Vt = np.linalg.svd(kernel)
    if s[0] == 0:                      # all-zero kernel: trivially separable
        return np.zeros((kernel.shape[0], 1)), np.zeros((1, kernel.shape[1]))
    if s.size > 1 and s[1] > tol * s[0]:
        return None
    root = np.sqrt(s[0])
    col = (U[:, 0] * root).reshape(-1, 1)      # kh x 1
    row = (Vt[0, :] * root).reshape(1, -1)     # 1 x kw
    return col, row


def conv2d_sep(img, kernel, pad_mode="zeros", tol=1e-10):
    """Separable convolution when possible, vectorized fallback otherwise."""
    factors = separable_factors(kernel, tol)
    if factors is None:
        return conv2d_vec(img, kernel, pad_mode)
    col, row = factors
    tmp = conv2d_vec(img, col, pad_mode)       # down the columns first
    return conv2d_vec(tmp, row, pad_mode)      # then along the rows