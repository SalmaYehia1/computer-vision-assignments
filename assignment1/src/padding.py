import numpy as np


def same_pads(k):
    """Return (before, after) padding for a kernel side k so that the
    output of a 'same' convolution has the input's size.

    scipy's mode="same" keeps the centred part of the full convolution,
    which starts at index (k-1)//2.  For odd k this gives (k//2, k//2).
    For even k the extra pixel goes on the 'before' side.
    """
    after = (k - 1) // 2
    before = (k - 1) - after
    return before, after


def pad_image(img, kh, kw, mode="zeros"):

    top, bottom = same_pads(kh)
    left, right = same_pads(kw)
    widths = ((top, bottom), (left, right))
    if mode == "zeros":
        return np.pad(img, widths, mode="constant", constant_values=0)
    if mode == "reflect":
        return np.pad(img, widths, mode="reflect")
    raise ValueError(f"unknown padding mode: {mode}")