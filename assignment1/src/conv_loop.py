import numpy as np
from padding import pad_image


def conv2d_loop(img, kernel, pad_mode="zeros"):
  
    img = np.asarray(img, dtype=np.float64)
    
    kernel = np.asarray(kernel, dtype=np.float64)
    H, W = img.shape
    kh, kw = kernel.shape

    padded = pad_image(img, kh, kw, pad_mode)
    flipped = kernel[::-1, ::-1]

    out = np.zeros((H, W), dtype=np.float64)
    for i in range(H):
        for j in range(W):
            acc = 0.0
            for u in range(kh):
                for v in range(kw):
                    acc += padded[i + u, j + v] * flipped[u, v]
            out[i, j] = acc
    return out