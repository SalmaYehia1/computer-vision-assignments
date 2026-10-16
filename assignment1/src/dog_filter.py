import matplotlib.pyplot as plt   
import numpy as np
from conv import conv2d
from edges import gradient_magnitude, binarize, derivatives

def gaussian_kernel(sigma):
    # Truncate the Gaussian at 3 standard deviations
    radius = int(np.ceil(3 * sigma))
    size = 2 * radius + 1

    # Center the 1D Gaussian at 0
    ax = np.arange(size) - radius
    g1d = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g1d /= g1d.sum()  # weights must sum to 1 to keeps brightness unchanged

    # 2D Gaussian = column * row (separable)
    return np.outer(g1d, g1d)


def dog_filters(sigma):
    gauss = gaussian_kernel(sigma)
    # derivative of the Gaussian kernel 
    return derivatives(gauss) 


def dog_gradient(image, sigma, pad_mode="zeros"):
    """Smoothed derivatives (dx, dy) of the image: blur and derivative in one kernel."""
    # blur and derivative in one kernel
    dog_x, dog_y = dog_filters(sigma)

    dx = conv2d(image, dog_x, pad_mode=pad_mode) # Vertical edges
    dy = conv2d(image, dog_y, pad_mode=pad_mode) # Horizontal edges
    return dx, dy


def dog_edges(image, sigma, thresh, pad_mode="zeros"):
    dog_x, dog_y = dog_filters(sigma)
    dx, dy = dog_gradient(image, sigma, pad_mode)

    magnitude = gradient_magnitude(dx, dy)
    edges = binarize(magnitude, thresh)

    return dog_x, dog_y, dx, dy, magnitude, edges


def dog_sweep(image, sigmas, thresholds, path=None, pad_mode="zeros"):
    """Grid of DoG edge maps: one row per sigma, one column per threshold."""
    fig, axes = plt.subplots(len(sigmas), len(thresholds), squeeze=False,
                             figsize=(3.5 * len(thresholds), 3.5 * len(sigmas)))
    for i, s in enumerate(sigmas):
        # the magnitude does not depend on the threshold: compute it once per sigma
        magnitude = dog_edges(image, s, 0.0, pad_mode)[4]
        for j, t in enumerate(thresholds):
            ax = axes[i, j]
            ax.imshow(binarize(magnitude, t), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"sigma={s}, thresh={t}")
            ax.axis("off")
    fig.tight_layout()
    if path is not None:      
        fig.savefig(path, dpi=120)
        plt.close(fig)
    else:                     
        plt.show()



