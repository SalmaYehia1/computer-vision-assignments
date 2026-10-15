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


def dog_edges(image, sigma, thresh, pad_mode="zeros"):
    # blur and derivative in one kernel
    dog_x, dog_y = dog_filters(sigma)

    dx = conv2d(image, dog_x, pad_mode=pad_mode) # Vertical edges
    dy = conv2d(image, dog_y, pad_mode=pad_mode) # Horizontal edges

    magnitude = gradient_magnitude(dx, dy)
    edges = binarize(magnitude, thresh)

    return dog_x, dog_y, dx, dy, magnitude, edges



if __name__ == "__main__":
    from starter.code.utils import *
    from edges import to_display

    img = r"asgmts\assignment1\starter\images\part1_filters\cameraman.png"
    gray = load_image(img, gray=True)
    dog_x, dog_y, dx, dy, magnitude, edges = dog_edges(gray, sigma=1.0, thresh=0.10)

    titles = ["DoG filter (x)", "DoG filter (y)","dI/dx", "dI/dy", "Gradient magnitude", "Edges"]
    show(to_display(dog_x), to_display(dog_y), to_display(dx), to_display(dy), magnitude / magnitude.max(), edges,
         titles=titles, size=4)



