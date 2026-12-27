# Assignment 1 — Image Filtering, Frequencies and Seam Carving

Notebooks: [Part 1](part1.ipynb) · [Part 2](part2.ipynb) · [Part 3](part3.ipynb) · [Report (PDF)](report/Assignment1_Report.pdf) · Code in [`src/`](src)

## Part 1: Convolution and edges
- 2D convolution written three ways (`conv_loop.py`, `conv_vec.py`, `conv_sep.py`) with several padding modes, and
  timed against each other.
- Image gradients and edge / corner response maps with threshold sweeps on the *cameraman* and *facade* images.
- **Difference of Gaussians (DoG)** filters compared with finite differences.

## Part 2: Frequencies, pyramids and blending
- **Hybrid images**: the low frequencies of one image plus the high frequencies of another (man/cat,
  motorbike/bicycle, rocket/tower), with cut-off sweeps.
- **Aliasing**: downsampling with and without a Gaussian blur at different σ.
- **Gaussian and Laplacian pyramids**, with exact reconstruction from the Laplacian pyramid.
- **Multiresolution blending** (the classic "oraple" apple/orange) and custom pairs, with band-by-band views.

## Part 3: Seam carving
- Energy maps from gradients and **dynamic-programming seams** to shrink images without squashing their content.
- Comparison of seam carving with plain scaling and cropping on six images.
- **Bonus**: object removal by forcing seams through a masked region (removing a person from a photo).
