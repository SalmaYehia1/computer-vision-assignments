"""Figures for the Bonus section. Put next to bonus.py and run:   python bonus_figures.py

Writes to results/bonus/:
    fig_undistort.png      one loop frame: original, undistorted, predicted distortion shift
    fig_residual_kappa.png residual against kappa for loop (minimum near -0.104)
    fig_path_homography.png loop path with the homography: no fix vs own kappa vs ground truth
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import utils, gt
from features import features
from bonus import (center, undistort_image, collect_matches, residual,
                   sample_pairs, chain, S2)

KAPPA = -0.104          # loop's own kappa from bonus.py
FRAME = 60              # frame shown in figure 1


def fig_undistort(frames, out):
    img = frames[FRAME]
    und = undistort_image(img, KAPPA)
    h, w = img.shape[:2]
    c = center(img)
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    r2 = (xs - c[0]) ** 2 + (ys - c[1]) ** 2
    shift = np.sqrt(r2) * abs(KAPPA) * r2 / S2        # |shift| in px = r * |kappa| * r^2 / 600^2
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].imshow(img, cmap='gray');  ax[0].set_title(f'original (frame {FRAME})')
    ax[1].imshow(und, cmap='gray');  ax[1].set_title(f'undistorted, kappa = {KAPPA:+.3f}')
    im = ax[2].imshow(shift, cmap='magma')
    ax[2].set_title('distortion shift (px): 0 at center, largest at corners')
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(f'{out}/fig_undistort.png', dpi=150)
    plt.close(fig)


def fig_residual(F, c, out):
    n = len(F)
    data = collect_matches(F, sample_pairs(n))
    ks = np.linspace(-0.4, 0.4, 161)
    res = np.array([residual(data, k, c) for k in ks])
    kbest = ks[int(np.argmin(res))]
    r0 = residual(data, 0.0, c)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ks, res, color='tab:blue')
    ax.axvline(kbest, color='tab:red', ls='--', label=f'minimum: kappa = {kbest:+.3f}')
    ax.scatter([0.0], [r0], color='k', zorder=3, label=f'no correction: {r0:.2f} px')
    ax.set_xlabel('kappa')
    ax.set_ylabel('mean median homography residual (px)')
    ax.set_title(f'loop: residual against kappa ({len(data)} pairs)')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{out}/fig_residual_kappa.png', dpi=150)
    plt.close(fig)


def path(folder, T, c):
    """Position of the frame center in frame-0 pixels: estimated and true."""
    ctr = np.array([c[0], c[1], 1.0])
    est, true = [], []
    for k, Tk in enumerate(T):
        e = Tk @ ctr
        g = np.linalg.inv(gt.gt_H(folder, 0, k)) @ ctr
        est.append(e[:2] / e[2])
        true.append(g[:2] / g[2])
    return np.array(est), np.array(true)


def fig_path(folder, frames, F, c, out):
    F_fix = [features(undistort_image(f, KAPPA)) for f in frames]
    est0, true = path(folder, chain(F, 'homography'), c)
    est1, _ = path(folder, chain(F_fix, 'homography'), c)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(true[:, 0], true[:, 1], 'k-', lw=2.5, label='ground truth')
    ax.plot(est0[:, 0], est0[:, 1], color='tab:red', label='homography, no fix')
    ax.plot(est1[:, 0], est1[:, 1], color='tab:green', label=f'homography, own kappa {KAPPA:+.3f}')
    ax.scatter(*true[0], color='k', zorder=3)
    ax.set_aspect('equal')
    ax.invert_yaxis()                       # image coordinates: y points down
    ax.set_xlabel('x (pixels of frame 0)')
    ax.set_ylabel('y (pixels of frame 0)')
    ax.set_title('loop: path of the frame center')
    ax.grid(alpha=.3)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(f'{out}/fig_path_homography.png', dpi=150)
    plt.close(fig)


def main():
    out = utils.results_dir('bonus')
    folder = utils.flight('loop')
    frames = utils.load_frames(folder)
    F = [features(f) for f in frames]
    c = center(frames[0])
    fig_undistort(frames, out)
    print('figure 1 done')
    fig_residual(F, c, out)
    print('figure 2 done')
    fig_path(folder, frames, F, c, out)
    print(f'figure 3 done; all in {out}')


if __name__ == '__main__':
    utils.run(main)