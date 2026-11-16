"""Bonus: fix the camera (radial lens distortion) and repeat Q3.2.

Put this file in code/ next to part3.py and run:   python bonus.py

Model:  p_d = c + (p - c) * (1 + kappa * |p - c|^2 / 600^2)
        p   = where an IDEAL camera would put a point
        p_d = where it appears in the real frame, c = image center

What the script does:
  1. Estimates kappa from our own matches (no ground truth) for loop and lost_at_sea.
  2. Checks that loop's kappa is stable (first half of the flight vs second half).
  3. Estimates one kappa from the matches of BOTH flights together (same camera).
  4. Undistorts the frames with cv2.remap.
  5. Repeats Q3.2 (similarity vs homography) with: no fix, own kappa, and shared kappa.

Ground truth (gt.py) is used ONLY to score the paths at the end, never to find kappa.
"""
import numpy as np, cv2
import utils, gt
from features import features, match
from fitting import estimate, ransac, fit_homography, fit_similarity

S2 = 600.0 ** 2


# ------------------------------------------------------------------ the distortion model
def center(img):
    h, w = img.shape[:2]
    return np.array([w / 2.0, h / 2.0])


def undistort_points(pd, kappa, c):
    """Distorted points -> ideal points, by fixed-point iteration:
    p = c + (pd - c) / (1 + kappa |p - c|^2 / 600^2)."""
    pd = np.asarray(pd, float)
    p = pd.copy()
    for _ in range(30):
        r2 = ((p - c) ** 2).sum(axis=1, keepdims=True)
        p = c + (pd - c) / (1 + kappa * r2 / S2)
    return p


def undistort_image(img, kappa):
    """For every pixel p of the OUTPUT (ideal) image, the model says where it appears in the real frame:
    p_d = c + (p - c)(1 + kappa r^2 / 600^2). cv2.remap reads the colors from those places."""
    h, w = img.shape[:2]
    c = center(img)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p = np.stack([xs, ys], axis=-1) - c
    r2 = (p ** 2).sum(axis=-1, keepdims=True)
    pd = c + p * (1 + kappa * r2 / S2)
    return cv2.remap(img, pd[..., 0].astype(np.float32), pd[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ finding kappa
def collect_matches(F, pairs, min_inliers=40):
    """Matches of the given frame pairs, wrong ones removed by a loose RANSAC (kappa = 0).
    Pairs with too few inliers (open sea) are skipped: they say nothing about kappa."""
    data = []
    for i, j in pairs:
        (k1, d1), (k2, d2) = F[i], F[j]
        mm = match(d1, d2)
        if len(mm) < 20:
            continue
        p, q = k1[mm[:, 0]], k2[mm[:, 1]]
        T, inl, _ = ransac(p, q, fit_similarity, 2, thresh=10.0)   # loose: distortion inflates errors
        if T is None or inl.sum() < min_inliers:
            continue
        data.append((p[inl], q[inl]))
    return data


def residual(data, kappa, c):
    """How badly a homography explains the matches once the points are undistorted with kappa.
    A homography cannot absorb radial distortion, so the right kappa gives the smallest residual."""
    scores = []
    for p, q in data:
        pu, qu = undistort_points(p, kappa, c), undistort_points(q, kappa, c)
        H = fit_homography(pu, qu)
        ph = np.c_[pu, np.ones(len(pu))] @ H.T
        ph = ph[:, :2] / ph[:, 2:3]
        scores.append(np.median(np.linalg.norm(ph - qu, axis=1)))   # median: robust to leftovers
    return float(np.mean(scores))


def search_kappa(data, c):
    grid = np.linspace(-0.6, 0.6, 61)                      # coarse search
    best = grid[np.argmin([residual(data, k, c) for k in grid])]
    fine = np.linspace(best - 0.02, best + 0.02, 41)       # fine search around the best one
    errs = [residual(data, k, c) for k in fine]
    return float(fine[int(np.argmin(errs))]), residual(data, 0.0, c), float(min(errs))


def sample_pairs(n, lo=0, hi=None, step=4):
    hi = n - 1 if hi is None else hi
    return [(i, i + 1) for i in range(lo, hi, step)]


# ------------------------------------------------------------------ repeat Q3.2
def chain(F, model):
    """T_k takes frame-k pixels to frame-0 pixels:  T_k = T_{k-1} H^-1.  Lost step: reuse the last good H."""
    T, last = [np.eye(3)], np.eye(3)
    for k in range(1, len(F)):
        H, n, _ = estimate(F[k - 1], F[k], model)
        if H is None or n < 15:
            H = last
        else:
            last = H
        T.append(T[-1] @ np.linalg.inv(H))
    return T


def score(folder, T):
    errs = []
    for k, Tk in enumerate(T):
        G = np.linalg.inv(gt.gt_H(folder, 0, k))            # truth: frame k -> frame 0
        errs.append(gt.reprojection_error(Tk, G))
    return float(np.mean(errs)), float(errs[-1])


def main():
    out = utils.results_dir('bonus')
    flights = {}
    for name in ('loop', 'lost_at_sea'):
        folder = utils.flight(name)
        frames = utils.load_frames(folder)
        flights[name] = dict(folder=folder, frames=frames, F=[features(f) for f in frames])
        print(f'{name}: {len(frames)} frames, features done')

    # ---- kappa from each flight
    c = center(flights['loop']['frames'][0])
    data = {}
    kappa = {}
    for name, fl in flights.items():
        n = len(fl['frames'])
        data[name] = collect_matches(fl['F'], sample_pairs(n))
        kappa[name], r0, r1 = search_kappa(data[name], c)
        print(f'{name}: own kappa = {kappa[name]:+.4f}  ({len(data[name])} pairs used)  '
              f'residual {r0:.2f} px -> {r1:.2f} px')

    # ---- is loop's kappa stable? first half vs second half
    n = len(flights['loop']['frames'])
    for label, (lo, hi) in (('first half', (0, n // 2)), ('second half', (n // 2, n - 1))):
        d = collect_matches(flights['loop']['F'], sample_pairs(n, lo, hi))
        k, _, _ = search_kappa(d, c)
        print(f'loop {label}: kappa = {k:+.4f}')

    # ---- one kappa from both flights together (same camera)
    kappa['shared'] = search_kappa(data['loop'] + data['lost_at_sea'], c)[0]
    print(f'shared kappa (both flights) = {kappa["shared"]:+.4f}')

    # ---- repeat Q3.2
    rows = []
    for name, fl in flights.items():
        variants = [('no fix', 0.0), ('own kappa', kappa[name]), ('shared kappa', kappa['shared'])]
        for label, k in variants:
            if label == 'no fix':
                F = fl['F']
            else:
                F = [features(undistort_image(f, k)) for f in fl['frames']]
            for model in ('similarity', 'homography'):
                mean, final = score(fl['folder'], chain(F, model))
                rows.append([name, label, model, f'{k:+.4f}', mean, final])
                print(f'  {name:12s} {label:13s} {model:11s} mean {mean:8.1f} px   final {final:8.1f} px')
    utils.table(f'{out}/bonus.md', ['flight', 'variant', 'model', 'kappa', 'mean error (px)',
                                'final error (px)'], rows)


if __name__ == '__main__':
    utils.run(main)