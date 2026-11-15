"""Bonus: fix the camera (radial lens distortion) and repeat Q3.2.

Put this file in code/ next to part3.py and run:   python bonus.py

Model:  p_d = c + (p - c) * (1 + kappa * |p - c|^2 / 600^2)
        p   = where an IDEAL camera would put a point
        p_d = where it appears in the real frame, c = image center

Steps:
  1. Estimate kappa from our own matches (no ground truth).
  2. Undistort every frame with cv2.remap.
  3. Chain the flight with a similarity and with a homography, before and after, and compare.

Ground truth (gt.py) is used ONLY to score the paths at the end, never to find kappa.
"""
import numpy as np, cv2
import utils, gt
from features import features, match
from fitting import estimate, ransac, fit_homography, fit_similarity

S2 = 600.0 ** 2


# ---------------------------------------------------------------- step 1: the distortion model
def center(img):
    h, w = img.shape[:2]
    return np.array([w / 2.0, h / 2.0])


def undistort_points(pd, kappa, c):
    """Distorted points -> ideal points. The model goes ideal -> distorted, so we invert it by
    fixed-point iteration:  p = c + (pd - c) / (1 + kappa |p - c|^2 / 600^2)."""
    pd = np.asarray(pd, float)
    p = pd.copy()
    for _ in range(30):
        r2 = ((p - c) ** 2).sum(axis=1, keepdims=True)
        p = c + (pd - c) / (1 + kappa * r2 / S2)
    return p


def undistort_image(img, kappa):
    """For every pixel p of the OUTPUT (ideal) image, look up where it appears in the distorted frame:
    that is exactly the model p_d = c + (p-c)(1 + kappa r^2/600^2). cv2.remap does the lookup."""
    h, w = img.shape[:2]
    c = center(img)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p = np.stack([xs, ys], axis=-1) - c
    r2 = (p ** 2).sum(axis=-1, keepdims=True)
    pd = c + p * (1 + kappa * r2 / S2)
    return cv2.remap(img, pd[..., 0].astype(np.float32), pd[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- step 2: find kappa from matches
def collect_matches(frames, pairs):
    """Matches of consecutive frames, with obvious wrong ones removed by a loose RANSAC (kappa = 0)."""
    data = []
    for i, j in pairs:
        (k1, d1), (k2, d2) = features(frames[i]), features(frames[j])
        mm = match(d1, d2)
        if len(mm) < 20:
            continue
        p, q = k1[mm[:, 0]], k2[mm[:, 1]]
        T, inl, _ = ransac(p, q, fit_similarity, 2, thresh=10.0)   # loose: distortion inflates errors
        if T is None:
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
        scores.append(np.median(np.linalg.norm(ph - qu, axis=1)))   # median: robust to leftover outliers
    return float(np.mean(scores))


def find_kappa(frames, step=8):
    c = center(frames[0])
    pairs = [(i, i + 1) for i in range(0, len(frames) - 1, step)]
    data = collect_matches(frames, pairs)
    grid = np.linspace(-0.6, 0.6, 61)                      # coarse search
    best = grid[np.argmin([residual(data, k, c) for k in grid])]
    fine = np.linspace(best - 0.02, best + 0.02, 41)       # fine search around the best one
    errs = [residual(data, k, c) for k in fine]
    return float(fine[int(np.argmin(errs))]), residual(data, 0.0, c), float(min(errs))


# ---------------------------------------------------------------- step 3: repeat Q3.2
def chain(frames, model):
    F = [features(f) for f in frames]
    T, last = [np.eye(3)], np.eye(3)
    for k in range(1, len(frames)):
        H, n, _ = estimate(F[k - 1], F[k], model)
        if H is None or n < 15:
            H = last                                        # lost step: reuse the previous motion
        else:
            last = H
        T.append(T[-1] @ np.linalg.inv(H))                  # T_k = T_{k-1} H^-1
    return T


def score(folder, T):
    errs = []
    for k, Tk in enumerate(T):
        G = np.linalg.inv(gt.gt_H(folder, 0, k))            # truth: frame k -> frame 0
        errs.append(gt.reprojection_error(Tk, G))
    return float(np.mean(errs)), float(errs[-1])


def main():
    out = utils.results_dir('bonus')
    rows = []
    for name in ('loop', 'lost_at_sea'):
        folder = utils.flight(name)
        frames = utils.load_frames(folder)
        kappa, r0, r1 = find_kappa(frames)
        print(f'{name}: kappa = {kappa:.4f}   residual {r0:.2f} px -> {r1:.2f} px')
        fixed = [undistort_image(f, kappa) for f in frames]
        for label, fr in (('distorted', frames), ('undistorted', fixed)):
            for model in ('similarity', 'homography'):
                mean, final = score(folder, chain(fr, model))
                rows.append([name, label, model, f'{kappa:.4f}', mean, final])
                print(f'  {label:12s} {model:11s} mean {mean:8.1f} px   final {final:8.1f} px')
    utils.table(f'{out}/bonus.md', ['flight', 'frames', 'model', 'kappa', 'mean error (px)', 'final error (px)'], rows)


if __name__ == '__main__':
    utils.run(main)