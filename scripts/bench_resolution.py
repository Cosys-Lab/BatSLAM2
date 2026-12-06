"""How much frequency/range resolution does the energy+shape descriptor need?

Pools the cached 64-band, 3 cm envelopes (power averaging) to fewer bands and
coarser range bins, then scores energy (power law 0.33) + spectral shape.

    python scripts/bench_resolution.py --dataset <dataset.mat>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from batslam.config import FrontendConfig  # noqa: E402
from batslam.dataset import load_dataset  # noqa: E402
from batslam.frontend.cochleogram import Cochleogram  # noqa: E402
from bench_frontend import blur, centred_unit, energy_image, shape_image  # noqa: E402
from bench_recognition import powers_cached, score, shift_sims  # noqa: E402


def pool(P, fc, fr):
    N, E, C, B = P.shape
    C2, B2 = C // fc, B // fr
    P = P[:, :, : C2 * fc, : B2 * fr].reshape(N, E, C2, fc, B2, fr)
    return P.mean(axis=(3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    path = Path(a.dataset)
    ds = load_dataset(path)
    cfg = FrontendConfig(n_channels=64, band_pool=1, range_bin=0.03)
    P0 = powers_cached(ds, cfg, path, a.stride)
    ranges = Cochleogram(cfg, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range).range_centers
    P0 = P0 * ranges[None, None, None, :] ** 2
    idx = np.arange(0, ds.n, a.stride)
    gt = ds.gt_pose[idx]
    s_all = np.concatenate([[0], np.cumsum(np.hypot(*ds.gt_delta[:, :2].T))])
    rng = np.random.default_rng(0)
    rows = []
    for fc, fr in [(1, 1), (1, 2), (2, 1), (2, 2), (4, 2), (2, 3), (4, 3)]:
        P = pool(P0, fc, fr)
        n = len(P)
        bin_cm = 3 * fr
        E = blur(energy_image(P, "pow0.33"), 2.0 / fr)       # keep the blur at 6 cm physical
        S = blur(shape_image(P), 2.0 / fr)
        X = np.concatenate([centred_unit(b.reshape(n, -1)).reshape(b.shape) for b in (E, S)], axis=1)
        r = score(shift_sims(X.reshape(n, -1).astype(np.float32), X.shape[1:], int(round(6 / fr))),
                  gt, s_all[idx], 6.0, rng)
        r.update(bands=64 // fc, range_bin_cm=bin_cm, floats=int(np.prod(X.shape[1:])))
        rows.append(r)
        print(f"{path.stem}: {64 // fc:2d} bands, {bin_cm} cm bins, {r['floats']:6d} floats -> "
              f"top1 {r['top1']:.3f} top5 {r['top5']:.3f} auc {r['auc']:.3f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
