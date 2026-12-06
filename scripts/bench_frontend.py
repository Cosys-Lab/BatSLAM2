"""Front-end design sweep for single-view recognition (64-band envelopes, cached).

Varies, on the same data:
  compression of the energy image: log with floor -30/-50/-70 dB, power law
      (amplitude^0.33, amplitude^0.5) and linear amplitude - each relative to
      the view's peak, after the time-varying gain r^1
  cue: energy image, + spectral shape per range bin (dB spectrum minus its mean,
      the direction cue), shape alone
  matching: Pearson with +-18 cm range-shift search (BatSLAM2), or the 2013
      BatSLAM paper's unit-energy Euclidean distance without shift (equivalent
      to ranking by the un-centred cosine)

    python scripts/bench_frontend.py --dataset <dataset.mat> [--channels 64]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from batslam.config import FrontendConfig  # noqa: E402
from batslam.dataset import load_dataset  # noqa: E402
from batslam.frontend.cochleogram import Cochleogram  # noqa: E402
from bench_recognition import powers_cached, score, shift_sims  # noqa: E402


def blur(x, s=2.0):
    return gaussian_filter(x, sigma=[0] * (x.ndim - 1) + [s], mode="constant")


def energy_image(P, mode):
    """P: TVG'd power [N, 2, C, B]. Returns the compressed energy image."""
    rel = P / (P.max(axis=(1, 2, 3), keepdims=True) + 1e-30)          # relative power, peak = 1
    if mode.startswith("log"):
        floor = -float(mode[3:])
        db = 10 * np.log10(rel + 1e-30)
        return (np.clip(db, floor, 0) - floor) / -floor
    if mode.startswith("pow"):
        g = float(mode[3:])
        return rel ** (g / 2)                                              # amplitude^g
    if mode == "lin":
        return np.sqrt(rel)                                                # linear amplitude
    raise ValueError(mode)


def shape_image(P, floor=-40.0):
    db = 10 * np.log10(P / (P.max(axis=(1, 2, 3), keepdims=True) + 1e-30) + 1e-30)
    mask = (db > floor).astype(np.float32)
    shape = np.clip((db - db.mean(axis=2, keepdims=True)) / 15.0, -1, 1) * mask
    return shape


def centred_unit(V):
    V = V - V.mean(1, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def unit(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    path = Path(a.dataset)
    ds = load_dataset(path)
    cfg = FrontendConfig(n_channels=a.channels, band_pool=1, range_bin=0.03)
    P = powers_cached(ds, cfg, path, a.stride)
    ranges = Cochleogram(cfg, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range).range_centers
    P = P * ranges[None, None, None, :] ** 2                             # TVG r^1 (amplitude)
    idx = np.arange(0, ds.n, a.stride)
    gt = ds.gt_pose[idx]
    s_all = np.concatenate([[0], np.cumsum(np.hypot(*ds.gt_delta[:, :2].T))])
    s_m = s_all[idx]
    rng = np.random.default_rng(0)
    n = len(P)
    S = blur(shape_image(P))
    rows = []

    def run(name, blocks, paper=False):
        if paper:        # 2013 BatSLAM: concatenate, unit energy, Euclidean (= un-centred cosine), no shift
            X = unit(np.concatenate([b.reshape(n, -1) for b in blocks], axis=1))
            sims = X @ X.T
        else:
            X = np.concatenate([centred_unit(b.reshape(n, -1)).reshape(b.shape) for b in blocks], axis=1)
            sims = shift_sims(X.reshape(n, -1).astype(np.float32), X.shape[1:], 6)
        r = score(sims, gt, s_m, 6.0, rng)
        r.update(variant=name, channels=a.channels)
        rows.append(r)
        print(f"{path.stem} {a.channels} ch  {name:34s} top1 {r['top1']:.3f} top5 {r['top5']:.3f} auc {r['auc']:.3f}",
              flush=True)

    for mode in ["log30", "log50", "log70", "pow0.33", "pow0.5", "lin"]:
        E = blur(energy_image(P, mode))
        run(f"energy {mode}", [E])
        run(f"energy {mode} + shape", [E, S])
        if mode in ("log30", "log50", "lin"):
            run(f"energy {mode} [paper: unit-energy euclid]", [E], paper=True)
    run("shape alone", [S])
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
