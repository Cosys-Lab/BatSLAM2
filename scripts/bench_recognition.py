"""Offline single-view recognition benchmark against ground truth.

Scores front-end settings (Gaussian blur along range and across frequency,
log floor) by how well one view finds the same place, independent of the
sequence verifier and the pose graph:

  top1   - of the queries that truly revisit an earlier place, fraction
           whose most similar earlier view IS that place (<= 1 m, <= 30 deg)
  top5   - ... whose top 5 contain it
  auc    - P(similarity of a true revisit pair > similarity of a
           different-place pair), over sampled pairs
  sim_true_med / sim_false_p99 - where the two populations sit

Views are compared exactly like the TemplateStore does (range-shift search,
Pearson correlation), against every earlier pulse >= exclude_m of travel back.

    python scripts/bench_recognition.py --dataset data/city.mat
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from batslam.config import FrontendConfig  # noqa: E402
from batslam.dataset import load_dataset  # noqa: E402
from batslam.eval.metrics import wrap  # noqa: E402
from batslam.frontend.cochleogram import Cochleogram  # noqa: E402


def powers_cached(ds, cfg: FrontendConfig, path: Path, stride: int):
    rb = "" if abs(cfg.range_bin - 0.03) < 1e-9 else f"_r{round(cfg.range_bin * 1000)}"
    cache = path.with_suffix(f".power_c{cfg.n_channels}{rb}_s{stride}.npz")
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        return np.load(cache)["P"]
    fe = Cochleogram(cfg, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range)
    idx = np.arange(0, ds.n, stride)
    P = np.zeros((len(idx), 2, cfg.n_channels, len(fe.range_centers)), np.float32)   # [ear, fine band, range]
    for k, i in enumerate(idx):
        P[k] = fe.power(*ds.echo(i), pooled=False)      # always the fine, unpooled filterbank
    np.savez_compressed(cache, P=P)
    return P


def descriptors(P, floor_db, sigma_range, sigma_freq, ranges=None, gain_k=0.0):
    if gain_k:
        P = P * ranges[None, None, None, :] ** (2 * gain_k)
    db = 10 * np.log10(P / (P.max(axis=(1, 2, 3), keepdims=True) + 1e-30) + 1e-30)
    v = (np.clip(db, floor_db, 0) - floor_db) / -floor_db
    if sigma_range > 0 or sigma_freq > 0:
        v = gaussian_filter(v, sigma=(0, 0, sigma_freq, sigma_range), mode="constant")
    return v.reshape(len(v), -1).astype(np.float32)


def whiten(V, mode: str, k: int = 64):
    """Remove what all views share. 'zscore': per-feature standardisation;
    'pca': project on the top-k principal components and scale each to unit
    variance (the leading component - 'I am in a street' - gets no more
    weight than any other)."""
    if mode == "none":
        return V
    mu, sd = V.mean(0), V.std(0) + 1e-3
    Z = (V - mu) / sd
    if mode == "zscore":
        return Z
    U, S, Wt = np.linalg.svd(Z[:: max(1, len(Z) // 2000)], full_matrices=False)
    W = Wt[:k] / (S[:k, None] / np.sqrt(len(Z)))
    return Z @ W.T


def shift_sims(V, shape, max_shift):
    """Best-over-shift Pearson similarity, all pairs: [n x n]."""
    n = len(V)
    B = shape[-1]
    X = V.reshape((n,) + shape)
    best = np.full((n, n), -1.0, np.float32)

    def norm(A):
        A = A - A.mean(1, keepdims=True)
        return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)

    T = norm(V)
    for s in range(-max_shift, max_shift + 1):
        Q = np.zeros_like(X)
        if s >= 0:
            Q[..., : B - s] = X[..., s:]
        else:
            Q[..., -s:] = X[..., : B + s]
        best = np.maximum(best, norm(Q.reshape(n, -1)) @ T.T)
    return best


def score(S, gt, s_m, exclude_m, rng):
    n = len(gt)
    dist = np.hypot(gt[:, None, 0] - gt[None, :, 0], gt[:, None, 1] - gt[None, :, 1])
    dth = np.abs(wrap(gt[:, None, 2] - gt[None, :, 2]))
    earlier = (s_m[None, :] < s_m[:, None] - exclude_m)
    true = earlier & (dist < 0.6) & (dth < 0.45)
    near = (dist < 1.0) & (dth < 0.52)
    false = earlier & ((dist > 3.0) | (dth > 1.0))
    Sm = np.where(earlier, S, -np.inf)
    q = np.where(true.any(1))[0]
    order = np.argsort(-Sm[q], axis=1)[:, :5]
    top1 = near[q, order[:, 0]].mean()
    top5 = np.mean([near[qi, order[k]].any() for k, qi in enumerate(q)])
    st, sf = S[true], S[false]
    a = rng.choice(st, 20000); b = rng.choice(sf, 20000)
    auc = float(np.mean(a > b) + 0.5 * np.mean(a == b))
    return {"top1": float(top1), "top5": float(top5), "auc": auc, "n_queries": int(len(q)),
            "sim_true_med": float(np.median(st)), "sim_false_p99": float(np.percentile(sf, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stride", type=int, default=3, help="use every k-th pulse")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--sweep", choices=["blur", "whiten", "snr", "channels"], default="blur")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_recognition.json"))
    a = ap.parse_args()

    path = Path(a.dataset)
    ds = load_dataset(path)
    base = FrontendConfig(n_channels=a.channels, band_pool=1, range_bin=0.03)
    t = time.time()
    P = powers_cached(ds, base, path, a.stride)
    print(f"power {P.shape} in {time.time() - t:.0f}s")
    idx = np.arange(0, ds.n, a.stride)
    gt = ds.gt_pose[idx]
    s_all = np.concatenate([[0], np.cumsum(np.hypot(*ds.gt_delta[:, :2].T))])
    s_m = s_all[idx]
    rng = np.random.default_rng(0)
    shape = P.shape[1:]

    rows = []
    ranges = Cochleogram(base, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1],
                         ds.max_range).range_centers
    if a.sweep == "channels":
        for nch in [8, 16, 32, 64]:
            cfg_c = FrontendConfig(n_channels=nch, band_pool=1, range_bin=0.03)
            Pc = powers_cached(ds, cfg_c, path, a.stride)
            for wmode in ["none", "zscore"]:
                V = whiten(descriptors(Pc, -30.0, 2.0, 0.0, ranges, 1.0), wmode)
                r = score(shift_sims(V, Pc.shape[1:], 6), gt, s_m, 6.0, rng)
                r.update(n_channels=nch, whiten=wmode)
                rows.append(r)
                print(f"{path.stem}: {nch:3d} channels  {wmode:>6} -> top1 {r['top1']:.3f} top5 {r['top5']:.3f} "
                      f"auc {r['auc']:.3f}  true-med {r['sim_true_med']:.2f} false-p99 {r['sim_false_p99']:.2f}", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))
        return
    if a.sweep == "snr":
        for floor, gk, wmode in itertools.product([-30.0, -50.0], [0.0, 1.0, 2.0], ["none", "zscore"]):
            V = whiten(descriptors(P, floor, 3.0, 0.0, ranges, gk), wmode)
            r = score(shift_sims(V, shape, 6), gt, s_m, 6.0, rng)
            r.update(floor_db=floor, range_gain_exponent=gk, whiten=wmode)
            rows.append(r)
            print(f"{path.stem}: floor {floor:4.0f} dB  TVG r^{gk:.0f}  {wmode:>6} -> top1 {r['top1']:.3f} "
                  f"top5 {r['top5']:.3f} auc {r['auc']:.3f}", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))
        return
    if a.sweep == "blur":
        grid = [(fl, sr, sf, "none") for fl, sr, sf in itertools.product([-30.0, -40.0], [0, 2, 4, 8, 12], [0, 0.7, 1.5])]
    else:
        grid = [(fl, sr, 0.0, w) for fl, sr, w in itertools.product([-30.0, -40.0], [2, 4, 8],
                                                                     ["none", "zscore", "pca16", "pca32", "pca64"])]
    for floor, sr, sf, wmode in grid:
        V = descriptors(P, floor, sr, sf)
        if wmode.startswith("pca"):
            V = whiten(V, "pca", int(wmode[3:]))
            S = V / np.linalg.norm(V, axis=1, keepdims=True)
            S = S @ S.T                              # (PCA space: no range-shift search)
        else:
            V = whiten(V, wmode)
            S = shift_sims(V, shape, 6)
        r = score(S, gt, s_m, 6.0, rng)
        r.update(floor_db=floor, sigma_range_bins=sr, sigma_freq_ch=sf, whiten=wmode)
        rows.append(r)
        print(f"floor {floor:5.0f}  blur range {sr:4.1f} bins ({sr * base.range_bin * 100:4.0f} cm)  "
              f"freq {sf:3.1f} ch  {wmode:>6}  ->  top1 {r['top1']:.3f}  top5 {r['top5']:.3f}  auc {r['auc']:.3f}  "
              f"true-med {r['sim_true_med']:.2f}  false-p99 {r['sim_false_p99']:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
