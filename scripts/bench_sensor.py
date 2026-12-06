"""Single-view recognition vs. sensor condition, for the original and the final descriptor.

Datasets: the SNR x range grid (hc_snr_A..D: 5/10 m range x noise 1.5e-5 / 1.5e-6,
same city world and route, 0.45 m pulse spacing). Descriptors:
  original  8 wide Gaussian bands, 3 cm bins, log compression with a -30 dB floor, no TVG
  +TVG      the same with the time-varying gain r^1
  final     energy (amplitude^(1/3)) + spectral shape, 32 bands pooled from 64, 6 cm bins, TVG r^1

    python scripts/bench_sensor.py --out results/bench_sensor_hc.json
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
from bench_descriptor import rel_db, shape_image  # noqa: E402
from bench_frontend import blur, centred_unit, energy_image  # noqa: E402
from bench_recognition import descriptors as old_descriptors, powers_cached, score, shift_sims  # noqa: E402
from bench_resolution import pool  # noqa: E402

from run_batslam import DATA as D  # noqa: E402
CONDS = [("snr_A_base", "5 m, noise 1.5e-5"), ("snr_B_range10", "10 m, noise 1.5e-5"),
         ("snr_C_snr20dB", "5 m, noise 1.5e-6"), ("snr_D_both", "10 m, noise 1.5e-6")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_sensor.json"))
    a = ap.parse_args()
    rows = []
    for name, label in CONDS:
        path = D / f"{name}.mat"
        ds = load_dataset(path)
        gt = ds.gt_pose
        s_m = np.concatenate([[0], np.cumsum(np.hypot(*ds.gt_delta[:, :2].T))])
        rng = np.random.default_rng(0)
        # original descriptor (8 wide bands) with and without TVG
        c8 = FrontendConfig(n_channels=8, band_pool=1, range_bin=0.03)
        P8 = powers_cached(ds, c8, path, 1)
        r8 = Cochleogram(c8, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range).range_centers
        for gk, tag in [(0.0, "original"), (1.0, "original + TVG")]:
            V = old_descriptors(P8, -30.0, 2.0, 0.0, r8, gk)
            r = score(shift_sims(V, P8.shape[1:], 6), gt, s_m, 6.0, rng)
            r.update(condition=label, descriptor=tag); rows.append(r)
            print(f"{label:22s} {tag:16s} top1 {r['top1']:.3f} auc {r['auc']:.3f}", flush=True)
        # final descriptor
        fine = FrontendConfig(n_channels=64, band_pool=1, range_bin=0.03)
        P = pool(powers_cached(ds, fine, path, 1), 2, 2)
        r3 = Cochleogram(fine, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range).range_centers
        r6 = r3[: (len(r3) // 2) * 2].reshape(-1, 2).mean(1)
        Pt = P * r6[None, None, None, :] ** 2
        n = len(P)
        E = blur(energy_image(Pt, "pow0.33"), 1.0)
        S = blur(shape_image(Pt, (rel_db(Pt) > -40).astype(np.float32)), 1.0)
        X = np.concatenate([centred_unit(b.reshape(n, -1)).reshape(b.shape) for b in (E, S)], axis=1)
        r = score(shift_sims(X.reshape(n, -1).astype(np.float32), X.shape[1:], 3), gt, s_m, 6.0, rng)
        r.update(condition=label, descriptor="final"); rows.append(r)
        print(f"{label:22s} {'final':16s} top1 {r['top1']:.3f} auc {r['auc']:.3f}", flush=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
