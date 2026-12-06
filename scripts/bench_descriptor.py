"""Descriptor design study at the final resolution (32 bands pooled from 64, 6 cm bins).

All variants use the same cached fine envelopes and the same matching as the
template store (Pearson, +-18 cm range shift), unless stated otherwise:

  cues         energy | +shape | +ILD | +shape+ILD | shape alone | ILD alone
  compression  (energy image, with shape): log floor -30 / -50 dB, amplitude^0.33, ^0.5, linear
  matching     2013 BatSLAM paper: unit-energy Euclidean distance, no range shift
  shape mask   peak-relative (-40 dB) vs. detection (6 dB above the per-band noise floor)

Scores against ground truth: top1, top5, AUC (see bench_recognition.py).

    python scripts/bench_descriptor.py --dataset <dataset.mat> --out results/bench_descriptor_<world>.json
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
from bench_frontend import blur, centred_unit, energy_image, unit  # noqa: E402
from bench_recognition import powers_cached, score, shift_sims  # noqa: E402
from bench_resolution import pool  # noqa: E402


def rel_db(Pt):
    return 10 * np.log10(Pt / (Pt.max(axis=(1, 2, 3), keepdims=True) + 1e-30) + 1e-30)


def shape_image(Pt, mask):
    db = rel_db(Pt)
    return np.clip((db - db.mean(axis=2, keepdims=True)) / 15.0, -1, 1) * mask


def ild_image(Pt, mask):
    db = rel_db(Pt)
    m = mask.max(axis=1)                                     # echo in either ear
    return (np.clip((db[:, 0] - db[:, 1]) / 20.0, -1, 1) * m)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    path = Path(a.dataset)
    ds = load_dataset(path)
    fine = FrontendConfig(n_channels=64, band_pool=1, range_bin=0.03)
    P = pool(powers_cached(ds, fine, path, 3), 2, 2)                       # [N, 2, 32, B6], un-gained
    r3 = Cochleogram(fine, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range).range_centers
    r6 = r3[: (len(r3) // 2) * 2].reshape(-1, 2).mean(1)
    Pt = P * r6[None, None, None, :] ** 2                                   # TVG r^1
    idx = np.arange(0, ds.n, 3); gt = ds.gt_pose[idx]
    s_all = np.concatenate([[0], np.cumsum(np.hypot(*ds.gt_delta[:, :2].T))])
    rng = np.random.default_rng(0); n = len(P)
    m_peak = (rel_db(Pt) > -40).astype(np.float32)
    floor = np.median(P[..., -P.shape[-1] // 3:], axis=-1, keepdims=True)
    m_snr = (P > floor * 10 ** 0.6).astype(np.float32)
    E = {mode: blur(energy_image(Pt, mode), 1.0) for mode in ["log30", "log50", "pow0.33", "pow0.5", "lin"]}
    S = blur(shape_image(Pt, m_peak), 1.0)
    S_snr = blur(shape_image(Pt, m_snr), 1.0)
    I = blur(ild_image(Pt, m_peak), 1.0)
    rows = []

    def ev(group, name, blocks, paper=False):
        if paper:
            X = unit(np.concatenate([b.reshape(n, -1) for b in blocks], axis=1)); sims = X @ X.T
        else:
            X = np.concatenate([centred_unit(b.reshape(n, -1)).reshape((n, -1) + b.shape[2:]) for b in blocks], axis=1)
            sims = shift_sims(X.reshape(n, -1).astype(np.float32), X.shape[1:], 3)
        r = score(sims, gt, s_all[idx], 6.0, rng)
        r.update(group=group, variant=name)
        rows.append(r)
        print(f"{path.stem:14s} {group:12s} {name:34s} top1 {r['top1']:.3f} top5 {r['top5']:.3f} auc {r['auc']:.3f}", flush=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))

    e = E["pow0.33"]
    ev("cues", "energy", [e])
    ev("cues", "energy + shape (final)", [e, S])
    ev("cues", "energy + ILD", [e, I])
    ev("cues", "energy + shape + ILD", [e, S, I])
    ev("cues", "shape alone", [S])
    ev("cues", "ILD alone", [I])
    for mode, lab in [("log30", "log, floor -30 dB"), ("log50", "log, floor -50 dB"), ("pow0.33", "amplitude^(1/3) (final)"),
                      ("pow0.5", "amplitude^(1/2)"), ("lin", "linear amplitude")]:
        ev("compression", lab, [E[mode], S])
    ev("matching", "2013 paper: unit-energy Euclidean, energy log -30", [E["log30"]], paper=True)
    ev("matching", "2013 paper: unit-energy Euclidean, energy+shape", [e, S], paper=True)
    ev("mask", "shape mask: detection (6 dB over noise)", [e, S_snr])


if __name__ == "__main__":
    main()
