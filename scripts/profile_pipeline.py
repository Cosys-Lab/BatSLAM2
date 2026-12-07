"""Per-pulse compute cost of the BatSLAM2 pipeline (for deployment sizing).

    python scripts/profile_pipeline.py --dataset C:/.../indoor_1km.mat --pulses 3000

Times, per pulse: the cochleogram front-end, template query (retrieval),
sequence verifier, iSAM2 update, link management; reports mean / p95 / max
and how they grow with the number of pulses (templates, graph size).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from batslam.config import BatSLAMConfig  # noqa: E402
from batslam.dataset import load_dataset  # noqa: E402
from batslam.frontend.cochleogram import Cochleogram  # noqa: E402
from batslam.slam import BatSLAM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pulses", type=int, default=3000)
    ap.add_argument("--out", default=str(ROOT / "results" / "profile.json"))
    ap.add_argument("--odom-bias-factor", type=float, default=None)
    ap.add_argument("--odom-seed", type=int, default=1)
    ap.add_argument("--trace", default=None, help="also save the per-pulse times (.npz)")
    ap.add_argument("--summary", default=None, help="also save the accuracy metrics of the run (.json)")
    a = ap.parse_args()
    cfg = BatSLAMConfig()
    ds = load_dataset(a.dataset)
    if a.odom_bias_factor is not None:     # same odometry as the suites
        from batslam.dataset import resynthesize_odometry
        resynthesize_odometry(ds, a.odom_bias_factor, 1.0, a.odom_seed)
    fe = Cochleogram(cfg.frontend, ds.fs, ds.speed_of_sound, ds.call, ds.echo_left_i16.shape[1], ds.max_range)
    slam = BatSLAM(cfg, BatSLAM.descriptor_shape(cfg, fe.shape), cfg.frontend.range_bin, tuple(ds.gt_pose[0]))

    # instrument the stages by wrapping the objects' methods
    T = {k: [] for k in ["frontend", "retrieval", "verifier", "graph", "total"]}

    def timed(obj, name, key):
        f = getattr(obj, name)

        def w(*args, **kw):
            t = time.perf_counter()
            r = f(*args, **kw)
            T[key][-1] += time.perf_counter() - t
            return r
        setattr(obj, name, w)

    timed(slam.templates, "query", "retrieval")
    timed(slam.verifier, "step", "verifier")
    timed(slam.graph, "update", "graph")
    timed(slam.graph, "manage", "graph")
    n = min(a.pulses, ds.n)
    for i in range(n):
        for k in T:
            T[k].append(0.0)
        t0 = time.perf_counter()
        d = fe.compute(*ds.echo(i))
        T["frontend"][-1] = time.perf_counter() - t0
        t1 = time.perf_counter()
        slam.process(d, None if i == 0 else ds.odom_delta[i - 1])
        T["total"][-1] = time.perf_counter() - t0
        if a.trace and (i + 1) % 1000 == 0:          # partial trace, so that a long run can be followed
            np.savez(a.trace, **{k: np.array(v) * 1e3 for k, v in T.items()},
                     templates=np.cumsum([e.new_template for e in slam.log]))
            print(f"{i + 1}/{n} pulses, {len(slam.templates)} templates, "
                  f"last 1000: {np.mean(T['total'][-1000:]) * 1e3:.0f} ms per pulse", flush=True)
    res = {"pulses": n, "templates": len(slam.templates)}
    for k, v in T.items():
        v = np.array(v) * 1e3
        res[k] = {"mean_ms": float(v.mean()), "p95_ms": float(np.percentile(v, 95)), "max_ms": float(v.max()),
                  "mean_last500_ms": float(v[-500:].mean())}
        print(f"{k:10s} mean {v.mean():7.2f} ms   p95 {np.percentile(v, 95):7.2f}   max {v.max():8.1f}   "
              f"(last 500 pulses: {v[-500:].mean():.2f} ms)")
    Path(a.out).write_text(json.dumps(res, indent=2))
    if a.trace:
        np.savez(a.trace, **{k: np.array(v) * 1e3 for k, v in T.items()},
                 templates=np.cumsum([e.new_template for e in slam.log]), links=np.array([e.n_links for e in slam.log]))
    if a.summary and n < ds.n:
        print("--summary needs the complete drive (--pulses >= number of pulses), skipped")
    elif a.summary:
        from batslam.eval.metrics import summarize
        Path(a.summary).write_text(json.dumps(summarize(slam.result(), ds, cfg), indent=2))


if __name__ == "__main__":
    main()
