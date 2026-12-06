"""Capture region of local-view templates: recognition vs. pose offset.

Uses the capture dataset (sim/generate_capture_dataset.m): views rendered at
controlled offsets (dx along-track, dy lateral, dth heading, in the template's
body frame) around template poses of a drive. The template of each pose is the
view the robot recorded during the drive at that pulse (a different noise
realisation, as in reality). The drive's full template map (one template every
spacing_m of travel) is the competition for the rank test.

Per offset view:
  sim        similarity (BatSLAM2 matching) to its own template
  recognised similarity >= llr_mid (the evidence-neutral point) AND the best
             match in the whole map is a template within 0.6 m / 26 deg of the
             true template pose (i.e. no other place wins)

    python scripts/capture_analysis.py --capture C:/.../capture_indoor.mat --drive C:/.../indoor_1km.mat
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from batslam.config import BatSLAMConfig  # noqa: E402
from batslam.dataset import load_dataset  # noqa: E402
from batslam.eval.metrics import wrap  # noqa: E402
from batslam.frontend.cochleogram import Cochleogram  # noqa: E402
from batslam.views.templates import TemplateStore  # noqa: E402
from run_batslam import descriptors_cached  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--drive", required=True)
    ap.add_argument("--config", default=None, help="partial config JSON (e.g. evidence constants)")
    ap.add_argument("--out", default=str(ROOT / "results" / "capture_indoor.json"))
    a = ap.parse_args()
    cfg = BatSLAMConfig.load(a.config) if a.config else BatSLAMConfig()
    drive = load_dataset(a.drive)
    Dd, rb = descriptors_cached(drive, cfg, Path(a.drive))
    m = scipy.io.loadmat(a.capture, squeeze_me=True, struct_as_record=False)
    meta = m["meta"]
    EL, ER, sc = m["echo_left"], m["echo_right"], np.atleast_1d(m["echo_scale"])
    off = np.atleast_2d(m["offsets"]); valid = np.atleast_1d(m["valid"]).astype(bool)
    t_idx = np.atleast_1d(m["template_index"]).astype(int) - 1      # MATLAB 1-based pulse index
    fe = Cochleogram(cfg.frontend, float(meta.fs), float(meta.speed_of_sound), np.asarray(meta.call, float),
                     EL.shape[1], float(meta.max_range))
    cache = Path(a.capture).with_suffix(".desc_final.npz")
    if cache.exists():
        Q = np.load(cache)["Q"]
    else:
        Q = np.zeros((len(EL),) + fe.shape, np.float32)
        for k in range(len(EL)):
            Q[k] = fe.compute(EL[k].astype(float) * sc[k], ER[k].astype(float) * sc[k])
        np.savez_compressed(cache, Q=Q)
    # the drive's template map (as BatSLAM2 would lay it; ground-truth distance)
    s_m = np.concatenate([[0], np.cumsum(np.hypot(*drive.gt_delta[:, :2].T))])
    store = TemplateStore(cfg.templates, Dd.shape[1:], rb)
    last = -np.inf
    for i in range(drive.n):
        if s_m[i] - last >= cfg.templates.spacing_m:
            store.add(i, Dd[i], s_m[i]); last = s_m[i]
    anchors = np.array([t.anchor_key for t in store.templates])
    ap_ = drive.gt_pose[anchors]
    rows = []
    for k in range(len(Q)):
        t = int(off[k, 0]) - 1
        tp = drive.gt_pose[t_idx[t]]
        own = TemplateStore(cfg.templates, Dd.shape[1:], rb)
        own.add(0, Dd[t_idx[t]], 0.0)
        s_own = float(own.similarities(Q[k])[0][0])
        sims, _ = store.similarities(Q[k])
        best = int(np.argmax(sims))
        bp = ap_[best]
        right = np.hypot(bp[0] - tp[0], bp[1] - tp[1]) < 0.6 and abs(wrap(bp[2] - tp[2])) < 0.45
        rows.append({"template": t, "dx": float(off[k, 2]), "dy": float(off[k, 3]), "dth_deg": float(off[k, 4]),
                     "sweep": int(off[k, 5]), "valid": bool(valid[k]), "sim_own": s_own,
                     "best_is_right": bool(right), "best_sim": float(sims[best]),
                     "recognised": bool(right and s_own >= cfg.recognition.llr_mid)})
    Path(a.out).write_text(json.dumps(rows))
    R = [r for r in rows if r["valid"]]
    for sw, key, name in [(1, "dx", "along-track dx [m]"), (2, "dy", "lateral dy [m]"), (3, "dth_deg", "heading [deg]")]:
        vals = sorted({r[key] for r in R if r["sweep"] == sw})
        print(f"\n{name}: recognised fraction / mean similarity (over templates)")
        for v in vals:
            sel = [r for r in R if r["sweep"] == sw and abs(r[key] - v) < 1e-6]
            print(f"  {v:+7.2f}: {np.mean([r['recognised'] for r in sel]):.2f}  sim {np.mean([r['sim_own'] for r in sel]):.3f}  "
                  f"(n={len(sel)})")


if __name__ == "__main__":
    main()
