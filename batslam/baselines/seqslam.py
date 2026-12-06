"""SeqSLAM matching + switchable constraints (closed form: dynamic covariance scaling).

Online version of SeqSLAM (Milford and Wyeth 2012, as in OpenSeqSLAM):

  * a database template is laid every ``spacing_m`` of odometric travel (no lock-on: SeqSLAM keeps
    every frame of the database), compared with the current view by the BatSLAM 2.0 similarity
    (correlation with range-shift search), as difference d = 1 - s;
  * local contrast enhancement: every query column of the difference matrix is normalised over a
    window of +-``contrast_window`` templates, (d - mean) / std;
  * sequence search over the last ``ds`` queries, along straight lines through the difference
    matrix with slopes between ``v_min`` and ``v_max`` times the nominal template rate;
  * a match is accepted when the best sequence score, divided by the best score outside
    +-``uniqueness_window`` templates around it, is below ``ratio``.

Every accepted match becomes one loop closure link in the BatSLAM 2.0 pose graph, with the DCS
kernel (switchable constraints in closed form, Phi = ``dcs_phi``) and no link management.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend.pose_graph import PoseGraph, pose2
from ..config import BatSLAMConfig
from ..slam import BatSLAMResult
from ..views.templates import TemplateStore


@dataclass
class SeqSLAMConfig:
    spacing_m: float = 0.45          # database spacing (as the BatSLAM 2.0 templates)
    ds: int = 20                     # sequence length in queries (pulses, 0.15 m apart: 3 m)
    contrast_window: int = 10        # templates on either side for the contrast enhancement
    v_min: float = 0.8               # slope range, relative to spacing of pulses / spacing of templates
    v_max: float = 1.25
    n_v: int = 9
    uniqueness_window: int = 10      # templates excluded around the best match for the second best
    ratio: float = 0.9               # accept when best / second best score < ratio
    floor: float = -3.0              # enhanced differences are shifted by this floor (and clipped at 0)
    exclude_recent_m: float = 6.0    # as the BatSLAM 2.0 candidates
    dcs_phi: float = 1.0             # switchable constraints / DCS
    pulse_spacing_m: float = 0.15


def _contrast(d: np.ndarray, w: int) -> np.ndarray:
    """(d - local mean) / local std over +-w neighbours, along the template axis."""
    n = len(d)
    c1 = np.concatenate([[0.0], np.cumsum(d)])
    c2 = np.concatenate([[0.0], np.cumsum(d * d)])
    lo = np.clip(np.arange(n) - w, 0, n)
    hi = np.clip(np.arange(n) + w + 1, 0, n)
    m = hi - lo
    mu = (c1[hi] - c1[lo]) / m
    var = np.maximum((c2[hi] - c2[lo]) / m - mu * mu, 1e-12)
    return (d - mu) / np.sqrt(var)


class SeqSLAM:
    def __init__(self, cfg: BatSLAMConfig, scfg: SeqSLAMConfig, descriptor_shape, range_bin: float,
                 initial_pose=(0.0, 0.0, 0.0)):
        self.cfg, self.s = cfg, scfg
        gcfg = BatSLAMConfig.from_dict({"graph": {"robust_kernel": "dcs", "robust_k": scfg.dcs_phi,
                                                  "link_management": False}}).graph
        self.graph = PoseGraph(gcfg)
        tcfg = BatSLAMConfig.from_dict({"templates": {"max_shift_bins": cfg.templates.max_shift_bins}}).templates
        self.templates = TemplateStore(tcfg, descriptor_shape, range_bin)
        self.range_bin = range_bin
        self.initial = initial_pose
        self.odom_s: list[float] = []
        self.cols: list[tuple[np.ndarray, np.ndarray]] = []   # last ds (enhanced column, shifts)
        self.t_s = np.zeros(0)                                 # odometric s of every template
        self._last_t = -np.inf
        self.n_links = 0
        v0 = scfg.pulse_spacing_m / scfg.spacing_m
        self.v = np.linspace(scfg.v_min, scfg.v_max, scfg.n_v) * v0

    def _match(self, key: int):
        """Sequence search ending at the current query; returns (template, ratio) or None."""
        s = self.s
        if len(self.cols) < s.ds:
            return None
        T = len(self.templates)
        M = np.full((s.ds, T), np.inf)
        for k in range(s.ds):                       # row k = query key - k
            col, _ = self.cols[-1 - k]
            M[k, : len(col)] = col
        recent = self.t_s > self.odom_s[key] - s.exclude_recent_m
        M[:, recent] = np.inf
        ks = np.arange(s.ds)
        best = np.full(T, np.inf)
        for v in self.v:
            off = np.round(v * ks).astype(int)          # template index of row k = j - off[k]
            j = np.arange(T)[None, :] - off[:, None]
            ok = j >= 0
            vals = np.where(ok, M[ks[:, None], np.clip(j, 0, T - 1)], np.inf)
            best = np.minimum(best, vals.mean(axis=0))
        if not np.isfinite(best).any():
            return None
        jb = int(np.argmin(best))
        far = np.abs(np.arange(T) - jb) > s.uniqueness_window
        second = best[far].min() if far.any() else np.inf
        if not np.isfinite(second) or second <= 0:
            return None
        r = best[jb] / second
        return (jb, r) if r < s.ratio else None

    def process(self, view: np.ndarray, odom_delta=None) -> None:
        if odom_delta is None:
            key = self.graph.add_first(self.initial)
            self.odom_s.append(0.0)
        else:
            key = self.graph.add_odometry(odom_delta)
            self.odom_s.append(self.odom_s[-1] + float(np.hypot(odom_delta[0], odom_delta[1])))
        sim, shift = self.templates.similarities(view)
        if sim.size:
            col = np.maximum(_contrast(1.0 - sim, self.s.contrast_window) - self.s.floor, 0.0)
        else:
            col = np.zeros(0)
        self.cols.append((col, shift))
        if len(self.cols) > self.s.ds:
            self.cols.pop(0)
        m = self._match(key)
        if m is not None:
            j, _ = m
            t = self.templates.templates[j]
            dx = float(self.cols[-1][1][j]) * self.range_bin
            self.graph.add_view_link(key, t.anchor_key, (dx, 0.0, 0.0), hypothesis_id=self.n_links,
                                     similarity=float(sim[j]))
            self.n_links += 1
            self.graph.update(extra_iterations=self.cfg.graph.extra_iterations_on_loop)
        else:
            self.graph.update()
        if self.odom_s[key] - self._last_t >= self.s.spacing_m:
            self.templates.add(key, view, self.odom_s[key])
            self.t_s = np.append(self.t_s, self.odom_s[key])
            self._last_t = self.odom_s[key]


def run(dataset, descriptors: np.ndarray, cfg: BatSLAMConfig, range_bin: float,
        scfg: SeqSLAMConfig | None = None) -> BatSLAMResult:
    scfg = scfg or SeqSLAMConfig()
    slam = SeqSLAM(cfg, scfg, descriptors.shape[1:], range_bin, tuple(dataset.gt_pose[0]))
    for i in range(dataset.n):
        slam.process(descriptors[i], None if i == 0 else dataset.odom_delta[i - 1])
    online = slam.graph.poses()
    final = slam.graph.batch_optimize()
    odo = [np.asarray(dataset.gt_pose[0], float)]
    p = pose2(dataset.gt_pose[0])
    for d in dataset.odom_delta:
        p = p.compose(pose2(d))
        odo.append(np.array([p.x(), p.y(), p.theta()]))
    return BatSLAMResult(final, online, np.array(odo),
                         np.array([t.anchor_key for t in slam.templates.templates]),
                         list(slam.graph.loops))
