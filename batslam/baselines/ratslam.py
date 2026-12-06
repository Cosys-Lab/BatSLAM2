"""RatSLAM, the back-end of the original BatSLAM (Steckel and Peremans 2013).

A port of OpenRatSLAM (Ball et al. 2013) with its default network parameters:

  * local view cells: the current view is compared with all view templates; the best one is
    active when its similarity reaches ``vt_threshold``, otherwise a new template is created;
  * pose cells: a (x, y, theta) continuous attractor network with wrap-around, updated per pulse by
    view-cell injection, local excitation and inhibition, global inhibition, normalisation and path
    integration of the odometry;
  * experience map: an experience is a (view template, pose-cell position) pair; a new one is
    created when no experience of the active template lies within ``exp_delta_pc`` cells of the
    pose-cell peak, and the robot jumps to an existing one otherwise. Every transition adds a link
    with the odometry since the last experience, and the map is relaxed after every pulse.

The robot pose at every pulse is its experience plus the odometry since then (both in the final
experience map). A jump to an experience created more than ``exclude_recent_m`` of travel earlier
is a loop closure, reported as a link between the current pulse and the pulse of that experience.

Two matchers: ``"pearson"`` (the BatSLAM 2.0 similarity, with range-shift search) and ``"cosine"``
(the original BatSLAM: Euclidean distance between unit-energy views, without range shift, written as
the cosine similarity).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve

from ..config import BatSLAMConfig
from ..slam import BatSLAMResult
from ..views.templates import TemplateStore


@dataclass
class RatSLAMConfig:
    matcher: str = "pearson"         # "pearson" | "cosine" (original BatSLAM)
    vt_threshold: float = 0.80       # similarity needed to re-activate a view template
    # pose cells (OpenRatSLAM defaults)
    pc_dim_xy: int = 21
    pc_dim_th: int = 36
    pc_w_e_dim: int = 7
    pc_w_e_var: float = 1.0
    pc_w_i_dim: int = 5
    pc_w_i_var: float = 2.0
    pc_global_inhib: float = 0.00002
    pc_vt_inject_energy: float = 0.1
    pc_cell_size_m: float = 0.25     # metres per pose cell
    pc_cells_to_avg: int = 3
    vt_active_decay: float = 1.0
    vt_global_decay: float = 0.1
    # experience map
    exp_delta_pc: float = 1.0        # cells
    exp_loops: int = 50              # relaxation iterations per pulse
    exp_correction: float = 0.5
    exclude_recent_m: float = 6.0    # a jump further back than this is a loop closure


def _weights(dim: int, var: float) -> np.ndarray:
    c = dim // 2
    g = np.arange(dim) - c
    w = np.exp(-(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) / (2 * var ** 2))
    return w / w.sum()


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class _CosineStore:
    """Unit-energy views compared by their dot product (no mean removal, no range shift)."""

    def __init__(self, dim: int):
        self.buf = np.zeros((256, dim), np.float32)
        self.n = 0

    def similarities(self, v: np.ndarray) -> np.ndarray:
        x = v.reshape(-1).astype(np.float32)
        x /= max(np.linalg.norm(x), 1e-12)
        return self.buf[: self.n] @ x

    def add(self, v: np.ndarray) -> None:
        if self.n == len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros_like(self.buf)])
        x = v.reshape(-1).astype(np.float32)
        self.buf[self.n] = x / max(np.linalg.norm(x), 1e-12)
        self.n += 1


class PoseCells:
    def __init__(self, c: RatSLAMConfig, theta0: float):
        self.c = c
        self.P = np.zeros((c.pc_dim_xy, c.pc_dim_xy, c.pc_dim_th))
        self.we = _weights(c.pc_w_e_dim, c.pc_w_e_var)
        self.wi = _weights(c.pc_w_i_dim, c.pc_w_i_var)
        self.dth = 2 * np.pi / c.pc_dim_th
        k = c.pc_dim_xy // 2
        self.P[k, k, int(round((theta0 % (2 * np.pi)) / self.dth)) % c.pc_dim_th] = 1.0
        self.best = self._find_best()

    def inject(self, pc, energy: float) -> None:
        i = np.round(pc).astype(int)
        self.P[i[0] % self.P.shape[0], i[1] % self.P.shape[1], i[2] % self.P.shape[2]] += energy

    @staticmethod
    def _shift(a: np.ndarray, sx: float, sy: float) -> np.ndarray:
        """Shift a 2D layer by (sx, sy) cells with bilinear interpolation and wrap-around."""
        ix, iy = int(np.floor(sx)), int(np.floor(sy))
        fx, fy = sx - ix, sy - iy
        r = np.roll(a, (ix, iy), axis=(0, 1))
        return ((1 - fx) * (1 - fy) * r + fx * (1 - fy) * np.roll(r, 1, 0)
                + (1 - fx) * fy * np.roll(r, 1, 1) + fx * fy * np.roll(np.roll(r, 1, 0), 1, 1))

    def step(self, vtrans: float, vrot: float) -> None:
        c = self.c
        P = convolve(self.P, self.we, mode="wrap")
        P = P - convolve(P, self.wi, mode="wrap")
        P = np.where(P >= c.pc_global_inhib, P - c.pc_global_inhib, 0.0)
        P /= max(P.sum(), 1e-300)
        # path integration: translate every heading layer along its heading, then rotate
        d = vtrans / c.pc_cell_size_m
        for k in range(c.pc_dim_th):
            th = k * self.dth
            P[:, :, k] = self._shift(P[:, :, k], d * np.cos(th), d * np.sin(th))
        s = vrot / self.dth
        i = int(np.floor(s))
        f = s - i
        P = (1 - f) * np.roll(P, i, axis=2) + f * np.roll(P, i + 1, axis=2)
        self.P = P
        self.best = self._find_best()

    def _find_best(self) -> np.ndarray:
        """Peak of the activity, refined by a circular mean over +-cells_to_avg around it."""
        c = self.c
        i = np.unravel_index(np.argmax(self.P), self.P.shape)
        out = []
        for ax, n in enumerate(self.P.shape):
            prof = self.P.sum(axis=tuple(a for a in range(3) if a != ax))
            idx = (np.arange(i[ax] - c.pc_cells_to_avg, i[ax] + c.pc_cells_to_avg + 1)) % n
            ang = idx * 2 * np.pi / n
            w = prof[idx]
            m = np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum())
            out.append((m % (2 * np.pi)) * n / (2 * np.pi))
        return np.array(out)

    def delta(self, a, b) -> float:
        d = np.abs(np.asarray(a) - np.asarray(b))
        n = np.array(self.P.shape, float)
        d = np.minimum(d, n - d)
        return float(np.sqrt((d ** 2).sum()))


class RatSLAM:
    def __init__(self, cfg: BatSLAMConfig, rcfg: RatSLAMConfig, descriptor_shape, range_bin: float,
                 initial_pose=(0.0, 0.0, 0.0)):
        self.c = rcfg
        if rcfg.matcher == "pearson":
            tcfg = BatSLAMConfig.from_dict({"templates": {"max_shift_bins": cfg.templates.max_shift_bins}}).templates
            self.vt = TemplateStore(tcfg, descriptor_shape, range_bin)
        else:
            self.vt = _CosineStore(int(np.prod(descriptor_shape)))
        self.vt_pc: list[np.ndarray] = []      # pose-cell position of every view template
        self.vt_decay: list[float] = []
        self.vt_exps: list[list[int]] = []     # experiences of every view template
        self.pc = PoseCells(rcfg, initial_pose[2])
        # experience map
        self.ex = np.zeros((0, 3))             # x, y, theta
        self.ex_vt: list[int] = []
        self.ex_pc: list[np.ndarray] = []
        self.ex_key: list[int] = []
        self.links: list[tuple[int, int, float, float, float]] = []   # (from, to, d, heading, facing)
        self._linked: set[tuple[int, int]] = set()
        self.cur = -1
        self.initial = np.array(initial_pose, float)
        self.rel = np.zeros(3)                 # robot pose in the frame of the current experience
        self.track: list[tuple[int, np.ndarray]] = []   # per pulse: (experience, pose in its frame)
        self.loops: list[tuple[int, int]] = []          # (query pulse, anchor pulse)
        self.s: list[float] = []

    # ---------------------------------------------------------------- views
    def _view(self, view: np.ndarray) -> tuple[int, bool]:
        n = len(self.vt_pc)
        if n:
            sim = self.vt.similarities(view)
            sim = sim[0] if isinstance(sim, tuple) else sim
            j = int(np.argmax(sim))
            if sim[j] >= self.c.vt_threshold:
                return j, False
        if isinstance(self.vt, TemplateStore):
            self.vt.add(len(self.s) - 1, view, self.s[-1])
        else:
            self.vt.add(view)
        self.vt_pc.append(self.pc.best.copy())
        self.vt_decay.append(self.c.vt_active_decay)
        self.vt_exps.append([])
        return n, True

    # ----------------------------------------------------------- experiences
    def _new_exp(self, vt: int, key: int, pose) -> int:
        self.ex = np.vstack([self.ex, np.asarray(pose, float)])
        self.ex_vt.append(vt)
        self.ex_pc.append(self.pc.best.copy())
        self.ex_key.append(key)
        self.vt_exps[vt].append(len(self.ex) - 1)
        return len(self.ex) - 1

    def _link_odometry(self, a: int, b: int) -> None:
        """Link a -> b with the odometry since a (self.rel: the robot pose in the frame of a)."""
        if a < 0 or (a, b) in self._linked or (b, a) in self._linked:
            return
        r = self.rel
        self.links.append((a, b, float(np.hypot(r[0], r[1])), float(np.arctan2(r[1], r[0])), float(r[2])))
        self._linked.add((a, b))

    def _world(self) -> np.ndarray:
        """World pose of the robot: its experience composed with self.rel."""
        e, r = self.ex[self.cur], self.rel
        c, s = np.cos(e[2]), np.sin(e[2])
        return np.array([e[0] + c * r[0] - s * r[1], e[1] + s * r[0] + c * r[1], float(_wrap(e[2] + r[2]))])

    def _relax(self) -> None:
        if not self.links:
            return
        L = np.array(self.links)
        a, b = L[:, 0].astype(int), L[:, 1].astype(int)
        d, h, f = L[:, 2], L[:, 3], L[:, 4]
        n = len(self.ex)
        deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        deg = np.maximum(deg, 1)[:, None]
        E = self.ex
        for _ in range(self.c.exp_loops):
            lx = E[a, 0] + d * np.cos(E[a, 2] + h)
            ly = E[a, 1] + d * np.sin(E[a, 2] + h)
            lth = E[a, 2] + f
            e = np.stack([lx - E[b, 0], ly - E[b, 1], _wrap(lth - E[b, 2])], axis=1) * self.c.exp_correction
            corr = np.zeros_like(E)
            np.add.at(corr, a, -e)
            np.add.at(corr, b, e)
            corr[0] = 0.0                # the first experience stays at the start pose (the map frame)
            E = E + corr / deg
            E[:, 2] = _wrap(E[:, 2])
        self.ex = E

    # ------------------------------------------------------------------ step
    def process(self, view: np.ndarray, odom_delta=None) -> None:
        key = len(self.s)
        if odom_delta is None:
            self.s.append(0.0)
            vtrans = vrot = 0.0
        else:
            dx, dy, dth = (float(v) for v in odom_delta)
            self.s.append(self.s[-1] + float(np.hypot(dx, dy)))
            c, s = np.cos(self.rel[2]), np.sin(self.rel[2])
            self.rel = np.array([self.rel[0] + c * dx - s * dy, self.rel[1] + s * dx + c * dy,
                                 float(_wrap(self.rel[2] + dth))])
            vtrans, vrot = float(np.hypot(dx, dy)) * np.sign(dx if dx != 0 else 1.0), dth
        vt, new = self._view(view)
        # view-cell injection (decaying with repeated activation)
        self.vt_decay = [max(v - self.c.vt_global_decay, 0.0) for v in self.vt_decay]
        if not new:
            self.vt_decay[vt] += self.c.vt_active_decay
            energy = self.c.pc_vt_inject_energy / 30.0 * (30.0 - np.exp(1.2 * self.vt_decay[vt]))
            if energy > 0:
                self.pc.inject(self.vt_pc[vt], energy)
        self.pc.step(vtrans, vrot)
        # experience map
        best = self.pc.best
        if self.cur < 0:
            self.cur = self._new_exp(vt, key, self.initial)
        elif vt != self.ex_vt[self.cur] or self.pc.delta(best, self.ex_pc[self.cur]) > self.c.exp_delta_pc:
            cand = self.vt_exps[vt]
            dm = [self.pc.delta(best, self.ex_pc[e]) for e in cand]
            if cand and min(dm) < self.c.exp_delta_pc:
                tgt = cand[int(np.argmin(dm))]
                if tgt != self.cur:
                    self._link_odometry(self.cur, tgt)
                    if self.s[key] - self.s[self.ex_key[tgt]] > self.c.exclude_recent_m:
                        self.loops.append((key, self.ex_key[tgt]))
                    self.cur = tgt
                    self.rel = np.zeros(3)
            else:
                prev = self.cur
                self.cur = self._new_exp(vt, key, self._world())
                self._link_odometry(prev, self.cur)
                self.rel = np.zeros(3)
        self._relax()
        self.track.append((self.cur, self.rel.copy()))

    def poses(self) -> np.ndarray:
        out = np.zeros((len(self.track), 3))
        for i, (k, r) in enumerate(self.track):
            e = self.ex[k]
            c, s = np.cos(e[2]), np.sin(e[2])
            out[i] = [e[0] + c * r[0] - s * r[1], e[1] + s * r[0] + c * r[1], _wrap(e[2] + r[2])]
        return out


@dataclass
class _Link:
    query_key: int
    anchor_key: int
    hypothesis_id: int
    measured: tuple = (0.0, 0.0, 0.0)
    similarity: float = float("nan")
    status: str = "active"


def run(dataset, descriptors: np.ndarray, cfg: BatSLAMConfig, range_bin: float,
        rcfg: RatSLAMConfig | None = None) -> BatSLAMResult:
    rcfg = rcfg or RatSLAMConfig()
    slam = RatSLAM(cfg, rcfg, descriptors.shape[1:], range_bin, tuple(dataset.gt_pose[0]))
    for i in range(dataset.n):
        slam.process(descriptors[i], None if i == 0 else dataset.odom_delta[i - 1])
    P = slam.poses()
    odo = [np.asarray(dataset.gt_pose[0], float)]
    for dx, dy, dth in dataset.odom_delta:
        x, y, th = odo[-1]
        c, s = np.cos(th), np.sin(th)
        odo.append(np.array([x + c * dx - s * dy, y + s * dx + c * dy, _wrap(th + dth)]))
    loops = [_Link(q, a, i) for i, (q, a) in enumerate(slam.loops)]
    return BatSLAMResult(P, P, np.array(odo), np.array(slam.ex_key), loops)
