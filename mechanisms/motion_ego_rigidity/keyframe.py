from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np

from mechanisms.motion_ego_rigidity.views import ViewBins, PatchMap, NoveltyLedger


class Birth(Enum):
    ANCHORED = 1
    PROVISIONAL = 2
    UNATTACHED = 3


class Status(Enum):
    ACCEPTED = 1
    REJECTED = 2
    ABSTAINED = 3       # not enough to judge
    REFRESHED_2D = 4    # 2D keyframe refresh; no L5


class Lifecycle:
    def __init__(self, ttl=30):
        self.ttl, self.state, self.parent, self.age = ttl, {}, {}, {}

    def born(self, pid, parent=None):
        if self.state.get(parent) is Birth.ANCHORED:
            self.state[pid], self.parent[pid] = Birth.PROVISIONAL, parent
        else:
            self.state[pid] = Birth.UNATTACHED
        self.age[pid] = 0

    def anchor(self, ids):
        for p in ids:
            if p in self.state:
                self.state[p] = Birth.ANCHORED
                self.parent.pop(p, None)

    def tick(self, seen):
        """Ages unseen places; returns the expired ids."""
        for p in self.age:
            self.age[p] = 0 if p in seen else self.age[p] + 1
        gone = [p for p, a in self.age.items() if a > self.ttl]
        for p in gone:
            del self.state[p], self.age[p]
            self.parent.pop(p, None)
        for child, par in list(self.parent.items()):
            if par not in self.state:
                self.state[child] = Birth.UNATTACHED
                del self.parent[child]
        return gone


class Liveness:
    def __init__(self, max_unattached=0.6, dwell=3, min_pins=4, acquire_frames=90):
        self.max_unattached, self.dwell = max_unattached, dwell
        self.min_pins, self.acquire_frames = min_pins, acquire_frames
        self.reset()

    def reset(self):
        self.had_anchor, self.had_min, self.bad, self.waiting = False, False, 0, 0

    def alive(self):
        self.waiting = 0

    def update(self, n_anchored, n_unattached, n_tracked, failing_frac) -> Optional[str]:
        self.had_anchor |= n_anchored > 0
        self.had_min |= n_anchored >= self.min_pins
        if failing_frac > 0.5:
            return "repeated anchor rejection"
        if not self.had_anchor:
            self.waiting = self.waiting + 1 if n_tracked >= self.min_pins else 0
            return "never acquired" if self.waiting >= self.acquire_frames else None
        why = None
        if self.had_min and n_anchored < self.min_pins:
            why = "anchors lost"
        elif n_tracked == 0:
            why = "nothing tracked"
        elif n_unattached > self.max_unattached * n_tracked:
            why = "mostly unattached"
        self.bad = self.bad + 1 if why else 0
        return why if self.bad >= self.dwell else None


class Drift:
    """Input: obs - rigid prediction from ANCHOR geometry, not post-L2 residuals."""

    def __init__(self, alpha=0.25, min_n=3):
        self.alpha, self.min_n, self.m = alpha, min_n, {}

    def update(self, residual):
        v = []
        for p, r in residual.items():
            if np.all(np.isfinite(r)):
                self.m[p] = (1 - self.alpha) * self.m.get(p, 0) + self.alpha * np.asarray(r, float)
                v.append(np.linalg.norm(self.m[p]))
        return float(np.median(v)) if len(v) >= self.min_n else 0.0

    def forget(self, ids):
        for p in ids:
            self.m.pop(p, None)


class PoseInfo:
    def __init__(self, P0):
        self.L = np.linalg.inv(P0)

    def mi(self, J, sigma):
        if J is None or len(J) == 0:
            return 0.0
        A = np.asarray(J) / sigma
        return 0.5 * float(np.linalg.slogdet(self.L + A.T @ A)[1]
                           - np.linalg.slogdet(self.L)[1])

    def commit(self, J, sigma):
        if J is not None and len(J):
            A = np.asarray(J) / sigma
            self.L = self.L + A.T @ A


@dataclass
class PartObs:
    part_id: str
    info: Dict[str, float]                  # persistent track id -> quality in [0,1]
    residual_px: Dict[str, np.ndarray] = field(default_factory=dict)
    R_cam_part: Optional[np.ndarray] = None
    c_cam: Optional[np.ndarray] = None
    canon: Dict[str, np.ndarray] = field(default_factory=dict)   # id -> part-frame xyz
    parents: Dict[str, str] = field(default_factory=dict)        # newborn -> parent
    J_new: Optional[np.ndarray] = None      # (2m,6)
    parallax_rad: float = 0.0
    ref_dist: Optional[float] = None
    #: [Build S] anchor-predicted residuals for Drift (obs minus the
    #: rigid prediction from anchor geometry -- see Drift).  None
    #: falls back to residual_px (legacy callers/tests).
    drift_residual_px: Optional[Dict[str, np.ndarray]] = None


@dataclass
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()


@dataclass(frozen=True)
class TopDownBelief:
    """[Build Z3] gated top-down object belief (off by default).

    ``active`` is strictly False unless confidence clears the
    runner's threshold (>= 0.6) AND the belief was confirmed within
    the last ``max_stale`` frames (runner decays confidence x0.7 per
    unconfirmed frame).  When inactive, suppression/points/labels
    are sanitized to empty by the runner -- no stale mask persists.
    """
    active: bool = False
    source: str = "abstain"          # "3d_verified"|"2d_common_fate"|"abstain"
    object_id: Optional[str] = None
    confidence: float = 0.0          # [0, 1]
    expected_fg_points: Tuple[Tuple[float, float], ...] = ()
    expected_fg_bbox: Optional[Tuple[float, float, float, float]] = None
    part_labels: Dict[Any, str] = field(default_factory=dict)   # tid -> part_id
    suppress_from_ego: Tuple[Any, ...] = ()                     # object tids


@dataclass
class Ports:
    anchor: Callable        # (PartObs, reasons, allow_3d) -> AnchorResult
    accumulate: Callable    # (part_id, bin_key, {track_id: quality})
    reinit: Callable        # (reason); must also reset the L5 evidence
    # [Build Z hook] opt-in SEPARATE 2D evidence sink (its own
    # Evidence instance); never mixed into 3D ACCEPTED totals.
    accumulate_2d: Optional[Callable] = None


class KeyframeController:
    def __init__(self, ports, sigma_px, patch_radius, P0=None, tau_res=1.0, tau_mi=0.5,
                 min_parallax=np.radians(2), cooldown=3, max_reject=5):
        self.ports, self.sigma = ports, sigma_px
        self.P0 = np.eye(6) if P0 is None else P0
        self.tau_res, self.tau_mi = tau_res, tau_mi
        self.min_parallax, self.cooldown, self.max_reject = min_parallax, cooldown, max_reject
        self.bins, self.patches = ViewBins(), PatchMap(patch_radius)
        self.ledger, self.life, self.live = NoveltyLedger(), Lifecycle(), Liveness()
        self.reset()

    def reset(self):
        for x in (self.bins, self.patches, self.ledger, self.live):
            x.reset()
        self.life = Lifecycle(self.life.ttl)
        self.drift, self.pose, self.wait, self.rejects = {}, {}, {}, {}

    def _patch_info(self, o):
        info, members = {}, {}
        for pid, q in o.info.items():
            if pid in o.canon:
                k = self.patches.key(o.part_id, o.canon[pid])
                if k is not None and np.isfinite(q):
                    info[k] = max(q, info.get(k, 0.0))
                    members.setdefault(k, []).append(pid)
        return info, members

    def step(self, parts):
        tracked = {p for o in parts for p in o.info}
        gone = self.life.tick(tracked)
        for d in self.drift.values():
            d.forget(gone)

        for o in parts:
            p = o.part_id
            for pid in o.info:
                if pid not in self.life.state:
                    self.life.born(pid, o.parents.get(pid))
            key, settled = None, False
            if o.R_cam_part is not None and o.c_cam is not None:
                key, settled = self.bins.observe(p, o.R_cam_part, o.c_cam, o.ref_dist)
            drift = self.drift.setdefault(p, Drift())
            pose = self.pose.setdefault(p, PoseInfo(self.P0))
            info, members = self._patch_info(o)
            novel = self.ledger.novel(p, key, info) if settled else set()

            reasons = []
            _dres = getattr(o, "drift_residual_px", None)
            if drift.update(_dres if _dres is not None
                            else o.residual_px) >= self.tau_res * self.sigma:
                reasons.append("drift")
            if pose.mi(o.J_new, self.sigma) >= self.tau_mi:
                reasons.append("information")
            if novel:
                reasons.append("novel_view")
            if self.wait.get(p, 0) > 0:
                self.wait[p] -= 1
                continue
            if not reasons:
                continue

            res = self.ports.anchor(o, reasons, o.parallax_rad >= self.min_parallax)
            if res.status is Status.ACCEPTED:
                self.rejects[p] = 0
                self.life.anchor(res.anchored_ids)
                drift.m.clear()
                pose.commit(o.J_new, self.sigma)
                if novel:
                    ids = {i: o.info[i] for k in novel for i in members[k]}
                    self.ports.accumulate(p, key, ids)
                    self.ledger.commit(p, key, info, novel)
            elif res.status is Status.REFRESHED_2D:
                drift.m.clear()
                self.live.alive()
                # [Build Z hook] opt-in 2D sink: log novel-view info
                # WITHOUT ledger/pose commit, so a later 3D anchor
                # may still count this view.  The same view may be
                # logged repeatedly -- treat as a log, not evidence.
                if novel and self.ports.accumulate_2d:
                    self.ports.accumulate_2d(
                        p, key, {i: o.info[i] for k in novel for i in members[k]})
            else:
                self.wait[p] = self.cooldown
                if res.status is Status.REJECTED:
                    self.rejects[p] = self.rejects.get(p, 0) + 1

        st = [self.life.state[i] for i in tracked]
        failing = sum(len(o.info) for o in parts
                      if self.rejects.get(o.part_id, 0) >= self.max_reject)
        why = self.live.update(st.count(Birth.ANCHORED), st.count(Birth.UNATTACHED),
                               len(tracked), failing / max(len(tracked), 1))
        if why:
            self.reset()
            self.ports.reinit(why)
        return why