import numpy as np


def _sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = i * np.pi * (3 - 5 ** 0.5)
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


class ViewBins:
    """Part-relative (direction, log distance) bins with margin and dwell."""

    def __init__(self, n_dirs=42, z_width=0.25, angle_margin=np.radians(6),
                 z_margin=0.25, dwell=3):
        self.dirs = _sphere(n_dirs)
        self.z_width, self.angle_margin = z_width, angle_margin
        self.z_margin, self.dwell = z_margin, dwell
        self._s = {}

    def observe(self, part, R_cam_part, c_cam, ref_dist=None):
        """Returns (key, settled). Pass the enrollment distance as ref_dist
        if keys must be comparable across sequences."""
        R, c = np.asarray(R_cam_part, float), np.asarray(c_cam, float)
        dist = np.linalg.norm(c)
        if not (np.isfinite(R).all() and np.isfinite(dist) and dist > 1e-9):
            return None, False
        s = self._s.get(part)
        #: [Build Q guard] explicit-None test, not truthiness:
        #: ref_dist=0.0 is a degenerate reference, not "missing".
        z0 = s["z0"] if s else (ref_dist if ref_dist is not None else dist)
        if not (np.isfinite(z0) and z0 > 0):
            return None, False
        ang = np.arccos(np.clip(self.dirs @ (-R.T @ c / dist), -1, 1))
        d = int(np.argmin(ang))
        u = np.log2(dist / z0) / self.z_width
        z = int(np.floor(u + 0.5))
        if s is None:
            self._s[part] = dict(z0=z0, key=(d, z), n=0)
            return (d, z), True
        kd, kz = s["key"]
        if ang[kd] - ang[d] <= self.angle_margin:
            d = kd
        if abs(u - kz) <= 0.5 + self.z_margin:
            z = kz
        if (d, z) == s["key"]:
            s["n"] = 0
            return s["key"], True
        s["n"] += 1                  # frames outside the key, not frames in one new bin
        if s["n"] >= self.dwell:
            s["key"], s["n"] = (d, z), 0
            return s["key"], True
        return s["key"], False

    def reset(self):
        self._s.clear()


class PatchMap:
    """Stable surface patches in the part frame; survives place-ID churn."""

    def __init__(self, radius):
        self.radius, self._c = radius, {}

    def key(self, part, x):
        x = np.asarray(x, float)
        if not np.isfinite(x).all():
            return None
        centres = self._c.setdefault(part, [])
        if centres:
            d = np.linalg.norm(np.stack(centres) - x, axis=1)
            if d.min() <= self.radius:
                return int(d.argmin())
        centres.append(x)
        return len(centres) - 1

    def reset(self):
        self._c.clear()


class NoveltyLedger:
    """Per-(part, bin) patch information; top-k so large parts don't dilute."""

    def __init__(self, tau=0.25, prior=1.0, top_k=4):
        self.tau, self.prior, self.top_k, self._F = tau, prior, top_k, {}

    def gains(self, part, key, info):
        F = self._F.get((part, key), {})
        return {p: 0.5 * np.log1p(v / (self.prior + F.get(p, 0.0)))
                for p, v in info.items() if np.isfinite(v) and v > 0}

    def novel(self, part, key, info):
        """Patches to count now, or an empty set."""
        g = self.gains(part, key, info)
        top = sorted(g.values(), reverse=True)[:self.top_k]
        if not top or np.mean(top) < self.tau:
            return set()
        return {p for p, v in g.items() if v >= self.tau}

    def commit(self, part, key, info, patches):
        F = self._F.setdefault((part, key), {})
        for p in patches:
            F[p] = F.get(p, 0.0) + info[p]

    def reset(self):
        self._F.clear()