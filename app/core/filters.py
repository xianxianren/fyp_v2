"""1-Euro Low-Pass Adaptive Filters for jitter-free gaze cones and head origins.

Reference: Casiez, Roussel, Vogel (CHI 2012), '1 Euro Filter: A Simple Speed-based Low-pass Filter
for Noisy Input in Interactive Systems'.
"""

from __future__ import annotations

import math


def _smoothing_factor(dt: float, cutoff_hz: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class OneEuroFilter1D:
    """Adaptive speed-aware 1D low-pass filter."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def update(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x
        dt = max(t - self._t_prev, 1e-3)
        self._t_prev = t

        dx = (x - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class OneEuroPoint2D:
    """2D coordinate 1-Euro filter for gaze origin and palm tracking."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.03, d_cutoff: float = 1.0) -> None:
        self._fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def update(self, x: float, y: float, t: float) -> tuple[float, float]:
        return (self._fx.update(x, t), self._fy.update(y, t))


class OneEuroAngleRad:
    """Circular 1-Euro filter handling -pi <-> +pi wrap-around seamlessly."""

    def __init__(self, min_cutoff: float = 1.1, beta: float = 0.25, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._theta_prev: float | None = None
        self._dtheta_prev: float = 0.0
        self._t_prev: float | None = None

    def update(self, theta: float, t: float) -> float:
        if self._theta_prev is None or self._t_prev is None:
            self._theta_prev = theta
            self._t_prev = t
            return theta
        dt = max(t - self._t_prev, 1e-3)
        self._t_prev = t

        diff = math.atan2(math.sin(theta - self._theta_prev), math.cos(theta - self._theta_prev))
        dtheta = diff / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dtheta_hat = a_d * dtheta + (1.0 - a_d) * self._dtheta_prev

        cutoff = self.min_cutoff + self.beta * abs(dtheta_hat)
        a = _smoothing_factor(dt, cutoff)
        unwrapped = self._theta_prev + a * diff
        theta_hat = math.atan2(math.sin(unwrapped), math.cos(unwrapped))

        self._theta_prev = theta_hat
        self._dtheta_prev = dtheta_hat
        return theta_hat


class OneEuroVector3D:
    """Singularity-free 3D unit vector 1-Euro filter for smooth rotation across the Z-axis."""

    def __init__(self, min_cutoff: float = 1.3, beta: float = 0.12, d_cutoff: float = 1.0) -> None:
        self._fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fz = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def update(self, gx: float, gy: float, gz: float, t: float) -> tuple[float, float, float]:
        sx = self._fx.update(gx, t)
        sy = self._fy.update(gy, t)
        sz = self._fz.update(gz, t)
        norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        if norm <= 1e-6:
            return (0.0, 0.0, 1.0)
        return (sx / norm, sy / norm, sz / norm)
