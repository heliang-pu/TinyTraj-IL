"""One visual correction for one action channel at a specified time."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WristCorrection:
    slope: float
    center: float
    limit: float
    channel: int = 0

    def __post_init__(self):
        if (
            not np.isfinite([self.slope, self.center, self.limit]).all()
            or self.limit <= 0
            or not isinstance(self.channel, (int, np.integer))
            or self.channel < 0
        ):
            raise ValueError("Invalid correction parameters")

    @classmethod
    def fit(cls, pixels, deltas, aligned_pixels, *, limit, channel=0):
        """Learn joint change per pixel. Supply a separate set of aligned centers."""
        x, y, c = (np.asarray(v, dtype=float) for v in (pixels, deltas, aligned_pixels))
        if (
            x.ndim != 1
            or x.shape != y.shape
            or x.size < 2
            or np.ptp(x) < 1e-8
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or c.ndim != 1
            or not np.isfinite(c).any()
        ):
            raise ValueError("Need distinct pixel samples and finite calibration data")
        return cls(np.polyfit(x, y, 1)[0], np.median(c[np.isfinite(c)]), limit, channel)

    def offset(self, pixel, measured, planned):
        """Compare the visually corrected target with the nominal future joint."""
        if not np.isfinite(pixel):
            return 0.0
        desired = measured[self.channel] + self.slope * (pixel - self.center)
        diff = desired - planned[self.channel]
        if not np.isfinite(diff):
            raise ValueError("Non-finite joint input")
        return float(np.clip(diff, -self.limit, self.limit))

    def apply(self, chunk, offset, *, step, start, end, rise=5, fade=9):
        """Return a corrected copy. The correction decays before the end of the window."""
        if start >= end or min(rise, fade) <= 0 or not np.isfinite(offset):
            raise ValueError("Invalid time window or offset")
        a = np.array(chunk, dtype=float, copy=True)
        if a.ndim != 2 or self.channel >= a.shape[1]:
            raise ValueError(
                "Expected a time by action array containing the selected channel"
            )
        t = step + np.arange(len(a))
        weight = np.clip((t - start + 1) / rise, 0, 1) * np.clip((end - t) / fade, 0, 1)
        a[:, self.channel] += np.clip(offset, -self.limit, self.limit) * weight
        return a
