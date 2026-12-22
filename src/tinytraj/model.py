"""Cubic landmark features, leave-one-out blending and low-rank regression."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


def lift(z):
    a, b = z[..., 0], z[..., 1]
    return np.stack(
        [
            a,
            b,
            0.45 * a * a,
            0.45 * a * b,
            0.45 * b * b,
            0.12 * a**3,
            0.12 * a * a * b,
            0.12 * a * b * b,
            0.12 * b**3,
        ],
        -1,
    )


def design(x, loc, scale):
    z = (x - loc) / scale
    return np.concatenate(
        [np.ones((len(x), 1)), lift(z.reshape(len(x), -1, 2)).reshape(len(x), -1)], 1
    )


def regress(x, y, alpha):
    loc = x.mean(0)
    scale = x.std(0).clip(1e-3)
    f = design(x, loc, scale)
    mat = f.T @ f
    inv = np.linalg.solve(mat + np.diag([0] + [alpha] * (len(mat) - 1)), f.T)
    w = inv @ y
    residual = (f @ w - y) / (np.maximum(1 - (f * inv.T).sum(1, keepdims=True), 1e-12))
    return w, loc, scale, residual


def _fit_head(x, y, alpha, rank, blend):
    # Per-joint movement functions. Compete a local and a global polynomial
    # with analytic leave-one-demonstration-out prediction, then factorize.
    Y = y.reshape(len(y), -1)
    w, loc, scale, err = regress(x, Y, alpha)
    if blend and x.shape[1] > 2:
        options = [(w, err)]
        for j in range(x.shape[1] // 2):
            sl = slice(j * 2, j * 2 + 2)
            a, _, _, e = regress(x[:, sl], Y, alpha)
            wm = np.zeros_like(w)
            wm[0] = a[0]
            wm[1 + j * 9 : 1 + (j + 1) * 9] = a[1:]
            options.append((wm, e))
        # Share the gate across all action channels, smoothly across neighbours.
        cost = np.array([np.mean(e.reshape(y.shape) ** 2, (0, 2)) for _, e in options])
        costs = np.array(
            [np.convolve(c, [0.1, 0.2, 0.4, 0.2, 0.1], mode="full")[2:-2] for c in cost]
        )
        v = 1 / (costs + 1e-11) ** 2
        weights = np.repeat(v / v.sum(0), y.shape[-1], axis=1)
        w = sum(g[None] * a for g, (a, e) in zip(weights, options))
    bias = w[0].copy()
    w[0] = 0.0
    u, s, v = np.linalg.svd(w, full_matrices=False)
    return dict(
        loc=loc, scale=scale, up=u[:, :rank] * s[:rank], down=v[:rank], bias=bias
    )


@dataclass(frozen=True)
class TrajectoryModel:
    """A fitted model for one task and a fixed action horizon."""

    loc: np.ndarray
    scale: np.ndarray
    up: np.ndarray
    down: np.ndarray
    bias: np.ndarray
    action_dim: int

    def __post_init__(self):
        if (
            self.loc.ndim != 1
            or not self.loc.size
            or self.loc.size % 2
            or self.scale.shape != self.loc.shape
            or np.any(self.scale <= 0)
            or self.up.ndim != 2
            or self.up.shape[0] != 1 + 9 * self.n_points
            or not self.up.shape[1]
            or self.bias.ndim != 1
            or self.down.shape != (self.up.shape[1], self.bias.size)
            or not isinstance(self.action_dim, (int, np.integer))
            or self.action_dim < 1
            or not self.bias.size
            or self.bias.size % self.action_dim
            or not all(np.isfinite(a).all() for a in self.weights().values())
        ):
            raise ValueError("Invalid trajectory parameters")

    @property
    def n_points(self):
        return self.loc.size // 2

    @property
    def horizon(self):
        return self.bias.size // self.action_dim

    def weights(self):
        return {k: getattr(self, k) for k in ("loc", "scale", "up", "down", "bias")}

    def predict(self, points):
        """Map one ordered array of shape (K, 2) to (time, action_dim)."""
        x = np.asarray(points, dtype=float)
        if x.shape != (self.n_points, 2) or not np.isfinite(x).all():
            raise ValueError(f"Expected {self.n_points} finite (x, y) landmarks")
        z = design(x.reshape(1, -1), self.loc, self.scale)
        y = (z @ self.up) @ self.down + self.bias
        if not np.isfinite(y).all():
            raise ValueError("Prediction overflow")
        return y.reshape(-1, self.action_dim)

    def save(self, path):
        with Path(path).open("wb") as f:
            np.savez(f, version=1, action_dim=self.action_dim, **self.weights())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if f["version"].item() != 1:
                raise ValueError("Unsupported model format")
            return cls(
                **{k: f[k] for k in ("loc", "scale", "up", "down", "bias")},
                action_dim=f["action_dim"].item(),
            )


def fit(points, actions, *, rank=16, alpha=0.008, blend=True):
    """Fit ordered (N,K,2) landmarks to time-aligned (N,T,D) action sequences."""
    x = np.asarray(points, dtype=float)
    y = np.asarray(actions, dtype=float)
    if x.ndim != 3 or x.shape[-1] != 2 or not x.size or len(x) < 2:
        raise ValueError("Expected points (N,K,2), N >= 2 and K >= 1")
    if y.ndim != 3 or not y.size or len(x) != len(y):
        raise ValueError("Expected matching actions (N,T,D)")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite training data")
    if (
        not np.isfinite(alpha)
        or alpha <= 0
        or not isinstance(rank, (int, np.integer))
        or rank < 1
    ):
        raise ValueError("alpha and integer rank must be positive")
    weights = _fit_head(x.reshape(len(x), -1), y, alpha, rank, blend)
    return TrajectoryModel(**weights, action_dim=y.shape[2])
