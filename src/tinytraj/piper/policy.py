"""Task-specific right-arm policy using only RGB and proprioception."""

import numpy as np
from ..model import TrajectoryModel
from ..servo import WristCorrection
from .vision import cup_tokens, bottle_pixels, wrist_features

TASKS = ("cup_nest", "cup_pyramid", "bottle_upright")
STRIDE = 8


def check_rgb(image):
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB (480,640,3)")


def check_state(q):
    q = np.asarray(q)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite right-arm values")
    return q


class PiperPolicy:
    """Load a five-head PiPER checkpoint. Each call returns eight actions."""

    def __init__(self, path, task):
        with np.load(path, allow_pickle=False) as ck:
            self.w = {k: ck[k] for k in ck}
        self.task = TASKS.index(task)
        self.bottle = self.task == 2
        self.t = None
        self.models = [
            TrajectoryModel(
                **{
                    k: self.w[f"{i}_{k}"]
                    for k in ("loc", "scale", "up", "down", "bias")
                },
                action_dim=7,
            )
            for i in range(5)
        ]
        if (
            any(
                (m.horizon, m.n_points) != ((209, 3) if i < 2 else (140, 1))
                for i, m in enumerate(self.models)
            )
            or self.w["initial"].shape != (10,)
            or self.w["servo"].shape != (2, 2, 2)
            or self.w["gates"].shape != (2, 2, 2)
            or not all(np.isfinite(v).all() for v in self.w.values())
        ):
            raise ValueError("Invalid PiPER checkpoint")

    def decode(self, head, tokens):
        return self.models[head].predict(tokens.reshape(-1, 2))

    def reset(self, high, q):
        self.t = None
        check_rgb(high)
        q = check_state(q)
        self.t = 0
        self.valid = True
        self.angle = 0.0
        self.corrected = 0
        self.home = q.copy()
        self.head = self.task
        if self.bottle:
            try:
                base, u, c, n = bottle_pixels(high)
                self.tokens = base
                self.head = 2 + int(c.argmax())
                self.conf = c.max()
                self.valid = bool(n >= 12 and np.isfinite(base).all())
            except (ValueError, IndexError):
                self.valid = False
        else:
            pts = cup_tokens(high)
            self.valid = len(pts) == 3
            self.tokens = np.array([p[0] for p in pts]).flatten()
        if self.valid:
            self.plan = self.decode(self.head, self.tokens)
            if self.bottle:
                self.plan[:10, :6] += (
                    self.w["initial"][:, None] * (q[:6] - self.plan[0, :6])[None]
                )
            self.valid = (
                np.isfinite(self.plan).all() and np.abs(self.plan[:, :6]).max() < 3.2
            )
        if not self.valid:
            self.plan = np.tile(q, (140 if self.bottle else 209, 1))

    def infer(self, wrist, q):
        if self.t is None:
            raise RuntimeError("Call reset before inference")
        if self.t >= len(self.plan):
            raise StopIteration
        check_rgb(wrist)
        q = check_state(q)
        t = self.t
        a = self.plan[t : t + STRIDE].copy()
        if len(a) < STRIDE:
            a = np.pad(a, ((0, STRIDE - len(a)), (0, 0)), mode="edge")
        if self.valid:
            center, colors = wrist_features(wrist, self.bottle)
            if (
                self.bottle
                and t == 8
                and colors.max() > 250
                and 2 + colors.argmax() != self.head
            ):
                self.head = 2 + int(colors.argmax())
                updated = self.decode(self.head, self.tokens)
                alpha = np.minimum(np.arange(1, 1 + len(updated) - t) / 6, 1)[:, None]
                self.plan[t:] += alpha * (updated[t:] - self.plan[t:])
                a = self.plan[t : t + STRIDE].copy()
            # Only servo while approaching a grasp. Fade before the placement.
            for slot, (start, end) in enumerate(self.w["gates"][int(self.bottle)]):
                if start < 0 or t < start or t >= end:
                    continue
                slope, bias = self.w["servo"][int(self.bottle), slot]
                servo = WristCorrection(slope, bias, 0.065 if self.bottle else 0.006)
                if t == start:
                    self.angle = 0.0
                    if np.isfinite(center) and 35 < center < 165:
                        self.angle = servo.offset(center, q, self.plan[t + 6])
                        self.corrected += 1
                a = servo.apply(a, self.angle, step=t, start=start, end=end)
        self.t += STRIDE
        if a.shape != (STRIDE, 7) or not np.isfinite(a).all():
            raise ValueError("Invalid predicted chunk")
        return a.astype("f")
