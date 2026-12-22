"""Train from a manifest of episode directories, without a simulator dependency."""

from pathlib import Path
import json
import numpy as np
import cv2
from .. import fit, WristCorrection
from .vision import cup_tokens, bottle_pixels, wrist_features
from .policy import TASKS, check_rgb


def _examples(manifest):
    path = Path(manifest)
    seen = set()
    for r in json.loads(path.read_text()):
        if r.get("split") != "train":
            raise ValueError("Pass a training-only manifest")
        task = TASKS.index(r["task"])
        root = (path.parent / r["path"]).resolve()
        if root in seen:
            raise ValueError("Duplicate episode")
        seen.add(root)
        img = cv2.imread(str(path.parent / r["high"]))
        if img is None:
            raise ValueError("Missing overhead RGB")
        high = img[:, :, ::-1]
        check_rgb(high)
        q = np.load(root / "prop.npy", allow_pickle=False)
        a = np.load(root / "action.npy", allow_pickle=False)
        w = np.load(root / "right_wrist.npy", allow_pickle=False, mmap_mode="r")
        n = len(a)
        if (
            a.shape != (n, 7)
            or not (31 <= n <= 140 if task == 2 else n == 209)
            or q.ndim != 2
            or len(q) != n
            or q.shape[1] < 6
            or w.ndim != 4
            or len(w) != n
            or w.shape[-1] != 3
            or w.dtype != np.uint8
            or not np.isfinite(q[:, :6]).all()
        ):
            raise ValueError(f"Invalid trajectory in {root.name}")
        yield task, high, q, a, w


def train(manifest, output):
    """Fit all five heads and wrist corrections from training episodes."""
    gates = np.array([[[16, 51], [112, 147]], [[8, 110], [-1, -1]]])
    # kind, gate, observation interval and future joint sample
    windows = [(0, 0, 7, 10, 30), (0, 1, 102, 106, 124), (1, 0, 5, 9, 30)]
    samples = [([], [], []) for _ in windows]
    data = [[] for _ in range(5)]
    initial = []
    for task, high, q, a, w in _examples(manifest):
        bottle = task == 2
        for (kind, slot, start, stop, goal), (xs, ys, centers) in zip(windows, samples):
            if bottle != kind:
                continue
            for t in range(start, stop):
                center, _ = wrist_features(w[t], kind)
                if 55 < center < 143:
                    xs.append(center)
                    ys.append(a[goal, 0] - q[t, 0])
            centers.append(wrist_features(w[gates[kind, slot, 0]], kind)[0])
        if bottle:
            base, _, color, count = bottle_pixels(high)
            if count < 12:
                raise ValueError("Ambiguous bottle base")
            _, votes = wrist_features(w[8], True)
            head = 2 + int((votes if votes.max() > 250 else color).argmax())
            y = np.pad(a.astype(float), ((0, 140 - len(a)), (0, 0)), mode="edge")
            initial.append((q[0, :6], y))
            data[head].append((base[None], y))
        else:
            points = cup_tokens(high)
            if len(points) != 3:
                raise ValueError("Expected three cup rims")
            data[task].append(([p[0] for p in points], a))
    params = dict(gates=gates, servo=np.zeros((2, 2, 2)))
    for head, episodes in enumerate(data):
        if len(episodes) < 2:
            raise ValueError(f"Need at least two demonstrations in head {head}")
        x, y = zip(*episodes)
        model = fit(x, y, alpha=0.008 if head < 2 else 0.35, rank=16 if head < 2 else 7)
        params.update({f"{head}_{k}": v for k, v in model.weights().items()})
    for (kind, slot, *_), pairs in zip(windows, samples):
        rule = WristCorrection.fit(*pairs, limit=0.065 if kind else 0.006)
        params["servo"][kind, slot] = [rule.slope, rule.center]
    q0, y = map(np.stack, zip(*initial))
    phase = q0[:, 0] - y[:, 10, 0]
    if phase @ phase <= 1e-12:
        raise ValueError("Need variation in initial bottle approaches")
    params["initial"] = np.clip(
        phase @ (y[:, :10, 0] - y[:, 10:11, 0]) / (phase @ phase), 0, 1
    )
    with Path(output).open("wb") as f:
        np.savez(f, **{k: v.astype("f") for k, v in params.items()})
    return [len(items) for items in data]
