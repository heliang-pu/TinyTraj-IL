"""Seeded numerical example with a known smooth pick-and-place mapping."""

from pathlib import Path
import numpy as np
from .model import fit, TrajectoryModel


def teacher(points):
    """Top-down pixels to x,y,z in mm and a normalized gripper opening."""
    pick, place = (points - [320, 240]) * 0.65
    waypoints = np.array(
        [
            [0, 0, 105, 1],
            [*pick, 90, 1],
            [*pick, 12, 1],
            [*pick, 12, 0],
            [*pick, 90, 0],
            [*place, 90, 0],
            [*place, 12, 0],
            [*place, 12, 1],
            [*place, 90, 1],
        ]
    )
    w = (1 - np.cos(np.linspace(0, np.pi, 10, endpoint=False))) / 2
    steps = (
        waypoints[:-1, None] + w[None, :, None] * np.diff(waypoints, axis=0)[:, None]
    )
    return np.vstack([steps.reshape(-1, 4), waypoints[-1]])


def demo(directory):
    """Write train and query inputs, a fitted model, predictions and a held-out metric."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train = rng.uniform(
        [[80, 90], [355, 90]], [[280, 390], [555, 390]], size=(64, 2, 2)
    )
    actions = np.stack([teacher(p) for p in train])
    query = np.array([[154.0, 286.0], [509.0, 156.0]])
    np.savez(out / "train.npz", points=train, actions=actions)
    np.save(out / "points.npy", query)
    fit(train, actions, rank=8).save(out / "model.npz")
    prediction = TrajectoryModel.load(out / "model.npz").predict(query)
    np.save(out / "predicted.npy", prediction)
    truth = teacher(query)
    error = np.linalg.norm(prediction[:, :3] - truth[:, :3], axis=1).mean()
    print(
        f"Synthetic demo | 64 demonstrations | {prediction.shape} actions | mean XYZ error {error:.4f} mm"
    )
    return error
