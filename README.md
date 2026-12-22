# TinyTraj-IL

[简体中文](docs/README.zh-CN.md) · [PiPER experiments](examples/piper/README.md)

Learn a time-aligned robot trajectory from a handful of ordered image landmarks. A NumPy model fits demonstrations on CPU using ridge regression and truncated SVD. An optional wrist camera can correct a selected joint during approach.

This works best for repeated tabletop motions with a fixed camera, recognizable objects and consistent timing. The package produces arrays. It has no robot driver or motion execution service.

```mermaid
flowchart LR
    I[Overhead RGB] --> V[Landmark detector]
    V --> K[Ordered pixel pairs]
    K --> M[Low-rank trajectory model]
    D[Demonstrated actions] -. training .-> M
    M --> A[Nominal action sequence]
    W[Wrist RGB + joint state] --> C[Bounded correction]
    A --> C
    C --> O[Action chunk]
```

## Run in a minute

Use Python 3.10 or newer. From the repository root, in a virtual environment, run

```bash
python -m pip install .
tinytraj demo artifacts/demo
```

This generates 64 synthetic pick-and-place examples and tests one unseen pair of pixels. The output is an 81-step sequence of XYZ coordinates and gripper opening. The printed error is against a smooth synthetic function. It does not measure physical robot accuracy.

To retrain from those arrays and predict again, run

```bash
tinytraj fit artifacts/demo/train.npz artifacts/demo/model.npz --rank 8
tinytraj predict artifacts/demo/model.npz artifacts/demo/points.npy artifacts/demo/predicted.npy
```

## Bring your own task

Store two finite numeric arrays in a single NPZ, with one row per demonstration.

| Key | Shape | Meaning |
| --- | --- | --- |
| `points` | `(N, K, 2)` | K ordered image landmarks per scene, in pixels |
| `actions` | `(N, T, D)` | T time-aligned action targets with D channels |

```python
import numpy as np
from tinytraj import fit, TrajectoryModel

with np.load("artifacts/demo/train.npz", allow_pickle=False) as data:
    model = fit(data["points"], data["actions"], rank=8, alpha=0.008)
model.save("artifacts/demo/model.npz")

policy = TrajectoryModel.load("artifacts/demo/model.npz")
trajectory = policy.predict([[154, 286], [509, 156]])
print(trajectory.shape)  # (81, 4)
```

- Start with one model per task. Keep landmark order, camera pose, image scale, joint order and action units consistent. Align approach, grasp and release times before fitting.
- A detector can be implemented in OpenCV or learned. Keep its output order fixed. Multiple cameras can contribute distinct landmark slots. The core accepts any positive action dimension, including 14 joint and gripper channels. Learning coordinated motion requires demonstrations with both arms active.
- Split by scene before fitting. Test unseen layouts separately from changes in object appearance and lighting. Cubic extrapolation can produce extreme targets outside the demonstration range. Check predictions in simulation before considering hardware.

## How the model works

1. Standardize each coordinate and lift each pixel pair into nine linear, quadratic and cubic features. These features do not mix coordinates from different landmarks.
2. Fit a ridge regression with an unpenalized intercept. For multiple landmarks, also fit single-landmark models. Smooth their analytic leave-one-out errors along time and weight the models at each step. Set `blend=False` to use only the joint fit. The weights aggregate squared errors across channels, so choose comparable scales.
3. Keep the intercept and factor the remaining weight matrix using truncated SVD. The rank caps the number of retained directions. One prediction decodes the whole trajectory.
4. Optionally use [WristCorrection](src/tinytraj/servo.py) to estimate a bounded joint offset at a chosen observation time and fade it out before placement. This is a local adjustment. The model does not replan every frame.

## Reference tasks and tests

Install the optional OpenCV adapter and test dependencies with

```bash
python -m pip install -e ".[vision,test]"
python -m pytest -q
```

The [PiPER adapter](examples/piper/README.md) covers nesting cups, building a cup pyramid and standing a bottle upright. It includes a training loader and an offline replay checker. The original demonstrations, weights, simulator assets and traces are excluded. The synthetic example above needs none of them.
