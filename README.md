# TinyTraj-IL

[简体中文](docs/README.zh-CN.md) · [PiPER experiment](examples/piper/README.md) · [Tests](https://github.com/heliang-pu/TinyTraj-IL/actions/workflows/test.yml)

**Move the object. Keep the destination. What should change in the robot’s trajectory?**

TinyTraj-IL learns a full action sequence from a few ordered image landmarks and time-aligned demonstrations. The core runs on a CPU with NumPy. It needs no pretrained weights or GPU.

In the synthetic example below, the pickup moves 80 pixels to the right. The predicted gripper position shifts about **52 mm** at pickup. Both predictions reach the same destination to two decimal places.

![Predicted X positions for two synthetic trajectories. The curves separate at pickup and meet again at placement.](docs/assets/pick-shift.svg)

## Isaac Sim results on positions beyond the training region

On matched layouts, TinyTraj-IL nested the cups in **12 of 13** trials and built the pyramid in **13 of 13**. Bottles were harder. With the same gripper compensation, Phoenix and Roll-JEPA stood up all eight distant bottles, while TinyTraj-IL stood up six.

| Task | TinyTraj-IL | Phoenix | DINO-JEPA | Roll-JEPA |
| --- | ---: | ---: | ---: | ---: |
| Nest three cups | **92.3% (12/13)** | 76.9% (10/13) | 23.1% (3/13) | 0% (0/13) |
| Build a cup pyramid | **100% (13/13)** | 84.6% (11/13) | 0% (0/13) | 0% (0/13) |
| Stand a bottle upright with gripper compensation | 75% (6/8) | **100% (8/8)** | 87.5% (7/8) | **100% (8/8)** |

**Which positions count?** After evaluation, we drew the smallest convex polygon enclosing the initial object centers in the TinyTraj-IL training data for each task. We used tabletop XY coordinates and pooled all three cup roles. We kept a shifted layout if at least one center fell outside that polygon. This selected 13 of 20 layouts shared by the two cup tasks and 8 of 15 bottle layouts. All four policies were scored on those same cases.

**How was success scored?** Cups had to stay released and correctly stacked for the final second. Bottles had to be lifted, released and remain upright. The simulator added up to 9.5 mm of closing travel per finger for the bottle row. With nominal closure all four methods scored **0/8**. The seven angled bottles were inside the training region. TinyTraj-IL stood up only **2/7** of them with compensation.

These are small, post-hoc subsets. Camera inputs, training budgets and replanning rates varied by method. The [full PiPER experiment](examples/piper/README.md#reference-experiment) reports all 140 TinyTraj-IL trials, including failures with nominal closure. Hardware and two-arm coordination remain untested.

## From three cup rims to 209 actions

The PiPER adapter learned from 295 simulated demonstrations (80 nesting, 80 pyramid, 135 bottle). Its five prediction heads and correction parameters occupy about **298 KiB**. The example below follows the right arm through a cup task.

**1. Find the cups.** The [OpenCV detector](src/tinytraj/piper/vision.py) fits an ellipse to each rim in the initial overhead RGB image. Sorting the centers by image height gives six pixel coordinates. If the detector does not find exactly three rims, the policy holds the starting pose.

**2. Learn which point matters when.** [Ridge regression](src/tinytraj/model.py) fits time-aligned demonstrations using nine polynomial features per center. It fits all centers together and each center separately. At each step, fits with lower smoothed leave-one-out error receive more weight. This lets the pickup position influence the reach and the destination influence placement.

**3. Compress the mapping.** Truncated SVD factors the fitted weights into two small matrices. For cups the adapter keeps 16 directions. A new layout changes the mixture of those directions and produces 209 rows of six joint targets and one gripper opening each.


Here $x$ contains the six pixel coordinates, $\phi(x)$ their polynomial features, $W_1$ and $W_2$ the two factors, and $b$ the learned offset.

$$
\hat A = \operatorname{reshape}_{209\times 7}\left(\phi(x) W_1 W_2 + b\right)
$$

**4. Correct the approach.** At steps 16 and 112, the [wrist controller](src/tinytraj/servo.py) converts horizontal pixel error into a joint target using a learned slope and the measured first joint. It compares that target with the plan six steps ahead, clips the offset to ±0.006 rad and fades it out before placement. The policy sends eight actions at a time. It does not continuously replan.

The expert used simulator object poses to generate demonstrations. At inference the [policy](src/tinytraj/piper/policy.py) received the task name, RGB images and measured joints. Replaying those inputs reproduced all 3,240 recorded action chunks within numerical tolerance. The package includes the adapter and replay checker. Original weights, demonstrations and Isaac scenes are separate.

## Try it with two points

Use Python 3.10 or newer in a virtual environment. No dataset download is required.

```bash
git clone https://github.com/heliang-pu/TinyTraj-IL.git
cd TinyTraj-IL
python -m pip install .
tinytraj demo artifacts/demo
```

The demo generates 64 synthetic demonstrations, fits a model, and predicts an unseen layout. Run this Python snippet from the same directory to reproduce the two curves.

```python
from tinytraj import TrajectoryModel

model = TrajectoryModel.load("artifacts/demo/model.npz")
for pick_x in (154, 234):
    path = model.predict([[pick_x, 286], [509, 156]])  # pickup, destination
    print(path.shape, path[[20, 60], 0].round(2))     # X at pick and place
```

Each prediction has 81 steps and four channels (X, Y, Z and gripper opening). The [synthetic teacher](src/tinytraj/demo.py) uses a scale of 0.65 mm per pixel. The demo error measures agreement with that function. It says nothing about physical positioning accuracy.

## Train on your own demonstrations

Start with one model per task. Store two finite numeric arrays in `train.npz`. Each row describes one demonstration.

| Key | Shape | Content |
| --- | --- | --- |
| `points` | `(N, K, 2)` | K ordered pixel pairs at the start of each scene |
| `actions` | `(N, T, D)` | T target actions with D channels each |

Keep landmark identities, image scale and action units consistent. Align grasp and release times across demonstrations. Hold out entire scenes before fitting. Use the demo files to check the format.

```bash
tinytraj fit artifacts/demo/train.npz artifacts/demo/model.npz --rank 8
tinytraj predict artifacts/demo/model.npz artifacts/demo/points.npy artifacts/demo/predicted.npy
```

Use comparable action scales because the blending weights aggregate errors across channels. To disable blending, pass `blend=False` to `fit`. The model accepts any positive action dimension. For two arms, concatenate both sets of targets in a consistent order and train on demonstrations where both arms participate. A 14-channel array alone does not teach coordination.

The package outputs arrays and contains no hardware driver. Cubic extrapolation can produce large targets. Check missing detections, joint limits, velocities and collisions in simulation before hardware integration.

## Run the tests

```bash
python -m pip install -e ".[vision,test]"
python -m pytest -q
```

The `vision` extra adds OpenCV for the [PiPER detector](src/tinytraj/piper/vision.py). The generic model accepts landmarks from any detector.
