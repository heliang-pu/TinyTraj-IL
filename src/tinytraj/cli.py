"""Local array tools. These commands do not communicate with a robot."""

import argparse
import numpy as np
from .model import TrajectoryModel, fit
from .demo import demo


def main(argv=None):
    p = argparse.ArgumentParser(prog="tinytraj", description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    example = commands.add_parser(
        "demo", help="Generate a deterministic synthetic example"
    )
    example.add_argument("directory")
    train = commands.add_parser(
        "fit", help="Fit a model from points and actions in a single NPZ"
    )
    train.add_argument("dataset")
    train.add_argument("output")
    train.add_argument("--rank", type=int, default=16)
    train.add_argument("--alpha", type=float, default=0.008)
    train.add_argument("--no-blend", action="store_true")
    pred = commands.add_parser(
        "predict", help="Generate one trajectory from a K by 2 NPY file"
    )
    pred.add_argument("model")
    pred.add_argument("points")
    pred.add_argument("output")
    args = p.parse_args(argv)
    try:
        if args.cmd == "demo":
            demo(args.directory)
        elif args.cmd == "fit":
            with np.load(args.dataset, allow_pickle=False) as f:
                model = fit(
                    f["points"],
                    f["actions"],
                    rank=args.rank,
                    alpha=args.alpha,
                    blend=not args.no_blend,
                )
            model.save(args.output)
            print(
                f"{model.n_points} landmarks | {model.horizon} steps | {model.action_dim} channels"
            )
        else:
            model = TrajectoryModel.load(args.model)
            y = model.predict(np.load(args.points, allow_pickle=False))
            with open(args.output, "wb") as f:
                np.save(f, y)
            print(f"Saved {y.shape} actions to {args.output}")
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as e:
        p.error(str(e))
