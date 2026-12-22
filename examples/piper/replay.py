"""Validate recorded policy outputs using images and proprioception alone."""

import argparse
from pathlib import Path
import numpy as np
from tinytraj.piper import PiperPolicy
from tinytraj.piper.policy import STRIDE


def replay(weights, root):
    count = chunks = 0
    for path in sorted(Path(root).glob("*/*/*/trace.npz")):
        task = path.parents[1].name.removesuffix("_grip")
        policy = PiperPolicy(weights, task)
        with np.load(path, allow_pickle=False) as f:
            high, wrist, q = f["top"], f["input_rgb"], f["qpos"][:, 7:]
            policy.reset(high[0], q[0])
            if len(wrist) != len(range(0, len(policy.plan), STRIDE)):
                raise ValueError("Incomplete episode")
            predictions = np.stack(
                [policy.infer(im, q[i * STRIDE]) for i, im in enumerate(wrist)]
            )
            np.testing.assert_allclose(
                predictions, f["predicted"], rtol=1e-6, atol=1e-5
            )
            policy.reset(np.zeros_like(high[0]), q[0])
            first = policy.infer(wrist[0], q[0])
            np.testing.assert_array_equal(first, np.tile(q[0], (STRIDE, 1)))
            chunks += len(predictions)
            count += 1
    if not count:
        raise ValueError("No replay files")
    print(f"{count} episodes, {chunks} matched chunks, {count} black-frame checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("root")
    args = p.parse_args()
    replay(args.weights, args.root)
