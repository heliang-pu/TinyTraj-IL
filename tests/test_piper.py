import numpy as np
import pytest

from tinytraj import fit

cv2 = pytest.importorskip("cv2")
piper = pytest.importorskip("tinytraj.piper")
PiperPolicy, train = piper.PiperPolicy, piper.train


def checkpoint(tmp_path):
    rng = np.random.default_rng(42)
    params = dict(
        initial=np.zeros(10),
        gates=np.array([[[16, 51], [112, 147]], [[8, 110], [-1, -1]]]),
        servo=np.zeros((2, 2, 2)),
    )
    for i in range(5):
        t, k = (209, 3) if i < 2 else (140, 1)
        model = fit(
            rng.uniform([0, 0], [640, 480], (6, k, 2)), np.full((6, t, 7), 0.25)
        )
        params.update({f"{i}_{key}": val for key, val in model.weights().items()})
    path = tmp_path / "fixture.npz"
    np.savez(path, **params)
    return path


@pytest.mark.parametrize("task", ["cup_nest", "cup_pyramid", "bottle_upright"])
def test_missing_detection_holds_position(tmp_path, task):
    policy = PiperPolicy(checkpoint(tmp_path), task)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    q = np.arange(7, dtype="f") / 10
    with pytest.raises(RuntimeError):
        policy.infer(frame, q)
    policy.reset(frame, q)
    assert not policy.valid
    np.testing.assert_array_equal(policy.infer(frame, q), np.tile(q, (8, 1)))


def test_cup_detection_and_end(tmp_path):
    p = PiperPolicy(checkpoint(tmp_path), "cup_nest")
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in (80, 240, 400):
        cv2.circle(img, (240, y), 34, (250, 240, 230), -1)
    q = np.zeros(7)
    p.reset(img, q)
    assert p.valid
    for _ in range(27):
        np.testing.assert_allclose(p.infer(img, q), 0.25)
    with pytest.raises(StopIteration):
        p.infer(img, q)


def test_training_rejects_validation(tmp_path):
    manifest = tmp_path / "split.json"
    manifest.write_text('[{"split":"val"}]')
    with pytest.raises(ValueError, match="training-only"):
        train(manifest, tmp_path / "weights.npz")
