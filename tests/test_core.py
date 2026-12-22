import numpy as np
import pytest
from tinytraj import TrajectoryModel, WristCorrection, fit
from tinytraj.cli import main
from tinytraj.demo import teacher


@pytest.mark.parametrize(
    "points,horizon,channels", [(1, 1, 1), (2, 3, 7), (3, 18, 7), (4, 60, 14)]
)
def test_shapes_and_roundtrip(tmp_path, points, horizon, channels):
    rng = np.random.default_rng(22)
    x = rng.normal(size=(50, points, 2))
    y = rng.normal(size=(50, horizon, channels))
    model = fit(x, y, rank=5)
    assert model.up.shape[1] <= 5
    a = model.predict(x[0])
    assert a.shape == (horizon, channels)
    model.save(tmp_path / "model.npz")
    np.testing.assert_allclose(
        TrajectoryModel.load(tmp_path / "model.npz").predict(x[0]), a
    )


def test_constant_and_invalid_data():
    x = np.ones((8, 2, 2))
    y = np.full((8, 13, 7), 0.42)
    m = fit(x, y)
    np.testing.assert_allclose(m.predict(x[0]), y[0])
    for points, actions in [
        (x[:1], y[:1]),
        (x, y[1:]),
        (x[:, 0], y),
        (x * np.nan, y),
        (x, y * np.inf),
    ]:
        with pytest.raises(ValueError):
            fit(points, actions)
    for kw in (dict(rank=0), dict(alpha=0)):
        with pytest.raises(ValueError):
            fit(x, y, **kw)
    with pytest.raises(ValueError):
        m.predict(x[0] * np.nan)


def test_feedback_limit_and_window():
    servo = WristCorrection.fit(
        [70, 90, 110], [-0.2, 0, 0.2], [88, 90, 92], limit=0.03, channel=7
    )
    q = np.zeros(14)
    assert servo.offset(np.nan, q, q) == 0
    assert servo.offset(100, q, q) == 0.03
    assert servo.offset(89, q, q) == pytest.approx(-0.01)
    a = np.zeros((30, 14))
    adjusted = servo.apply(a, 0.1, step=0, start=4, end=22)
    assert adjusted[:, 7].max() == 0.03
    assert not adjusted[:4].any() and not adjusted[22:].any()
    assert not np.delete(adjusted, 7, axis=1).any() and not a.any()
    with pytest.raises(ValueError):
        WristCorrection.fit([1, 1], [0, 1], [1], limit=0.1)


def test_demo_cli(tmp_path):
    def f(name):
        return str(tmp_path / name)

    main(["demo", str(tmp_path)])
    main(["fit", f("train.npz"), f("m.npz"), "--rank", "8"])
    main(["predict", f("m.npz"), f("points.npy"), f("out.npy")])
    a = np.load(f("out.npy"))
    np.testing.assert_allclose(a, np.load(f("predicted.npy")))
    assert np.abs(a - teacher(np.load(f("points.npy")))).max() < 1
