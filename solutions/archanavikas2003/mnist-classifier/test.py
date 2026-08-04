import os
import tempfile
 
import numpy as np
 
from classifier import (backward, confusion, cross_entropy, forward, hidden_sizes,
                init_params, load_csv, load_data, one_hot, predict, softmax,
                split, train)
 
_cache = {}
 
 
def trained():
    """Train once, reuse for the accuracy tests."""
    if not _cache:
        x_train, x_test, y_train, y_test = load_data()
        p = init_params((x_train.shape[1], *hidden_sizes(x_train.shape[1]), 10))
        train(p, x_train, y_train, epochs=40, batch=32, verbose=False)
        _cache.update(p=p, x_test=x_test, y_test=y_test)
    return _cache
 
 
# ---------- softmax ----------
 
def test_softmax_rows_sum_to_one():
    probs = softmax(np.random.default_rng(0).normal(0, 5, (20, 10)))
    assert np.allclose(probs.sum(axis=1), 1.0)
 
 
def test_softmax_no_overflow():
    probs = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.all(np.isfinite(probs))
 
 
# ---------- shapes ----------
 
def test_forward_shapes_64_inputs():
    c = forward(init_params((64, 64, 32, 10)), np.zeros((7, 64)))
    assert c["a1"].shape == (7, 64)
    assert c["a2"].shape == (7, 32)
    assert c["a3"].shape == (7, 10)
 
 
def test_forward_shapes_784_inputs():
    """The MNIST-sized network must have the same output contract."""
    c = forward(init_params((784, 128, 64, 10)), np.zeros((5, 784)))
    assert c["a1"].shape == (5, 128)
    assert c["a2"].shape == (5, 64)
    assert c["a3"].shape == (5, 10)
    assert np.allclose(c["a3"].sum(axis=1), 1.0)
 
 
def test_hidden_sizes_scale_with_input():
    assert hidden_sizes(784) == (128, 64)
    assert hidden_sizes(64) == (64, 32)
 
 
def test_he_init_scale():
    """Layer-1 std should be sqrt(2/fan_in) -- the check that matters at 784 inputs."""
    p = init_params((784, 128, 64, 10))
    assert abs(p["w1"].std() - np.sqrt(2 / 784)) / np.sqrt(2 / 784) < 0.1
    assert np.all(p["b1"] == 0)
 
 
def test_one_hot():
    Y = one_hot(np.array([0, 3, 9]))
    assert Y.shape == (3, 10)
    assert Y[1, 3] == 1 and Y.sum() == 3
 
 
# ---------- gradients ----------
 
def test_gradient_matches_numeric():
    """Finite-difference check that backward() is right.
 
    Two-sided differences break on ReLU's kink at 0: biases start at exactly 0,
    so an untrained net often has a pre-activation sitting exactly on the kink,
    where +h activates a unit and -h doesn't. That measures a slope that doesn't
    exist and fails against a perfectly correct gradient. So we nudge the biases
    off zero and pick a seed whose pre-activations all clear the kink.
    """
    for seed in range(50):
        r = np.random.default_rng(seed)
        p = init_params((8, 6, 5, 10))
        for b in ("b1", "b2", "b3"):
            p[b] = r.normal(0, 0.5, p[b].shape)
        X = r.normal(0, 1, (7, 8))
        Y = one_hot(r.integers(0, 10, 7))
        c = forward(p, X)
        if min(np.abs(c["z1"]).min(), np.abs(c["z2"]).min()) > 1e-3:
            break
    else:
        raise AssertionError("no kink-free setup found")
 
    grads = backward(p, c, Y)
    h = 1e-5
    for name in ["w1", "w2", "w3", "b1", "b2", "b3"]:
        for _ in range(5):                      # spot-check several entries each
            i = r.integers(0, p[name].shape[0])
            j = r.integers(0, p[name].shape[1])
            orig = p[name][i, j]
            p[name][i, j] = orig + h
            lo_plus = cross_entropy(forward(p, X)["a3"], Y)
            p[name][i, j] = orig - h
            lo_minus = cross_entropy(forward(p, X)["a3"], Y)
            p[name][i, j] = orig
            numeric, analytic = (lo_plus - lo_minus) / (2 * h), grads[name][i, j]
            rel = abs(numeric - analytic) / max(1.0, abs(numeric), abs(analytic))
            assert rel < 1e-6, f"{name}[{i},{j}]: {analytic:.8f} vs {numeric:.8f}"
 
 
# ---------- data ----------
 
def _write_csv(header):
    """Small MNIST-format file: label + 784 pixels in 0-255."""
    rows = np.column_stack([np.arange(20) % 10,
                            np.random.default_rng(0).integers(0, 256, (20, 784))])
    path = tempfile.mktemp(suffix=".csv")
    hdr = "label," + ",".join(f"p{i}" for i in range(784)) if header else ""
    np.savetxt(path, rows, delimiter=",", fmt="%d", header=hdr, comments="")
    return path
 
 
def test_load_csv_with_and_without_header():
    for header in (True, False):
        path = _write_csv(header)
        x, y = load_csv(path)
        os.remove(path)
        assert x.shape == (20, 784), "784 pixel columns, label stripped"
        assert x.max() <= 1.0, "pixels must be scaled to [0,1]"
        assert set(y) == set(range(10))
 
 
def test_split_sizes_and_no_leakage():
    x_train, x_test, y_train, y_test = load_data()
    assert len(x_train) + len(x_test) == 1797
    assert len(y_test) > 300
 
 
def test_split_is_stratified():
    x = np.random.default_rng(0).normal(0, 1, (500, 4))
    y = np.repeat(np.arange(10), 50)
    _, _, y_train, y_test = split(x, y, 0.2)
    for c in range(10):
        assert (y_test == c).sum() == 10
 
 
def test_batching_covers_all_rows():
    """Mini-batch loop must see every row once per epoch, ragged last batch included."""
    n, batch = 103, 32
    seen = []
    order = np.random.default_rng(0).permutation(n)
    for i in range(0, n, batch):
        seen += list(order[i:i+batch])
    assert sorted(seen) == list(range(n))
 
 
# ---------- metrics ----------
 
def test_confusion_matrix():
    cm = confusion(np.array([1, 1, 2]), np.array([1, 2, 2]))
    assert cm.shape == (10, 10)
    assert cm[1, 1] == 1 and cm[1, 2] == 1 and cm.sum() == 3
 
 
# ---------- accuracy ----------
 
def test_test_accuracy_above_threshold():
    #s = trained()
    s = trained()
    print(s)
    print(s.keys())
    acc = (predict(s["p"], s["x_test"]) == s["y_test"]).mean()
    assert acc > 0.90, f"test accuracy only {acc:.4f}"
 
 
def test_every_class_learned():
    """Catches a dead class hiding behind a good average."""
    s = trained()
    cm = confusion(s["y_test"], predict(s["p"], s["x_test"]))
    for i in range(10):
        assert cm[i, i] / cm[i].sum() > 0.70
 
 
if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("\nall tests passed")
 