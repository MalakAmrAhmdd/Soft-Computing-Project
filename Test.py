import sys
import tempfile
from glob import glob
from pathlib import Path

# allow running from repo root after building into common build dirs
ROOT = Path(__file__).resolve().parent
build_dirs = [
    ROOT / "build/Release", ROOT / "build",
    ROOT / "cmake-build-debug", ROOT / "cmake-build-debug/Release",
    ROOT / "cmake-build-release", ROOT / "cmake-build-release/Release",
    ROOT.parent / "build/Release", ROOT.parent / "build",
    Path(tempfile.gettempdir()) / "opencode" / "*" / "Release",
]
for pattern in build_dirs:
    for match in glob(str(pattern)):
        p = Path(match).resolve()
        if p.exists():
            sys.path.insert(0, str(p))
# also allow explicit path via arg: python Test.py <build-dir>
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

import soft_project as sp


def main():
    data = sp.Dataset(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0.0], [1.0], [1.0], [0.0]],
    )

    hp = sp.Hyperparameters()
    hp.learning_rate = 0.5
    hp.epochs = 5000
    hp.batch_size = 1
    hp.seed = 42

    net = sp.Network(sp.NetworkConfig([2, 4, 1], ["tanh", "sigmoid"]), 42)
    loss = sp.MSELoss()
    ev = sp.Evaluator()

    before = ev.evaluate(net, loss, data)
    history = sp.Trainer(net, loss, hp).train(data)
    after = ev.evaluate(net, loss, data)
    acc = ev.accuracy(net, data)

    print(f"XOR loss before {before:.6f}, after {after:.6f}, accuracy {acc:.2f}, epochs {history.epochs()}")

    assert history.epochs() == 5000
    assert history.epoch_losses[0] > history.final_loss()
    assert after < 0.01, f"loss too high: {after}"
    assert acc == 1.0, f"accuracy not 100%: {acc}"
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
