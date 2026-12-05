"""Exercise the full training, evaluation, encoding and reporting path."""
import json

import pandas as pd
import torch

from city.experiment import experiment
from city.simulation import Config


def test_experiment_artifacts(tmp_path):
    torch.set_num_threads(1)
    root = tmp_path / "integration"
    experiment(Config(years=1), [1, 2], 1, root, record=True)
    assert json.loads((root / "manifest.json").read_text())["seeds"] == [1, 2]
    outcomes = pd.read_csv(root / "evaluation.csv")
    assert set(outcomes["mode"]) == {"random", "rule", "frozen"}
    assert len(outcomes) == 6
    assert outcomes["completed"].all()
    assert (outcomes["quarter"] == 4).all()
    assert (root / "report.md").is_file()
    frozen = root / "seed-1" / "frozen"
    assert (frozen / "before-after.png").is_file()
    for name in ("simulation", "timelapse"):
        assert (frozen / "videos" / f"{name}.mp4").stat().st_size > 1000
