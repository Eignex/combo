"""Cross-check the standalone evaluator against the official YAHPO Gym Python package."""
import argparse
import os
from pathlib import Path
import random
import tempfile


def verify(data):
    from yahpo_gym import BenchmarkSet, local_config
    from yahpo import SCENARIOS, Yahpo

    local_config.init_config(data.resolve())
    rng = random.Random(137)
    checked = 0
    for scenario in SCENARIOS:
        reference = BenchmarkSet("rbv2_" + scenario, multithread=False)
        for instance in ("3", "31", "37", "44", "1067", "1489", "1590", "40981"):
            model = Yahpo(scenario, instance, data)
            for i in range(12):
                x = [i % 3] * model.categorical + [
                    -5. if i < 3 else 5. if i < 6 else rng.uniform(-5., 5.) for _ in model.reals]
                expected = 1. - float(reference.objective_function(model.configuration(x))[0]["acc"])
                if model.loss(x) != expected:
                    raise ValueError(f"Prediction mismatch for {scenario} task {instance}, point {x}")
                checked += 1
    print(f"Matched {checked} official YAHPO Gym predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("combo-bench/build/yahpo"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        os.environ["YAHPO_LOCAL_CONFIG"] = str(Path(temporary) / "settings.yaml")
        verify(args.data)
