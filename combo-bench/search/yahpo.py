"""Fixed-fidelity mixed slices of YAHPO Gym 1.0.2's rbv2 OpenML surrogates."""
import json
import math
from pathlib import Path

import numpy as np

# Input order and inactive values follow yahpo_gym.benchmarks.rbv2 and BenchmarkSet._config_to_xs.
IMPUTE = "num.impute.selected.cpo"
SCENARIOS = {
    "ranger": (["respect.unordered.factors", IMPUTE], ["sample.fraction", "mtry.power"]),
    "svm": (["kernel", IMPUTE], ["cost", "tolerance"]),
    "xgboost": ([IMPUTE], ["eta", "gamma", "lambda", "alpha", "subsample", "min_child_weight",
                            "colsample_bytree", "colsample_bylevel"]),
}


class Yahpo:
    """Map the common nominal/[-5, 5] study to a typed full-training configuration."""
    k = 3
    minimum = None

    def __init__(self, task, instance, root):
        import onnxruntime as ort

        self.task = task
        self.instance = str(instance)
        self.labels, self.reals = SCENARIOS[task]
        self.categorical = len(self.labels)
        self.d = self.categorical + len(self.reals)
        self.center = [0] * self.categorical + [0.] * len(self.reals)
        folder = Path(root) / ("rbv2_" + task)
        self.encoding = json.loads((folder / "encoding.json").read_text())
        self.schema = {p["name"]: p for p in json.loads((folder / "config_space.json").read_text())["hyperparameters"]}
        if self.instance not in self.schema["task_id"]["choices"]:
            raise ValueError(f"Unknown rbv2 task {self.instance}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = [v.name for v in self.session.get_inputs()]

    def configuration(self, x):
        n = self.categorical
        if (len(x) != self.d or not all(type(j) is int and 0 <= j < self.k for j in x[:n])
                or not all(-5 <= v <= 5 for v in x[n:])):
            raise ValueError(f"Invalid mixed point {x}")
        p = dict(task_id=self.instance, trainsize=1., repl=1)
        for key, index in zip(self.labels, x[:n]):
            p[key] = self.schema[key]["choices"][index]
        for key, v in zip(self.reals, x[n:]):
            hp = self.schema[key]
            lo, hi = hp["lower"], hp["upper"]
            u = (v + 5) / 10
            value = math.exp(math.log(lo) + u * math.log(hi / lo)) if hp["log"] else lo + u * (hi - lo)
            p[key] = min(hi, max(lo, value))
        if self.task == "ranger":
            p.update({"num.trees": 500, "min.node.size": 5, "splitrule": "gini"})
        elif self.task == "svm":
            if p["kernel"] == "polynomial":
                p["degree"] = 3
            if p["kernel"] == "radial":
                p["gamma"] = 1.
        else:
            p.update(booster="gbtree", nrounds=200, max_depth=6)
        return p

    def loss(self, x):
        p = self.configuration(x)
        if self.task == "ranger":
            cats = ["task_id", "respect.unordered.factors", "splitrule", IMPUTE]
            nums = ["num.trees", "sample.fraction", "mtry.power", "min.node.size", "num.random.splits"]
        elif self.task == "svm":
            cats = ["task_id", "kernel", IMPUTE]
            nums = ["cost", "gamma", "tolerance", "degree"]
        else:
            cats = ["task_id", "booster", IMPUTE]
            nums = ["nrounds", "eta", "gamma", "lambda", "alpha", "subsample", "max_depth",
                    "min_child_weight", "colsample_bytree", "colsample_bylevel", "rate_drop", "skip_drop"]
        encoded = [self.encoding[key][p[key]] for key in cats]
        values = [p.get(key, 0) for key in nums + ["trainsize", "repl"]]
        feeds = {self.inputs[0]: np.array([encoded], np.int32), self.inputs[1]: np.array([values], np.float32)}
        return 1. - float(self.session.run(None, feeds)[0][0, 0])  # First output is validation accuracy.
