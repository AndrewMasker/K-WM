"""train -> eval (both suites) -> compare, end to end on the debug experiment."""

import json

from kwm.compare import table
from kwm.eval import evaluate
from kwm.train import train
from tests.conftest import compose_cfg


def test_train_eval_compare(tmp_path):
    run_dir = tmp_path / "runs" / "debug" / "20261128_000000"
    train(compose_cfg("train", ["experiment=debug"]), run_dir)
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "checkpoints" / "last.pt").exists()
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3 and "loss/rec" in json.loads(lines[-1])

    results = tmp_path / "results"
    diag = evaluate(compose_cfg("eval", [f"run={run_dir}", f"results_dir={results}", "suite=diagnostics",
                                         "suite.n_batches=1", "suite.batch_size=2", "suite.horizon=3"]))
    plan = evaluate(compose_cfg("eval", [f"run={run_dir}", f"results_dir={results}", "experiment=debug",
                                         "suite=plan_synthetic"]))
    assert diag == results / "debug" / "20261128_000000" / "diagnostics.json"
    d = json.loads(diag.read_text())["result"]
    assert len(d["rollout/best"]) == 3 and "fold_sensitivity" in d
    p = json.loads(plan.read_text())["result"]
    assert 0.0 <= p["success_rate"] <= 1.0 and p["n_goals"] == 2

    md = table([diag, plan], ["success_rate", "state_dist", "fold_sensitivity"])
    assert md.count("\n") == 3 and "debug/20261128_000000" in md
