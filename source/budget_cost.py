"""Compare 40 checks with zero checks on the seeds used to fit the budget game."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def read_text(name):
    path = ROOT / "preparation" / name
    if path.is_file():
        return path.read_text(encoding="utf-8-sig")
    with ZipFile(ROOT / "simulation.zip") as archive:
        return archive.read("preparation/" + name).decode("utf-8-sig")


def main():
    config = json.loads(read_text("paper_figures_20261122/fresh/frozen_policies.json"))
    weights = {k: w for k, w in config["weights"]["minimax_mixed"].items() if w > 0}
    output = []
    for dataset in ("mnist", "fashion"):
        runs = csv.DictReader(io.StringIO(read_text(f"phase_budget_20261122/{dataset}/runs.csv")))
        runs = {(r["method"], r["seed"], r["policy"]):r for r in runs}
        for method in ("adamw", "muon"):
            for seed in sorted({s for m,s,p in runs if m == method}):
                fixed = runs[method,seed,"fixed"]
                mixed = [runs[method,seed,rule] for rule in weights]
                assert int(fixed["decision_events"]) == 0 and all(int(r["decision_events"]) == 40 for r in mixed)
                assert all(r["initialization"] == fixed["initialization"] and
                           r["batch_sequence"] == fixed["batch_sequence"] for r in mixed)
                result = dict(dataset=dataset, method=method, seed=seed)
                for key in ("train_seconds","validation_ce"):
                    result[f"fixed_{key}"] = float(fixed[key])
                    result[f"mixed_{key}"] = sum(weights[r["policy"]] * float(r[key]) for r in mixed)
                output.append(result)
    assert len(output) == 20
    target = ROOT / "results/budget_cost_pairs.csv"
    target.parent.mkdir(exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
