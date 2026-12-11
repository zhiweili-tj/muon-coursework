"""Character suffix-count baselines on the archived Transformer's exact validation targets."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))
from run_context import inputs


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    data, size, windows, targets, _ = inputs()
    train, windows, target = data["train"].numpy(), windows.numpy(), targets.numpy()
    position = np.arange(len(target))
    char_count = np.bincount(train, minlength=size)
    # Include the unknown character used by the archived neural model.
    previous = np.tile((char_count+1)/(len(train)+size), (len(target), 1))
    summary, predictions = [], []
    for length in range(5):
        if length:
            # Base-size encoding is injective for fixed-length keys including leading zeroes.
            train_key = np.zeros(len(train)-length, dtype=np.int64)
            val_key = np.zeros(len(target), dtype=np.int64)
            for j in range(length):
                train_key = train_key * size + train[j:len(train)-length+j]
                val_key = val_key * size + windows[:, -length+j]
            keys, counts = np.unique(train_key*size+train[length:], return_counts=True)
            requests = val_key[:, None]*size + np.arange(size)
            index = np.searchsorted(keys, requests)
            valid_index = np.minimum(index, len(keys)-1)
            observed = np.where((index < len(keys)) & (keys[valid_index] == requests),
                                counts[valid_index], 0)
            previous = (observed + 10*previous)/(observed.sum(1, keepdims=True) + 10)
        np.testing.assert_allclose(previous.sum(1), 1, rtol=1e-12, atol=1e-12)
        probability = previous[position, target]
        assert np.all(probability > 0)
        pred = previous.argmax(1)
        losses = -np.log(probability)
        summary.append(dict(history=length, n=len(target), ce=losses.mean(), accuracy=(pred == target).mean()))
        predictions.extend(dict(target_order=int(i), history=length, char_id=int(target[i]),
                                predicted_id=int(pred[i]), true_probability=float(probability[i]))
                           for i in position)
    save(HERE / "summary.csv", summary)
    save(HERE / "targets.csv", predictions)
    neural = list(csv.DictReader((HERE.parent/"context/results.csv").open(encoding="utf-8")))
    table = []
    for length in (0, 1, 4):
        table.append(dict(method="count", history=length, ce=summary[length]["ce"], accuracy=summary[length]["accuracy"], runs=1))
        if length == 0:
            continue
        for method in ("AdamW","Muon"):
            subset = [r for r in neural if r["method"] == method and r["group"] == "all" and int(r["length"]) == length]
            assert len(subset)==6 and all(int(r["count"]) == len(target) for r in subset)
            table.append(dict(method=method, history=length, ce=np.mean([float(r["ce"]) for r in subset]),
                              accuracy=np.mean([float(r["accuracy"]) for r in subset]), runs=len(subset)))
    save(HERE/"comparison.csv", table)
    for row in table:
        print(row)


if __name__ == "__main__":
    evaluate()
