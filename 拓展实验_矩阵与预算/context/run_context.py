"""Paired context ablation at fixed prediction targets, after fresh training."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREP = HERE.parents[1] / "preparation"
sys.path.insert(0, str(PREP / "final_supplement/experiments/source"))
import run_final as original

SEEDS = [91423, 91433, 91453, 91459, 91463, 91493]
METHODS = {"AdamW": ("adamw", .018), "Muon": ("rms", .045)}
LENGTHS = [1, 4, 16, 64]
GROUPS = ["all", "low", "mid", "high"]


def inputs():
    text = (PREP / "experiments/data/tinyshakespeare.txt").read_text(encoding="utf-8")
    a, b = int(.9 * len(text)), int(.95 * len(text))
    vocab = {ch: i for i, ch in enumerate(sorted(set(text[:a])))}
    train = torch.tensor([vocab[c] for c in text[:a]])
    valid = torch.tensor([vocab.get(c, len(vocab)) for c in text[a:b]])
    targets = torch.linspace(64, len(valid)-1, 4096, dtype=torch.float64).floor().long()
    assert len(torch.unique(targets)) == 4096
    contexts = valid[targets[:, None] - torch.arange(64, 0, -1)]
    y = valid[targets]
    frequency = torch.bincount(train, minlength=len(vocab)+1).double() / len(train)
    f = frequency[y]
    masks = [torch.ones_like(y, dtype=torch.bool), f < .01, (f >= .01) & (f < .05), f >= .05]
    assert sum(mask.sum() for mask in masks[1:]) == len(y)
    return {"train": train}, len(vocab)+1, contexts, y, masks


@torch.inference_mode()
def evaluate(model, windows, ys, masks, seed, method):
    model.eval()
    records = []
    for length in LENGTHS:
        preds = []
        for x in windows.split(128):
            h = model.embed(x[:, -length:]) + model.pos(torch.arange(64-length, 64))
            for block in model.blocks:
                h = block(h)
            logits = model.head(model.norm(h)[:, -1])
            if length == 64 and not preds:
                torch.testing.assert_close(logits, model(x)[:, -1], atol=1e-5, rtol=1e-5)
            preds.append(logits)
        pred = torch.cat(preds)
        losses = F.cross_entropy(pred, ys, reduction="none").double()
        for group, mask in zip(GROUPS, masks):
            records.append(dict(seed=seed, method=method, length=length, group=group,
                                count=int(mask.sum()), ce=losses[mask].mean().item(),
                                accuracy=(pred.argmax(1)[mask] == ys[mask]).double().mean().item()))
    return records


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def effects(rows):
    lookup = {(int(r["seed"]),r["method"],int(r["length"]),r["group"]):float(r["ce"]) for r in rows}
    output = []
    for group in GROUPS:
        diffs = {l: np.array([lookup[s,"Muon",l,group] - lookup[s,"AdamW",l,group] for s in SEEDS])
                 for l in LENGTHS}
        for contrast, values in [(f"muon_minus_adamw_L{l}", diffs[l]) for l in LENGTHS] + [
            ("context_gain_interaction_L4_L64", diffs[4] - diffs[64])]:
            half = t.ppf(.975, len(values)-1) * values.std(ddof=1)/np.sqrt(len(values))
            output.append(dict(group=group, contrast=contrast, mean=values.mean(), low=values.mean()-half,
                               high=values.mean()+half, pairs=len(values)))
    return output


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data, size, windows, y, masks = inputs()
    path = HERE / "results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    for index, seed in enumerate(SEEDS):
        for label in list(METHODS)[::1 if index % 2 == 0 else -1]:
            if sum(int(r["seed"]) == seed and r["method"] == label for r in rows) == 16:
                continue
            torch.manual_seed(seed)
            model = original.base.TextModel(size)
            name, lr = METHODS[label]
            opts, _ = original.build(model, name, lr, decay=True)
            generator = torch.Generator().manual_seed(seed+100000)
            for step in range(1, 901):
                original.update(model, opts, data, generator, step)
            rows.extend(evaluate(model, windows, y, masks, seed, label))
            write_rows(path, rows)
            print(seed, label, "complete", flush=True)
    assert len(rows) == 192
    write_rows(HERE / "effects.csv", effects(rows))


if __name__ == "__main__":
    main()
