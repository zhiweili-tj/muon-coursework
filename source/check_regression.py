"""Replay the archived 8-by-12 regression and measure each Muon direction.

Run python source/check_regression.py from the report or unpacked simulation.
Add --exact-polar to write results/regression_exact_polar.csv on the same
archived states, bypassing the triangle bound; the baseline CSV stays untouched.
Requires NumPy. The raw endpoint and training code come from the same package.
The CSV records the full training loss before and after each original update,
including weight decay. The final counts compare the unscaled direction's
first-order sign with what happened at the scheduled step size.
"""
import argparse
import csv
import io
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path("拓展实验_矩阵与预算") / "rotation"


def original_runs():
    if (ROOT / FOLDER).is_dir():
        module_dir = ROOT / FOLDER
        content = (module_dir / "endpoints.csv").read_text(encoding="utf-8-sig")
    else:
        archive = ROOT / "simulation.zip"
        with ZipFile(archive) as z:
            content = z.read((FOLDER / "endpoints.csv").as_posix()).decode("utf-8-sig")
        module_dir = archive / FOLDER
    sys.path.insert(0, str(module_dir))
    import run_rotation
    baseline = [r for r in csv.DictReader(io.StringIO(content))
                if r["method"] == "Muon" and r["kind"] == "rotation" and r["angle"] == "0"]
    assert len(baseline) == 36
    return run_rotation, baseline


def polar(a):
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    assert s[-1] > np.finfo(float).eps * max(a.shape) * s[0]
    return u @ vt


def replay(original, row, *, exact_polar=False):
    seed, k, rate = int(row["seed"]), int(row["condition"]), float(row["rate"])
    cov, target, init, x, y, batches = original.regression(seed, k)
    weights = original.path("Muon", rate, init, x, y, batches)
    np.testing.assert_allclose(original.excess(weights[-1], target, cov), float(row["base_risk"]),
                               rtol=1e-8, atol=1e-12)
    # Evaluate the same 768 examples at every state on the original path.
    losses = [np.mean((x @ w.T - y)**2) / 2 for w in weights]
    buffer = np.zeros_like(init)
    for t, batch in enumerate(batches):
        w = weights[t]
        full_grad = (x @ w.T - y).T @ x / (original.M * len(x))
        xb = x[batch]
        batch_grad = (xb @ w.T - y[batch]).T @ xb / (original.M * len(batch))
        buffer = .95*buffer + .05*batch_grad
        h = .95*buffer + .05*batch_grad
        schedule = .1 + .45*(1 + np.cos(np.pi * t/(original.STEPS-1)))
        # Recover the unscaled direction used by the archived path, removing decay.
        q = ((1-original.SHRINK*schedule)*w - weights[t+1]) / (
            rate*schedule*.2*np.sqrt(max(w.shape)))
        p_h, p_g = polar(h), polar(full_grad)
        record = dict(seed=seed, condition=k, step=t+1,
                   error_to_momentum=np.linalg.norm(q-p_h,ord=2),
                   error_to_gradient=np.linalg.norm(q-p_g,ord=2),
                   full_gradient_gain=np.sum(q*full_grad)/np.linalg.norm(full_grad,ord="nuc"),
                   loss_before=losses[t], loss_after=losses[t+1])
        if exact_polar:
            record["exact_polar_distance"] = np.linalg.norm(p_h-p_g, ord=2)
        yield record


def report_exact(original, baselines):
    """Direct SVD diagnostic, holding the entire historical trajectory fixed."""
    folder = ROOT / "results"
    with (folder / "regression_directions.csv").open(newline="", encoding="utf-8-sig") as f:
        archived = {(int(r["seed"]), int(r["condition"]), int(r["step"])): r for r in csv.DictReader(f)}
    records = []
    for base in baselines:
        for r in replay(original, base, exact_polar=True):
            key = (r["seed"], r["condition"], r["step"])
            prev = archived.pop(key)
            # Both distance columns and both observed losses identify the frozen state.
            fields = ("error_to_momentum","error_to_gradient","loss_before","loss_after")
            np.testing.assert_allclose([r[f] for f in fields], [float(prev[f]) for f in fields],
                                       atol=1e-11, rtol=1e-8)
            lower = r["error_to_gradient"] - r["error_to_momentum"]
            d = r["exact_polar_distance"]
            if not np.isfinite(d) or d + 1e-11 < lower:
                raise ValueError(f"Invalid polar distance at {key}")
            records.append(dict(seed=key[0], condition=key[1], step=key[2],
                                triangle_lower=lower, exact_polar_distance=d))
    assert not archived and len(records) == 3456
    with (folder / "regression_exact_polar.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("States:",len(records), "certified by lower bound:",sum(r["triangle_lower"] >= 1 for r in records),
          "direct SVD:",sum(r["exact_polar_distance"] >= 1 for r in records))



if __name__ == "__main__":
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-polar", action="store_true")
    args = parser.parse_args()
    original, baselines = original_runs()
    if args.exact_polar:
        report_exact(original, baselines)
        raise SystemExit(0)
    rows = [step for base in baselines for step in replay(original, base)]
    path = ROOT / "results" / "regression_directions.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(baselines)} trajectories, {len(rows)} steps, {perf_counter()-start:.3f} seconds")
    for k in original.CONDITIONS:
        group = [r for r in rows if r["condition"]==k]
        print(k, "comparisons", len(group), "error >= 1 (H, G):",
              *(sum(row[field]>=1 for row in group) for field in ("error_to_momentum","error_to_gradient")),
              "nonpositive gain:", sum(row["full_gradient_gain"]<=0 for row in group))

    # The two measured errors bound how far the exact momentum polar factor
    # must be from the full-gradient polar factor at the same position.
    separated = sum(r["error_to_gradient"] - r["error_to_momentum"] >= 1 for r in rows)
    print(f"At least {separated}/{len(rows)} original updates have "
          "||P(H)-P(G)||_op >= 1 (reverse triangle inequality)")

    outside = [r for r in rows if r["error_to_gradient"] >= 1]
    print(f"Full-gradient polar error >= 1: {len(outside)}/{len(rows)} updates")
    for positive, label in ((True, "positive"), (False, "nonpositive")):
        group = [r for r in outside if (r["full_gradient_gain"] > 0) == positive]
        lower = sum(r["loss_after"] < r["loss_before"] for r in group)
        higher = sum(r["loss_after"] > r["loss_before"] for r in group)
        print(f"  {label} gradient-direction product: {len(group)}; "
              f"actual training loss lower {lower}, higher {higher}, tied {len(group)-lower-higher}")
