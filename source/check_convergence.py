"""Check the full-gradient bound on full-gradient trajectories using only NumPy.

All iterates stay diagonal. The arrays are signed diagonals of 8-by-8
matrices, so the operator and nuclear norms are max(abs(x)) and sum(abs(x)).
Run from any directory. Results are written next to source/ in results/.
"""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
BUDGETS = (16, 64, 256, 1024)
DELTA = 0.9
DIM = 8


def ns5(h):
    x = h / (np.linalg.norm(h) + 1e-7)
    for _ in range(5):
        x = x * (3.4445 - 4.7750 * x**2 + 2.0315 * x**4)
    return x


def run(horizon, method):
    w = np.geomspace(1.0, 0.01, DIM)
    w /= np.linalg.norm(w)
    # f_inf=0, f(W0)=1/2, L=8. Use the same step in every arm.
    eta = 1 / ((1 + DELTA) * np.sqrt(DIM * horizon))
    bound = (1 + DELTA) / (1 - DELTA) * np.sqrt(DIM / horizon)
    momentum = np.zeros_like(w)
    records = []
    for t in range(horizon):
        polar = np.sign(w)
        if method == "exact":
            q = polar
        elif method == "ns5":
            q = ns5(w)
        elif method == "momentum_ns5":
            momentum = .95 * momentum + .05 * w
            q = ns5(.05 * w + .95 * momentum)
        else:
            raise ValueError(method)
        nuclear = np.abs(w).sum()
        error = np.max(np.abs(q - polar))
        loss = np.dot(w, w) / 2
        after = w - eta * q
        next_loss = np.dot(after, after) / 2
        upper_step_loss = loss - eta*(1-DELTA)*nuclear + DIM/2*eta**2*(1+DELTA)**2
        if error <= DELTA:
            assert next_loss <= upper_step_loss + 1e-13
        records.append(dict(method=method, T=horizon, t=t, eta=eta, nuclear=nuclear,
                            delta_t=error, loss=loss, next_loss=next_loss,
                            inner_product=np.dot(w, q), step_upper=upper_step_loss,
                            direction_op=np.max(np.abs(q))))
        w = after
    violations = [r["t"] for r in records if r["delta_t"] > DELTA]
    minimum = min(r["nuclear"] for r in records)
    if not violations:
        assert minimum <= bound + 1e-13
    summary = dict(method=method, T=horizon, eta=eta, threshold=DELTA,
                   max_error=max(r["delta_t"] for r in records),
                   violations=len(violations), first_violation=violations[0] if violations else "",
                   best_nuclear=minimum, bound_if_applicable=bound if not violations else "",
                   final_loss=records[-1]["next_loss"])
    # Use the step size actually used in this run, before minimizing the bound over eta.
    # For an exact direction delta=0, Delta=1/2 and L=DIM for this quadratic.
    summary["exact_bound_same_eta"] = 0.5 / (horizon * eta) + DIM * eta / 2 if method == "exact" else ""
    # A trajectory can align with the gradient even when its least accurate
    # singular direction exceeds the preset polar-distance threshold.
    nonstationary = [r for r in records if r["nuclear"] > 0]
    alpha = min(r["inner_product"]/r["nuclear"] for r in nonstationary)
    radius = max(r["direction_op"] for r in records)
    summary["min_relative_alignment"] = alpha
    summary["max_direction_op"] = radius
    summary["alignment_bound_same_eta"] = ""
    if alpha > 0:
        bound_from_alignment = (.5/(horizon*eta) + DIM*eta*radius**2/2)/alpha
        assert minimum <= bound_from_alignment + 1e-13
        summary["alignment_bound_same_eta"] = bound_from_alignment
    return records, summary


def write(filename, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    start = perf_counter()
    all_steps, summaries = [], []
    for T in BUDGETS:
        for method in ("exact", "ns5", "momentum_ns5"):
            steps, summary = run(T, method)
            all_steps.extend(steps)
            summaries.append(summary)
    RESULTS.mkdir(exist_ok=True)
    write("convergence_steps.csv", all_steps)
    write("convergence_summary.csv", summaries)
    print(f"{len(summaries)} trajectories, {len(all_steps)} steps, {perf_counter()-start:.3f} seconds")
