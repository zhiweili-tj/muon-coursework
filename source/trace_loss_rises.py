"""Join the original 263 updates to their line searches; audit Figure 5 intervals.

Reads the archived direction and fork records using only the Python standard
library. Identifiers, rather than row offsets or counts, define each comparison.
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as inp:
        return list(csv.DictReader(inp))


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(r):
    return int(r["seed"]), int(r["condition"]), int(r["step"])


def check_rises():
    steps = read("regression_directions.csv")
    lines = read("direction_linesearch_steps.csv")
    lookup = {key(r): r for r in lines}
    if len(steps) != len(set(map(key, steps))) or len(lines) != len(lookup):
        raise ValueError("Duplicated step identifiers")
    if {key(r) for r in steps if int(r["step"]) > 1} != set(lookup):
        raise ValueError("The archived line searches must cover steps 2 through 96")
    matched = []
    for r in steps:
        before, after = float(r["loss_before"]), float(r["loss_after"])
        if not (float(r["error_to_gradient"]) >= 1 and float(r["full_gradient_gain"]) > 0
                and after > before):
            continue
        j = lookup[key(r)]
        decay = float(j["loss_at_shrunken_weights"])
        a, b, s = (float(j[k]) for k in ("momentum_slope", "momentum_curvature", "scheduled_step"))
        if b <= 0 or s <= 0:
            raise ValueError("Nonpositive curvature or step")
        for check in (decay - a*s + b*s*s/2, float(j["momentum_scheduled_loss"])):
            if not math.isclose(check, after, abs_tol=1e-13, rel_tol=1e-10):
                raise ValueError(f"Loss at {key(r)} does not match the trajectory")
        if a <= 0:
            reason = "non_descent_from_Z"
        elif s > 2*a/b:
            reason = "overshoot"
        elif s < 2*a/b:
            reason = "partial_recovery"
        else:
            reason = "unchanged_from_Z"
        if (reason == "partial_recovery") != (before < after < decay):
            raise ValueError(f"Unexpected ordering at {key(r)}")
        matched.append(dict(seed=r["seed"], condition=r["condition"], step=r["step"],
                            loss_before=before, loss_decay_only=decay, loss_after=after,
                            slope=a, curvature=b, actual_step=s, threshold=2*a/b,
                            reason=reason))
    for reason in sorted({r["reason"] for r in matched}):
        print(reason, sum(r["reason"] == reason for r in matched))
    save("matched_loss_rises.csv", matched)


def check_forks():
    groups = {}
    for r in read("one_step_followup_forks.csv"):
        k = tuple(int(r[v]) for v in ("seed", "condition", "fork"))
        step = int(r["step"])
        if step in groups.setdefault(k, {}):
            raise ValueError("Duplicate training state")
        groups[k][step] = (float(r["loss_reference"]), float(r["loss_branch"]))
    out = []
    for (seed, condition, f), series in sorted(groups.items()):
        initial_a, initial_b = series[f]
        for step in sorted({f+3, f+15, f+31, 96}):
            a, b = series[step]
            out.append(dict(seed=seed, condition=condition, fork=f, step=step,
                            horizon=step-f+1, reference_drop=initial_a-a, branch_drop=initial_b-b,
                            reference_dropped_more=int(initial_a-a > initial_b-b),
                            branch_ahead=int(a > b), relative_gap_pct=100*(a-b)/a))
    for label, subset in [("relative step 4", [r for r in out if r["horizon"] == 4]),
                          ("step 96", [r for r in out if r["step"] == 96])]:
        print(label, len(subset), "reference dropped more",
              sum(r["reference_dropped_more"] for r in subset), "branch ahead",
              sum(r["branch_ahead"] for r in subset))
    save("fork_interval_changes.csv", out)


if __name__ == "__main__":
    check_rises()
    check_forks()
