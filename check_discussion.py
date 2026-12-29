"""用 Python 3 运行本文件，核对单步试走、峰值比较、图像分类、字符预测和收敛性算例。

优先读取同目录的 results/ 和 拓展实验_矩阵与预算/，也可直接读取 simulation.zip。
无需安装第三方库，不训练模型，不写入结果。
"""
import csv
from collections import Counter
from contextlib import nullcontext
from io import TextIOWrapper
from math import exp, fsum, isclose, log, log1p, sqrt
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZipFile


def table(archive, name, folder="results"):
    filename = f"{folder}/{name}.csv"
    if isinstance(archive, Path):
        if not (archive / filename).is_file() and (archive / "simulation.zip").is_file():
            with ZipFile(archive / "simulation.zip") as packed:
                return table(packed, name, folder)
        with (archive / filename).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    with archive.open(filename) as raw:
        return list(csv.DictReader(TextIOWrapper(raw, encoding="utf-8-sig", newline="")))


def directions(archive):
    print("一、峰值 0.1 时两条轨迹上的单步降幅与终点表现")
    pairs = {(seed, c) for seed in range(392001, 392013) for c in (1, 16, 64)}

    def key(row):
        return int(row["seed"]), int(row["condition"])

    def steps(name, start):
        rows = [r for r in table(archive, name) if float(r["rate"]) == 0.1
                and start <= int(r["step"]) <= 96]
        keys = {(key(r), int(r["step"])) for r in rows}
        assert len(rows) == len(keys)
        assert keys == {(pair, step) for pair in pairs for step in range(start, 97)}
        return rows

    last = {}
    for title, name in [("动量", "direction_linesearch_steps"), ("零动量", "reverse_path_steps")]:
        rows = steps(name, 33)
        last[title] = {key(r): r for r in rows if int(r["step"]) == 96}
        print(f"{title}轨迹，第 33–96 步，{len(rows)} 个位置分别取最佳非负步长")
        for label, column in [("当前批次", "batch_best_loss"), ("动量", "momentum_best_loss")]:
            drop = mean(1 - float(r[column]) / float(r["loss_at_shrunken_weights"]) for r in rows)
            print(f"  {label}方向的最大相对降幅均值 {drop:.2%}")

    search = steps("direction_linesearch_steps", 2)
    # 式（15）从衰减后的 Z 算起。分清步长过大和沿原方向根本不能下降。
    tail = [r for r in search if 33 <= int(r["step"]) <= 96]
    rises = [r for r in tail if float(r["momentum_scheduled_loss"]) >
             float(r["loss_at_shrunken_weights"])]
    overshoot, nonpositive = [], []
    alternative = {(key(r), int(r["step"])): r for r in table(archive, "momentum_trials")
                   if float(r["rate"]) == .1}
    for r in rises:
        a = float(r["momentum_slope"])
        b = float(r["momentum_curvature"])
        step = float(r["scheduled_step"])
        assert b > 0 and step > 0
        if a > 0:
            assert step > 2 * a / b
            overshoot.append(r)
        else:
            nonpositive.append(r)
            # 两个方向从同一个 Z 出发。当前批次方向在原试走中已按式（18）缩放。
            trial = alternative[key(r), int(r["step"])]
            c = float(r["batch_slope"])
            k = float(r["batch_curvature"])
            base_loss = float(r["loss_at_shrunken_weights"])
            alt_loss = float(r["batch_scheduled_loss"])
            assert isclose(alt_loss, float(trial["loss_batch"]), rel_tol=1e-10, abs_tol=1e-13)
            assert isclose(alt_loss, base_loss - c*step + k*step**2/2, rel_tol=1e-10, abs_tol=1e-13)
            assert alt_loss < base_loss
    assert (len(tail), len(rises), len(overshoot), len(nonpositive)) == (2304,334,194,140)
    print(f"  第 33–96 步，动量组 {len(rises)} 次更新后损失高于衰减后的起点。"
          f"缩短步长可避免 {len(overshoot)} 次。其余 {len(nonpositive)} 次改用当前批次方向等长试走，损失均低于同一起点。")

    for start, end in ((2, 32), (33, 96)):
        rows = [r for r in search if start <= int(r["step"]) <= end]
        better = sum(float(r["momentum_best_loss"]) < float(r["batch_best_loss"]) for r in rows)
        print(f"两方向分别取最佳步长，第 {start}–{end} 步动量方向胜出 {better}/{len(rows)}")
    branches = [r for r in search if int(r["step"]) in (33, 49, 65)]
    assert len(branches) == 108
    assert all(float(r["batch_slope"]) > float(r["momentum_slope"]) for r in branches)
    assert all(float(r["batch_scheduled_loss"]) < float(r["momentum_scheduled_loss"]) for r in branches)
    more = sum(float(r["batch_curvature"]) > float(r["momentum_curvature"]) for r in branches)
    print(f"108 次换向中当前批次方向的起点下降速度都较大，其中曲率也较大的有 {more} 次")
    trials = steps("momentum_trials", 2)
    for start, end in [(2, 2), (2, 8), (17, 32), (2, 32), (2, 96)]:
        rows = [r for r in trials if start <= int(r["step"]) <= end]
        wins = sum(float(r["loss_momentum"]) < float(r["loss_batch"]) for r in rows)
        assert wins == sum(int(r["momentum_better"]) for r in rows)
        period = str(start) if start == end else f"{start}–{end}"
        print(f"动量轨迹上等长试走，第 {period} 步动量方向胜出 {wins}/{len(rows)}（{wins/len(rows):.1%}）")

    # 两组从头训练时各自实际走出的最后一步。动量轨迹上的 loss_batch 只对应一次临时换向。
    zero = {k: float(r["batch_scheduled_loss"]) for k, r in last["零动量"].items()}
    mom = {k: float(r["momentum_scheduled_loss"]) for k, r in last["动量"].items()}
    assert all(isclose(mom[key(r)], float(r["loss_momentum"]), abs_tol=1e-12)
               for r in trials if int(r["step"]) == 96)
    rows = [r for r in table(archive, "momentum_endpoints") if float(r["rate"]) == 0.1]
    risk = {key(r): (float(r["risk_batch"]), float(r["risk_momentum"])) for r in rows}
    assert len(rows) == len(pairs) and risk.keys() == pairs
    lower_loss = {k for k in pairs if zero[k] < mom[k]}
    lower_risk = {k for k in pairs if risk[k][0] < risk[k][1]}
    print(f"从头训练至第 96 步，零动量、动量的平均训练损失 {mean(zero.values()):.8f}、{mean(mom.values()):.8f}")
    print(f"  零动量训练损失更低 {len(lower_loss)}/{len(pairs)}，超额风险更低 {len(lower_risk)}/{len(pairs)}，"
          f"两项都低 {len(lower_loss & lower_risk)}/{len(pairs)}")

    # 单步试走与从头训练用同一个种子和条件数配对。当前批次方向对应选择 β=0。
    assert lower_loss == lower_risk == pairs
    equal = {(key(r), int(r["step"])): r for r in trials}
    optimum = {(key(r), int(r["step"])): r for r in search}
    assert equal.keys() == optimum.keys()

    def choices(step):
        scheduled, best = set(), set()
        for k in pairs:
            e, b = equal[k, step], optimum[k, step]
            for label in ("momentum", "batch"):
                assert isclose(float(e["loss_" + label]), float(b[label + "_scheduled_loss"]),
                               rel_tol=1e-10, abs_tol=1e-13)
            for selected, gap in (
                (scheduled, float(e["loss_momentum"]) - float(e["loss_batch"])),
                (best, float(b["momentum_best_loss"]) - float(b["batch_best_loss"])),
            ):
                assert abs(gap) > 1e-14, (k, step, "两方向并列")
                if gap < 0:
                    selected.add(k)
        return scheduled, best

    scheduled, best = choices(2)
    assert scheduled < best and (len(scheduled), len(best - scheduled)) == (27, 5)
    print(f"第 2 步，同一批 {len(pairs)} 个位置，等长试走选动量 {len(scheduled)} 个，"
          f"各取最佳非负步长选动量 {len(best)} 个（原 {len(scheduled)} 个，另增 {len(best-scheduled)} 个）")
    for title, selected in (("等长试走", scheduled), ("各取最佳非负步长", best)):
        matched = sum((k in selected) == (mom[k] < zero[k]) for k in pairs)
        print(f"  {title}，与从头训练第 96 步训练损失较低的一组一致 {matched}/{len(pairs)} 对")

    # 在同一衰减后位置，分别由起点下降速度 a 与曲率 b 重算两种试走的降幅。
    added = best - scheduled
    multiples = []
    for k in sorted(added):
        r = optimum[k, 2]
        t, loss = float(r["scheduled_step"]), float(r["loss_at_shrunken_weights"])
        assert t > 0
        for field in ("slope", "curvature"):
            assert 0 < float(r["momentum_" + field]) < float(r["batch_" + field])
        fixed, maximum = {}, {}
        for label in ("momentum", "batch"):
            a, b = float(r[label + "_slope"]), float(r[label + "_curvature"])
            fixed[label] = a * t - b * t**2 / 2
            maximum[label] = a**2 / (2 * b)
            assert isclose(a / b, float(r[label + "_best_step"]), rel_tol=1e-12)
            for rule, drop in (("scheduled", fixed[label]), ("best", maximum[label])):
                assert isclose(loss - drop, float(r[f"{label}_{rule}_loss"]), abs_tol=1e-13, rel_tol=1e-12)
        assert fixed["momentum"] < fixed["batch"] and maximum["momentum"] > maximum["batch"]
        multiples.append(float(r["momentum_best_step"]) / t)
        assert mom[k] > zero[k]
    assert (round(min(multiples), 2), round(max(multiples), 2)) == (11.58, 13.57)
    print(f"  改选动量的 {len(added)} 对中，动量方向的 a、b 均为正且较小，等长降幅较小，"
          f"最大降幅 a²/(2b) 较大。动量方向最优步长为预定步长的 {min(multiples):.2f}–{max(multiples):.2f} 倍。")

    # 第 2 步试走只用于选择已有的整条轨迹。两条轨迹各取实际采用的最后一步。
    print("探索性事后比较，12 个种子各三种条件。未在第 2 步切换系数，不计试走成本。")
    baseline = mean(zero.values())
    checks, averages = [], []
    for title, selected in (("始终用零动量", set()), ("第 2 步等长试走", scheduled),
                            ("第 2 步各取最佳非负步长", best), ("始终用 0.95", pairs)):
        avg = mean(mom[k] if k in selected else zero[k] for k in pairs)
        averages.append(avg)
        relative = avg / baseline - 1
        checks.append((round(avg, 6), round(100 * relative, 2)))
        print(f"  {title}，{len(selected)}/{len(pairs)} 对取 β=0.95，"
              f"第 96 步平均训练损失 {avg:.9f}，相对始终用零动量 {relative:+.2%}")
    assert checks == [(.003283, 0.), (.003989, 21.51), (.004147, 26.31), (.004267, 29.98)]
    extra = fsum(mom[k] - zero[k] for k in added)
    assert isclose(extra / len(pairs), averages[2] - averages[1], abs_tol=1e-15)
    assert round(extra / len(pairs), 8) == .00015753
    print(f"  改选的 {len(added)} 对终点损失均较高，合计增加 {extra:.10f}，"
          f"除以全部 {len(pairs)} 对，平均损失增加 {extra / len(pairs):.8f}。")
    later = [choices(step) for step in range(17, 33)]
    assert all(not scheduled and not best for scheduled, best in later)
    print(f"第 17–32 步逐步核对，两种试走规则每步均选零动量 {len(pairs)}/{len(pairs)} 对")


    # 第 95 步的两个试走都从同一条动量轨迹出发。另取从头使用零动量的实际损失。
    case = (392003, 64)
    eq_set, opt_set = choices(95)
    assert eq_set == opt_set == {case}
    trial = optimum[case, 95]
    ref95, swap95 = (float(trial[d + "_scheduled_loss"]) for d in ("momentum", "batch"))
    zeros = [r for r in steps("reverse_path_steps", 33)
             if key(r) == case and int(r["step"]) == 95]
    assert len(zeros) == 1
    zero95 = float(zeros[0]["batch_scheduled_loss"])
    assert zero95 < ref95 < swap95 and zero[case] < mom[case]
    print("  倒数第二步的个例，种子 392003、条件数 64。第 95 步两种规则均选动量。")
    print(f"    同一起点等长试走，动量 {ref95:.8f}，当前批次 {swap95:.8f}。"
          f"从头用零动量，第 95 步 {zero95:.8f}。")
    print(f"    第 96 步实际训练损失，动量 {mom[case]:.8f}，零动量 {zero[case]:.8f}。")


def compare(high, low):
    """同一批种子和条件下比较两档峰值。每对风险按 β=0、β=0.95 排列。"""
    assert high.keys() == low.keys()
    for title, group in [("调低前", high), ("调低后", low)]:
        zero, mom = zip(*group.values())
        print(f"  {title}平均风险 {mean(zero):.8f}、{mean(mom):.8f}，"
              f"零动量领先 {sum(x < y for x, y in group.values())} 对，"
              f"0.95 组领先 {sum(y < x for x, y in group.values())} 对")
    changes = {k: (low[k][0] - high[k][0], low[k][1] - high[k][1]) for k in high}
    dz, dm = map(mean, zip(*changes.values()))
    larger = {k for k, (x, y) in changes.items() if x > y}
    print(f"  平均增量 {dz:.8f}、{dm:.8f}，增量之差 {dz - dm:+.8f}，"
          f"零动量增量更大 {len(larger)}/{len(high)} 对，"
          f"0.95 组增量更大 {sum(x < y for x, y in changes.values())}/{len(high)} 对")
    return larger


def endpoints(archive):
    print("\n二、共用峰值从 0.1 降到 0.03，第 96 步超额风险（依次为零动量、0.95）")
    rows = table(archive, "momentum_endpoints")
    high, low = ({(int(r["seed"]), int(r["condition"])):
                  (float(r["risk_batch"]), float(r["risk_momentum"]))
                  for r in rows if float(r["rate"]) == rate} for rate in (0.1, 0.03))
    assert len(high) == 36 and all(x < y for x, y in high.values())
    larger = compare(high, low)
    still_lower = {k for k in larger if low[k][0] < low[k][1]}
    both_up = sum(all(a < b for a, b in zip(high[k], low[k])) for k in high)
    print(f"  两组风险均上升 {both_up} 对。零动量组增量更大的配对中，"
          f"仍由零动量组领先 {len(still_lower)} 对")

    # 固定两组各自的更新矩阵时，同初值和相同衰减使终点权重差缩至原来的 0.3 倍。
    # √R 是加权误差范数。由三角不等式，调低后两范数之差的绝对值至多为下列上界。
    gap = {k: sqrt(x) - sqrt(y) for k, (x, y) in low.items()}
    bound = {k: 0.3 * (sqrt(x) + sqrt(y)) for k, (x, y) in high.items()}
    print("比较逐步重算所得的加权距离差与固定更新矩阵时的假设上限")
    for condition in (1, 16, 64, None):
        keys = [k for k in gap if condition is None or k[1] == condition]
        overtook = {k for k in keys if gap[k] > 0}
        exceeded = {k for k in keys if abs(gap[k]) > bound[k]}
        label = f"条件数 {condition}" if condition else "全部"
        print(f"  {label}，0.95 组反超 {len(overtook)}/{len(keys)}，"
              f"实测差的绝对值超过假设上限 {len(exceeded)}/{len(keys)}，其中反超 {len(overtook & exceeded)} 对")
    key = (392001, 1)
    print(f"  种子 392001、条件数 1，实测距离差 {gap[key]:.6f}，固定更新矩阵时上限 {bound[key]:.6f}")
    g, b = mean(gap.values()), mean(bound.values())
    print(f"  零动量组减 0.95 组，实测平均距离差 {g:.8f}，假设上限的均值 {b:.8f}，两者之差 {g - b:.8f}")

    print("\n十七档峰值中的两段相邻比较（三个开发种子，每个种子三种条件，超额风险的算术均值）")
    grid, initial = {}, {}
    for r in table(archive, "regression_grid_runs"):
        if r["phase"] != "development" or r["method"] not in ("Muon-batch", "Muon-momentum"):
            continue
        s, c = int(r["seed"]), int(r["condition"])
        key = float(r["rate"]), s, c, r["method"]
        assert key not in grid
        start = float(r["initial_risk"])
        initial.setdefault((s, c), start)
        assert initial[s, c] == start
        grid[key] = float(r["final_risk"])
    rates = sorted({rate for rate, *_ in grid})
    pairs = {(s, c) for _, s, c, _ in grid}
    assert pairs == {(s, c) for s in range(391001, 391004) for c in (1, 16, 64)}
    assert len(rates) == 17 and len(grid) == 2 * len(pairs) * len(rates)

    def risks(rate):
        return {(s, c): (grid[rate, s, c, "Muon-batch"], grid[rate, s, c, "Muon-momentum"])
                for s, c in pairs}

    intervals = (rates.index(0.1), rates.index(0.03) + 2)
    assert isclose(*(rates[i - 1] / rates[i] for i in intervals))
    assert [(round(rates[i], 5), round(rates[i - 1], 5)) for i in intervals] == [
        (.1, .07401), (.05477, .04054)]
    for i in intervals:
        print(f"峰值 {rates[i]:.5f} → {rates[i - 1]:.5f}")
        before, after = risks(rates[i]), risks(rates[i - 1])
        larger = compare(before, after)
        # 增量保留升降方向。比较变化幅度时，先在每一对内分别取绝对值。
        magnitude = {k: abs(after[k][0] - before[k][0]) - abs(after[k][1] - before[k][1])
                     for k in pairs}
        assert all(d != 0 for d in magnitude.values())
        larger_magnitude = {k for k, d in magnitude.items() if d > 0}
        count = len(larger_magnitude)
        assert count == (0 if i == intervals[0] else 7)
        print(f"  按风险增量的绝对值比较，零动量组变化幅度更大 {count}/{len(pairs)} 对，"
              f"0.95 组变化幅度更大 {len(pairs)-count}/{len(pairs)} 对")
        # 两组增量的大小次序不能区分各组的风险是升是降。
        assert all(before[k][j] != after[k][j] for k in pairs for j in (0, 1))
        assert all(after[k][0] - before[k][0] != after[k][1] - before[k][1] for k in pairs)
        zero_up, mom_up = ({k for k in pairs if after[k][j] > before[k][j]} for j in (0, 1))
        overtook = {k for k in pairs if before[k][0] < before[k][1] and after[k][0] > after[k][1]}
        both_up = len(zero_up & mom_up)
        both_down = len(pairs - zero_up - mom_up)
        if i == intervals[0]:
            assert (both_up, both_down, len(pairs - zero_up), len(larger)) == (3, 1, 6, 1)
            assert not overtook
        else:
            assert (both_up, both_down, len(pairs - zero_up)) == (8, 0, 0)
            assert len(larger) == 7 and larger == larger_magnitude == overtook
        print(f"  两组风险均上升 {both_up} 对，均下降 {both_down} 对，"
              f"零动量降而 0.95 升 {len(mom_up-zero_up)} 对，零动量升而 0.95 降 {len(zero_up-mom_up)} 对")
        print(f"  零动量组风险下降 {len(pairs-zero_up)}/{len(pairs)} 对，"
              f"0.95 组反超 {len(overtook)}/{len(pairs)} 对，其中零动量组增量更大 {len(larger & overtook)} 对")


def validation(rows):
    # 两项 CE 贡献都以全部验证图数为分母。先合并各次预测，再在错分记录内算几何平均。
    n = sum(int(r["validation_n"]) for r in rows)
    wrong = sum(round(int(r["validation_n"]) * float(r["validation_error_fraction"])) for r in rows)

    def pooled(column):
        return sum(int(r["validation_n"]) * float(r[column]) for r in rows) / n

    error_mass = pooled("validation_wrong_ce_mass")
    correct_mass = pooled("validation_correct_ce_mass")
    ce = pooled("validation_ce")
    assert isclose(error_mass + correct_mass, ce, abs_tol=1e-12)
    p = exp(-error_mass * n / wrong)
    print(f"    错分 {wrong}/{n}（{wrong / n:.4%}），错分时正确类别概率的几何平均 {p:.5%}")
    print(f"    错分贡献 {error_mass:.6f}，正确贡献 {correct_mass:.6f}，平均交叉熵 {ce:.6f}")
    return ce, error_mass, correct_mass


def fashion(archive):
    print("图 8，服饰分类验证交叉熵与错分贡献（纳特/图）")
    first = table(archive, "fashion_schedule_trajectory")
    fresh = table(archive, "fashion_schedule_confirm_runs")
    results = {}
    for rows, n, schedule, step in [(first, 5, 3600, 3600), (first, 5, 20000, 3600),
                                    (first, 5, 3600, 20000), (fresh, 6, 3600, 20000),
                                    (fresh, 6, 20000, 20000)]:
        print(f"{n} 个种子，{schedule} 步日程，第 {step} 步")
        values = {}
        for label, rate in [("小", 0.00125), ("大", 0.0025)]:
            group = [r for r in rows if int(r["schedule_steps"]) == schedule
                     and int(r["step"]) == step and float(r["lr"]) == rate]
            assert len(group) == len({r["seed"] for r in group}) == n
            print(f"  {label}峰值")
            values[label] = validation(group)
        results[n, schedule, step] = values
        gap = values["小"][0] - values["大"][0]
        print(f"  小峰值减大峰值 {gap:+.6f}")

    for title, before, after in [
        ("五个种子，短日程第 20000 步减第 3600 步", (5, 3600, 3600), (5, 3600, 20000)),
        ("六个种子，第 20000 步长日程减短日程", (6, 3600, 20000), (6, 20000, 20000)),
    ]:
        print(title)
        changes = {}
        for label in ("小", "大"):
            a, b = results[before][label], results[after][label]
            ce, wrong, correct = (y - x for x, y in zip(a, b))
            changes[label] = ce
            print(f"  {label}峰值，错分贡献变化 {wrong:+.6f}，正确贡献变化 {correct:+.6f}，"
                  f"平均交叉熵变化 {ce:+.6f}")
        diff = changes["小"] - changes["大"]
        print(f"  交叉熵增量之差（小峰值减大峰值）{diff:+.6f}")



def matched_models(archive):
    # 相对第 32 步可能与训练终点重合，按实际步号索引，始终只记一对模型。
    paths = {}
    for r in table(archive, "one_step_followup_forks"):
        k = (int(r["seed"]), int(r["condition"]), int(r["fork"]))
        step = int(r["step"])
        path = paths.setdefault(k, {})
        assert step not in path and step == k[2] + int(r["horizon"]) - 1
        path[step] = r
    assert len(paths) == 108
    wins = Counter()
    ratios = {}
    behind = Counter()
    leads = Counter()
    assert len({(s, c) for s, c, _ in paths}) == 36
    assert Counter(s for s, c, k in paths) == Counter({s: 9 for s in range(392001, 392013)})
    assert all({k for s, c, k in paths if (s,c)==group} == {33,49,65}
               for group in {(s,c) for s,c,_ in paths})
    for key, path in paths.items():
        fork = key[2]
        assert path.keys() == {fork, fork + 3, fork + 15, fork + 31, 96}
        gap = {step: float(row["loss_reference"]) - float(row["loss_branch"])
               for step, row in path.items()}
        assert gap[fork] > 0
        ratios[key] = abs(gap[96]) / gap[fork]
        # 第 16 步从各自换向当步算起，终点始终用训练第 96 步。
        assert all(gap[x] != 0 for x in (fork+15, fork+31, 96))
        leads[gap[fork+15] > 0, gap[96] > 0] += 1
        if gap[96] > 0:
            behind[gap[fork + 15] < 0, gap[fork + 31] < 0] += 1
        r = path[96]
        comparison = []
        for metric in ("loss", "risk"):
            a, b = float(r[metric + "_branch"]), float(r[metric + "_reference"])
            assert a != b
            comparison.append(a < b)
        wins[tuple(comparison)] += 1
    # 以每条支路自己的换向时刻为基准。同一种子先对三种条件和三个换向时点平均。
    sample = {}
    for (seed, condition, fork), path in paths.items():
        sample[seed, condition, fork] = [path[i] for i in (fork, fork+3, fork+15, fork+31, 96)]
    def difference(row, metric="loss"):
        return float(row[metric+"_reference"]) - float(row[metric+"_branch"])
    def fraction(row, metric="loss", ref="reference"):
        return difference(row, metric) / float(row[metric+"_"+ref])
    smaller = [p for p in sample.values() if abs(difference(p[1])) < abs(difference(p[0]))]
    paradox = [p for p in smaller if fraction(p[1]) > fraction(p[0])]
    assert (len(smaller), len(paradox)) == (59, 32)
    assert all(float(p[1]["loss_reference"]) < float(p[0]["loss_reference"]) for p in paradox)
    print(f"换向当步至相对第 4 步，训练损失绝对差缩小 {len(smaller)} 对，其中改用当步分母后相对差增大 {len(paradox)} 对")
    print("换向后第 1、4、16、32 步和训练终点，各种子的九对均值再取中位数")
    for ref in ("before", "reference"):
        for metric in ("loss", "risk"):
            vals = []
            for step in range(5):
                group = [mean(fraction(p[step],metric,ref) for (s,c,k),p in sample.items() if s == seed)
                         for seed in sorted({s for s,c,k in sample})]
                vals.append(median(group))
            print("  ", ref, metric, " ".join(f"{v:.2%}" for v in vals))
            if ref == "reference" and metric == "loss":
                stored = {r["checkpoint"]: float(r["paired_gain_pct_median"])
                          for r in table(archive, "fork_effect_scales_summary")
                          if (r["stratum"], r["level"], r["metric"]) == ("all", "all", "loss")}
                assert all(isclose(100*v, stored[t]) for t, v in zip(("1", "4", "16", "32", "final"), vals))
                pooled = median(fraction(p[0]) for p in sample.values())
                assert (round(100 * vals[0], 2), round(100 * pooled, 2)) == (13.28, 12.00)
                print(f"  图 5 换向当步，每个种子先平均九对相对差，12 个均值的中位数 {vals[0]:.2%}，"
                      f"直接取 108 对相对差的中位数 {pooled:.2%}")
    print("  换向组损失更低的对数", [sum(difference(p[i]) > 0 for p in sample.values()) for i in range(5)])
    print("  参照组从换向后累计降幅更大的对数", [sum(difference(p[i]) < difference(p[0]) for p in sample.values()) for i in range(1,5)])
    example = sample[392001,1,33]
    print("  种子 392001、条件数 1 的第 33、48、96 步相对差", " ".join(f"{fraction(example[i]):.2%}" for i in (0,2,4)))
    both = wins[True, True]
    print("第 96 步换向组的终点表现")
    print(f"  训练损失更低 {both + wins[True, False]} 对，超额风险更低 {both + wins[False, True]} 对")
    print(f"  两项都低 {both} 对，两项都高 {wins[False, False]} 对，"
          f"仅训练损失低 {wins[True, False]} 对，仅超额风险低 {wins[False, True]} 对")
    seed, condition, fork = largest = max(ratios, key=ratios.get)
    print(f"  训练损失绝对差缩小 {sum(v < 1 for v in ratios.values())}/{len(ratios)} 对，"
          f"终点与换向当步的绝对差之比最大为 {ratios[largest]:.2%}（约 {ratios[largest]:.1%}，"
          f"种子 {seed}、条件数 {condition}、第 {fork} 步换向）")
    top, lost, gained, bottom = [leads[a,b] for a in (True,False) for b in (True,False)]
    assert (top, lost, gained, bottom) == (58,26,20,4)
    # 比较同一条换向支路自己的损失，区分相对名次与损失增减。
    lost_paths = [p for p in sample.values() if difference(p[2]) > 0 and difference(p[-1]) < 0]
    improving = sum(float(p[-1]["loss_branch"]) < float(p[2]["loss_branch"]) for p in lost_paths)
    assert len(lost_paths) == lost and improving == 25
    print(f"  换向组在相对第 16 步领先、训练第 96 步落后的 {lost} 对中，"
          f"有 {improving} 对的换向组终点损失低于自身在相对第 16 步的损失。这里只比较两个时点。")
    assert top+gained == sum(behind.values()) == both+wins[True,False]
    assert behind[False,True] == 8 and gained+behind[False,True] == 28
    print("单步换向后的训练损失。行是相对第 16 步，列是训练第 96 步，均按换向组、参照组的顺序")
    print(f"  换向组领先   {top:2} {lost:2}   行合计 {top+lost}")
    print(f"  参照组领先   {gained:2} {bottom:2}   行合计 {gained+bottom}")
    print(f"  终点领先对数 {top+gained:2} {lost+bottom:2}   总计 {len(paths)}")
    print(f"  两个时点领先方不同 {lost+gained} 对。换向组的领先对数净减少 {lost-gained} 对。")
    print(f"  终点换向组领先的配对中，相对第 16 步落后 {gained} 对，另有 {behind[False, True]} 对只在相对第 32 步落后。")
    n = sum(behind.values())
    print(f"  终点训练损失领先的配对中，相对第 16、32 步至少一次落后 {n-behind[False, False]}/{n} 对"
          f"（仅第 16 步 {behind[True, False]}，仅第 32 步 {behind[False, True]}，两次 {behind[True, True]}）")

    trials = table(archive, "direction_linesearch_steps")
    assert len(trials) == 3420
    # 批次方向的一阶降幅若更大、但终点损失也更高，就出现了次序变化。反之亦然。
    def delta(r, column):
        return float(r["batch_" + column]) - float(r["momentum_" + column])
    reversals = [r for r in trials if delta(r, "slope") * delta(r, "scheduled_loss") > 0]
    print(f"  {len(trials)} 次等长试走中有 {len(reversals)} 次走完一步与起点排序相反")
    example = next(r for r in reversals if (r["seed"], r["condition"], r["step"]) == ("392008", "16", "9"))
    step = float(example["scheduled_step"])
    linear = step * delta(example, "slope")
    quadratic = 0.5 * step**2 * delta(example, "curvature")
    assert isclose(quadratic-linear, delta(example, "scheduled_loss"), abs_tol=1e-13)
    print(f"  种子 392008、条件数 16、第 9 步，批次方向减动量方向，一阶降幅差 {linear:.6f}，"
          f"二次项差 {quadratic:.6f}，终点损失差 {quadratic-linear:.6f}")


def paired_interval(diffs, ref=None, sign=1):
    """由每个种子的差值算双侧 95% 配对 t 区间。归档对比方向相反时，将上下限取反并互换。"""
    n = len(diffs)
    t975 = {4: 2.7764451051977987, 5: 2.570581835636314, 23: 2.0686576104190406}
    d = mean(diffs)
    half = t975[n - 1] * stdev(diffs) / sqrt(n)
    if ref is None:
        return d, d-half, d+half
    count, low, high = ("n", "lower95", "upper95") if "n" in ref else ("pairs", "low", "high")
    assert int(ref[count]) == n
    for field, value in [("mean", sign*d), (low, sign*d-half), (high, sign*d+half)]:
        assert isclose(float(ref[field]), value, abs_tol=1e-10)
    return d, d-half, d+half


def primary_comparison(archive):
    """表 3。按式（19）选取峰值，用同一批 24 个新种子比较两组 Muon。"""
    methods = ("Muon-momentum", "Muon-batch")
    dev, confirm = {}, {}
    for row in table(archive, "regression_grid_runs"):
        if row["method"] not in methods:
            continue
        k = row["method"], float(row["rate"]), int(row["seed"]), int(row["condition"])
        sample = dev if row["phase"] == "development" else confirm
        assert row["phase"] in ("development", "confirmation") and k not in sample
        sample[k] = float(row["initial_risk"]), float(row["final_risk"])
    dev_seeds, seeds = range(391001, 391004), range(673101, 673125)
    conditions = (1, 16, 64)
    grid = sorted({lr for _, lr, _, _ in dev})
    assert len(grid) == 17 and len(dev) == 2 * len(grid) * 9
    assert {seed for _, _, seed, _ in confirm} == set(seeds)

    def score(method, rate):
        return mean(final / initial for seed in dev_seeds for c in conditions
                    for initial, final in [dev[method, rate, seed, c]])

    def picked(candidates):
        return tuple(min(candidates, key=lambda rate: (score(method, rate), rate))
                     for method in methods)

    def ratio(rates, noise):
        logs = []
        for seed in seeds:
            paired = []
            for c in conditions:
                (i1, m), (i0, z) = (confirm[method, lr, seed, c]
                                    for method, lr in zip(methods, rates))
                assert isclose(i1, i0, rel_tol=1e-13) and m > z > 0
                paired.append(log((m + noise) / (z + noise)))
            logs.append(mean(paired))
        return tuple(map(exp, paired_interval(logs)))

    coarse = picked(grid[::4])
    dense = picked(grid)
    assert coarse == (.1, .1) and round(dense[0], 5) == .17321 and dense[1] == .1
    assert round(ratio(coarse, 0)[0], 2) == 6.40
    print("表 3，十七档选峰值，0.95 组与零动量组的峰值分别为 %.5f 和 %.5f。" % dense)
    for metric, noise, digits, rounded in (
        ("excess_risk", 0, 2, (4.80, 4.54, 5.07)),
        ("prediction_risk", .0032, 3, (1.157, 1.146, 1.168)),
    ):
        values = ratio(dense, noise)
        assert tuple(round(v, digits) for v in values) == rounded
        refs = [r for r in table(archive, "regression_prediction_risk")
                if r["metric"] == metric and r["condition"] == "all"
                and (r["numerator"], r["denominator"]) == methods]
        assert len(refs) == 1 and int(refs[0]["seeds"]) == 24
        for field, value in zip(("geometric_mean", "low95", "high95"), values):
            assert isclose(value, float(refs[0][field]), abs_tol=1e-10)
        gm, lo, hi = values
        title = "预设主比较，超额风险" if not noise else "同批加回噪声，总预测损失"
        print(f"  {title}比（0.95 组除以零动量组）{gm:.6f} [{lo:.6f}, {hi:.6f}]，"
              f"相对差 {gm - 1:+.2%}。")
    other_seeds = {int(r['seed']) for r in table(archive, 'momentum_sweep_runs')
                   if r['phase'] == 'confirmation'}
    assert len(other_seeds) == 24 and set(seeds).isdisjoint(other_seeds)


def momentum_sweep(archive):
    """从表 4 的逐次记录复核选参，再以新种子为单位计算风险比。"""
    betas = (0., .5, .8, .9, .95, .99)
    conditions = (1, 16, 64)
    dev_seeds = range(391001, 391004)
    seeds = range(784101, 784125)
    rows = table(archive, "momentum_sweep_runs")
    dev, confirm, initial = {}, {}, {}
    for r in rows:
        b, lr = float(r["beta"]), float(r["lr"])
        s, k = int(r["seed"]), int(r["condition"])
        start, end = float(r["initial_risk"]), float(r["final_risk"])
        assert start > 0 and end > 0 and b in betas and k in conditions
        initial.setdefault((s, k), start)
        assert initial[s, k] == start
        if r["phase"] == "development":
            assert s in dev_seeds
            dev[b, lr, s, k] = end / start
        else:
            assert r["phase"] == "confirmation" and s in seeds
            confirm[b, s, k] = lr, end
    grid = sorted({lr for _, lr, _, _ in dev})
    assert len(rows) == 1350 and len(grid) == 17 and len(dev) == 918 and len(confirm) == 432
    scores = {(b, lr): mean(dev[b, lr, s, k] for s in dev_seeds for k in conditions)
              for b in betas for lr in grid}
    rates = {b: min(grid, key=lambda lr: scores[b, lr]) for b in betas}
    positive = min(betas[1:], key=lambda b: scores[b, rates[b]])
    assert positive == .5 and all(lr == rates[b] for (b, s, k), (lr, _) in confirm.items())

    paired_rows = table(archive, "momentum_sweep_pairs")
    summary_rows = table(archive, "momentum_sweep_summary")
    pairs = {(float(r["beta"]), r["condition"], r["metric"], int(r["seed"])): r for r in paired_rows}
    summary = {(float(r["beta"]), r["condition"], r["metric"]): r for r in summary_rows}
    assert len(paired_rows) == len(pairs) == 1152 and len(summary_rows) == len(summary) == 48
    print(f"\n表 4，开发种子选出的最佳正系数为 {positive}，24 个新种子的几何平均比与逐项 95% 配对 t 区间")
    print("  同一种子先平均三种条件的对数比，以零动量组为分母。总预测损失两组均加 0.0032。")
    for b in betas:
        for metric, label, floor in (("excess", "超额风险", 0.), ("prediction", "总预测损失", .0032)):
            logs = {(s, k): log((confirm[b, s, k][1] + floor) / (confirm[0., s, k][1] + floor))
                    for s in seeds for k in conditions}
            for condition in ("all", *conditions):
                subset = conditions if condition == "all" else (condition,)
                sample = [mean(logs[s, k] for k in subset) for s in seeds]
                key = b, str(condition), metric
                for s, value in zip(seeds, sample):
                    pair = pairs[(*key, s)]
                    assert isclose(float(pair["log_ratio"]), value, abs_tol=1e-12)
                    assert isclose(float(pair["ratio"]), exp(value))
                ref = summary[key]
                assert int(ref["seeds"]) == len(seeds) and float(ref["lr"]) == rates[b]
                assert int(ref["selected_positive"]) == int(b == positive)
                assert isclose(float(ref["dev_score"]), scores[b, rates[b]])
                better = sum(x < 0 for x in sample)
                assert better == int(ref["beta_lower"])
                assert sum(x > 0 for x in sample) == int(ref["zero_lower"])
                ratio, lo, hi = map(exp, paired_interval(sample))
                for field, val in (("ratio", ratio), ("low95", lo), ("high95", hi)):
                    assert isclose(float(ref[field]), val, abs_tol=1e-12)
                if condition == "all" and (b == positive or (b == .95 and metric == "prediction")):
                    print(f"  β={b:.2f}，峰值 {rates[b]:.5f}，{label}比 {ratio:.6f} "
                          f"[{lo:.6f}, {hi:.6f}]，相对差 {ratio-1:+.2%} "
                          f"[{lo-1:+.2%}, {hi-1:+.2%}]")
                elif condition == 64 and b == positive and metric == "prediction":
                    print(f"  仅条件数 64，β={b:.2f}，总预测损失较低 {better}/{len(seeds)} 对，"
                          f"损失比 {ratio:.6f} [{lo:.4f}, {hi:.4f}]")
    print(f"  六档动量的 {len(pairs)} 行配对及 {len(summary)} 行汇总均已核对。")


def long_schedule_changes(data, seeds):
    """同一长日程下，按种子分解第 3600 步相对第 2000 步的验证损失变化。"""
    print("  两万步日程，第 2000 步至第 3600 步，每项贡献都以全部验证图为分母（纳特/图）")
    changes = {}
    for label, rate in (("小", .00125), ("大", .0025)):
        levels = []
        for step in (2000, 3600):
            group = [data[s, 20000, step, rate] for s in seeds]
            for r in group:
                assert int(r["validation_n"]) == 6000
                assert isclose(float(r["validation_accuracy"]) + float(r["validation_error_fraction"]), 1)
                assert isclose(float(r["validation_correct_ce_mass"]) + float(r["validation_wrong_ce_mass"]),
                               float(r["validation_ce"]), rel_tol=1e-12)
            levels.append([[float(r["validation_" + field]) for r in group]
                           for field in ("correct_ce_mass", "wrong_ce_mass", "ce", "error_fraction")])
        # 每个种子的验证图数相同，合并错分记录后的平均损失为错分贡献均值除以错误率均值。
        p, q = [], []
        for _, wrong, _, error in levels:
            p.append(mean(error))
            q.append(exp(-mean(wrong) / p[-1]))
        deltas = [[y - x for x, y in zip(a, b)] for a, b in zip(*levels)]
        correct, wrong, ce, error = map(mean, deltas)
        assert isclose(correct + wrong, ce, abs_tol=1e-13)
        assert isclose(p[1] - p[0], error, abs_tol=1e-13)
        assert all(d < 0 if label == "小" else d > 0 for d in deltas[1])
        if label == "小":
            assert (round(correct, 5), round(wrong, 5), round(ce, 5)) == (-.02150, -.01336, -.03485)
        else:
            assert (round(correct, 5), round(wrong, 5), round(ce, 5)) == (-.02141, .01568, -.00573)
            assert [round(100 * x, 2) for x in p + q] == [11.79, 11.33, 12.83, 10.27]
        changes[label] = correct, wrong, ce
        print(f"    {label}峰值，正确贡献 {correct:+.8f}，错分贡献 {wrong:+.8f}"
              f"（{len(seeds)} 个种子均{'下降' if wrong < 0 else '上升'}），交叉熵 {ce:+.8f}")
        print(f"    错误率 {p[0]:.2%} → {p[1]:.2%}（{100 * error:+.3f} 个百分点），"
              f"错分时真实类别概率的几何均值 {q[0]:.2%} → {q[1]:.2%}")
    correct, wrong, ce = (a - b for a, b in zip(changes["小"], changes["大"]))
    assert isclose(correct + wrong, ce, abs_tol=1e-13) and round(ce, 5) == -.02912
    print(f"    小峰值减大峰值，正确贡献增量之差 {correct:+.6f}，错分贡献增量之差 {wrong:+.6f}，"
          f"交叉熵增量之差 {ce:+.6f}")


def paired_schedules(archive):
    checkpoints = [(3600, step) for step in (3600, 6000, 10000, 20000)]
    checkpoints += [(20000, step) for step in (2000, 3600, 20000)]
    rows = [r for r in table(archive, "fashion_schedule_trajectory")
            if (int(r["schedule_steps"]), int(r["step"])) in checkpoints]
    data = {(r["seed"], int(r["schedule_steps"]), int(r["step"]), float(r["lr"])): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == 5 and len(data) == len(rows) == 2 * len(seeds) * len(checkpoints)
    for seed in seeds:
        for column in ("initial_hash", "first_batch_hash"):
            values = {r[column] for r in rows if r["seed"] == seed}
            assert len(values) == 1 and "" not in values
        for step in {r["step"] for r in rows}:
            hashes = {r["batch_hash"] for r in rows if r["seed"] == seed and r["step"] == step}
            assert len(hashes) == 1 and "" not in hashes
    stored = {(r["contrast"], r["schedule_steps"], int(r["step"])): r
              for r in table(archive, "fashion_schedule_contrasts")
              if r["metric"] == "validation_ce" and r["step"]
              and r["contrast"] in ("small_minus_large", "rate_difference_stretched_minus_short_tail")}
    print("图 8a，五对按种子匹配，初值和同一步的批次序列一致")
    print("  平均验证交叉熵差（小峰值减大峰值，纳特/图）及逐时点 95% 配对 t 区间")
    gaps = {}
    for schedule, step in checkpoints:
        diffs = [float(data[s, schedule, step, .00125]["validation_ce"])
                 - float(data[s, schedule, step, .0025]["validation_ce"]) for s in seeds]
        if step == 3600:
            gaps[schedule] = diffs
        ref = stored["small_minus_large", str(schedule), step]
        d, lo, hi = paired_interval(diffs, ref)
        ahead = sum(x < 0 for x in diffs)
        behind = sum(x > 0 for x in diffs)
        assert ahead == int(ref["negative_seeds"]) and behind == int(ref["positive_seeds"])
        print(f"  {schedule} 步日程，第 {step} 步，{d:+.5f} [{lo:.5f}, {hi:.5f}]，"
              f"小峰值领先 {ahead}/{len(seeds)} 对，大峰值领先 {behind}/{len(seeds)} 对")
    long_schedule_changes(data, seeds)
    diffs = [long - short for short, long in zip(gaps[3600], gaps[20000])]
    ref = stored["rate_difference_stretched_minus_short_tail", "", 3600]
    d, lo, hi = paired_interval(diffs, ref)
    negative = sum(x < 0 for x in diffs)
    assert negative == int(ref["negative_seeds"])
    print(f"  第 3600 步，两档峰值的损失差随日程的变化（长减短）{d:+.5f} [{lo:.5f}, {hi:.5f}]，"
          f"负值 {negative}/{len(seeds)} 对")

    fresh = table(archive, "fashion_schedule_confirm_runs")
    seeds = sorted({r["seed"] for r in fresh})
    assert len(seeds) == 6 and len(fresh) == 4 * len(seeds)
    diffs = []
    for seed in seeds:
        group = [r for r in fresh if r["seed"] == seed]
        assert len(group) == 4 and all(int(r["step"]) == 20000 for r in group)
        for column in ("initial_hash", "first_batch_hash", "batch_hash"):
            assert len({r[column] for r in group}) == 1 and group[0][column]
        ce = {(int(r["schedule_steps"]), float(r["lr"])): float(r["validation_ce"]) for r in group}
        small, large = (ce[20000, lr] - ce[3600, lr] for lr in (.00125, .0025))
        diffs.append(small - large)
    ref = next(r for r in table(archive, "fashion_schedule_confirm_summary") if r["contrast"] == "interaction")
    d, lo, hi = paired_interval(diffs, ref)
    print(f"图 8b，另六对，第 20000 步长日程减短日程的增量之差（小减大）"
          f"{d:+.5f} [{lo:.5f}, {hi:.5f}]")


def image_peaks(archive):
    print("\n三、图像分类，两档峰值的交叉熵差均为小峰值 0.00125 减大峰值 0.0025（纳特/图）")
    small, large = .00125, .0025

    def pairs(rows, n, steps):
        data = {(r["seed"], float(r["lr"])): r for r in rows}
        seeds = sorted({s for s, _ in data})
        assert len(seeds) == n and len(rows) == len(data) == 2 * n
        grouped = {}
        for seed in seeds:
            a, b = data[seed, small], data[seed, large]
            for field in ("initial_hash", "first_batch_hash"):
                assert a[field] == b[field] and a[field]
            if steps:
                assert int(a["steps"]) == int(b["steps"]) == steps
                assert a["batch_hash"] == b["batch_hash"] and a["batch_hash"]
            else:
                # 限时训练的总步数可以不同，不能要求全部批次的指纹相同。
                assert all(round(float(r["train_seconds"]), 1) == 10 for r in (a, b))
            grouped[seed] = a, b
        return grouped

    development = table(archive, "repeat_peak_selection_runs")
    choices = table(archive, "repeat_peak_selection_summary")
    assert len(development) == 32 and len(choices) == 4
    labels = {"mnist": "手写数字", "fashion": "服饰分类"}
    print("表 5，四个新开发种子的验证交叉熵")
    for ref in choices:
        ds, budget = ref["dataset"], ref["budget"]
        rows = [r for r in development if r["dataset"] == ds and r["budget"] == budget]
        steps = 3600 if budget == "steps" else None
        runs = pairs(rows, 4, steps)
        if ds == "fashion" and steps == 3600:
            assert all(r["stage"] == "development" and r["method"] == "muon" for r in rows)
            fashion_dev = runs
        x, y = (mean(float(p[i]["validation_ce"]) for p in runs.values()) for i in (0, 1))
        assert isclose(x, float(ref["small_mean_ce"])) and isclose(y, float(ref["large_mean_ce"]))
        assert isclose(x-y, float(ref["small_minus_large"]))
        assert float(ref["selected_lr"]) == (small if x < y else large)
        assert all((float(a["validation_ce"]) - float(b["validation_ce"])) * (x-y) > 0
                   for a, b in runs.values())
        print(f"  {labels[ds]}，{'3600 步' if steps else '10 秒'}，小 {x:.5f}，大 {y:.5f}，差 {x-y:+.5f}，"
              f"四对均选 {ref['selected_lr']}")

    print("图 7 和表 6，每项任务五对，正式训练的平均测试交叉熵、配对差及逐项 95% 配对 t 区间")
    recorded = {(r["dataset"], r["seed"]): r for r in table(archive, "horizon_effects_by_seed")}
    summary = {(r["dataset"], r["contrast"]): r for r in table(archive, "horizon_effects_summary")}
    timed = {r["dataset"]: r for r in table(archive, "paired_time_rates_summary")}
    for ds, title in labels.items():
        markers = {}
        for budget, stem in (("3600", f"image_boundary_{ds}_steps_confirm"),
                             ("20000", f"long_step_rates_{ds}"), ("time", f"paired_time_rates_{ds}")):
            steps = int(budget) if budget != "time" else None
            rows = [r for r in table(archive, stem) if r["method"] == "muon"]
            assert all(r["stage"] == "confirm" and r["dataset"] == ds
                       and r["budget"] == ("steps" if steps else "time") for r in rows)
            runs = pairs(rows, 5, steps)
            assert runs.keys() == {s for dataset, s in recorded if dataset == ds}
            diffs = []
            for seed, (a, b) in runs.items():
                marker = a["initial_hash"], a["first_batch_hash"]
                assert markers.setdefault(seed, marker) == marker
                diff = float(a["test_ce"]) - float(b["test_ce"])
                assert isclose(diff, float(recorded[ds, seed]["delta_" + budget]))
                diffs.append(diff)
            x, y = (mean(float(p[i]["test_ce"]) for p in runs.values()) for i in (0, 1))
            ref = summary[ds, budget]
            d, lo, hi = paired_interval(diffs, ref)
            wins = sum(v < 0 for v in diffs)
            assert wins == int(ref["negative_pairs"])
            if ds == "fashion" and steps == 3600:
                # 图 8a 短日程的第 3600 步与图 7 的 3600 步终点应逐份对应。
                short = [r for r in table(archive, "fashion_schedule_trajectory")
                         if int(r["schedule_steps"]) == int(r["step"]) == 3600]
                traces = {(r["seed"], float(r["lr"])): r for r in short}
                assert len(short) == len(traces) == len(rows) == 10
                assert fashion_dev.keys().isdisjoint(runs)
                for row in rows:
                    key = row["seed"], float(row["lr"])
                    trace = traces[key]
                    for field in ("initial_hash", "first_batch_hash", "batch_hash", "validation_ce"):
                        assert row[field] == trace[field] and row[field], (key, field)
                print("  服饰分类 3600 步，确认记录与短日程轨迹逐一匹配 10/10 份，交叉熵差取小峰值减大峰值")
                for name, group, field in (("新开发种子，验证集", fashion_dev, "validation_ce"),
                                           ("另五对确认模型，验证集", runs, "validation_ce"),
                                           ("同五对确认模型，测试集", runs, "test_ce")):
                    gaps = [float(a[field]) - float(b[field]) for a, b in group.values()]
                    print(f"    {name}，平均差 {mean(gaps):+.5f} 纳特/图，"
                          f"大峰值损失较低 {sum(v > 0 for v in gaps)}/{len(gaps)} 对")
            if ds == "fashion" and steps:
                acc = mean(float(row[0]["test_accuracy"]) for row in runs.values())
                baseline = {3600:(.88866,.3131,.3133), 20000:(.89210,.3337,.4210)}
                assert (round(acc,5), round(x,4), round(y,4)) == baseline[steps]
                print(f"  服饰分类 {steps} 步，小峰值测试准确率 {acc:.2%}，小、大峰值的交叉熵 {x:.4f}、{y:.4f}")
            if steps:
                print(f"  {title}，{steps} 步，小 {x:.5f}，大 {y:.5f}，"
                      f"差 {d:+.5f} [{lo:.5f}, {hi:.5f}]，小峰值领先 {wins}/5 对")
                continue
            assert all({a["within_pair_order"], b["within_pair_order"]} == {"1", "2"}
                       for a, b in runs.values())
            ref = timed[ds]
            for field, value in (("mean_timed_small_ce", x), ("mean_timed_large_ce", y),
                                 ("mean_timed_delta", d), ("timed_delta_ci95_low", lo),
                                 ("timed_delta_ci95_high", hi)):
                assert isclose(float(ref[field]), value)
            print(f"  表 6，{title}，10 秒，小 {x:.4f}，大 {y:.4f}，差 {d:+.4f} [{lo:.4f}, {hi:.4f}]，"
                  f"相对差 {d/y:+.1%}，小峰值领先 {wins}/5 对")


def image_runs(archive):
    print("M5 首轮两项图像任务的训练次数")
    for budget, label in (("steps", "3600 步"), ("time", "10 秒")):
        counts = {}
        for stage, n in (("development", 2), ("confirm", 5)):
            rows = [r for ds in ("mnist", "fashion")
                    for r in table(archive, f"image_boundary_{ds}_{budget}_{stage}")]
            assert all(r["stage"] == stage and r["budget"] == budget for r in rows)
            groups = Counter((r["dataset"], r["method"], r["lr"]) for r in rows)
            assert set(groups.values()) == {n}
            assert len(rows) == len({(r["dataset"], r["method"], r["lr"], r["seed"]) for r in rows})
            counts[stage] = len(rows)
        print(f"  {label}共 {sum(counts.values())} 次，选参 {counts['development']} 次，"
              f"确认 {counts['confirm']} 次")


def warmup_order(archive):
    """每个种子先汇总 24 次验证或单取末次，再在种子间配对。"""
    folder = "拓展实验_矩阵与预算/warmup"
    schedule = table(archive, "schedule", folder)
    assert [int(r["step"]) for r in schedule] == list(range(1, 1201))
    rates = [float(r["original"]) for r in schedule]
    changed = rates.copy()
    changed[30:90], changed[270:330] = rates[270:330], rates[30:90]
    assert sorted(rates) == sorted(changed)
    decay = [exp(fsum(log1p(-.0003 * x) for x in seq)) for seq in (rates, changed)]
    assert isclose(*decay)
    print("补充对照，3600 步日程的前 1200 步，每项任务另取六个种子")
    print(f"调换第 31–90 步与第 271–330 步的系数，调换前后累计衰减乘数均为 {decay[0]:.4f}")

    def series(name):
        rows = [r for r in table(archive, name, folder) if r.get("warmup", "360") == "360"]
        points = {(r["dataset"], r["seed"], r["method"], int(r["step"])): float(r["ce"])
                  for r in rows}
        assert len(rows) == len(points) == 2 * 6 * 2 * 24
        return points

    original, exchanged = series("curves"), series("exchange_curves")
    assert original.keys() == exchanged.keys()
    refs = {(r["dataset"], r["horizon"]): r for r in table(archive, "exchange_effects", folder)
            if r["contrast"] == "change"}
    print("验证交叉熵降幅为原日程减对调后（纳特/图），优化器间的损失差取 Muon 减 AdamW")
    for ds, label in (("mnist", "手写数字"), ("fashion", "服饰分类")):
        seeds = sorted({seed for dataset, seed, _, _ in original if dataset == ds})
        assert len(seeds) == 6
        for horizon, title, times in (("uniform", "24 个时点平均", range(50, 1201, 50)),
                                      ("fixed", "第 1200 步", (1200,))):
            drops = {alg: [mean(original[ds, s, alg, t] - exchanged[ds, s, alg, t] for t in times)
                           for s in seeds] for alg in ("muon", "adamw")}
            # 对调后的 Muon 与 AdamW 差减去原差，等于 AdamW 降幅减 Muon 降幅。
            change = [a-m for a, m in zip(drops["adamw"], drops["muon"])]
            ref = refs[ds, horizon]
            d, lo, hi = paired_interval(change, dict(ref, lower95=ref["low"], upper95=ref["high"]))
            print(f"  {label}，{title}，Muon 降幅 {mean(drops['muon']):+.6f}，"
                  f"AdamW 降幅 {mean(drops['adamw']):+.6f}，"
                  f"两者损失差的变化 {d:+.5f}，95% 配对区间 [{lo:.5f}, {hi:.5f}]")


def characters(archive):
    folder = "拓展实验_矩阵与预算/context"
    lengths = (1, 4, 16, 64)
    records = table(archive, "results", folder)
    rows = [r for r in records if r["group"] == "all"]
    data = {(r["seed"], r["method"], int(r["length"])): float(r["ce"]) for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    assert list(map(int, seeds)) == [91423, 91433, 91453, 91459, 91463, 91493]
    assert len(rows) == len(data) == len(seeds) * 2 * len(lengths)
    assert all(int(r["count"]) == 4096 for r in rows)
    # run_context.py 用同一批目标，CSV 没有逐位置编号。按频率分组复核样本数及加权均值。
    groups = {(r["seed"], r["method"], int(r["length"]), r["group"]): r
              for r in records if r["group"] != "all"}
    assert len(groups) == len(records) - len(rows) == 3 * len(rows)
    for key, ce in data.items():
        parts = [groups[(*key, group)] for group in ("low", "mid", "high")]
        assert [int(r["count"]) for r in parts] == [554, 2166, 1376]
        assert isclose(ce, fsum(int(r["count"]) * float(r["ce"]) for r in parts) / 4096)
    stored = {r["contrast"]: r for r in table(archive, "effects", folder) if r["group"] == "all"}
    print("\n四、字符预测（纳特/字符，六个种子，95% 配对 t 区间）")
    print("  表 S4，四档上文均用 4096 个验证目标。64 字符的组间差为预设次要比较。")
    gains = {}
    for length in lengths:
        gains[length] = [data[s, "AdamW", length] - data[s, "Muon", length] for s in seeds]
        ref = stored[f"muon_minus_adamw_L{length}"]
        d, lo, hi = paired_interval(gains[length], ref, sign=-1)
        print(f"  上文 {length} 个字符，纯 AdamW {mean(data[s, 'AdamW', length] for s in seeds):.8f}，"
              f"混合组 {mean(data[s, 'Muon', length] for s in seeds):.8f}，"
              f"纯 AdamW 减混合组 {d:.8f} [{lo:.5f}, {hi:.5f}]，"
              f"混合组损失更低 {sum(v > 0 for v in gains[length])}/{len(seeds)} 对")
    print("  预设主要比较为上文从 4 个字符增至 64 个时两组降幅之差，1 和 16 字符的结果补充展示。")
    for method, label in (("AdamW", "纯 AdamW"), ("Muon", "混合组")):
        drops = [data[s, method, 4] - data[s, method, 64] for s in seeds]
        d, lo, hi = paired_interval(drops)
        print(f"  上文从 4 增至 64 个字符，{label}，交叉熵降幅 {d:.8f} [{lo:.5f}, {hi:.5f}]")
    # 先按种子取差，再求均值，避免直接用已四舍五入的 0.0689 和 0.0565 相减。
    diffs = [long - short for long, short in zip(gains[64], gains[4])]
    d, lo, hi = paired_interval(diffs, stored["context_gain_interaction_L4_L64"])
    print(f"  上文从 4 增至 64 个字符，交叉熵降幅之差（混合组减纯 AdamW）"
          f"{d:.8f} [{lo:.5f}, {hi:.5f}]，混合组降得更多 {sum(v > 0 for v in diffs)}/{len(seeds)} 对")
    print(f"  表 S4 预设主要比较，降幅之差 {d:+.5f} [{lo:.5f}, {hi:.5f}]")


def convergence_example(archive):
    print("1024 步二次函数收敛性实验")
    rows = table(archive, "convergence_steps")
    summary = {r["method"]: r for r in table(archive, "convergence_summary") if int(r["T"]) == 1024}
    for method, title in (("ns5", "对梯度迭代五次"), ("momentum_ns5", "对动量迭代五次")):
        path = sorted((r for r in rows if r["method"] == method and int(r["T"]) == 1024),
                      key=lambda r: int(r["t"]))
        assert [int(r["t"]) for r in path] == list(range(1024))
        best = min(path, key=lambda r: float(r["nuclear"]))
        nuclear = float(best["nuclear"])
        final = float(path[-1]["next_loss"])
        assert isclose(nuclear, float(summary[method]["best_nuclear"]))
        assert isclose(final, float(summary[method]["final_loss"]))
        print(f"  {title}，沿途最小梯度核范数 {nuclear:.5f}，终点损失 {final:.3g}")
        if method == "momentum_ns5":
            print(f"  动量组内积非正 {sum(float(r['inner_product']) <= 0 for r in path)} 步，"
                  f"梯度核范数最小时 t={best['t']}，内积 {float(best['inner_product']):.6g}，"
                  f"损失从 {float(best['loss']):.3g} 变为 {float(best['next_loss']):.3g}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    records = nullcontext(root) if (root / "results").is_dir() else ZipFile(root / "simulation.zip")
    with records as archive:
        directions(archive)
        matched_models(archive)
        endpoints(archive)
        primary_comparison(archive)
        momentum_sweep(archive)
        image_peaks(archive)
        fashion(archive)
        paired_schedules(archive)
        image_runs(archive)
        warmup_order(archive)
        characters(archive)
        convergence_example(archive)
