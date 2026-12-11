"""Allocate one optional Armijo probe among each three successive eligible updates."""
from collections import deque
import math
from random import Random


class SlotBudget:
    """A causal empirical gradient rank or a matched random score drives stopping."""

    def __init__(self, policy, seed):
        if policy not in ('rank_high', 'rank_low', 'random_clock'):
            raise ValueError(f'Unknown allocation policy {policy}')
        self.policy = policy
        self.history = deque(maxlen=20)
        self.rng = Random(int(seed) + 8010001)
        self.used = False
        self.previous_slot = 0
        self.last = {}

    def take(self, slot, grad_norm):
        norm = float(grad_norm)
        if not math.isfinite(norm) or slot != self.previous_slot + 1:
            raise ValueError('Expected a finite gradient norm and consecutive one-based slots')
        position = (slot - 1) % 3
        if position == 0:
            self.used = False
        # Smoothed midrank among the last 20 eligible times and the current norm.
        lower = sum(x < norm for x in self.history)
        ties = sum(x == norm for x in self.history)
        rank = (lower + 0.5 * (1 + ties)) / (1 + len(self.history))
        score = rank if self.policy == 'rank_high' else 1.0 - rank
        if self.policy == 'random_clock':
            score = self.rng.random()
        # With i.i.d. Uniform(0,1) opportunity values, future one-choice values
        # for two, one and zero remaining opportunities are 5/8, 1/2 and 0.
        threshold = (0.625, 0.5, 0.0)[position]
        active = not self.used and score >= threshold
        self.last = dict(grad_norm=norm, rank_quantile=rank, gate_score=score,
                         threshold=threshold, slot_position=position + 1,
                         budget_remaining=int(not self.used), enabled=active)
        self.used |= active
        self.history.append(norm)
        self.previous_slot = slot
        return active


if __name__ == '__main__':
    # A fixed budget applies even on constant signals, ordered signals and ties.
    for samples in ([1] * 120, list(range(120)), list(range(119, -1, -1))):
        for policy in ('rank_high', 'rank_low', 'random_clock'):
            gate = SlotBudget(policy, 173)
            decisions = [gate.take(i + 1, x) for i, x in enumerate(samples)]
            assert all(sum(decisions[i:i+3]) == 1 for i in range(0, 120, 3))
    print('Three policies x three signal regimes: every three-slot block uses one probe.')
