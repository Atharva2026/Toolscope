"""Statistics for paired, small-sample accuracy comparisons.

Why paired tests: baseline and candidate catalogs are run on the *same* tasks, so per-task outcomes
are correlated (an easy task is easy in both). Comparing two independent proportions ignores that
pairing and throws away power; McNemar's test uses only the discordant tasks — the ones that flipped.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as sps


def mcnemar_exact(losses: int, gains: int) -> float:
    """Two-sided exact McNemar p-value.

    ``losses`` = tasks right in baseline and wrong in candidate; ``gains`` = the reverse.
    Under H0 each discordant task is equally likely to flip either way: Binomial(n, 0.5).
    """
    n = losses + gains
    if n == 0:
        return 1.0
    return float(sps.binomtest(min(losses, gains), n, 0.5, alternative="two-sided").pvalue)


def bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI for the mean of per-task paired differences (resampling tasks, not samples,
    because the k samples of one task are not independent)."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return (0.0, 0.0)
    if np.all(d == d[0]):
        return (float(d[0]), float(d[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def bootstrap_mean_ci(values: Sequence[float], **kw) -> tuple[float, float]:
    return bootstrap_ci(values, **kw)


def pass_hat_k(correct_counts: Sequence[int], n: int, k: int) -> float:
    """Unbiased pass^k: probability that k samples drawn (without replacement) from a task's n
    samples are *all* correct, averaged over tasks. C(c, k) / C(n, k)."""
    if not correct_counts or k > n:
        return float("nan")
    denom = math.comb(n, k)
    return float(np.mean([math.comb(c, k) / denom for c in correct_counts]))


def adjust_pvalues(p: Sequence[float], method: str = "holm") -> list[float]:
    """Multiple-comparison correction across tools (each tool is its own hypothesis test)."""
    p = list(p)
    m = len(p)
    if m == 0 or method == "none":
        return p
    order = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p[i]))
            adj[i] = running
    elif method == "bh":
        running = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            running = min(running, min(1.0, p[i] * m / (rank + 1)))
            adj[i] = running
    else:
        raise ValueError(f"unknown correction {method!r}")
    return adj


def mcnemar_tasks_needed(drop: float, discordant: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Tasks per tool needed to detect an accuracy drop with McNemar (Connor 1987 approximation).

    ``drop``        expected accuracy drop, e.g. 0.10 (= p_loss - p_gain)
    ``discordant``  expected fraction of tasks that flip in either direction (p_loss + p_gain);
                    must be >= drop. It is the number that matters: noisy tools need more tasks.
    """
    if discordant < drop or drop <= 0:
        raise ValueError("need 0 < drop <= discordant")
    za = sps.norm.ppf(1 - alpha / 2)
    zb = sps.norm.ppf(power)
    n = (za * math.sqrt(discordant) + zb * math.sqrt(discordant - drop ** 2)) ** 2 / drop ** 2
    return math.ceil(n)


def mcnemar_power(n_tasks: int, drop: float, discordant: float, *, alpha: float = 0.05, sims: int = 20_000,
                  seed: int = 0) -> float:
    """Simulated power of the exact McNemar test (checks the approximation above at small n)."""
    p_loss = (discordant + drop) / 2
    p_gain = (discordant - drop) / 2
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_tasks, [p_loss, p_gain, 1 - p_loss - p_gain], size=sims)
    # p-values depend only on (losses, gains); memoise the small grid
    memo: dict[tuple[int, int], float] = {}
    hits = 0
    for loss, gain, _ in draws:
        key = (int(loss), int(gain))
        if key not in memo:
            memo[key] = mcnemar_exact(*key)
        hits += memo[key] < alpha and loss > gain
    return hits / sims


def spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return (float("nan"), float("nan"))
    r = sps.spearmanr(x, y)
    return (float(r.statistic), float(r.pvalue))


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Probability a random positive outranks a random negative (Mann-Whitney U / ROC AUC)."""
    pos = [s for s, lab in zip(scores, labels, strict=True) if lab]
    neg = [s for s, lab in zip(scores, labels, strict=True) if not lab]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))
