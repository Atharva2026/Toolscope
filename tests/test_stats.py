import math

import pytest

from toolscope.stats import (
    adjust_pvalues,
    auc,
    bootstrap_ci,
    mcnemar_exact,
    mcnemar_power,
    mcnemar_tasks_needed,
    pass_hat_k,
    spearman,
)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(6, 0) == pytest.approx(2 * 0.5 ** 6)  # 0.03125
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)  # 5 one-way flips is NOT enough at 0.05
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(5, 1) == mcnemar_exact(1, 5)


def test_bootstrap_ci_contains_mean_and_is_degenerate_for_constants():
    lo, hi = bootstrap_ci([-0.2, -0.1, 0.0, -0.3, -0.1] * 4, seed=1)
    assert lo < -0.14 < hi
    assert bootstrap_ci([0.0] * 10) == (0.0, 0.0)


def test_pass_hat_k():
    assert pass_hat_k([5, 5], 5, 5) == 1.0
    assert pass_hat_k([4], 5, 5) == 0.0
    assert pass_hat_k([4], 5, 1) == pytest.approx(0.8)
    assert pass_hat_k([3], 5, 2) == pytest.approx(3 / 10)


def test_holm_and_bh():
    p = [0.01, 0.04, 0.03, 0.2]
    assert adjust_pvalues(p, "holm") == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert adjust_pvalues(p, "bh") == pytest.approx([0.04, 0.0533333, 0.0533333, 0.2], rel=1e-4)
    assert adjust_pvalues(p, "none") == p
    with pytest.raises(ValueError):
        adjust_pvalues(p, "bonferroni-ish")


def test_sample_size_and_simulated_power_agree():
    # A one-directional 10-point drop needs ~77 tasks; with 20% of tasks flipping both ways, ~155.
    n1 = mcnemar_tasks_needed(0.10, 0.10)
    assert 70 <= n1 <= 85
    assert mcnemar_power(n1, 0.10, 0.10, sims=3000) > 0.7
    n = mcnemar_tasks_needed(0.10, 0.20)
    assert 140 <= n <= 170
    assert mcnemar_power(n, 0.10, 0.20, sims=3000) > 0.65
    assert mcnemar_power(20, 0.10, 0.20, sims=3000) < 0.2  # 20 tasks/tool cannot see a noisy 10-pt drop


def test_spearman_and_auc():
    rho, p = spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert rho == pytest.approx(1.0)
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3])[0])
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
