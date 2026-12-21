import numpy as np
import pytest

from trustrag.evaluation.retrieval_metrics import paired_bootstrap
from trustrag.evaluation.stats import (
    _boot_means,
    _cluster_sums,
    cluster_bootstrap_mean_ci,
    cluster_paired_bootstrap,
    holm_adjust,
)


def test_holm_known_values():
    # sorted: .005, .01, .03, .04 -> x4, x3, x2, x1 = .02, .03, .06, .04 -> running max .02, .03, .06, .06
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjust([0.5]) == [0.5]
    assert holm_adjust([0.4, 0.9]) == pytest.approx([0.8, 0.9])   # .4*2 = .8 ; .9*1 = .9
    assert holm_adjust([0.3, 0.6]) == pytest.approx([0.6, 0.6])   # .3*2 = .6 ; .6*1 = .6
    assert holm_adjust([0.6, 0.7, 0.9]) == pytest.approx([1.0, 1.0, 1.0])  # capped at 1


def test_holm_properties_and_nan():
    rng = np.random.default_rng(0)
    p = rng.random(25)
    adj = np.array(holm_adjust(p))
    assert np.all(adj >= p - 1e-12) and np.all(adj <= 1)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)                       # monotone in the raw order
    out = holm_adjust([0.01, float("nan"), 0.02])
    assert np.isnan(out[1]) and out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.02)
    assert holm_adjust({"a": 0.01, "b": 0.04}) == pytest.approx({"a": 0.02, "b": 0.04})
    assert holm_adjust([]) == []


def test_cluster_equals_question_level_when_every_question_is_its_own_cluster():
    rng = np.random.default_rng(1)
    a, b = rng.random(60), rng.random(60)
    labels = [f"{i:03d}" for i in range(60)]           # sorted label order == question order
    c = cluster_paired_bootstrap(a, b, labels, n_boot=500, seed=3)
    q = paired_bootstrap(a, b, n_boot=500, seed=3)
    for k in ("diff", "ci_low", "ci_high"):
        assert c[k] == pytest.approx(q[k])
    assert c["n"] == 60 and c["n_clusters"] == 60


def test_cluster_ci_is_wider_when_documents_differ():
    rng = np.random.default_rng(2)
    n_docs, per = 40, 10
    labels = np.repeat(np.arange(n_docs), per)
    effect = rng.normal(0, 0.2, n_docs)[labels]        # whole documents shift together
    a = rng.random(n_docs * per)
    b = a + effect + rng.normal(0, 0.05, n_docs * per)
    c = cluster_paired_bootstrap(a, b, labels, 2000, 0)
    q = paired_bootstrap(a, b, 2000, 0)
    assert (c["ci_high"] - c["ci_low"]) > 2 * (q["ci_high"] - q["ci_low"])


def test_constant_and_zero_difference():
    labels = np.repeat(np.arange(10), 5)
    a = np.random.default_rng(0).random(50)
    r = cluster_paired_bootstrap(a, a + 0.1, labels, 999, 0)
    assert r["diff"] == pytest.approx(0.1) and r["ci_low"] == pytest.approx(0.1) and r["ci_high"] == pytest.approx(0.1)
    assert r["p"] == pytest.approx(2 * 1 / 1000)       # never exactly 0
    z = cluster_paired_bootstrap(a, a, labels, 999, 0)
    assert z["diff"] == 0 and z["p"] == 1.0


def test_resampling_weights_documents_by_question_count():
    # one document with 1 question (value 0), one with 9 questions (value 1)
    s, n = _cluster_sums(np.array([0.0] + [1.0] * 9), ["A"] + ["B"] * 9)
    means = _boot_means(s, n, 2000, 0)
    assert set(np.round(means, 6)) == {0.0, 0.9, 1.0}  # AA, AB/BA, BB


def test_nan_and_validation():
    r = cluster_paired_bootstrap([1, np.nan, 0.5], [2, 3, np.nan], ["a", "b", "c"], 100, 0)
    assert r["n"] == 1 and r["diff"] == pytest.approx(1.0)
    assert np.isnan(cluster_paired_bootstrap([np.nan], [1.0], ["a"], 10)["diff"])
    with pytest.raises(ValueError):
        cluster_paired_bootstrap([1, 2], [1], ["a", "b"])
    ci = cluster_bootstrap_mean_ci([0.2, 0.4, 0.6, np.nan], ["a", "a", "b", "b"], 200, 0)
    assert ci["mean"] == pytest.approx(0.4) and ci["n"] == 3 and ci["n_clusters"] == 2
