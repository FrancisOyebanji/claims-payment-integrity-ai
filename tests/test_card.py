"""Tests for the Credit Card Intelligence module (underwriting + fraud)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    os.chdir(tmp_path_factory.mktemp("card"))
    from card import run_card_intelligence
    return run_card_intelligence.main()


# ---------- underwriting validation ----------
def test_underwriting_has_signal(report):
    it = report["underwriting"]["in_time_validation"]
    assert it["roc_auc"] > 0.65
    assert it["gini"] == pytest.approx(2 * it["roc_auc"] - 1, abs=1e-3)
    assert it["ks_statistic"] > 0.2


def test_scorecard_bands_rank_order(report):
    bands = report["underwriting"]["in_time_validation"]["scorecard_bands"]
    # lowest-risk decile bad rate must be well below highest-risk decile
    assert bands[0]["bad_rate"] < bands[-1]["bad_rate"]
    assert report["underwriting"]["in_time_validation"]["bad_rate_monotonic"]


def test_out_of_time_backtest_present(report):
    oot = report["underwriting"]["out_of_time_backtest"]
    assert oot["roc_auc"] > 0.6                      # model holds out-of-time
    assert "ks_statistic" in oot


def test_psi_detects_population_shift(report):
    # the OOT sample is generated with a deliberate population shift
    assert report["underwriting"]["population_stability_index_dev_vs_oot"] > 0.1


def test_recovers_credit_risk_drivers(report):
    top = list(report["underwriting"]["top_risk_drivers"])
    assert "fico_proxy" in top and "utilization" in top


def test_ks_and_psi_math():
    from card.underwriting import ks_statistic, psi
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks_statistic(y, perfect) == pytest.approx(1.0)      # perfect separation
    a = np.random.default_rng(0).normal(0, 1, 5000)
    assert psi(a, a) < 0.01                                    # same dist -> ~0 PSI


# ---------- fraud ----------
def test_fraud_ranks_well_on_imbalanced_data(report):
    fr = report["fraud"]
    assert fr["fraud_rate"] < 0.05                    # rare event
    assert fr["roc_auc"] > 0.82
    # top-1% alert queue catches materially more than the base rate (lift)
    assert fr["at_1pct_budget"]["precision"] > 5 * fr["fraud_rate"]
