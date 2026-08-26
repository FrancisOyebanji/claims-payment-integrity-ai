"""Credit-card underwriting risk model + the credit-risk validation suite.

Trains a default (charge-off) probability model and validates it the way credit
risk teams do — the metrics a Capital One reviewer expects:

  - ROC-AUC and Gini (2*AUC - 1)
  - KS statistic (max separation of good/bad cumulative distributions)
  - Confusion matrix at a chosen approval cutoff
  - Scorecard bands (deciles) with monotonic bad-rate check
  - Out-of-time (OOT) backtest — validate on a later booking window
  - PSI (Population Stability Index) between dev and OOT score distributions
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from card.generate_credit_data import FEATURES


def load(path):
    rows = list(csv.DictReader(open(path)))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y = np.array([int(r["default"]) for r in rows])
    return X, y


def ks_statistic(y_true, scores) -> float:
    """Max gap between cumulative bad-rate and good-rate distributions."""
    order = np.argsort(scores)
    y = y_true[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return round(float(np.max(np.abs(cum_bad - cum_good))), 4)


def scorecard_bands(y_true, scores, n_bands=10) -> list[dict]:
    """Decile the score; report bad rate per band (should increase monotonically)."""
    edges = np.quantile(scores, np.linspace(0, 1, n_bands + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bands = []
    for b in range(n_bands):
        m = (scores >= edges[b]) & (scores < edges[b + 1])
        if m.sum() == 0:
            continue
        bands.append({"band": b + 1, "n": int(m.sum()),
                      "avg_score": round(float(scores[m].mean()), 4),
                      "bad_rate": round(float(y_true[m].mean()), 4)})
    return bands


def psi(expected, actual, n_bins=10) -> float:
    """Population Stability Index between two score distributions (dev vs OOT).
    < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift."""
    edges = np.quantile(expected, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return round(float(np.sum((a - e) * np.log(a / e))), 4)


def validate(y, scores, cutoff=0.5) -> dict:
    auc = roc_auc_score(y, scores)
    pred = (scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    bands = scorecard_bands(y, scores)
    bad_rates = [b["bad_rate"] for b in bands]
    # allow a 2pp tolerance for decile sampling noise (standard in scorecard review)
    monotonic = all(bad_rates[i] <= bad_rates[i + 1] + 0.02 for i in range(len(bad_rates) - 1))
    return {
        "roc_auc": round(float(auc), 4), "gini": round(float(2 * auc - 1), 4),
        "ks_statistic": ks_statistic(y, scores),
        "confusion_matrix_at_cutoff": {"cutoff": cutoff, "tp": int(tp), "fp": int(fp),
                                       "tn": int(tn), "fn": int(fn)},
        "scorecard_bands": bands, "bad_rate_monotonic": bool(monotonic),
    }


def run(out_path="results/underwriting_validation.json") -> dict:
    Xd, yd = load("data/card/applications_dev.csv")
    Xo, yo = load("data/card/applications_oot.csv")
    Xtr, Xval, ytr, yval = train_test_split(Xd, yd, test_size=0.3, random_state=42, stratify=yd)

    gbm = GradientBoostingClassifier(random_state=42, n_estimators=250, max_depth=3, learning_rate=0.05)
    gbm.fit(Xtr, ytr)
    scorecard = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # interpretable baseline
    scorecard.fit(Xtr, ytr)

    s_val = gbm.predict_proba(Xval)[:, 1]
    s_oot = gbm.predict_proba(Xo)[:, 1]
    s_dev_all = gbm.predict_proba(Xd)[:, 1]

    result = {
        "model": "gradient_boosting", "n_dev": len(yd), "n_oot": len(yo),
        "in_time_validation": validate(yval, s_val),
        "out_of_time_backtest": validate(yo, s_oot),
        "scorecard_baseline_auc": round(float(roc_auc_score(yval, scorecard.predict_proba(Xval)[:, 1])), 4),
        "population_stability_index_dev_vs_oot": psi(s_dev_all, s_oot),
        "top_risk_drivers": dict(sorted(zip(FEATURES, gbm.feature_importances_.round(4)),
                                        key=lambda kv: -kv[1])[:5]),
    }
    result["psi_interpretation"] = ("stable" if result["population_stability_index_dev_vs_oot"] < 0.1
                                    else "moderate shift" if result["population_stability_index_dev_vs_oot"] < 0.25
                                    else "significant shift — monitor / recalibrate")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    r = run()
    it, oot = r["in_time_validation"], r["out_of_time_backtest"]
    print(f"In-time : AUC {it['roc_auc']} | Gini {it['gini']} | KS {it['ks_statistic']} | "
          f"bad-rate monotonic {it['bad_rate_monotonic']}")
    print(f"Out-of-time backtest: AUC {oot['roc_auc']} | KS {oot['ks_statistic']}")
    print(f"PSI dev vs OOT: {r['population_stability_index_dev_vs_oot']} ({r['psi_interpretation']})")
    print(f"Top risk drivers: {list(r['top_risk_drivers'])}")
