"""Credit-card transaction fraud scoring — the imbalanced-classification pillar.

Fraud is rare (~0.5%), so accuracy is meaningless; this model is evaluated the
way a fraud team does — ROC-AUC, PR-AUC, and precision/recall at a fixed alert
budget (the top-scored transactions a review queue can actually work). Synthetic
transactions with a known fraud process (amount anomaly, geo mismatch, velocity,
odd hour). No real transaction data is used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["amount", "amount_zscore", "geo_mismatch", "velocity_1h",
            "hour_of_day", "is_card_not_present", "merchant_risk"]


def _generate(n=60000, seed=7):
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(3.5, 1.1, n), 1, 8000)
    amount_z = (amount - amount.mean()) / amount.std()
    geo_mismatch = (rng.random(n) < 0.05).astype(int)
    velocity = rng.poisson(1.0, n)
    hour = rng.integers(0, 24, n)
    cnp = (rng.random(n) < 0.4).astype(int)
    merch_risk = rng.beta(2, 6, n)

    z = (-6.0 + 0.9 * amount_z + 2.2 * geo_mismatch + 0.5 * velocity
         + 0.8 * (hour < 5) + 0.7 * cnp + 3.0 * merch_risk + rng.normal(0, 0.4, n))
    p = 1 / (1 + np.exp(-z))
    fraud = (rng.random(n) < p).astype(int)
    X = np.column_stack([amount, amount_z, geo_mismatch, velocity, hour, cnp, merch_risk])
    return X, fraud


def precision_recall_at_budget(y, scores, budget=0.005) -> dict:
    """Alert the top `budget` fraction of transactions; measure the queue."""
    n = max(1, int(len(y) * budget))
    idx = np.argsort(-scores)[:n]
    flagged = np.zeros(len(y), dtype=int); flagged[idx] = 1
    tp = int((flagged & (y == 1)).sum())
    precision = tp / n
    recall = tp / max(int(y.sum()), 1)
    return {"alert_budget_pct": budget * 100, "alerts": n, "precision": round(precision, 4),
            "recall": round(recall, 4), "frauds_caught": tp}


def run(out_path="results/fraud_metrics.json") -> dict:
    X, y = _generate()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    m = GradientBoostingClassifier(random_state=42, n_estimators=200, max_depth=3, learning_rate=0.06)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    result = {
        "fraud_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(yte, p)), 4),
        "pr_auc": round(float(average_precision_score(yte, p)), 4),
        "at_0_5pct_budget": precision_recall_at_budget(yte, p, 0.005),
        "at_1pct_budget": precision_recall_at_budget(yte, p, 0.01),
        "top_features": dict(sorted(zip(FEATURES, m.feature_importances_.round(4)),
                                    key=lambda kv: -kv[1])[:4]),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    r = run()
    print(f"Fraud rate {r['fraud_rate']:.2%} | ROC-AUC {r['roc_auc']} | PR-AUC {r['pr_auc']}")
    b = r["at_1pct_budget"]
    print(f"At 1% alert budget: precision {b['precision']}, recall {b['recall']} "
          f"({b['frauds_caught']} frauds caught in {b['alerts']} alerts)")
