"""Improper-payment detection model.

Features combine engineered PI signals (duplicate-window flags, E/M intensity,
component-vs-bundle presence, provider billing rates) with the custom claim
embedding from embeddings.py. Target: any integrity issue (duplicate / upcoding
/ unbundling) vs clean. Evaluated with precision/recall/PR-AUC and lift at the
top of the review queue — the metric a PI review team actually staffs against.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from embeddings import CodeEmbedder, train_from_claims

RESULTS = Path("results")


def load_claims(path="data/claims.csv") -> list[dict]:
    return list(csv.DictReader(open(path)))


def engineer(claims: list[dict], emb: CodeEmbedder) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # Provider-level rates (behavioral signal)
    prov_claims = defaultdict(int)
    prov_highem = defaultdict(int)
    for c in claims:
        prov_claims[c["provider_id"]] += 1
        if "P1004" in c["codes"]:
            prov_highem[c["provider_id"]] += 1

    # Duplicate-window detection: same member+provider+codes within 7 days
    seen = defaultdict(list)
    for c in claims:
        seen[(c["member_id"], c["provider_id"], c["codes"])].append(int(c["service_date"][-2:]))

    X, y = [], []
    for c in claims:
        codes = c["codes"].split("|")
        key = (c["member_id"], c["provider_id"], c["codes"])
        days = sorted(seen[key])
        dup_window = int(any(0 < b - a <= 7 for a, b in zip(days, days[1:]))) if len(days) > 1 else 0

        engineered = [
            float(c["n_codes"]),
            float(c["paid_amount"]),
            int("P1004" in codes),                       # top-level E/M present
            int("P6001" in codes and "P6002" in codes),  # unbundled components
            int("P6000" in codes),                       # bundle present
            dup_window,
            prov_highem[c["provider_id"]] / max(prov_claims[c["provider_id"]], 1),  # provider upcode rate
        ]
        feat = np.concatenate([engineered, emb.encode_claim(codes)])
        X.append(feat)
        y.append(int(c["integrity_label"] != "clean"))
    names = (["n_codes", "paid_amount", "has_top_em", "unbundled", "has_bundle",
              "dup_window", "provider_upcode_rate"]
             + [f"emb_{i}" for i in range(emb.vectors.shape[1])])
    return np.array(X), np.array(y), names


def lift_at_k(y, p, k=0.10) -> float:
    n = max(1, int(len(y) * k))
    idx = np.argsort(-p)[:n]
    return float(y[idx].mean() / y.mean())


def main() -> dict:
    claims = load_claims()
    emb = train_from_claims()
    emb.save("models/code_embeddings.npz")
    X, y, names = engineer(claims, emb)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = GradientBoostingClassifier(random_state=42, n_estimators=250, max_depth=3, learning_rate=0.06)
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)

    # Embedding ablation: how much does the custom embedding add?
    eng_cols = [i for i, n in enumerate(names) if not n.startswith("emb_")]
    m2 = GradientBoostingClassifier(random_state=42, n_estimators=250, max_depth=3, learning_rate=0.06)
    m2.fit(Xtr[:, eng_cols], ytr)
    p_eng = m2.predict_proba(Xte[:, eng_cols])[:, 1]

    results = {
        "n_claims": len(claims), "issue_rate": round(float(y.mean()), 4),
        "with_embedding": {
            "roc_auc": round(roc_auc_score(yte, p), 4),
            "pr_auc": round(average_precision_score(yte, p), 4),
            "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
            "lift_at_10pct": round(lift_at_k(yte, p, 0.10), 2),
        },
        "engineered_only": {
            "roc_auc": round(roc_auc_score(yte, p_eng), 4),
            "pr_auc": round(average_precision_score(yte, p_eng), 4),
        },
        "embedding_pr_auc_gain": round(average_precision_score(yte, p)
                                       - average_precision_score(yte, p_eng), 4),
        "top_features": dict(sorted(
            zip(names, model.feature_importances_.round(4)), key=lambda kv: -kv[1])[:8]),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "detection_metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
