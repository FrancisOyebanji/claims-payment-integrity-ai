"""Run the Credit Card Intelligence suite: underwriting risk + transaction fraud."""
from __future__ import annotations

import json
from pathlib import Path

from card import fraud_scoring, generate_credit_data, underwriting


def main() -> dict:
    print("=== 1/3 Generating synthetic credit data (dev + out-of-time) ===")
    generate_credit_data.generate()
    print("=== 2/3 Underwriting risk model + validation ===")
    uw = underwriting.run()
    it, oot = uw["in_time_validation"], uw["out_of_time_backtest"]
    print(f"   AUC {it['roc_auc']} | Gini {it['gini']} | KS {it['ks_statistic']} "
          f"| monotonic {it['bad_rate_monotonic']} | OOT AUC {oot['roc_auc']} "
          f"| PSI {uw['population_stability_index_dev_vs_oot']} ({uw['psi_interpretation']})")
    print("=== 3/3 Transaction fraud model ===")
    fr = fraud_scoring.run()
    print(f"   fraud ROC-AUC {fr['roc_auc']} | PR-AUC {fr['pr_auc']} | "
          f"recall@1% {fr['at_1pct_budget']['recall']}")
    summary = {"underwriting": uw, "fraud": fr}
    Path("results").mkdir(exist_ok=True)
    Path("results/card_intelligence.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
