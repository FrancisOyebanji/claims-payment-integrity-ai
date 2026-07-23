"""End-to-end: generate claims -> train custom embeddings -> detection model ->
agent evaluation over flagged claims. Writes results/ artifacts.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import generate_claims
from agent.investigator import InvestigatorAgent
from agent.tools import PiToolbox
from detect import main as run_detection
from embeddings import train_from_claims


def evaluate_agent(n_sample: int = 400) -> dict:
    emb = train_from_claims()
    tb = PiToolbox(embedder=emb)
    agent = InvestigatorAgent(tb)

    rng = random.Random(0)
    sample = rng.sample(tb.claims, min(n_sample, len(tb.claims)))
    # Agent determination -> did it correctly separate issue vs clean?
    tp = fp = tn = fn = 0
    examples = []
    for c in sample:
        r = agent.investigate(c["claim_id"])
        flagged = r["determination"] in ("DENY", "PEND")
        is_issue = c["integrity_label"] != "clean"
        tp += flagged and is_issue
        fp += flagged and not is_issue
        tn += (not flagged) and (not is_issue)
        fn += (not flagged) and is_issue
        if len(examples) < 3 and is_issue:
            examples.append({"claim_id": r["claim_id"], "true_label": r["true_label"],
                             "determination": r["determination"], "reason": r["reason"],
                             "n_tool_calls": len(r["trace"])})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"sample": len(sample), "precision": round(precision, 3), "recall": round(recall, 3),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "example_investigations": examples}


def main() -> None:
    print("=== 1/4 Generating synthetic claims ===")
    generate_claims.generate()
    print("=== 2/4 Training custom code embeddings (PMI + SVD) ===")
    emb = train_from_claims(); emb.save("models/code_embeddings.npz")
    print(f"  {len(emb.vocab)} codes, dim={emb.vectors.shape[1]}; "
          f"P6001 nearest -> {emb.nearest_codes('P6001', 2)}")
    print("=== 3/4 Training improper-payment detection model ===")
    det = run_detection()
    print(f"  PR-AUC {det['with_embedding']['pr_auc']} (embedding gain "
          f"{det['embedding_pr_auc_gain']:+}), recall {det['with_embedding']['recall']}")
    print("=== 4/4 Evaluating investigator agent ===")
    ag = evaluate_agent()
    Path("results").mkdir(exist_ok=True)
    Path("results/agent_eval.json").write_text(json.dumps(ag, indent=2))
    print(f"  Agent precision {ag['precision']}, recall {ag['recall']} over {ag['sample']} claims")


if __name__ == "__main__":
    main()
