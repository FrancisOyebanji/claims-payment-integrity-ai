# Claims Payment Integrity AI

**An AI system for healthcare claims Payment Integrity (PI): a custom procedure-code embedding model trained from scratch, an improper-payment detection model, and a tool-using investigator agent (tools + memory) that adjudicates flagged claims with a cited rationale. Python + SQL + Scala/Spark.**

> **In one breath:** Built an end-to-end Claims Payment Integrity AI system featuring a custom domain-specific embedding model trained from scratch on procedure-code co-occurrence (PMI matrix factorization), a gradient-boosted improper-payment detection model (0.97 ROC-AUC, 6.8x lift at the top of the review queue), and a LangChain-style tool-using agent with memory that investigates flagged claims via semantic similar-claim search, coding-rule checks, and policy retrieval, then issues a DENY/PAY/PEND determination with an auditable trace.

## The three components

**1. Custom code embeddings ([src/embeddings.py](src/embeddings.py))** — trained from scratch, no pretrained model or embedding API. Uses the word2vec-as-matrix-factorization result (Levy & Goldberg 2014): build a code co-occurrence matrix from claims, compute positive PMI, factorize with SVD. Codes that get billed together land near each other — lab codes retrieve lab codes, cardiac retrieves cardiac — giving semantic similarity over codes and, by mean-pooling, over whole claims. Interface (`.encode_claim()`) is swappable for a SentenceTransformer or Azure OpenAI embedding.

**2. Detection model ([src/detect.py](src/detect.py))** — gradient boosting on engineered PI signals (duplicate-window flags, E/M intensity, unbundling, provider upcoding rate) **plus** the custom claim embedding. Metrics on held-out claims:

| Metric | Value |
|---|---|
| ROC-AUC | 0.974 |
| PR-AUC | 0.900 |
| Precision / Recall | 0.75 / 0.72 |
| Lift @ top 10% of review queue | 6.8x |

**3. Investigator agent ([src/agent/](src/agent/))** — a ReAct-style loop with **tools** (`check_coding_rules`, `check_duplicate`, `lookup_policy`, `find_similar_claims`) and **memory** (the ordered observation trace that becomes the audit record). Given a flagged claim it plans tool calls, accumulates evidence, and renders a determination. Over a 400-claim sample: **precision 0.74, recall 0.98** at separating issues from clean.

```
$ python -m agent C000003
Claim C000003 (P1002|P3003|P4001|P4003)
  Determination: DENY (conf 0.92) — duplicate within 7-day window (PI-DUP)
  True label: duplicate
    - check_coding_rules(C000003) -> No coding-rule violations detected.
    - check_duplicate(C000003)    -> DUPLICATE match: C000002 within 2 days, identical codes.
    - lookup_policy(duplicate billing) -> [PI-DUP] Duplicate billing: same service...
    - find_similar_claims(C000003) -> semantic neighbors via custom embeddings
```

The planner slot is a deterministic policy here so the agent runs offline and its tests are reproducible; in production that slot is an LLM (Claude / Azure OpenAI) doing tool selection — the loop, tool contracts, and memory are identical, so it drops into a LangChain `AgentExecutor` unchanged.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python src/run_pipeline.py     # claims -> embeddings -> detection -> agent eval
PYTHONPATH=src python -m agent <claim_id>     # investigate a single claim
PYTHONPATH=src python -m pytest tests/ -q     # 5 tests: embedding structure, agent verdicts
```

## The stack (mirrors the target Databricks environment)

| Layer | File | Role |
|---|---|---|
| Rule pre-filter | [sql/pi_candidate_queries.sql](sql/pi_candidate_queries.sql) | Cheap Spark-SQL rules that funnel volume into the AI stage |
| Distributed features | [scala/ClaimsFeatureJob.scala](scala/ClaimsFeatureJob.scala) | Spark/Scala feature job — the scale-out target for `detect.py` |
| Embeddings + ML + agent | `src/` | Python model development end-to-end |

The SQL → Scala/Spark → Python layering is the two-stage PI funnel: deterministic rules cut the claim volume, then the ML model and agent spend compute only on candidates.

## Design choices worth noting

- **A real embedding model, not an import.** The PMI-SVD trainer is ~40 lines and its learned structure is asserted in a test (`test_embedding_groups_related_codes`) — lab codes must retrieve lab codes.
- **Embedding ablation is reported honestly.** `detect.py` trains with and without the embedding and prints the delta; on this synthetic data the engineered rule-flags already carry most of the signal, and the README says so rather than overclaiming the embedding's lift.
- **The agent is graded against ground truth.** Injected duplicates and unbundling must be caught (tests), and the determination carries a tool-by-tool trace — the auditability a PI denial legally requires.
- **LLM-swappable by construction.** Tools have name + description + callable (the LangChain tool shape); the planner is the only LLM-bound slot.

## Data & compliance

All claims, codes (invented `Pxxxx`, not real CPT), and providers are synthetic and seeded. No real claims, PHI, or licensed code sets are used or represented.

---

*Francis Oluwatobi · oluwatobi.ou@gmail.com*
