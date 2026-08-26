# Financial Fraud & Risk Intelligence — Credit Card + Claims Payment Integrity

**Machine-learning models across two financial-risk domains: a Credit Card Intelligence suite (default-risk underwriting model with full credit-risk validation, plus transaction fraud scoring) and a healthcare Claims Payment Integrity system (custom embeddings, improper-payment detection, tool-using investigator agent). Python + SQL + Scala/Spark.**

> **In one breath (credit-card / financial risk focus):** Built a credit-card default-risk underwriting model validated the way credit-risk teams validate — ROC-AUC / Gini, KS statistic, confusion matrix, monotonic scorecard bands, an out-of-time backtest, and a Population Stability Index (PSI) drift check — recovering the true risk drivers (FICO, utilization, delinquencies), alongside an imbalanced transaction fraud model measured by precision/recall at a fixed alert budget. Paired with an end-to-end Claims Payment Integrity system (custom code embeddings, improper-payment detection, and a tool-using investigator agent), it spans the underwriting and fraud pillars of the card lifecycle.

---

## Credit Card Intelligence (headline for the Card Intelligence role)

Models across the credit-card lifecycle, validated end to end:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m card.run_card_intelligence    # underwriting + fraud, with validation
PYTHONPATH=src python -m card.build_dashboard          # scorecard + backtest dashboard
PYTHONPATH=src python -m pytest tests/test_card.py -q  # 7 tests incl. KS/PSI math, OOT, monotonicity
```

**Underwriting default-risk model** ([src/card/underwriting.py](src/card/underwriting.py)) — validated the way a credit-risk reviewer expects:

| Validation | Result |
|---|---|
| ROC-AUC / Gini | 0.70 / **0.39** |
| KS statistic | **0.29** (typical for a credit scorecard) |
| Scorecard bands | bad rate rises monotonically 6% → 51% across risk deciles |
| Out-of-time backtest | AUC 0.70 holds on a later booking window |
| PSI (dev vs OOT) | **0.188 — moderate population shift detected** (monitoring signal) |
| Top drivers recovered | FICO, utilization, delinquencies, inquiries, DTI |

**Transaction fraud model** ([src/card/fraud_scoring.py](src/card/fraud_scoring.py)) — evaluated for imbalanced data (fraud ≈ 3.6%): ROC-AUC 0.84, and at a **1% alert budget** the review queue is ~70% precision (≈20x lift over the base rate) — the metric a fraud-ops team actually staffs against.

This covers the JD's emphasis on building and **validating** models (confusion matrix, ROC curve, backtesting) across the card lifecycle's **underwriting and fraud** pillars, with the credit-risk-specific rigor (KS, Gini, scorecard monotonicity, out-of-time, PSI) that Capital One's modeling culture is built on.

---

## Healthcare Claims Payment Integrity (the original system)

**An AI system for healthcare claims Payment Integrity: a custom procedure-code embedding model trained from scratch, an improper-payment detection model, and a tool-using investigator agent (tools + memory) that adjudicates flagged claims with a cited rationale.**

> Built an end-to-end Claims Payment Integrity AI system featuring a custom domain-specific embedding model trained from scratch on procedure-code co-occurrence (PMI matrix factorization), a gradient-boosted improper-payment detection model (0.97 ROC-AUC, 6.8x lift at the top of the review queue), and a LangChain-style tool-using agent with memory that investigates flagged claims and issues a DENY/PAY/PEND determination with an auditable trace. The same fraud/anomaly-detection discipline underpins the credit-card fraud model above.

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
