"""Tools the payment-integrity agent can call.

Each tool has a name, a description (what an LLM would see when choosing it),
and a callable. This is the same tool-abstraction LangChain uses; keeping it
local means the agent runs offline and deterministically, and any tool can be
re-registered with a LangChain AgentExecutor unchanged.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from embeddings import CodeEmbedder

# Payment-integrity policy snippets the agent can retrieve (semantic-search corpus)
POLICIES = {
    "PI-DUP": "Duplicate billing: the same service for the same member and provider within "
              "a 7 day window is presumptively a duplicate and should be denied pending records.",
    "PI-UPC": "Upcoding: an evaluation & management level billed above the documented complexity, "
              "or above the provider's peer norm, requires medical-record review.",
    "PI-UNB": "Unbundling: component codes P6001 and P6002 billed separately must be repriced to "
              "the bundle P6000 unless modifier documentation supports separate payment.",
    "PI-EM":  "E/M leveling: level-4 office visits (P1004) exceeding 30% of a provider's E/M mix "
              "are flagged for peer comparison.",
}


@dataclass
class Tool:
    name: str
    description: str
    run: Callable


class PiToolbox:
    def __init__(self, claims_csv="data/claims.csv", embedder: CodeEmbedder | None = None):
        self.claims = list(csv.DictReader(open(claims_csv)))
        self.by_id = {c["claim_id"]: c for c in self.claims}
        self.emb = embedder
        if self.emb is not None:
            self._matrix = np.array([self.emb.encode_claim(c["codes"].split("|")) for c in self.claims])
        # index for duplicate lookups
        self._by_key = defaultdict(list)
        for c in self.claims:
            self._by_key[(c["member_id"], c["provider_id"], c["codes"])].append(c)

    # --- tool implementations ---
    def lookup_policy(self, query: str) -> str:
        q = query.lower()
        hits = [f"[{k}] {v}" for k, v in POLICIES.items()
                if any(w in v.lower() or w in k.lower() for w in q.split())]
        return "\n".join(hits) if hits else "No matching policy found."

    def find_similar_claims(self, claim_id: str, k: int = 3) -> str:
        if self.emb is None or claim_id not in self.by_id:
            return "Similarity search unavailable."
        i = self.claims.index(self.by_id[claim_id])
        sims = self._matrix @ self._matrix[i]
        order = [j for j in np.argsort(-sims) if j != i][:k]
        return "; ".join(f"{self.claims[j]['claim_id']}(sim={sims[j]:.2f},"
                         f"label={self.claims[j]['integrity_label']})" for j in order)

    def check_duplicate(self, claim_id: str) -> str:
        c = self.by_id.get(claim_id)
        if not c:
            return "claim not found"
        peers = [p for p in self._by_key[(c["member_id"], c["provider_id"], c["codes"])]
                 if p["claim_id"] != claim_id]
        for p in peers:
            gap = abs(int(p["service_date"][-2:]) - int(c["service_date"][-2:]))
            if gap <= 7:
                return f"DUPLICATE match: {p['claim_id']} within {gap} days, identical codes."
        return "No duplicate within the 7-day window."

    def check_coding_rules(self, claim_id: str) -> str:
        c = self.by_id.get(claim_id)
        if not c:
            return "claim not found"
        codes = c["codes"].split("|")
        findings = []
        if "P1004" in codes:
            findings.append("top-level E/M (P1004) present — verify documentation (PI-EM/PI-UPC)")
        if "P6001" in codes and "P6002" in codes and "P6000" not in codes:
            findings.append("components P6001+P6002 without bundle P6000 — unbundling (PI-UNB)")
        return "; ".join(findings) if findings else "No coding-rule violations detected."

    def as_tools(self) -> dict[str, Tool]:
        return {
            "lookup_policy": Tool("lookup_policy",
                "Retrieve payment-integrity policy text relevant to a query.", self.lookup_policy),
            "find_similar_claims": Tool("find_similar_claims",
                "Semantic search for historically similar claims by claim_id (uses custom embeddings).",
                self.find_similar_claims),
            "check_duplicate": Tool("check_duplicate",
                "Check whether a claim_id has a duplicate within the 7-day window.", self.check_duplicate),
            "check_coding_rules": Tool("check_coding_rules",
                "Apply deterministic coding-rule checks (upcoding, unbundling) to a claim_id.",
                self.check_coding_rules),
        }
