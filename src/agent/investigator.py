"""Payment-integrity investigator agent: tools + memory + a decision policy.

A ReAct-style loop without the LLM dependency: given a flagged claim, the agent
plans which tools to call, records observations in working memory, and renders a
determination (DENY / PAY / PEND) with a cited rationale and confidence.

  - Planner: a deterministic policy that decides the next tool from the claim's
    features and what's already in memory. In production this slot is an LLM
    (Claude / Azure OpenAI) doing tool selection; the agent loop is identical, so
    swapping the planner for an LLMRouter or LangChain agent is a drop-in.
  - Memory: an ordered trace of (tool, input, observation) — the audit trail a PI
    determination must carry, and the context an LLM planner would condition on.

Run:  python -m agent.investigator C000042
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from agent.tools import PiToolbox
from embeddings import train_from_claims


@dataclass
class Memory:
    steps: list[dict] = field(default_factory=list)
    def record(self, tool: str, arg: str, obs: str):
        self.steps.append({"tool": tool, "input": arg, "observation": obs})
    def saw(self, needle: str) -> bool:
        return any(needle in s["observation"] for s in self.steps)


class InvestigatorAgent:
    def __init__(self, toolbox: PiToolbox, max_steps: int = 6):
        self.tb = toolbox
        self.tools = toolbox.as_tools()
        self.max_steps = max_steps

    def _plan(self, claim: dict, mem: Memory) -> tuple[str, str] | None:
        """Deterministic planner (LLM-swappable). Returns (tool_name, argument)."""
        cid = claim["claim_id"]
        called = {s["tool"] for s in mem.steps}
        # 1. Always establish coding-rule findings first
        if "check_coding_rules" not in called:
            return "check_coding_rules", cid
        # 2. If duplicate is plausible (repeat member/provider/codes), check it
        if "check_duplicate" not in called:
            return "check_duplicate", cid
        # 3. Pull relevant policy for whatever the rule check surfaced
        if "lookup_policy" not in called:
            if mem.saw("unbundling"):
                return "lookup_policy", "unbundling component bundle"
            if mem.saw("E/M"):
                return "lookup_policy", "upcoding evaluation management"
            return "lookup_policy", "duplicate billing"
        # 4. Corroborate with similar historical claims
        if "find_similar_claims" not in called:
            return "find_similar_claims", cid
        return None

    def _decide(self, mem: Memory) -> dict:
        if mem.saw("DUPLICATE match"):
            return {"determination": "DENY", "reason": "duplicate within 7-day window (PI-DUP)",
                    "confidence": 0.92}
        if mem.saw("unbundling"):
            return {"determination": "DENY", "reason": "unbundled components should reprice to bundle (PI-UNB)",
                    "confidence": 0.85}
        if mem.saw("top-level E/M"):
            return {"determination": "PEND", "reason": "possible upcoding — medical-record review (PI-UPC/PI-EM)",
                    "confidence": 0.6}
        return {"determination": "PAY", "reason": "no integrity findings", "confidence": 0.8}

    def investigate(self, claim_id: str) -> dict:
        claim = self.tb.by_id.get(claim_id)
        if not claim:
            return {"error": f"claim {claim_id} not found"}
        mem = Memory()
        for _ in range(self.max_steps):
            step = self._plan(claim, mem)
            if step is None:
                break
            tool_name, arg = step
            obs = self.tools[tool_name].run(arg)
            mem.record(tool_name, arg, obs)
        decision = self._decide(mem)
        return {"claim_id": claim_id, "codes": claim["codes"],
                "true_label": claim["integrity_label"],  # for grading only
                **decision, "trace": mem.steps}


def build_agent() -> InvestigatorAgent:
    emb = train_from_claims()
    return InvestigatorAgent(PiToolbox(embedder=emb))


if __name__ == "__main__":
    cid = sys.argv[1] if len(sys.argv) > 1 else "C000000"
    result = build_agent().investigate(cid)
    print(f"Claim {result['claim_id']} ({result['codes']})")
    print(f"  Determination: {result['determination']} "
          f"(conf {result['confidence']}) — {result['reason']}")
    print(f"  True label: {result['true_label']}")
    print("  Trace:")
    for s in result["trace"]:
        print(f"    - {s['tool']}({s['input']}) -> {s['observation'][:80]}")
