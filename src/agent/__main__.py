"""Enable: python -m agent <claim_id>"""
import sys

from agent.investigator import build_agent

cid = sys.argv[1] if len(sys.argv) > 1 else "C000000"
r = build_agent().investigate(cid)
print(f"Claim {r['claim_id']} ({r['codes']})")
print(f"  Determination: {r['determination']} (conf {r['confidence']}) — {r['reason']}")
print(f"  True label: {r['true_label']}")
for s in r["trace"]:
    print(f"    - {s['tool']}({s['input']}) -> {s['observation'][:80]}")
