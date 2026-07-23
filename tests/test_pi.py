"""Tests for embeddings, detection, and the investigator agent."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    work = tmp_path_factory.mktemp("pi")
    import generate_claims
    old = Path.cwd()
    import os
    os.chdir(work)
    try:
        generate_claims.generate()
        yield work
    finally:
        os.chdir(old)


# ---------- Custom embeddings ----------
def test_embedding_groups_related_codes(workdir):
    from embeddings import train_from_claims
    emb = train_from_claims(str(workdir / "data/claims.csv"))
    # Codes in the same clinical family should be nearer than cross-family codes.
    lab_neighbors = [c for c, _ in emb.nearest_codes("P5001", 4)]
    assert any(c.startswith("P500") for c in lab_neighbors), \
        f"lab code P5001 should retrieve other lab codes, got {lab_neighbors}"


def test_claim_embedding_is_unit_norm(workdir):
    from embeddings import train_from_claims
    emb = train_from_claims(str(workdir / "data/claims.csv"))
    v = emb.encode_claim(["P1001", "P2001"])
    assert abs(np.linalg.norm(v) - 1.0) < 1e-6 or np.linalg.norm(v) == 0


# ---------- Agent ----------
def test_agent_catches_injected_duplicate(workdir):
    import csv
    from agent.investigator import InvestigatorAgent
    from agent.tools import PiToolbox
    from embeddings import train_from_claims
    emb = train_from_claims(str(workdir / "data/claims.csv"))
    tb = PiToolbox(str(workdir / "data/claims.csv"), embedder=emb)
    agent = InvestigatorAgent(tb)
    dup = next(c for c in tb.claims if c["integrity_label"] == "duplicate")
    r = agent.investigate(dup["claim_id"])
    assert r["determination"] == "DENY"
    assert "duplicate" in r["reason"].lower()
    assert len(r["trace"]) >= 1  # the agent actually used tools


def test_agent_catches_unbundling(workdir):
    from agent.investigator import InvestigatorAgent
    from agent.tools import PiToolbox
    from embeddings import train_from_claims
    emb = train_from_claims(str(workdir / "data/claims.csv"))
    tb = PiToolbox(str(workdir / "data/claims.csv"), embedder=emb)
    agent = InvestigatorAgent(tb)
    unb = next(c for c in tb.claims if c["integrity_label"] == "unbundling")
    r = agent.investigate(unb["claim_id"])
    assert r["determination"] == "DENY"


def test_agent_passes_clean_claims(workdir):
    from agent.investigator import InvestigatorAgent
    from agent.tools import PiToolbox
    from embeddings import train_from_claims
    emb = train_from_claims(str(workdir / "data/claims.csv"))
    tb = PiToolbox(str(workdir / "data/claims.csv"), embedder=emb)
    agent = InvestigatorAgent(tb)
    # A clean claim with no top-EM / unbundle, and no duplicate peer (the first
    # half of an injected duplicate pair is labeled clean but legitimately looks
    # like a duplicate — exclude those, since both halves warrant review).
    from collections import Counter
    key_counts = Counter((c["member_id"], c["provider_id"], c["codes"]) for c in tb.claims)
    clean = next(c for c in tb.claims if c["integrity_label"] == "clean"
                 and "P1004" not in c["codes"] and "P6001" not in c["codes"]
                 and key_counts[(c["member_id"], c["provider_id"], c["codes"])] == 1)
    r = agent.investigate(clean["claim_id"])
    assert r["determination"] == "PAY"
