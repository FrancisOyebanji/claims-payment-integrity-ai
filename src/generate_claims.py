"""Synthetic professional claims with known payment-integrity issues.

Each claim is a bag of procedure codes (CPT-like) plus a diagnosis, provider,
and paid amount. A subset carries INJECTED integrity issues with ground-truth
labels, so detection and the agent can be graded against truth:

  - duplicate      : same member/provider/code billed twice in a short window
  - upcoding       : a higher-intensity code billed where the peer norm is lower
  - unbundling     : component codes billed separately that should be one bundle
  - clean          : no issue

Procedure codes are organized into clinical "families" so that codes within a
family co-occur — this is the structure the custom embedding model will learn.
All data is synthetic; codes are invented (Pxxx), not real CPT codes.
"""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 7
random.seed(SEED)

# Clinical families: codes in a family tend to appear together on a claim.
FAMILIES = {
    "office_visit":   ["P1001", "P1002", "P1003", "P1004"],   # E/M levels 1-4 (intensity ordered)
    "cardiac":        ["P2001", "P2002", "P2003", "P2004"],
    "orthopedic":     ["P3001", "P3002", "P3003"],
    "imaging":        ["P4001", "P4002", "P4003"],
    "lab_panel":      ["P5001", "P5002", "P5003", "P5004", "P5005"],
    "surgery_bundle": ["P6000", "P6001", "P6002"],            # P6000 = bundle; 01/02 are components
}
CODE_PRICE = {}
for fam, codes in FAMILIES.items():
    for i, c in enumerate(codes):
        CODE_PRICE[c] = round(80 + 60 * i + (400 if fam == "surgery_bundle" else 0), 2)
CODE_PRICE["P6000"] = 900.0  # the bundled price is less than sum of components

DIAGNOSES = ["D_HTN", "D_DM", "D_CAD", "D_FX", "D_URI", "D_HLD"]
N_PROVIDERS = 60
N_CLAIMS = 9000


def _price(codes: list[str]) -> float:
    return round(sum(CODE_PRICE[c] for c in codes), 2)


def generate(out_dir: str = "data") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    start = date(2025, 1, 1)

    def add(member, provider, codes, dx, day, label="clean", note=""):
        rows.append({
            "claim_id": f"C{len(rows):06d}", "member_id": member, "provider_id": provider,
            "service_date": (start + timedelta(days=day)).isoformat(),
            "diagnosis": dx, "codes": "|".join(codes), "n_codes": len(codes),
            "paid_amount": _price(codes), "integrity_label": label, "issue_note": note,
        })

    for _ in range(N_CLAIMS):
        member = f"M{random.randrange(4000):05d}"
        provider = f"PR{random.randrange(N_PROVIDERS):03d}"
        day = random.randrange(300)
        dx = random.choice(DIAGNOSES)

        # Base clean claim: one office visit + one or two clinically-related families
        codes = [random.choice(FAMILIES["office_visit"][:3])]
        for fam in random.sample(["cardiac", "orthopedic", "imaging", "lab_panel"],
                                 k=random.randint(1, 2)):
            codes += random.sample(FAMILIES[fam], k=random.randint(1, len(FAMILIES[fam])))
        codes = sorted(set(codes))

        roll = random.random()
        if roll < 0.05:
            # UPCODING: swap the E/M level up to the max intensity
            codes = [c for c in codes if not c.startswith("P100")] + ["P1004"]
            add(member, provider, sorted(set(codes)), dx, day, "upcoding",
                "E/M billed at highest level vs peer norm")
        elif roll < 0.09:
            # UNBUNDLING: bill components separately instead of the bundle
            codes = [c for c in codes if not c.startswith("P6")] + ["P6001", "P6002"]
            add(member, provider, sorted(set(codes)), dx, day, "unbundling",
                "components P6001+P6002 billed separately vs bundle P6000")
        elif roll < 0.13:
            # DUPLICATE: same claim billed again 1-4 days later
            add(member, provider, codes, dx, day, "clean")
            add(member, provider, codes, dx, day + random.randint(1, 4), "duplicate",
                "same member/provider/codes within 4 days")
        else:
            add(member, provider, codes, dx, day, "clean")

    with open(out / "claims.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    counts = {}
    for r in rows:
        counts[r["integrity_label"]] = counts.get(r["integrity_label"], 0) + 1
    print(f"Wrote {len(rows):,} claims to {out}/claims.csv")
    print("  labels: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    generate()
