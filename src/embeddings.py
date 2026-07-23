"""Custom domain-specific embedding model for procedure codes — from scratch.

Trains code embeddings directly on claim data using the word2vec-as-matrix-
factorization result (Levy & Goldberg, 2014): skip-gram with negative sampling
implicitly factorizes a shifted positive PMI matrix. We build it explicitly:

  1. Co-occurrence: count code pairs that appear together on the same claim.
  2. PPMI: positive pointwise mutual information, shifted by log(k) negatives.
  3. Factorize PPMI with truncated SVD -> dense code vectors.

The result is a genuine domain embedding: codes that get billed together land
near each other, so we get semantic similarity over codes and, by pooling,
over whole claims. No pretrained model, no external embedding API.

Interface mirrors a production embedder so it can be swapped for a
SentenceTransformer / Azure OpenAI embedding behind .encode_claim().
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


class CodeEmbedder:
    def __init__(self, dim: int = 16, neg_shift: int = 1):
        self.dim = dim
        self.neg_shift = neg_shift  # k in shifted PPMI = PMI - log(k)
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}
        self.vectors: np.ndarray | None = None

    def fit(self, claim_code_lists: list[list[str]]) -> "CodeEmbedder":
        self.vocab = sorted({c for codes in claim_code_lists for c in codes})
        self.index = {c: i for i, c in enumerate(self.vocab)}
        V = len(self.vocab)

        cooc = np.zeros((V, V))
        unigram = Counter()
        for codes in claim_code_lists:
            ids = [self.index[c] for c in set(codes)]
            for a in ids:
                unigram[a] += 1
                for b in ids:
                    if a != b:
                        cooc[a, b] += 1

        total = cooc.sum()
        if total == 0:
            raise ValueError("no co-occurrences to train on")
        # PPMI = max(0, log( P(a,b) / (P(a)P(b)) ) - log(k))
        p_ab = cooc / total
        p_a = np.array([unigram[i] for i in range(V)], dtype=float)
        p_a = p_a / p_a.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(p_ab / np.outer(p_a, p_a))
        pmi[~np.isfinite(pmi)] = 0.0
        ppmi = np.maximum(pmi - np.log(self.neg_shift), 0.0)

        # Symmetric factorization via SVD: PPMI ~ U S V^T ; embedding = U sqrt(S)
        U, S, _ = np.linalg.svd(ppmi)
        d = min(self.dim, int((S > 1e-9).sum()))
        self.vectors = U[:, :d] * np.sqrt(S[:d])
        # L2 normalize for cosine similarity
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = self.vectors / np.where(norms == 0, 1, norms)
        return self

    def encode_code(self, code: str) -> np.ndarray:
        return self.vectors[self.index[code]] if code in self.index else np.zeros(self.vectors.shape[1])

    def encode_claim(self, codes: list[str]) -> np.ndarray:
        """Mean-pool code vectors -> a claim-level embedding."""
        vecs = [self.encode_code(c) for c in codes if c in self.index]
        if not vecs:
            return np.zeros(self.vectors.shape[1])
        v = np.mean(vecs, axis=0)
        n = np.linalg.norm(v)
        return v / n if n else v

    def nearest_codes(self, code: str, k: int = 4) -> list[tuple[str, float]]:
        q = self.encode_code(code)
        sims = self.vectors @ q
        order = np.argsort(-sims)
        return [(self.vocab[i], round(float(sims[i]), 3)) for i in order if self.vocab[i] != code][:k]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, vectors=self.vectors, vocab=np.array(self.vocab))
        sample = {c: self.nearest_codes(c, 3) for c in self.vocab[:8]}
        Path(path).with_suffix(".neighbors.json").write_text(json.dumps(sample, indent=2))


def train_from_claims(claims_csv: str = "data/claims.csv", dim: int = 16) -> CodeEmbedder:
    import csv
    code_lists = [row["codes"].split("|") for row in csv.DictReader(open(claims_csv))]
    return CodeEmbedder(dim=dim).fit(code_lists)


if __name__ == "__main__":
    emb = train_from_claims()
    emb.save("models/code_embeddings.npz")
    print(f"Trained {len(emb.vocab)}-code embedding, dim={emb.vectors.shape[1]}")
    for code in ["P1001", "P6001", "P2001"]:
        print(f"  {code} nearest: {emb.nearest_codes(code, 3)}")
