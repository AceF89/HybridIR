"""SPLADE learned-sparse retrieval.

SPLADE (Formal et al., 2021) runs each input token through a BERT masked-LM head
and pools the vocabulary logits into a single sparse vector per text:

    w_j = max_i  log(1 + ReLU(logit_{i,j}))

A document is therefore represented by a few hundred weighted *vocabulary terms*:
the ones it contains plus the ones the model expands to (synonyms, morphological
variants). It stays a lexical, inverted-index model at serving time -- but a
*learned* one, so it closes the vocabulary-mismatch gap that pure BM25 cannot.
Relevance is the dot product of the two sparse vectors.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .base import Corpus, Queries, Run


class SpladeRetriever:
    name = "splade"

    def __init__(
        self,
        model: str = "naver/splade-cocondenser-ensembledistil",
        batch_size: int = 32,
        max_length: int = 256,
    ) -> None:
        # lazy imports: torch/transformers live behind the optional [models] extra
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._torch = torch
        self.model_name = model
        self.batch_size = batch_size
        self.max_length = max_length
        self._tok = AutoTokenizer.from_pretrained(model)
        self._model = AutoModelForMaskedLM.from_pretrained(model)
        self._model.eval()
        self._doc_ids: list[str] = []
        self._doc_mat: sparse.csr_matrix | None = None  # (n_docs, vocab)

    def _encode(self, texts: list[str]) -> sparse.csr_matrix:
        """Encode texts into an (n_texts, vocab) sparse matrix of SPLADE weights."""
        torch = self._torch
        rows: list[sparse.csr_matrix] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            enc = self._tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**enc).logits  # (b, seq, vocab)
            # log(1 + ReLU(logits)), zero out padding, then max-pool over tokens
            weighted = torch.log1p(torch.relu(logits))
            weighted = weighted * enc["attention_mask"].unsqueeze(-1)
            pooled = weighted.max(dim=1).values  # (b, vocab)
            rows.append(sparse.csr_matrix(pooled.numpy().astype(np.float32)))
        return sparse.vstack(rows).tocsr()

    def index(self, corpus: Corpus) -> None:
        self._doc_ids = list(corpus.keys())
        texts = [
            f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()
            for d in self._doc_ids
        ]
        self._doc_mat = self._encode(texts)

    def search(self, queries: Queries, top_k: int = 1000) -> Run:
        if self._doc_mat is None:
            raise RuntimeError("index() must be called before search()")
        qids = list(queries.keys())
        q_mat = self._encode([queries[x] for x in qids])  # (n_queries, vocab)
        scores = (q_mat @ self._doc_mat.T).toarray()  # (n_queries, n_docs)
        k = min(top_k, len(self._doc_ids))
        run: Run = {}
        for i, qid in enumerate(qids):
            row = scores[i]
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx])]
            run[qid] = {self._doc_ids[int(j)]: float(row[j]) for j in idx}
        return run
