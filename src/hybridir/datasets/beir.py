"""Load BEIR datasets (corpus.jsonl, queries.jsonl, qrels/<split>.tsv).

BEIR is the standard zero-shot IR benchmark. Each dataset ships three files, and
learning to parse them by hand (instead of hiding behind a wrapper) is half the
point of building retrieval from scratch.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import requests

from ..retrievers.base import Corpus, Queries

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
Qrels = dict[str, dict[str, int]]


def download_beir(name: str, out_dir: str | Path = "data/datasets") -> Path:
    """Download + unzip a BEIR dataset. Returns the dataset directory."""
    out = Path(out_dir)
    dest = out / name
    if dest.exists():
        return dest
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / f"{name}.zip"
    url = BEIR_URL.format(name=name)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    zip_path.unlink(missing_ok=True)
    return dest


def load_beir(path: str | Path, split: str = "test") -> tuple[Corpus, Queries, Qrels]:
    """Parse a downloaded BEIR dataset directory into (corpus, queries, qrels)."""
    path = Path(path)
    corpus: Corpus = {}
    with open(path / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = {"title": d.get("title", ""), "text": d.get("text", "")}

    queries: Queries = {}
    with open(path / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]

    qrels: Qrels = {}
    qrels_file = path / "qrels" / f"{split}.tsv"
    with open(qrels_file, encoding="utf-8") as f:
        header = next(f)  # noqa: F841  (query-id\tcorpus-id\tscore)
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)

    # keep only queries that have judgments for this split
    queries = {qid: q for qid, q in queries.items() if qid in qrels}
    return corpus, queries, qrels
