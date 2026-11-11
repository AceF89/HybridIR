"""HybridIR command line: dataset download, pipeline run + eval, and a metrics demo."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .eval import evaluate

app = typer.Typer(
    add_completion=False,
    help="Hybrid retrieval + reranking with an IR eval harness.",
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"hybridir {__version__}")


@app.command("eval-demo")
def eval_demo() -> None:
    """Run the evaluation harness on a tiny synthetic example (no models/data needed)."""
    qrels = {"q1": {"d1": 1, "d2": 1, "d5": 1}, "q2": {"d3": 1}}
    run = {
        "q1": {"d1": 9.0, "d9": 8.0, "d2": 7.0, "d5": 1.0},
        "q2": {"d7": 5.0, "d3": 4.0},
    }
    metrics = ["ndcg@10", "recall@100", "mrr@10", "map", "precision@3"]
    _print_metrics("HybridIR eval harness (synthetic demo)", evaluate(qrels, run, metrics))


@app.command()
def download(dataset: str, out: str = "data/datasets") -> None:
    """Download a BEIR dataset (e.g. scifact, nfcorpus, fiqa)."""
    from .datasets import download_beir

    console.print(f"Downloading BEIR/{dataset} ...")
    path = download_beir(dataset, out)
    console.print(f"[green]ready[/green] -> {path}")


@app.command()
def run(config: str, data_dir: str = "data/datasets") -> None:
    """Run a hybrid pipeline from a YAML config and report IR metrics."""
    from .config import load_config
    from .datasets import download_beir
    from .pipeline import run_pipeline

    cfg = load_config(config)
    ds_dir = Path(data_dir) / cfg.dataset
    if not ds_dir.exists():
        console.print(f"Dataset not found locally; downloading BEIR/{cfg.dataset} ...")
        download_beir(cfg.dataset, data_dir)

    console.print(f"Running on [bold]{cfg.dataset}[/bold] (split={cfg.split}) ...")
    res = run_pipeline(cfg, ds_dir)
    _print_metrics(f"HybridIR -- {cfg.dataset} [{'+'.join(res.retrievers)}]", res.metrics)

    notes = [
        f"{res.n_queries} queries",
        f"{res.n_docs} docs",
        f"retrievers={'+'.join(res.retrievers)}",
    ]
    if res.skipped:
        notes.append(f"skipped (not yet implemented): {','.join(res.skipped)}")
    if res.rerank_pending:
        notes.append("rerank: pending")
    console.print(f"[dim]{' · '.join(notes)}[/dim]")


def _print_metrics(title: str, metrics: dict[str, float]) -> None:
    table = Table(title=title)
    table.add_column("metric")
    table.add_column("score", justify="right")
    for name, value in metrics.items():
        table.add_row(name, f"{value:.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
