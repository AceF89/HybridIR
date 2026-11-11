"""HybridIR command line: dataset download, (soon) index/search/eval, and a
metrics demo that runs with no models or data."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .eval import evaluate

app = typer.Typer(
    add_completion=False, help="Hybrid retrieval + reranking with an IR eval harness."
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
        "q1": {"d1": 9.0, "d9": 8.0, "d2": 7.0, "d5": 1.0},  # ranked: d1, d9, d2, d5
        "q2": {"d7": 5.0, "d3": 4.0},  # ranked: d7, d3
    }
    metrics = ["ndcg@10", "recall@100", "mrr@10", "map", "precision@3"]
    results = evaluate(qrels, run, metrics)
    table = Table(title="HybridIR eval harness (synthetic demo)")
    table.add_column("metric")
    table.add_column("score", justify="right")
    for name, value in results.items():
        table.add_row(name, f"{value:.4f}")
    console.print(table)


@app.command()
def download(dataset: str, out: str = "data/datasets") -> None:
    """Download a BEIR dataset (e.g. scifact, nfcorpus, fiqa)."""
    from .datasets import download_beir

    console.print(f"Downloading BEIR/{dataset} ...")
    path = download_beir(dataset, out)
    console.print(f"[green]ready[/green] -> {path}")


@app.command()
def run(config: str) -> None:
    """Run a full hybrid pipeline from a YAML config. (Retriever backends: roadmap steps 4-6.)"""
    from .config import load_config

    cfg = load_config(config)
    console.print(f"Loaded pipeline for [bold]{cfg.dataset}[/bold] (split={cfg.split}).")
    console.print(
        "[yellow]Retriever backends + reranking land in roadmap steps 4-6; "
        "the metrics + fusion core is already wired and tested.[/yellow]"
    )
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
