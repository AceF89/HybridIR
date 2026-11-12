"""HybridIR command line: dataset download, pipeline run, ablation bench, metrics demo."""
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


def _ensure_dataset(dataset: str, data_dir: str) -> Path:
    ds_dir = Path(data_dir) / dataset
    if not ds_dir.exists():
        from .datasets import download_beir

        console.print(f"Dataset not found locally; downloading BEIR/{dataset} ...")
        download_beir(dataset, data_dir)
    return ds_dir


@app.command()
def run(
    config: str,
    data_dir: str = "data/datasets",
    judge_k: int = typer.Option(
        0, "--judge-k", help="Also report LLM-judged P@k over the top-k (needs an LLM API key)."
    ),
) -> None:
    """Run a single hybrid pipeline from a YAML config and report IR metrics."""
    from .config import load_config
    from .pipeline import run_pipeline

    cfg = load_config(config)
    ds_dir = _ensure_dataset(cfg.dataset, data_dir)
    console.print(f"Running on [bold]{cfg.dataset}[/bold] (split={cfg.split}) ...")
    res = run_pipeline(cfg, ds_dir, judge_k=judge_k or None)
    parts = list(res.retrievers)
    if res.reranked:
        parts.append("rerank")
    prefix = "hyde/rewrite -> " if res.transformed else ""
    _print_metrics(f"HybridIR -- {cfg.dataset} [{prefix}{'+'.join(parts)}]", res.metrics)
    console.print(f"[dim]{res.n_queries} queries · {res.n_docs} docs[/dim]")


@app.command()
def bench(config: str, data_dir: str = "data/datasets") -> None:
    """Ablation: score each enabled retriever alone vs. their RRF fusion."""
    from .config import load_config
    from .pipeline import run_ablation

    cfg = load_config(config)
    ds_dir = _ensure_dataset(cfg.dataset, data_dir)
    console.print(f"Ablation on [bold]{cfg.dataset}[/bold] (split={cfg.split}) ...")
    results, n_docs, n_queries = run_ablation(cfg, ds_dir)

    table = Table(title=f"HybridIR ablation -- {cfg.dataset}")
    table.add_column("config")
    for m in cfg.eval.metrics:
        table.add_column(m, justify="right")
    for name, metrics in results.items():
        table.add_row(name, *[f"{metrics[m]:.4f}" for m in cfg.eval.metrics])
    console.print(table)
    console.print(f"[dim]{n_queries} queries · {n_docs} docs[/dim]")


def _print_metrics(title: str, metrics: dict[str, float]) -> None:
    table = Table(title=title)
    table.add_column("metric")
    table.add_column("score", justify="right")
    for name, value in metrics.items():
        table.add_row(name, f"{value:.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
