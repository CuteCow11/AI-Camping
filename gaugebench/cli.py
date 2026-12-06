from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from pathlib import Path

import click

LOGGER = logging.getLogger("gaugebench")


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.option(
    "--root",
    type=click.Path(file_okay=False, path_type=Path),
    default=_default_root,
    show_default=True,
    help="GaugeBench project root directory.",
)
@click.pass_context
def main(ctx: click.Context, verbose: bool, root: Path) -> None:
    """GaugeBench synthetic gauge evaluation pipeline."""
    _configure_logging(verbose)
    ctx.ensure_object(dict)
    ctx.obj["root"] = root.resolve()


@main.command()
@click.option("--n", type=click.IntRange(min=1), default=600, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--task",
    type=click.Choice(["all", "T1", "T2", "T3", "T4", "T5", "T6"]),
    default="all",
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for generated images and tasks.jsonl.",
)
@click.option(
    "--config",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Generation YAML config path.",
)
@click.pass_context
def generate(
    ctx: click.Context,
    n: int,
    seed: int,
    task: str,
    out: Path | None,
    config: Path | None,
) -> None:
    """Generate synthetic gauge images, tasks, and ground truth."""
    root: Path = ctx.obj["root"]
    out_dir = out or (root / "samples")
    cfg_path = config or (root / "configs" / "gen.yaml")
    click.echo(
        click.style(
            f"[generate] n={n} seed={seed} task={task} out={out_dir} config={cfg_path}",
            fg="cyan",
        )
    )
    from gaugebench.gen.tasks import generate_dataset

    tasks_path = generate_dataset(
        n=n,
        seed=seed,
        task_filter=task,
        out_dir=out_dir,
        config_path=cfg_path,
    )
    click.echo(click.style(f"[generate] wrote {tasks_path}", fg="green"))


@main.command()
@click.option(
    "--tasks",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Path to tasks.jsonl.",
)
@click.option(
    "--report",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Path to validation_report.json.",
)
@click.option("--skip-ocr", is_flag=True, help="Skip EasyOCR check for fast smoke runs.")
@click.option("--export-audit/--no-export-audit", default=True, show_default=True)
@click.pass_context
def validate(
    ctx: click.Context,
    tasks: Path | None,
    report: Path | None,
    skip_ocr: bool,
    export_audit: bool,
) -> None:
    """Run independent solvability, OCR, CV, mutation, and audit checks."""
    root: Path = ctx.obj["root"]
    tasks_path = tasks or (root / "samples" / "tasks.jsonl")
    report_path = report or (root / "samples" / "validation_report.json")
    click.echo(click.style(f"[validate] tasks={tasks_path}", fg="cyan"))
    from gaugebench.validate.audit import run_full_validation

    summary = run_full_validation(
        tasks_path=tasks_path,
        report_path=report_path,
        validation_md_path=root / "VALIDATION.md",
        skip_ocr=skip_ocr,
        export_audit=export_audit,
    )
    click.echo(
        click.style(
            f"[validate] passed={summary['passed']} dataset_hash={summary['dataset_hash']}",
            fg="green" if summary["passed"] else "red",
        )
    )
    if not summary["passed"]:
        raise click.ClickException("validation failed")


@main.command(name="eval")
@click.option(
    "--tasks",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Path to tasks.jsonl.",
)
@click.option(
    "--models-config",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Path to models.yaml.",
)
@click.option("--model", "model_names", multiple=True, help="Filter to specific model names.")
@click.option(
    "--condition",
    type=click.Choice(["all", "standard", "text_only", "zoom", "probe"]),
    default="all",
    show_default=True,
)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option("--replay", is_flag=True, help="Replay purely from cache/ without API calls.")
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Response cache directory.",
)
@click.option(
    "--smoke-test",
    is_flag=True,
    help="Send one JSON connectivity check to each configured model.",
)
@click.pass_context
def eval_cmd(
    ctx: click.Context,
    tasks: Path | None,
    models_config: Path | None,
    model_names: tuple[str, ...],
    condition: str,
    limit: int | None,
    replay: bool,
    cache_dir: Path | None,
    smoke_test: bool,
) -> None:
    """Evaluate multimodal models or replay cached responses."""
    from gaugebench.eval.models import load_model_specs, smoke_test_models

    root: Path = ctx.obj["root"]
    cfg_path = models_config or (root / "configs" / "models.yaml")
    defaults, specs = load_model_specs(cfg_path)
    if model_names:
        selected = [s for s in specs if s.name in model_names]
        if not selected:
            raise click.ClickException(f"no models matched {model_names}")
        specs = selected

    if smoke_test:
        click.echo(click.style(f"[eval] smoke-testing {len(specs)} models", fg="cyan"))
        responses = asyncio.run(smoke_test_models(specs, defaults))
        failures = 0
        for resp in responses:
            if resp.error or resp.parsed is None:
                failures += 1
                msg = resp.error or f"unparseable output: {resp.raw_text!r}"
                click.echo(
                    click.style(f"  FAIL {resp.model_name} ({resp.litellm_id}): {msg}", fg="red")
                )
            else:
                click.echo(
                    click.style(
                        f"  OK   {resp.model_name} ({resp.litellm_id}) "
                        f"latency={resp.latency_s:.2f}s answer={resp.parsed.get('answer')!r}",
                        fg="green",
                    )
                )
        if failures:
            raise click.ClickException(f"{failures} model smoke test(s) failed")
        return

    tasks_path = tasks or (root / "samples" / "tasks.jsonl")
    cdir = cache_dir or (root / "cache")
    from gaugebench.eval.run_eval import run_evaluation

    results_path = run_evaluation(
        tasks_path=tasks_path,
        specs=specs,
        defaults=defaults,
        condition=condition,
        limit=limit,
        replay=replay,
        cache_dir=cdir,
        out_path=root / "samples" / "predictions.jsonl",
    )
    click.echo(click.style(f"[eval] wrote {results_path}", fg="green"))


@main.command()
@click.option(
    "--tasks",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
)
@click.option(
    "--results",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
)
@click.pass_context
def analyze(
    ctx: click.Context,
    tasks: Path | None,
    results: Path | None,
    out_dir: Path | None,
) -> None:
    """Compute metrics, psychometric curves, error taxonomy, and FINDINGS.md."""
    root: Path = ctx.obj["root"]
    tasks_path = tasks or (root / "samples" / "tasks.jsonl")
    results_path = results or (root / "samples" / "predictions.jsonl")
    figures_dir = out_dir or (root / "samples" / "figures")
    from gaugebench.analysis.findings import run_analysis

    findings_path = run_analysis(
        tasks_path=tasks_path,
        predictions_path=results_path,
        figures_dir=figures_dir,
        findings_md_path=root / "FINDINGS.md",
    )
    click.echo(click.style(f"[analyze] wrote {findings_path}", fg="green"))


@main.command()
@click.option("--port", type=click.IntRange(1024, 65535), default=8501, show_default=True)
@click.option("--headless", is_flag=True, help="Run Streamlit in headless mode.")
@click.pass_context
def dashboard(ctx: click.Context, port: int, headless: bool) -> None:
    """Launch the Streamlit evaluation dashboard."""
    root: Path = ctx.obj["root"]
    app_path = Path(__file__).resolve().parent / "app" / "dashboard.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])
    click.echo(click.style(f"[dashboard] starting on port {port}", fg="cyan"))
    subprocess.run(cmd, cwd=root, check=True)


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1024, 65535), default=8000, show_default=True)
@click.pass_context
def web(ctx: click.Context, host: str, port: int) -> None:
    """Launch the React frontend and GaugeBench HTTP inference API server."""
    from gaugebench.app.server import serve_web

    root: Path = ctx.obj["root"]
    dist_dir = root / "frontend" / "dist"
    if not dist_dir.exists():
        click.echo(
            click.style(
                "[web] frontend/dist missing; serving API/static only. "
                "Build UI via `npm install && npm run build` in frontend/.",
                fg="yellow",
            )
        )
    click.echo(click.style(f"[web] listening on http://{host}:{port}", fg="green"))
    serve_web(host=host, port=port)


@main.command(name="all")
@click.option("--n", type=click.IntRange(min=1), default=600, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--replay", is_flag=True, help="Replay evaluation purely from cache/.")
@click.option("--skip-ocr", is_flag=True, help="Skip EasyOCR check during validation.")
@click.pass_context
def all_cmd(ctx: click.Context, n: int, seed: int, replay: bool, skip_ocr: bool) -> None:
    """Run generate, validate, eval, and analyze end to end."""
    ctx.invoke(generate, n=n, seed=seed, task="all", out=None, config=None)
    ctx.invoke(validate, tasks=None, report=None, skip_ocr=skip_ocr, export_audit=True)
    ctx.invoke(
        eval_cmd,
        tasks=None,
        models_config=None,
        model_names=(),
        condition="all",
        limit=None,
        replay=replay,
        cache_dir=None,
        smoke_test=False,
    )
    ctx.invoke(analyze, tasks=None, results=None, out_dir=None)
    click.echo(click.style("[all] pipeline finished", fg="green"))
