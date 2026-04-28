"""Command-line interface for LCSlot research training."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from omegaconf import OmegaConf
from rich.console import Console

from lcslot.checkpoint import load_checkpoint_config
from lcslot.config import load_config, load_config_from_mapping
from lcslot.engine import ResearchTrainer
from lcslot.longbench import LongBenchEvaluator, load_longbench_jsonl, load_longbench_v2
from lcslot.optim import SUPPORTED_OPTIMIZERS
from lcslot.reader import FakeReader, HFLocalReader, ReaderRequest


app = typer.Typer(help="LCSlot research training CLI.")
console = Console()


@app.command("inspect-config")
def inspect_config(
    overrides: Annotated[list[str] | None, typer.Argument(help="OmegaConf dotlist overrides.")] = None,
) -> None:
    """Print the resolved experiment config."""

    config = load_config(overrides or [])
    console.print(OmegaConf.to_yaml(OmegaConf.create(asdict(config))))


@app.command("train")
def train(
    steps: Annotated[int | None, typer.Option(help="Override trainer.steps.")] = None,
    output_dir: Annotated[str | None, typer.Option(help="Override paths.output_dir.")] = None,
    optimizer: Annotated[str | None, typer.Option(help="Override optimizer.name.")] = None,
    resume_from: Annotated[Path | None, typer.Option(help="Resume checkpoint path.")] = None,
) -> None:
    """Run a configured research training job."""

    overrides = _cli_overrides(steps=steps, output_dir=output_dir, optimizer=optimizer)
    config = _load_train_config(overrides, resume_from=resume_from, explicit_optimizer=optimizer)
    report = ResearchTrainer(config).train(resume_from=resume_from)
    console.print(
        f"steps={report.steps} final_loss={report.final_loss:.4f} "
        f"parameter_delta={report.parameter_delta:.4f} checkpoint={report.checkpoint_path}"
    )


@app.command("eval")
def evaluate(
    output_dir: Annotated[str | None, typer.Option(help="Override paths.output_dir.")] = None,
    optimizer: Annotated[str | None, typer.Option(help="Override optimizer.name.")] = None,
) -> None:
    """Run a one-batch evaluation using the configured model."""

    overrides = _cli_overrides(steps=None, output_dir=output_dir, optimizer=optimizer)
    config = load_config(overrides)
    metrics = ResearchTrainer(config).evaluate()
    for name, value in metrics.items():
        console.print(f"{name}={value:.4f}")


@app.command("reader-smoke")
def reader_smoke(
    question: Annotated[str, typer.Option(help="Question to send to the reader.")] = "Which option is correct?",
    context: Annotated[str | None, typer.Option(help="Optional context for the reader.")] = None,
    model_id: Annotated[str, typer.Option(help="Hugging Face model id.")] = "Qwen/Qwen3.5-4B",
    fake_reader: Annotated[bool, typer.Option(help="Use deterministic fake reader instead of loading a model.")] = False,
    max_new_tokens: Annotated[int, typer.Option(help="Maximum generated tokens for HF reader.")] = 64,
    quantization: Annotated[
        str | None,
        typer.Option(help="Optional HF quantization mode: 4bit or 8bit."),
    ] = None,
) -> None:
    """Run a minimal reader generation smoke test."""

    reader = _build_reader(
        model_id=model_id,
        fake_reader=fake_reader,
        max_new_tokens=max_new_tokens,
        quantization=quantization,
    )
    response = reader.generate(ReaderRequest(question=question, context=context))
    console.print(f"model={response.model_id} input_tokens={response.input_tokens} output_tokens={response.output_tokens}")
    console.print(f"answer={response.text}")


@app.command("longbench-eval")
def longbench_eval(
    fixture: Annotated[Path | None, typer.Option(help="JSONL fixture path. If omitted, loads THUDM/LongBench-v2.")] = None,
    limit: Annotated[int | None, typer.Option(help="Limit examples for smoke runs.")] = 10,
    model_id: Annotated[str, typer.Option(help="Hugging Face model id.")] = "Qwen/Qwen3.5-4B",
    fake_reader: Annotated[bool, typer.Option(help="Use deterministic fake reader instead of loading a model.")] = False,
    fake_answer_needle: Annotated[
        list[str] | None,
        typer.Option(help="Fake reader mapping as substring=answer. Can be repeated."),
    ] = None,
    include_full_context: Annotated[
        bool,
        typer.Option(help="Also run full-context prompting, the mode comparable to official LongBench scores."),
    ] = False,
    max_new_tokens: Annotated[int, typer.Option(help="Maximum generated tokens for HF reader.")] = 32,
    quantization: Annotated[
        str | None,
        typer.Option(help="Optional HF quantization mode: 4bit or 8bit."),
    ] = None,
    chunk_words: Annotated[int, typer.Option(help="Words per LCSlot memory chunk.")] = 160,
) -> None:
    """Run question-only versus LCSlot LongBench-style evaluation."""

    reader = _build_reader(
        model_id=model_id,
        fake_reader=fake_reader,
        max_new_tokens=max_new_tokens,
        quantization=quantization,
        fake_answer_needle=fake_answer_needle,
    )
    if fixture is not None:
        examples = load_longbench_jsonl(fixture)
        if limit is not None:
            examples = examples[:limit]
    else:
        examples = load_longbench_v2(limit=limit)

    report = LongBenchEvaluator(reader=reader, chunk_words=chunk_words).evaluate(
        examples,
        include_full_context=include_full_context,
    )
    console.print(f"examples={report.examples}")
    console.print(f"question_only_accuracy={report.question_only_accuracy:.4f}")
    console.print(f"lcslot_accuracy={report.lcslot_accuracy:.4f}")
    if report.full_context_accuracy is not None:
        console.print(f"full_context_accuracy={report.full_context_accuracy:.4f}")
    console.print(f"official_longbench_v2_qwen35_4b={report.official_comparison.score:.4f}")
    console.print(f"official_source={report.official_comparison.source}")


def _cli_overrides(*, steps: int | None, output_dir: str | None, optimizer: str | None) -> list[str]:
    overrides: list[str] = []
    if steps is not None:
        overrides.append(f"trainer.steps={steps}")
        overrides.append(f"scheduler.total_steps={max(1, steps)}")
    if output_dir is not None:
        overrides.append(f"paths.output_dir={output_dir}")
    if optimizer is not None:
        overrides.append(f"optimizer.name={optimizer}")
    return overrides


def _load_train_config(
    overrides: list[str],
    *,
    resume_from: Path | None,
    explicit_optimizer: str | None,
):
    if resume_from is None:
        return load_config(overrides)

    checkpoint_config = load_checkpoint_config(resume_from)
    if checkpoint_config:
        return load_config_from_mapping(checkpoint_config, overrides)

    inferred_optimizer = _infer_optimizer_from_resume_path(resume_from)
    if explicit_optimizer is None and inferred_optimizer is not None:
        overrides = [*overrides, f"optimizer.name={inferred_optimizer}"]
    return load_config(overrides)


def _infer_optimizer_from_resume_path(path: Path) -> str | None:
    parts = [part.lower() for part in path.parts]
    for optimizer_name in SUPPORTED_OPTIMIZERS:
        if optimizer_name in parts:
            return optimizer_name
    return None


def _build_reader(
    *,
    model_id: str,
    fake_reader: bool,
    max_new_tokens: int,
    quantization: str | None,
    fake_answer_needle: list[str] | None = None,
):
    quantization = _normalize_quantization(quantization)
    if fake_reader:
        return FakeReader(answer_by_prompt=_parse_fake_answer_needles(fake_answer_needle), default_answer="A")
    return HFLocalReader(model_id=model_id, max_new_tokens=max_new_tokens, quantization=quantization)


def _normalize_quantization(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.lower()
    if normalized not in {"4bit", "8bit"}:
        raise typer.BadParameter("quantization must be one of: 4bit, 8bit")
    return normalized


def _parse_fake_answer_needles(items: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter("fake answer needles must use substring=answer")
        needle, answer = item.rsplit("=", 1)
        parsed[needle] = answer
    return parsed


def main() -> None:
    app()


if __name__ == "__main__":
    main()
